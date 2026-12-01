import argparse
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


MODEL_NAME = "baidu/Unlimited-SVG"
MODEL_REVISION = "9151a9b1fb290c1a2a67908786ba92ca11b43de8"
EVENT_PREFIX = "UNLIMITED_SVG_EVENT "


def emit_event(event, **data):
    print(EVENT_PREFIX + json.dumps({"event": event, **data}), flush=True)


def generation_streamer(tokenizer):
    from transformers.generation.streamers import BaseStreamer

    class SVGStreamer(BaseStreamer):
        def __init__(self):
            self.tokens = []
            self.prompt_pending = True

        def put(self, value):
            if self.prompt_pending:
                self.prompt_pending = False
                return
            self.tokens.extend(value.reshape(-1).tolist())
            if len(self.tokens) == 1 or len(self.tokens) % 12 == 0:
                self.publish()

        def end(self):
            self.publish()

        def publish(self):
            emit_event("source", text=tokenizer.decode(self.tokens, skip_special_tokens=True))

    return SVGStreamer()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


@contextmanager
def model_for_device(model_path, device):
    if device == "cuda":
        yield model_path
        return

    model_path = Path(model_path)
    source_path = model_path / "modeling_unlimitedsvg.py"
    source = source_path.read_text(encoding="utf-8")
    # Keep the downloaded checkpoint and its code immutable.
    replacements = (
        ("inputs_embeds[idx].masked_scatter_(images_seq_mask[idx].unsqueeze(-1).cuda(), images_in_this_batch)",
         "inputs_embeds[idx][images_seq_mask[idx]] = images_in_this_batch.to(inputs_embeds.dtype)", 1),
        ('with torch.autocast("cuda", dtype=torch.bfloat16):', "with torch.no_grad():", 2),
        ("images_crop.cuda(), images_ori.cuda()",
         "images_crop.to(device=self.device, dtype=self.dtype), images_ori.to(device=self.device, dtype=self.dtype)", 2),
        ("input_ids.unsqueeze(0).cuda().shape[1]", "input_ids.shape[0]", 3),
        (".cuda()", ".to(self.device)", 4),
    )
    for old, new, count in replacements:
        if source.count(old) != count:
            raise RuntimeError(f"Unsupported model source at {source_path}: expected {count} occurrences of {old!r}")
        source = source.replace(old, new)

    with TemporaryDirectory(prefix="unlimited_svg_mps_") as directory:
        patched = Path(directory)
        for file in model_path.iterdir():
            if file.is_file() and file.name != source_path.name:
                (patched / file.name).symlink_to(file.resolve())
        (patched / source_path.name).write_text(source, encoding="utf-8")
        yield patched


def load_mps_model(model_path):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModel.from_config(
            config, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
    # The official file lacks framework metadata. Read each tensor directly
    # onto MPS so a second complete copy is not allocated on the CPU.
    weights = list(model_path.glob("model*.safetensors"))
    if len(weights) != 1:
        raise RuntimeError("The MPS loader expects the official single-file checkpoint.")
    with safe_open(weights[0], framework="pt", device="mps", backend="pread") as shard:
        state_dict = {key: shard.get_tensor(key) for key in shard.keys()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    missing = set(missing) - {"model.vision_model.embeddings.position_ids"}
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={unexpected}")
    return model.eval().to("mps")


def main():
    parser = argparse.ArgumentParser(description="Convert an image to SVG with Unlimited-SVG.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "mps"), default="auto")
    parser.add_argument("--model-path", type=Path, help="Use an existing official model snapshot.")
    parser.add_argument("--image-size", type=int, choices=(640, 1024, 1280, 2048))
    parser.add_argument("--max-new-tokens", type=positive_int)
    parser.add_argument("--output", type=Path, default=Path("output.svg"))
    parser.add_argument("--stream-events", action="store_true", help="Print generation events for the local web UI.")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image does not exist: {args.image}")

    # PyTorch reads this setting on import. It handles unimplemented MPS operators.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from PIL import Image, ImageOps
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable. Use an arm64 Python environment on a supported Mac.")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch CUDA is unavailable.")
    image_size = args.image_size or (1024 if device == "mps" else 2048)
    max_new_tokens = args.max_new_tokens or (2048 if device == "mps" else 30000)
    raw_path = args.output.with_suffix(".txt")
    if args.output.suffix.lower() != ".svg":
        parser.error("--output must name an .svg file")

    if args.stream_events:
        emit_event("phase", phase="loading")
    model_path = args.model_path or Path(snapshot_download(
        MODEL_NAME, revision=MODEL_REVISION, ignore_patterns=["assets/*"],
    ))
    print(f"Loading model on {device} (BF16, {image_size}px)", flush=True)
    with model_for_device(model_path, device) as prepared_model:
        tokenizer = AutoTokenizer.from_pretrained(prepared_model, trust_remote_code=True)
        if device == "mps":
            model = load_mps_model(prepared_model)
        else:
            options = {"low_cpu_mem_usage": True}
            weights = list(prepared_model.glob("model*.safetensors"))
            if len(weights) == 1:
                with safe_open(weights[0], framework="pt", device="cpu") as shard:
                    metadata = shard.metadata()
                if metadata is None:
                    options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
            model = AutoModel.from_pretrained(
                prepared_model, trust_remote_code=True, use_safetensors=True,
                torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
            ).eval().to(device)
            del options
        original_generate = model.generate

        def generate(*generation_args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(max_new_tokens=max_new_tokens, no_repeat_ngram_size=0,
                          do_sample=False, repetition_penalty=1)
            if args.stream_events:
                kwargs["streamer"] = generation_streamer(tokenizer)
            return original_generate(*generation_args, **kwargs)

        model.generate = generate
        print(f"Generating SVG (up to {max_new_tokens} tokens)", flush=True)
        with TemporaryDirectory() as directory:
            prepared = Path(directory) / "input.png"
            with Image.open(args.image) as image:
                ImageOps.pad(
                    flatten_alpha(ImageOps.exif_transpose(image)), (image_size, image_size),
                    method=Image.Resampling.BICUBIC, color=(127, 127, 127),
                ).save(prepared)
            with torch.inference_mode():
                if args.stream_events:
                    emit_event("phase", phase="encoding")
                raw = model.infer(
                    tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                    output_path=directory, base_size=image_size, image_size=image_size,
                    crop_mode=False, eval_mode=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        raise RuntimeError(f"Incomplete SVG. See {raw_path}.")
    svg = match.group()
    ElementTree.fromstring(svg)
    args.output.write_text(svg, encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()

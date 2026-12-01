"""Run the Unlimited-SVG workspace on the local loopback interface."""
import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from infer_hf import EVENT_PREFIX, positive_int


ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}


class WorkspaceHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def begin(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def json_error(self, status, message):
        data = json.dumps({"message": message}, ensure_ascii=False).encode()
        self.begin(status, "application/json", len(data))
        self.wfile.write(data)

    def is_local(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin") in (None, f"http://{host}")

    def do_GET(self):
        if not self.is_local():
            return self.json_error(403, "请从本机服务地址打开页面。")
        asset = ASSETS.get(self.path)
        if asset is None:
            return self.json_error(404, "页面不存在。")
        filename, content_type = asset
        data = (ROOT / "web" / filename).read_bytes()
        self.begin(200, content_type, len(data))
        self.wfile.write(data)

    def do_POST(self):
        if not self.is_local():
            return self.json_error(403, "请从本机服务地址提交图片。")
        if self.path != "/generate":
            return self.json_error(404, "接口不存在。")
        if self.headers.get_content_type() not in IMAGE_TYPES:
            return self.json_error(415, "请选择 PNG、JPG 或 WebP 图片。")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD:
            return self.json_error(413, "请选择小于或等于 20 MB 的非空图片。")
        if not self.server.generation_lock.acquire(blocking=False):
            return self.json_error(409, "已有图片正在生成，请等当前任务完成。")
        try:
            with TemporaryDirectory(prefix="unlimited_svg_upload_") as directory:
                image = Path(directory) / "input"
                output = Path(directory) / "result.svg"
                self.connection.settimeout(30)
                with image.open("wb") as file:
                    while size:
                        chunk = self.rfile.read(min(size, 65536))
                        if not chunk:
                            return self.json_error(400, "图片传输未完成，请重试。")
                        file.write(chunk)
                        size -= len(chunk)
                self.connection.settimeout(None)
                from PIL import Image, UnidentifiedImageError
                try:
                    with Image.open(image) as opened:
                        if opened.format not in ("PNG", "JPEG", "WEBP"):
                            return self.json_error(415, "请选择 PNG、JPG 或 WebP 图片。")
                        opened.verify()
                except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
                    return self.json_error(400, "图片无法读取，请重新导出后再试。")
                self.run_generation(image, output)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.server.generation_lock.release()

    def send_event(self, data):
        self.wfile.write((json.dumps(data, ensure_ascii=False) + "\n").encode())
        self.wfile.flush()

    def run_generation(self, image, output):
        args = self.server.options
        command = [
            sys.executable, "-u", str(ROOT / "infer_hf.py"), str(image), "--stream-events",
            "--device", args.device, "--image-size", str(args.image_size),
            "--max-new-tokens", str(args.max_new_tokens), "--output", str(output),
        ]
        if args.model_path:
            command.extend(["--model-path", str(args.model_path)])
        self.begin(200, "application/x-ndjson")
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    if line.startswith(EVENT_PREFIX):
                        self.send_event(json.loads(line[len(EVENT_PREFIX):]))
                    else:
                        print(line, end="", flush=True)
                if process.wait() != 0 or not output.is_file():
                    message = ("模型未输出完整的 SVG。可以换一张更简单的图片重试。"
                               if output.with_suffix(".txt").exists() else
                               "推理未完成。请查看启动服务的终端，再重试。")
                    self.send_event({"event": "error", "message": message})
                    return
                self.send_event({"event": "result", "svg": output.read_text(encoding="utf-8")})
            finally:
                if process.poll() is None:
                    process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("auto", "mps", "cuda"), default="auto")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--image-size", type=int, choices=(640, 1024, 1280, 2048), default=1024)
    parser.add_argument("--max-new-tokens", type=positive_int, default=2048)
    args = parser.parse_args()
    if args.model_path and not args.model_path.is_dir():
        parser.error("--model-path must point to a model directory")
    with ThreadingHTTPServer(("127.0.0.1", args.port), WorkspaceHandler) as server:
        server.options = args
        server.generation_lock = Lock()
        print(f"Unlimited-SVG: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

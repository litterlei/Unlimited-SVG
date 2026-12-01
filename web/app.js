const byId = id => document.getElementById(id);
const picker = byId('file');
const drop = byId('drop');
const generate = byId('generate');
const download = byId('download');
const source = byId('source');
const status = byId('status');
let inputFile;
let inputUrl;
let outputUrl;
let busy = false;

function setStatus(message, state = '') {
  status.lastElementChild.textContent = message;
  status.dataset.state = state;
}

function clearResult() {
  if (outputUrl) URL.revokeObjectURL(outputUrl);
  outputUrl = undefined;
  download.removeAttribute('href');
  download.setAttribute('aria-disabled', 'true');
  byId('result-preview').hidden = true;
  byId('result-preview').removeAttribute('src');
  byId('result-content').hidden = false;
  byId('output-filename').textContent = '尚无生成结果';
}

function selectFile(file) {
  if (!file || busy) return;
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
    setStatus('请选择 PNG、JPG 或 WebP 图片。', 'error');
    return;
  }
  if (!file.size || file.size > 20 * 1024 * 1024) {
    setStatus('请选择小于或等于 20 MB 的非空图片。', 'error');
    return;
  }
  if (inputUrl) URL.revokeObjectURL(inputUrl);
  inputFile = file;
  inputUrl = URL.createObjectURL(file);
  byId('input-preview').src = inputUrl;
  byId('input-preview').hidden = false;
  byId('drop-content').hidden = true;
  drop.title = '点击或拖入图片以替换';
  byId('filename').textContent = file.name;
  byId('filename').title = file.name;
  generate.disabled = false;
  clearResult();
  byId('preview-status').textContent = '等待生成';
  byId('preview-description').textContent = '完成后在这里查看矢量图';
  source.textContent = '点击「生成 SVG」开始。';
  setStatus('图片已就绪');
}

picker.addEventListener('change', () => {
  selectFile(picker.files[0]);
  picker.value = '';
});

for (const type of ['dragenter', 'dragover', 'dragleave', 'drop']) {
  drop.addEventListener(type, event => {
    event.preventDefault();
    drop.classList.toggle('over', !busy && ['dragenter', 'dragover'].includes(type));
    if (type === 'drop') {
      const files = event.dataTransfer.files;
      if (files.length > 1 && !busy) {
        setStatus('每次请选择一张图片。', 'error');
      } else {
        selectFile(files[0]);
      }
    }
  });
}

function showResult(svg) {
  outputUrl = URL.createObjectURL(new Blob([svg], {type: 'image/svg+xml'}));
  const name = inputFile.name.replace(/\.[^.]+$/, '') + '.svg';
  byId('result-preview').src = outputUrl;
  byId('result-preview').hidden = false;
  byId('result-content').hidden = true;
  byId('output-filename').textContent = name;
  download.href = outputUrl;
  download.download = name;
  download.removeAttribute('aria-disabled');
  source.textContent = svg;
  source.scrollTop = 0;
  setStatus('生成完成');
}

async function readEvents(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = '';
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      pending += value;
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines) {
        if (line) onEvent(JSON.parse(line));
      }
    }
    if (pending.trim()) onEvent(JSON.parse(pending));
  } finally {
    reader.releaseLock();
  }
}

generate.addEventListener('click', async () => {
  if (busy || !inputFile) return;
  busy = true;
  generate.disabled = true;
  picker.disabled = true;
  clearResult();
  setStatus('发送到本机引擎…', 'active');
  byId('preview-status').textContent = '正在生成';
  byId('preview-description').textContent = '完整 SVG 生成后会显示在这里';
  source.textContent = '正在准备图片…';
  try {
    const response = await fetch('/generate', {
      method: 'POST',
      headers: {'Content-Type': inputFile.type},
      body: inputFile,
    });
    if (!response.ok) throw new Error((await response.json()).message);
    await readEvents(response, message => {
      if (message.event === 'phase' && message.phase === 'loading') {
        setStatus('加载模型', 'active');
        source.textContent = '正在加载本地模型权重…';
      }
      if (message.event === 'phase' && message.phase === 'encoding') {
        setStatus('编码图片', 'active');
        source.textContent = '正在读取图形特征…';
      }
      if (message.event === 'source') {
        setStatus('生成 SVG 源码', 'active');
        const atEnd = source.scrollHeight - source.scrollTop - source.clientHeight < 28;
        source.textContent = message.text;
        if (atEnd) source.scrollTop = source.scrollHeight;
      }
      if (message.event === 'result') showResult(message.svg);
      if (message.event === 'error') throw new Error(message.message);
    });
    if (!outputUrl) throw new Error('服务未返回完整结果，请重试。');
  } catch (error) {
    setStatus(error.message === 'Failed to fetch' ? '无法连接本机服务，请确认服务正在运行。' : error.message, 'error');
    byId('preview-status').textContent = '生成失败';
    byId('preview-description').textContent = '可重试，或更换一张图片';
  } finally {
    busy = false;
    generate.disabled = false;
    picker.disabled = false;
  }
});

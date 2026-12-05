const $ = s => document.querySelector(s);
const appEl = $('.app'), chat = $('#chat'), input = $('#input'), sendBtn = $('#send');
const uploadBtn = $('#upload-btn'), docFile = $('#doc-file'), toggleChunksBtn = $('#toggle-chunks');
const welcomeHTML = $('#welcome').outerHTML;
let history = [], busy = false, mode = 'both';

function greet() {
  const h = new Date().getHours();
  const g = $('#greet');
  if (g) g.textContent = h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
}
greet();

// Safe, minimal markdown: headings, bold, inline code, links, bullet/numbered lists, paragraphs
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function inlineMd(line) {
  return esc(line)
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<]+?)(?=[.,;)]*(?:\s|<|$))/g,
      (m, label, u1, u2) => { const u = u1 || u2; return `<a href="${u}" target="_blank" rel="noopener noreferrer">${label || u}</a>`; })
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}
function md(text) {
  let out = '', listTag = '';
  const closeList = () => { if (listTag) { out += `</${listTag}>`; listTag = ''; } };
  for (const rawLine of String(text || '').split('\n')) {
    const line = rawLine.trimEnd();
    if (/^---+$/.test(line.trim())) { closeList(); out += '<hr>'; continue; }
    const heading = line.match(/^#{1,3}\s+(.*)/);
    if (heading) { closeList(); out += `<h3 class="md-h">${inlineMd(heading[1])}</h3>`; continue; }
    const ul = line.match(/^\s*[*-]\s+(.*)/);
    if (ul) {
      if (listTag !== 'ul') { closeList(); out += '<ul>'; listTag = 'ul'; }
      out += `<li>${inlineMd(ul[1])}</li>`;
      continue;
    }
    const ol = line.match(/^\s*\d+\.\s+(.*)/);
    if (ol) {
      if (listTag !== 'ol') { closeList(); out += '<ol>'; listTag = 'ol'; }
      out += `<li>${inlineMd(ol[1])}</li>`;
      continue;
    }
    closeList();
    if (line.trim()) out += `<p>${inlineMd(line)}</p>`;
  }
  closeList();
  return out;
}

function addMsg(role, text, isErr = false, sources = [], chunks = []) {
  $('#welcome')?.remove();
  const el = document.createElement('div');
  el.className = `msg ${role}${isErr ? ' err' : ''}`;
  el.innerHTML = role === 'bot' ? md(text) : `<p>${esc(text)}</p>`;
  if (role === 'bot' && Array.isArray(sources) && sources.length > 0) {
    const wrap = document.createElement('div');
    wrap.className = 'sources';
    wrap.innerHTML = '<span class="sources-label">Sources:</span>' +
      sources.map(s => `<span class="source-chip">${esc(s)}</span>`).join('');
    el.append(wrap);
  }
  if (role === 'bot' && Array.isArray(chunks) && chunks.length > 0) {
    const box = document.createElement('div');
    box.className = 'chunks-box';
    box.innerHTML =
      `<div class="chunks-title">Retrieved chunks (${chunks.length})</div>` +
      chunks.map(c => {
        const metaParts = [c.label || c.source || 'unknown'];
        if (c.location) metaParts.push(c.location);
        if (typeof c.score === 'number') metaParts.push(`score ${c.score.toFixed(2)}`);
        return `<div class="chunk-item">` +
          `<div class="chunk-meta">${esc(metaParts.join(' · '))}</div>` +
          `<div class="chunk-text">${esc(c.content || '')}</div>` +
          `</div>`;
      }).join('');
    el.append(box);
  }
  chat.append(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

function setBusy(v) {
  busy = v; sendBtn.disabled = v;
  $('.go').disabled = v;
}

async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  addMsg('user', text);
  history.push({ role: 'user', content: text });
  setBusy(true);
  const typing = addMsg('bot', '');
  typing.innerHTML = '<span class="dots" role="status" aria-label="Fetching live data"><i></i><i></i><i></i></span>';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: history })
    });
    const raw = await res.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch {}
    if (!res.ok) throw new Error(data.error || data.detail || `Server error (${res.status}).`);
    if (typeof data.reply !== 'string') throw new Error('Unexpected response from server.');
    history.push({ role: 'assistant', content: data.reply });
    typing.remove();
    addMsg('bot', data.reply, false, data.sources || [], data.chunks || []);
  } catch (e) {
    history.pop();
    typing.remove();
    addMsg('bot', `Could not get an answer. ${e.message} Check that server.py is running, then try again.`, true);
  } finally {
    setBusy(false);
    input.focus();
  }
}

// Mode switch (Weather / News / Both)
document.querySelectorAll('.seg button').forEach(b => b.addEventListener('click', () => {
  mode = b.dataset.mode;
  document.querySelectorAll('.seg button').forEach(x => x.setAttribute('aria-pressed', x === b));
}));

// Quick lookup form
$('#finder').addEventListener('submit', e => {
  e.preventDefault();
  const place = $('#place').value.trim();
  if (!place) return;
  const q = {
    weather: `What is the current weather in ${place}?`,
    news: `What is the latest news in ${place}?`,
    guide: `Tell me about the history, culture, food, and places to visit in ${place}.`,
    both: `Give me the current weather, latest news, and background guide for ${place}.`
  }[mode];
  send(q);
});

// Chat composer
$('#composer').addEventListener('submit', e => {
  e.preventDefault();
  const t = input.value;
  input.value = ''; input.style.height = 'auto';
  send(t);
});
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 140) + 'px';
});

// Suggestion chips (delegated so they survive "New chat")
chat.addEventListener('click', e => {
  const chip = e.target.closest('.chip');
  if (chip) send(chip.dataset.q);
});

// New chat
$('#clear').addEventListener('click', () => {
  if (busy) return;
  history = [];
  chat.innerHTML = welcomeHTML;
  greet();
});

// Toggle retrieved chunks inspector
toggleChunksBtn.addEventListener('click', () => {
  const active = appEl.classList.toggle('show-chunks');
  toggleChunksBtn.setAttribute('aria-pressed', String(active));
  chat.scrollTop = chat.scrollHeight;
});

// Add document upload (.pdf, .txt, .md -> data/ -> re-ingest)
uploadBtn.addEventListener('click', () => {
  if (!busy) docFile.click();
});
docFile.addEventListener('change', async () => {
  const file = docFile.files[0];
  docFile.value = '';
  if (!file || busy) return;
  const formData = new FormData();
  formData.append('file', file);
  uploadBtn.disabled = true;
  uploadBtn.textContent = 'Indexing…';
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const raw = await res.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch {}
    if (!res.ok) throw new Error(data.error || data.detail || `Upload failed (${res.status}).`);
    addMsg('bot', `**Document indexed:** ${data.message}`);
  } catch (e) {
    addMsg('bot', `Document upload failed. ${e.message}`, true);
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = 'Add document';
  }
});

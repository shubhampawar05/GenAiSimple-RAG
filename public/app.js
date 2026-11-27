// app.js — browser side of DocChat. Talks to server.js through /api/*.
// The browser never sees the OpenAI key; it only calls our own server.

const $ = (id) => document.getElementById(id);
const els = {
  sidebar: $('sidebar'), scrim: $('scrim'), openSidebar: $('openSidebar'), closeSidebar: $('closeSidebar'),
  dropzone: $('dropzone'), fileInput: $('fileInput'), uploadStatus: $('uploadStatus'), maxMb: $('maxMb'),
  docList: $('docList'), docEmpty: $('docEmpty'),
  messages: $('messages'), emptyState: $('emptyState'), emptyTitle: $('emptyTitle'), emptyText: $('emptyText'),
  suggestions: $('suggestions'), composer: $('composer'), question: $('question'), sendBtn: $('sendBtn'),
  newChat: $('newChat'), pwDialog: $('passwordDialog'), pwForm: $('passwordForm'), pwInput: $('passwordInput'), pwError: $('passwordError'),
};

const state = {
  history: [],          // [{ role, content }] sent with each question so follow-ups work
  documents: [],
  streaming: null,      // AbortController while an answer is streaming
  maxFileMb: 10,
};

// ---------- Password (stored per browser, only if the server asks for one) ----------
function getPassword() {
  try { return localStorage.getItem('docchat-password') || ''; } catch { return ''; }
}
function setPassword(value) {
  try { localStorage.setItem('docchat-password', value); } catch { /* private mode: ask again next time */ }
}

let unlockResolver = null;
function askForPassword(wrong = false) {
  els.pwError.hidden = !wrong;
  els.pwInput.value = '';
  if (!els.pwDialog.open) els.pwDialog.showModal();
  els.pwInput.focus();
  return new Promise((resolve) => { unlockResolver = resolve; });
}
els.pwForm.addEventListener('submit', () => {
  setPassword(els.pwInput.value);
  unlockResolver?.();
});
// The dialog can't be dismissed: without the password nothing works.
els.pwDialog.addEventListener('cancel', (e) => e.preventDefault());

// fetch() wrapper: adds the password header and re-asks on 401.
async function api(url, options = {}) {
  const headers = { ...(options.headers || {}), 'x-app-password': getPassword() };
  const res = await fetch(url, { ...options, headers });
  if (res.status === 401) {
    await askForPassword(Boolean(getPassword()));
    return api(url, options);
  }
  return res;
}

async function readError(res) {
  try { return (await res.json()).error || `Request failed (${res.status})`; } catch { return `Request failed (${res.status})`; }
}

// ---------- Tiny, safe Markdown renderer ----------
// The LLM answers in Markdown. We escape ALL HTML first, then add our own
// tags, so a document or answer can never inject <script> into the page.
// (In bigger apps use a library like "marked" + "DOMPurify".)
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
}
function renderMarkdown(md) {
  const lines = escapeHtml(md).split('\n');
  let html = '';
  let list = null;      // 'ul' | 'ol' | null
  let para = [];
  let code = null;      // array of lines while inside ``` block

  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join('<br>'))}</p>`; para = []; } };
  const closeList = () => { if (list) { html += `</${list}>`; list = null; } };

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (line.trim().startsWith('```')) {
      if (code) { html += `<pre><code>${code.join('\n')}</code></pre>`; code = null; }
      else { flushPara(); closeList(); code = []; }
      continue;
    }
    if (code) { code.push(raw); continue; }

    const heading = line.match(/^#{1,6}\s+(.*)/);
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)/);

    if (heading) { flushPara(); closeList(); html += `<h4>${inline(heading[1])}</h4>`; }
    else if (bullet || numbered) {
      flushPara();
      const type = bullet ? 'ul' : 'ol';
      if (list !== type) { closeList(); html += `<${type}>`; list = type; }
      html += `<li>${inline((bullet || numbered)[1])}</li>`;
    } else if (!line.trim()) { flushPara(); closeList(); }
    else { closeList(); para.push(line); }
  }
  if (code) html += `<pre><code>${code.join('\n')}</code></pre>`;
  flushPara(); closeList();
  return html;
}

// ---------- Documents ----------
async function loadDocuments() {
  const res = await api('/api/documents');
  if (!res.ok) { showUploadStatus(await readError(res), 'error'); return; }
  state.documents = (await res.json()).documents;
  renderDocuments();
  renderEmptyState();
}

const FILE_ICON = '<svg class="doc-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 3h8l4 4v14H6z M14 3v4h4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>';
const TRASH_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';

function renderDocuments() {
  els.docList.innerHTML = '';
  els.docEmpty.hidden = state.documents.length > 0;
  for (const doc of state.documents) {
    const li = document.createElement('li');
    li.className = 'doc';
    li.innerHTML = `${FILE_ICON}
      <div class="doc-text"><div class="doc-name"></div><div class="doc-meta">${doc.chunks} chunks</div></div>
      <button class="icon-btn" title="Remove document" aria-label="Remove ${escapeHtml(doc.source)}">${TRASH_ICON}</button>`;
    li.querySelector('.doc-name').textContent = doc.source;
    li.querySelector('.doc-name').title = doc.source;
    li.querySelector('button').addEventListener('click', () => confirmDelete(li, doc.source));
    els.docList.append(li);
  }
}

// Deleting is permanent, so we ask first, naming the document.
function confirmDelete(li, source) {
  if (li.classList.contains('confirming')) return;
  li.classList.add('confirming');
  const row = document.createElement('div');
  row.className = 'confirm-row';
  row.innerHTML = '<button class="btn btn-danger">Remove</button><button class="btn btn-ghost">Keep</button>';
  const [remove, keep] = row.querySelectorAll('button');
  keep.addEventListener('click', () => { row.remove(); li.classList.remove('confirming'); });
  remove.addEventListener('click', async () => {
    remove.disabled = true;
    remove.textContent = 'Removing…';
    const res = await api(`/api/documents/${encodeURIComponent(source)}`, { method: 'DELETE' });
    if (!res.ok) showUploadStatus(await readError(res), 'error');
    else showUploadStatus(`Removed ${source}`, 'success');
    loadDocuments();
  });
  li.append(row);
  keep.focus();
}

function showUploadStatus(text, kind = '') {
  els.uploadStatus.hidden = !text;
  els.uploadStatus.className = `upload-status ${kind}`;
  els.uploadStatus.textContent = text;
}

async function uploadFile(file) {
  if (!file) return;
  if (file.size > state.maxFileMb * 1024 * 1024) {
    showUploadStatus(`${file.name} is larger than ${state.maxFileMb} MB. Try a smaller file.`, 'error');
    return;
  }
  els.dropzone.classList.add('busy');
  showUploadStatus(`Reading and embedding ${file.name}… this can take a few seconds.`);
  const form = new FormData();
  form.append('file', file);
  try {
    const res = await api('/api/documents', { method: 'POST', body: form });
    if (!res.ok) { showUploadStatus(await readError(res), 'error'); return; }
    const info = await res.json();
    showUploadStatus(`Added ${info.source}: ${info.pages} page(s), ${info.chunks} chunks.`, 'success');
    await loadDocuments();
  } catch {
    showUploadStatus('Upload failed. Check your connection and try again.', 'error');
  } finally {
    els.dropzone.classList.remove('busy');
    els.fileInput.value = '';
  }
}

els.fileInput.addEventListener('change', () => uploadFile(els.fileInput.files[0]));
els.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.fileInput.click(); }
});
['dragenter', 'dragover'].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.add('dragging'); }));
['dragleave', 'drop'].forEach((t) => els.dropzone.addEventListener(t, () => els.dropzone.classList.remove('dragging')));
els.dropzone.addEventListener('drop', (e) => { e.preventDefault(); uploadFile(e.dataTransfer.files[0]); });

// ---------- Empty state & suggestions ----------
function renderEmptyState() {
  if (!els.emptyState.isConnected) return;
  els.suggestions.innerHTML = '';
  if (state.documents.length === 0) {
    els.emptyTitle.textContent = 'Upload a document to start';
    els.emptyText.textContent = 'Add a PDF, TXT or Markdown file. Then ask anything about it, and every answer cites its page.';
    const btn = document.createElement('button');
    btn.className = 'btn btn-primary';
    btn.textContent = 'Upload a document';
    btn.addEventListener('click', () => els.fileInput.click());
    els.suggestions.append(btn);
    return;
  }
  els.emptyTitle.textContent = 'Ask your documents anything';
  els.emptyText.textContent = 'Answers come only from your documents, with page citations.';
  const name = state.documents[0].source;
  const ideas = [`Summarize ${name} in 5 points`, 'What are the key ideas?', 'Explain the main topic in simple words'];
  for (const idea of ideas) {
    const b = document.createElement('button');
    b.className = 'suggestion';
    b.textContent = idea;
    b.addEventListener('click', () => ask(idea));
    els.suggestions.append(b);
  }
}

// ---------- Chat ----------
function addMessage(role) {
  els.emptyState.remove();
  const wrap = document.createElement('div');
  wrap.className = `msg msg-${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  wrap.append(bubble);
  els.messages.append(wrap);
  return { wrap, bubble };
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function renderSources(wrap, sources) {
  if (!sources?.length) return;
  const details = document.createElement('details');
  details.className = 'sources';
  details.innerHTML = `<summary>${sources.length} sources used</summary><div class="source-list"></div>`;
  const list = details.querySelector('.source-list');
  for (const s of sources) {
    const card = document.createElement('div');
    card.className = 'source';
    // score = cosine similarity; shown as a % so it's easy to read
    card.innerHTML = '<div class="source-head"><span class="where"></span><span class="score"></span></div><div class="source-text"></div>';
    card.querySelector('.where').textContent = s.page ? `${s.source} · p. ${s.page}` : s.source;
    card.querySelector('.score').textContent = `${Math.round(s.score * 100)}% match`;
    card.querySelector('.source-text').textContent = s.text.replace(/\s+/g, ' ');
    list.append(card);
  }
  wrap.append(details);
}

function setStreaming(on) {
  els.sendBtn.textContent = on ? 'Stop' : 'Send';
  els.sendBtn.classList.toggle('btn-ghost', on);
  els.sendBtn.classList.toggle('btn-primary', !on);
}

async function ask(question) {
  question = question.trim();
  if (!question || state.streaming) return;

  addMessage('user').bubble.textContent = question;
  const { wrap, bubble } = addMessage('assistant');
  bubble.innerHTML = '<span class="typing" aria-label="Thinking"><span></span><span></span><span></span></span>';
  scrollToBottom();

  const controller = new AbortController();
  state.streaming = controller;
  setStreaming(true);

  let answer = '';
  let sources = [];
  try {
    const res = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history: state.history }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(await readError(res));

    // Read the NDJSON stream line by line (see server.js for the format).
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffered = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, { stream: true });
      const lines = buffered.split('\n');
      buffered = lines.pop(); // last piece may be incomplete; keep it for next round
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === 'sources') sources = event.sources;
        else if (event.type === 'token') {
          answer += event.text;
          bubble.innerHTML = renderMarkdown(answer);
          scrollToBottom();
        } else if (event.type === 'error') throw new Error(event.error);
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      bubble.classList.add('error');
      bubble.textContent = err.message || 'Something went wrong. Please try again.';
    }
  } finally {
    state.streaming = null;
    setStreaming(false);
  }

  if (answer) {
    if (controller.signal.aborted) bubble.innerHTML = renderMarkdown(answer + '\n\n*(stopped)*');
    renderSources(wrap, sources);
    state.history.push({ role: 'user', content: question }, { role: 'assistant', content: answer });
  } else if (controller.signal.aborted) {
    bubble.textContent = 'Stopped.';
  }
  scrollToBottom();
  els.question.focus();
}

els.composer.addEventListener('submit', (e) => {
  e.preventDefault();
  if (state.streaming) { state.streaming.abort(); return; } // button acts as "Stop" while streaming
  const q = els.question.value;
  els.question.value = '';
  autoGrow();
  ask(q);
});

// Enter sends, Shift+Enter adds a new line.
els.question.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    els.composer.requestSubmit();
  }
});
function autoGrow() {
  els.question.style.height = 'auto';
  els.question.style.height = `${els.question.scrollHeight + 2}px`;
}
els.question.addEventListener('input', autoGrow);

els.newChat.addEventListener('click', () => {
  state.streaming?.abort();
  state.history = [];
  els.messages.innerHTML = '';
  els.messages.append(els.emptyState);
  renderEmptyState();
  els.question.focus();
});

// ---------- Mobile drawer ----------
function toggleSidebar(open) {
  els.sidebar.classList.toggle('open', open);
  els.scrim.hidden = !open;
  if (open) els.closeSidebar.focus();
}
els.openSidebar.addEventListener('click', () => toggleSidebar(true));
els.closeSidebar.addEventListener('click', () => toggleSidebar(false));
els.scrim.addEventListener('click', () => toggleSidebar(false));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && els.sidebar.classList.contains('open')) toggleSidebar(false); });

// ---------- Start ----------
(async function init() {
  const config = await fetch('/api/config').then((r) => r.json()).catch(() => ({}));
  if (config.maxFileMb) { state.maxFileMb = config.maxFileMb; els.maxMb.textContent = config.maxFileMb; }
  if (config.passwordRequired && !getPassword()) await askForPassword();
  await loadDocuments();
  els.question.focus();
})();

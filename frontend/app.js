/* ─── app.js – StyleAI Frontend Logic ─── */
const API = 'http://localhost:8000';

let currentGender = 'men';

/* ════════ Init ════════ */
document.addEventListener('DOMContentLoaded', () => {
  checkHealth();
  loadStats();
  setInterval(checkHealth, 15000);
});

/* ════════ Health Check ════════ */
async function checkHealth() {
  const dot  = document.getElementById('api-status').querySelector('.status-dot');
  const txt  = document.getElementById('api-status').querySelector('.status-text');
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      const data = await r.json();
      dot.className  = 'status-dot ok';
      txt.textContent = data.engine_loaded ? 'Engine Ready' : 'Loading…';
    } else throw new Error();
  } catch {
    dot.className  = 'status-dot err';
    txt.textContent = 'Offline';
  }
}

/* ════════ Stats ════════ */
async function loadStats() {
  try {
    const r    = await fetch(`${API}/api/dataset-stats`);
    const data = await r.json();
    document.getElementById('stat-products').textContent = data.total_products;
    document.getElementById('stat-outfits').textContent  = data.total_outfits;
    document.getElementById('stat-brands').textContent   = data.brands;
    renderDatasetAnalysis(data);
  } catch (e) {
    console.warn('Stats load failed', e);
  }
}

function renderDatasetAnalysis(data) {
  const el = document.getElementById('dataset-analysis');
  if (!el) return;
  const rows = [
    ['Total Products', data.total_products],
    ['Curated Outfits', data.total_outfits],
    ['Unique Brands', data.brands],
    ['Price Range (INR)', `₹${Math.round(data.price_range.min)} – ₹${Math.round(data.price_range.max)}`],
    ['Avg Price (INR)', `₹${Math.round(data.price_range.avg)}`],
    ['Data Sources', data.sources.join(', ')],
  ];
  const barsData = Object.entries(data.by_occasion || {});
  const maxOcc   = Math.max(...barsData.map(([,v]) => v), 1);

  el.innerHTML = `
    ${rows.map(([k,v]) => `
      <div class="analysis-row">
        <span class="analysis-key">${k}</span>
        <span class="analysis-val">${v}</span>
      </div>`).join('')}
    <div class="analysis-bar-wrap" style="margin-top:14px">
      <p style="font-size:11px;color:var(--text-3);margin-bottom:8px;font-weight:600;text-transform:uppercase;letter-spacing:1px">By Occasion</p>
      ${barsData.map(([occ, cnt]) => `
        <div class="analysis-bar-label">
          <span>${occ}</span><span>${cnt}</span>
        </div>
        <div class="analysis-bar" style="margin-bottom:8px">
          <div class="analysis-bar-fill" style="width:${(cnt/maxOcc*100).toFixed(0)}%"></div>
        </div>`).join('')}
    </div>`;
}

/* ════════ Panel Navigation ════════ */
function showPanel(name) {
  ['chat','explore','profile'].forEach(p => {
    document.getElementById(`panel-${p}`).classList.toggle('hidden', p !== name);
    document.getElementById(`nav-${p}`).classList.toggle('active', p === name);
  });
  if (name === 'explore') loadOutfits();
}

/* ════════ Gender Toggle ════════ */
function setGender(g) {
  currentGender = g;
  document.querySelectorAll('#gender-toggle .toggle-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.value === g);
  });
}

/* ════════ Chat ════════ */
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const msg   = input.value.trim();
  if (!msg) return;

  appendUserMsg(msg);
  input.value = '';
  input.style.height = 'auto';
  showTyping(true);

  const gender  = currentGender;
  const age     = parseInt(document.getElementById('age-input').value) || 25;

  try {
    const res = await fetch(`${API}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg, gender, age }),
    });
    const data = await res.json();
    showTyping(false);
    appendAIMsg(data.reply, data.outfits || []);
  } catch (err) {
    showTyping(false);
    appendAIMsg("⚠️ Couldn't reach the API. Make sure the backend is running on port 8000.", []);
  }
}

function sendQuickPrompt(text) {
  document.getElementById('chat-input').value = text;
  sendMessage();
}

/* ─ Message rendering ─ */
function appendUserMsg(text) {
  const wrap = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'msg msg-user';
  div.innerHTML = `
    <div class="msg-avatar">You</div>
    <div class="msg-content">
      <div class="msg-bubble"><p>${escHtml(text)}</p></div>
    </div>`;
  wrap.appendChild(div);
  scrollChat();
}

function appendAIMsg(text, outfits) {
  const wrap = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'msg msg-ai';

  const cardsHtml = outfits.length
    ? `<div class="outfit-cards-row">${outfits.map(outfitCard).join('')}</div>`
    : '';

  div.innerHTML = `
    <div class="msg-avatar">✦</div>
    <div class="msg-content">
      <div class="msg-bubble"><p>${escHtml(text)}</p></div>
      ${cardsHtml}
    </div>`;
  wrap.appendChild(div);
  scrollChat();
}

function outfitCard(outfit) {
  const items    = outfit.items || [];
  const imgItems = items.slice(0, 4);
  const totalPrice = items.reduce((s,i) => s + (parseFloat(i.price_inr) || 0), 0);
  const score   = outfit.compatibility_score ? `${Math.round(outfit.compatibility_score * 100)}%` : '';
  const dataAttr = escAttr(JSON.stringify(outfit));

  const imgs = imgItems.map(item => {
    const src   = item.image ? `${API}/${item.image}` : '';
    const role  = item.role  || item.category_label || '';
    return `<div class="outfit-item-img">
      <img src="${src}" alt="${escHtml(item.name)}" onerror="this.src='data:image/svg+xml,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'100\\' height=\\'100\\'><rect fill=\\'%231a1a2e\\' width=\\'100\\' height=\\'100\\'/><text x=\\'50%\\' y=\\'50%\\' fill=\\'%23475569\\' text-anchor=\\'middle\\' dominant-baseline=\\'middle\\' font-size=\\'24\\'>👗</text></svg>'">
      <span class="item-role-badge">${escHtml(role)}</span>
    </div>`;
  }).join('');

  const gridClass = imgItems.length === 1 ? 'style="grid-template-columns:1fr"' : '';

  return `
  <div class="outfit-card" onclick='openModal(${dataAttr})'>
    <div class="outfit-card-header">
      <div class="outfit-theme">${escHtml(outfit.theme || 'Outfit')}</div>
      <div class="outfit-meta">
        ${outfit.occasion ? `<span class="tag tag-occasion">${outfit.occasion}</span>` : ''}
        ${outfit.gender   ? `<span class="tag tag-gender">${outfit.gender}</span>` : ''}
        ${outfit.source   ? `<span class="tag tag-source">${outfit.source}</span>` : ''}
        ${score           ? `<span class="tag tag-score">✦ ${score}</span>` : ''}
      </div>
    </div>
    <div class="outfit-items-grid" ${gridClass}>${imgs}</div>
    <div class="outfit-card-footer">
      <p class="outfit-rationale">${escHtml((outfit.rationale || '').substring(0,160))}…</p>
      ${totalPrice ? `<p class="outfit-price">Total: ₹${totalPrice.toLocaleString('en-IN')}</p>` : ''}
      <button class="view-detail-btn">View Full Outfit →</button>
    </div>
  </div>`;
}

/* ════════ Explore Panel ════════ */
async function loadOutfits() {
  const grid   = document.getElementById('outfits-grid');
  const gender = document.getElementById('explore-gender').value;
  const occ    = document.getElementById('explore-occasion').value;
  grid.innerHTML = `<div class="loading-spinner"><div class="spinner"></div><p>Loading outfits…</p></div>`;

  try {
    const params = new URLSearchParams();
    if (gender) params.set('gender', gender);
    if (occ)    params.set('occasion', occ);
    const res   = await fetch(`${API}/api/outfits?${params}`);
    const data  = await res.json();
    const outfits = data.outfits || [];

    if (!outfits.length) {
      grid.innerHTML = `<p style="color:var(--text-2);text-align:center;grid-column:1/-1;padding:40px">No outfits found for this filter.</p>`;
      return;
    }
    grid.innerHTML = outfits.map(o => outfitCard(o)).join('');
  } catch (e) {
    grid.innerHTML = `<p style="color:var(--accent3);grid-column:1/-1;padding:40px;text-align:center">⚠️ Failed to load. Is the backend running?</p>`;
  }
}

/* ════════ Modal ════════ */
function openModal(outfit) {
  const overlay = document.getElementById('modal-overlay');
  const content = document.getElementById('modal-content');
  const items   = outfit.items || [];
  const total   = items.reduce((s,i) => s + (parseFloat(i.price_inr)||0), 0);

  content.innerHTML = `
    <div class="modal-theme">${escHtml(outfit.theme || 'Complete Outfit')}</div>
    <div class="modal-tags">
      ${outfit.occasion ? `<span class="tag tag-occasion">${outfit.occasion}</span>` : ''}
      ${outfit.gender   ? `<span class="tag tag-gender">${outfit.gender}</span>` : ''}
      ${outfit.palette  ? `<span class="tag" style="background:rgba(255,255,255,0.05);color:var(--text-2)">🎨 ${escHtml(outfit.palette)}</span>` : ''}
      ${outfit.compatibility_score ? `<span class="tag tag-score">✦ ${Math.round(outfit.compatibility_score*100)}% Compatible</span>` : ''}
    </div>
    <div class="modal-rationale">
      <strong style="color:var(--accent)">🧠 Stylist Rationale</strong><br/>
      ${escHtml(outfit.rationale || 'A carefully curated outfit combination.')}
    </div>
    <div class="modal-items-grid">
      ${items.map(item => `
        <div class="modal-item">
          <img src="${API}/${item.image}" alt="${escHtml(item.name)}"
               onerror="this.src='data:image/svg+xml,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'160\\' height=\\'160\\'><rect fill=\\'%231a1a2e\\' width=\\'160\\' height=\\'160\\'/><text x=\\'50%\\' y=\\'50%\\' fill=\\'%23475569\\' font-size=\\'40\\' text-anchor=\\'middle\\' dominant-baseline=\\'middle\\'>👗</text></svg>'"/>
          <div class="modal-item-info">
            <div class="modal-item-role">${escHtml(item.role || item.category_label || '')}</div>
            <div class="modal-item-name">${escHtml(item.name)}</div>
            <div class="modal-item-meta">${escHtml(item.brand || '')} · ${escHtml(item.category_label || '')}</div>
            ${item.price_inr ? `<div class="modal-item-price">₹${Number(item.price_inr).toLocaleString('en-IN')}</div>` : ''}
          </div>
        </div>`).join('')}
    </div>
    ${total ? `<p style="text-align:right;margin-top:16px;font-size:16px;font-weight:700;color:var(--gold)">Total Outfit: ₹${total.toLocaleString('en-IN')}</p>` : ''}`;

  overlay.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
}

function closeModal() {
  document.getElementById('modal-overlay').classList.add('hidden');
  document.body.style.overflow = '';
}

/* ════════ Helpers ════════ */
function scrollChat() {
  const el = document.getElementById('chat-messages');
  el.scrollTop = el.scrollHeight;
}

function showTyping(show) {
  document.getElementById('typing-indicator').classList.toggle('hidden', !show);
  if (show) scrollChat();
}

function escHtml(str) {
  return String(str ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function escAttr(str) {
  return String(str ?? '').replace(/'/g, '&#39;');
}

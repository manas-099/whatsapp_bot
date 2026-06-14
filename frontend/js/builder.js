// ── State store ──
const states = [
  { id: 'start',        name: 'Start',        sub: 'Entry point',    color: '#4ade80', prompt: 'Hello, I am {agent_name} calling from {lender_name}. Am I speaking with {name}?', tag: 'Entry', x: 50, y: 40 },
  { id: 'conversation', name: 'Conversation',  sub: 'Context recall',  color: '#60a5fa', prompt: 'ACTIVE CONTEXT RECALL\nInternalize {previous_context} silently as background intelligence before engaging. This contains the customer\'s complete prior call behavior, reasons, commitments, and patterns.', tag: 'Active context recall', x: 50, y: 180 },
  { id: 'rpc',          name: 'RPC State',     sub: 'Payment intent',  color: '#fbbf24', prompt: 'You are now in RPC state. Confirm the customer\'s identity, state the EMI amount {emi_amount} due on {due_date}, and collect a firm commitment.', tag: 'Collect EMI promise', x: 50, y: 320 },
  { id: 'escalation',   name: 'Escalation',    sub: 'Human handoff',   color: '#f87171', prompt: 'The customer requires human assistance. Politely inform them a senior will follow up.', tag: 'Human handoff', x: 50, y: 460 },
];

let selectedState = null;
let convId = null;
let convVariables = {};

// ── DOM ready ──
document.addEventListener('DOMContentLoaded', () => {
  renderFlowNodes();
  bindTabs();
  document.getElementById('editGlobal').onclick = () => document.getElementById('globalModal').classList.add('open');
  selectStateById('conversation');
});

// ── Tab switching ──
function bindTabs() {
  document.querySelectorAll('.ptab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.ptab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tabId = 'tab-' + btn.dataset.tab;
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      document.getElementById(tabId).classList.add('active');
    });
  });
}

// ── Flow canvas ──
function renderFlowNodes() {
  const container = document.getElementById('flowNodes');
  const svg = document.getElementById('flowSvg');
  container.innerHTML = '';
  svg.innerHTML = `<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,1 L7,4 L0,7 Z" fill="#3d4452"/></marker></defs>`;

  const canvasW = document.getElementById('flowCanvas').offsetWidth || 600;
  const cx = canvasW / 2;

  states.forEach((s, i) => {
    const nodeW = 180;
    const nodeX = cx - nodeW / 2;
    const nodeY = 30 + i * 140;
    s._x = nodeX; s._y = nodeY;

    const div = document.createElement('div');
    div.className = 'flow-node';
    div.id = 'fn-' + s.id;
    div.style.left = nodeX + 'px';
    div.style.top = nodeY + 'px';
    div.style.minWidth = nodeW + 'px';
    div.innerHTML = `
      <div class="fn-eyebrow">
        <div style="width:7px;height:7px;border-radius:50%;background:${s.color};flex-shrink:0"></div>
        ${i === 0 ? 'Start' : i === states.length - 1 ? 'End state' : 'State'}
      </div>
      <div class="fn-name">${s.name}</div>
      <div class="fn-tag">${s.tag}</div>`;
    div.onclick = () => selectStateById(s.id);
    container.appendChild(div);

    // Draw arrow to next state (vertical chain)
    if (i < states.length - 1) {
      const y1 = nodeY + 72;
      const y2 = nodeY + 140;
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', cx); line.setAttribute('y1', y1);
      line.setAttribute('x2', cx); line.setAttribute('y2', y2 - 8);
      line.setAttribute('stroke', '#3d4452'); line.setAttribute('stroke-width', '1.5');
      line.setAttribute('stroke-dasharray', '5,4');
      line.setAttribute('marker-end', 'url(#arr)');
      svg.appendChild(line);
    }
  });
}

// ── State selection ──
function selectStateById(id) {
  const s = states.find(x => x.id === id);
  if (!s) return;
  selectedState = s;

  document.querySelectorAll('.state-row').forEach(r => r.classList.toggle('active', r.dataset.state === id));
  document.querySelectorAll('.flow-node').forEach(n => n.classList.toggle('fn-selected', n.id === 'fn-' + id));

  document.getElementById('epTitle').textContent = s.name;
  document.getElementById('epBadge').textContent = s.id === 'start' ? 'Entry' : 'State';
  document.getElementById('epName').value = s.name;
  document.getElementById('epPrompt').value = s.prompt;

  const vars = (s.prompt.match(/\{[^}]+\}/g) || []);
  document.getElementById('varChips').innerHTML = [...new Set(vars)].map(v => `<span class="var-chip">${v}</span>`).join('');
}

function selectState(el, id) { selectStateById(id); }

function saveState() {
  if (!selectedState) return;
  selectedState.name = document.getElementById('epName').value;
  selectedState.prompt = document.getElementById('epPrompt').value;
  renderFlowNodes();
  selectStateById(selectedState.id);
  showToast('State saved');
}

// ── Add state ──
let pickedColor = '#4ade80';

function addState() { document.getElementById('addStateModal').classList.add('open'); }
function closeAddState(e) {
  if (!e || e.target === document.getElementById('addStateModal')) {
    document.getElementById('addStateModal').classList.remove('open');
  }
}
function pickColor(el) {
  document.querySelectorAll('.color-swatch').forEach(s => s.classList.remove('selected'));
  el.classList.add('selected');
  pickedColor = el.dataset.color;
}
function confirmAddState() {
  const name = document.getElementById('newStateName').value.trim();
  const sub = document.getElementById('newStateSub').value.trim();
  if (!name) { showToast('Enter a state name'); return; }
  const id = name.toLowerCase().replace(/\s+/g, '_');
  states.push({ id, name, sub: sub || 'Custom state', color: pickedColor, prompt: '', tag: 'Custom', x: 0, y: 0 });
  const li = document.createElement('div');
  li.className = 'state-row';
  li.dataset.state = id;
  li.onclick = () => selectState(li, id);
  li.innerHTML = `<div class="state-dot" style="background:${pickedColor}"></div><div class="state-info"><div class="state-row-name">${name}</div><div class="state-row-sub">${sub}</div></div>`;
  document.getElementById('stateList').appendChild(li);
  renderFlowNodes();
  closeAddState();
  document.getElementById('newStateName').value = '';
  document.getElementById('newStateSub').value = '';
  showToast('State created');
}

// ── Global modal ──
function closeGlobalModal(e) {
  if (!e || e.target === document.getElementById('globalModal')) {
    document.getElementById('globalModal').classList.remove('open');
  }
}
function saveGlobal() {
  closeGlobalModal();
  showToast('Global instructions saved');
}

// ── Variable table ──
function addVariable() {
  const tbody = document.getElementById('varTableBody');
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><code>{new_var}</code></td><td>string</td><td>—</td><td>Description</td><td><button class="btn-icon-del" onclick="delVar(this)">×</button></td>`;
  tbody.appendChild(tr);
}
function delVar(btn) { btn.closest('tr').remove(); }

// ── Playground ──
let isStarting = false;

async function startConversation() {
  if (isStarting) return;
  isStarting = true;
  const btn = document.getElementById('btnStartConv');
  const status = document.getElementById('convStatus');
  btn.textContent = 'Starting…';
  status.textContent = '';
  status.className = 'conv-status';

  const lender = document.getElementById('cfgLender').value;
  const supervisor = document.getElementById('cfgSupervisor').value;
  const support = document.getElementById('cfgSupport').value;
  const phone = document.getElementById('cfgPhone').value.trim();

  try {
    const res = await API.startConversation({
      userId: 'playground_user',
      lenderId: lender,
      supervisorProvider: supervisor,
      supportProvider: support,
      customerWhatsappNumber: phone || null,
    });
    convId = res.conversation_id;
    convVariables = { name: 'Customer', emi_amount: '5200', due_date: '15 June 2026' };
    btn.textContent = '✓ Connected — ' + lender;
    btn.classList.add('active');
    status.textContent = `conv id: ${convId.slice(0, 20)}…`;
    status.className = 'conv-status ok';
    clearChat(false);
    showToast('Conversation started');
  } catch (err) {
    btn.textContent = 'Start conversation';
    status.textContent = err.message;
    status.className = 'conv-status err';
    showToast('Error: ' + err.message, true);
  } finally {
    isStarting = false;
  }
}

async function sendMessage() {
  const input = document.getElementById('pgInput');
  const text = input.value.trim();
  if (!text) return;
  if (!convId) { showToast('Start a conversation first'); return; }

  input.value = '';
  appendMsg('user', text);
  const typing = appendTyping();
  document.getElementById('pgSend').disabled = true;

  const statePrompt = selectedState ? selectedState.prompt : '';

  try {
    const res = await API.sendMessage({
      conversationId: convId,
      message: text,
      currentStatePrompt: statePrompt,
      variables: convVariables,
    });
    typing.remove();
    appendMsg('agent', res.reply || '(no reply)');
    if (res.wa_send_failed) showToast('WA send failed — check logs', true);
  } catch (err) {
    typing.remove();
    appendMsg('agent', 'Error: ' + err.message);
  } finally {
    document.getElementById('pgSend').disabled = false;
    input.focus();
  }
}

function appendMsg(role, text) {
  const msgs = document.getElementById('pgMessages');
  const empty = msgs.querySelector('.pg-empty');
  if (empty) empty.remove();

  const wrap = document.createElement('div');
  wrap.className = 'msg-wrap from-' + (role === 'user' ? 'user' : 'agent');
  const now = new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false });
  wrap.innerHTML = `<div class="msg-bubble">${escHtml(text)}</div><div class="msg-time">${now}${role === 'user' ? ' ✓✓' : ''}</div>`;
  msgs.appendChild(wrap);
  msgs.scrollTop = msgs.scrollHeight;
  return wrap;
}

function appendTyping() {
  const msgs = document.getElementById('pgMessages');
  const wrap = document.createElement('div');
  wrap.className = 'msg-wrap from-agent';
  wrap.innerHTML = `<div class="msg-bubble"><div class="msg-typing"><span></span><span></span><span></span></div></div>`;
  msgs.appendChild(wrap);
  msgs.scrollTop = msgs.scrollHeight;
  return wrap;
}

function clearChat(keepStatus = true) {
  const msgs = document.getElementById('pgMessages');
  msgs.innerHTML = `<div class="pg-empty"><svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity=".3"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg><p>Start a conversation to test your agent</p></div>`;
  if (!keepStatus) return;
  convId = null;
  const btn = document.getElementById('btnStartConv');
  btn.textContent = 'Start conversation';
  btn.classList.remove('active');
  document.getElementById('convStatus').textContent = '';
  document.getElementById('convStatus').className = 'conv-status';
}

// ── Deploy ──
document.getElementById('btnDeploy').addEventListener('click', () => {
  if (!convId) { showToast('Start a conversation first to verify config'); return; }
  showToast('Deploy triggered — check your server logs');
});

// ── Utilities ──
function showToast(msg, isErr = false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.borderColor = isErr ? 'var(--red)' : 'var(--border-hi)';
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3000);
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>');
}
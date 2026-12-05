// Side panel: voice/text input, live transcript, bridge WebSocket client, tool executor and network recorder.
'use strict';

const $ = s => document.querySelector(s);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const params = new URLSearchParams(location.search);
const DEFAULT_BRIDGE = 'ws://127.0.0.1:8765/ws';

// ------------------------------------------------------------------------------------------- target tab
let targetTabId = null;
const isWeb = u => /^https?:/.test(u || '');

async function resolveTab() {
  const [active] = await chrome.tabs.query({active: true, lastFocusedWindow: true});
  if (active && isWeb(active.url)) return (targetTabId = active.id);
  // The panel may itself be open as a tab (tests) or the active tab is chrome://: use the last web tab used.
  const tabs = (await chrome.tabs.query({})).filter(t => isWeb(t.url));
  if (targetTabId && tabs.some(t => t.id === targetTabId)) return targetTabId;
  tabs.sort((a, b) => (b.lastAccessed || 0) - (a.lastAccessed || 0));
  if (!tabs.length) throw new Error('no web page open: open the site in a tab first');
  return (targetTabId = tabs[0].id);
}

// ------------------------------------------------------------------------------------------- recorder
const inflight = new Map();          // tabId -> Set(requestId)
const pagesByTab = new Map();        // tabId -> [{url, html}] (recent documents: CSRF token sources, form defaults)
const rec = {active: false, tabId: null, wr: new Map(), done: [], hooked: [], forms: []};

const flight = id => { if (!inflight.has(id)) inflight.set(id, new Set()); return inflight.get(id); };
const lowerHeaders = arr => Object.fromEntries((arr || []).map(h => [h.name.toLowerCase(), h.value || '']));
const WR_KIND = {main_frame: 'document', xmlhttprequest: 'xhr'};
const decoder = new TextDecoder();

function wrBody(rb) {
  if (!rb) return ['', ''];
  if (rb.formData) {
    const p = new URLSearchParams();
    for (const [k, vs] of Object.entries(rb.formData)) for (const v of vs) p.append(k, v);
    return [p.toString(), 'application/x-www-form-urlencoded'];
  }
  if (rb.raw) return [rb.raw.map(x => (x.bytes ? decoder.decode(x.bytes) : '')).join(''), ''];
  return ['', ''];
}

const F = {urls: ['<all_urls>']};
chrome.webRequest.onBeforeRequest.addListener(d => {
  if (d.tabId < 0) return;
  if (d.type === 'main_frame' || d.type === 'xmlhttprequest') flight(d.tabId).add(d.requestId);
  if (!rec.active || d.tabId !== rec.tabId || !WR_KIND[d.type]) return;
  const [body, ctype] = wrBody(d.requestBody);
  rec.wr.set(d.requestId, {method: d.method, url: d.url, kind: WR_KIND[d.type], headers: {}, body, ctype,
                           status: 0, location: '', resp_type: '', resp: '', referer: '', t: d.timeStamp / 1000});
}, F, ['requestBody']);
chrome.webRequest.onSendHeaders.addListener(d => {
  const e = rec.wr.get(d.requestId); if (!e) return;
  e.headers = lowerHeaders(d.requestHeaders);
  if (e.ctype && !e.headers['content-type']) e.headers['content-type'] = e.ctype;
  e.referer = e.headers.referer || '';
}, F, ['requestHeaders', 'extraHeaders']);
chrome.webRequest.onHeadersReceived.addListener(d => {
  const e = rec.wr.get(d.requestId); if (!e) return;
  const h = lowerHeaders(d.responseHeaders);
  e.status = d.statusCode; e.resp_type = h['content-type'] || ''; e.location = h.location || '';
}, F, ['responseHeaders', 'extraHeaders']);
chrome.webRequest.onBeforeRedirect.addListener(d => {  // a redirect ends this hop; the next hop reuses requestId
  const e = rec.wr.get(d.requestId); if (!e) return;
  e.status = d.statusCode; e.location = d.redirectUrl;
  rec.done.push(e); rec.wr.delete(d.requestId);
}, F);
chrome.webRequest.onCompleted.addListener(d => {
  flight(d.tabId).delete(d.requestId);
  const e = rec.wr.get(d.requestId); if (!e) return;
  e.status = d.statusCode; rec.done.push(e); rec.wr.delete(d.requestId);
}, F);
chrome.webRequest.onErrorOccurred.addListener(d => { flight(d.tabId).delete(d.requestId); rec.wr.delete(d.requestId); }, F);

chrome.runtime.onMessage.addListener((m, sender) => {
  const tabId = sender.tab && sender.tab.id;
  if (tabId == null) return;
  if (m.type === 'page') { const p = pagesByTab.get(tabId) || []; p.push({url: m.url, html: m.html}); pagesByTab.set(tabId, p.slice(-30)); }
  if (!rec.active || tabId !== rec.tabId) return;
  if (m.type === 'net') rec.hooked.push(m.entry);
  if (m.type === 'form') rec.forms.push(m);
});

function collectEntries() {
  // webRequest gives every request (and redirects); hooks give fetch/XHR bodies and responses. Merge them.
  const out = rec.done.slice();
  for (const h of rec.hooked) {
    const i = out.findIndex(e => e.kind === 'xhr' && !e.merged && e.method === h.method && e.url === h.url);
    if (i >= 0) out[i] = {...out[i], ...h, headers: {...out[i].headers, ...h.headers}, merged: true};
    else out.push({...h, merged: true});
  }
  for (const e of out) {
    if (e.kind === 'document' && e.method !== 'GET' && !e.body) {
      const f = rec.forms.find(f => f.method === e.method && f.action === e.url);
      if (f) { e.body = f.body; e.headers['content-type'] = e.headers['content-type'] || 'application/x-www-form-urlencoded'; }
    }
    delete e.merged; delete e.ctype;
  }
  return out.sort((a, b) => a.t - b.t);
}

// ------------------------------------------------------------------------------------------- tool executor
async function inject(tabId, func, args = [], world = 'ISOLATED') {
  const [r] = await chrome.scripting.executeScript({target: {tabId}, func, args, world});
  if (r && r.error) throw new Error(String(r.error.message || r.error));
  return r ? r.result : undefined;
}

async function settle(tabId, timeout = 5000) {
  const end = Date.now() + timeout;
  await sleep(150);
  while (Date.now() < end) {
    const t = await chrome.tabs.get(tabId);
    if (t.status === 'complete' && flight(tabId).size === 0) break;
    await sleep(50);
  }
  await sleep(50);
}

// The harness's own snapshot (recall_js.js); the bridge renders it with render_snapshot, as in the eval.
async function snapshot(tabId, a = {}) {
  await settle(tabId);
  for (let i = 0; i < 3; i++) {
    try { return await inject(tabId, RECALL_JS.SNAPSHOT, [[a.max_header || 200, a.max_opts || 60]]); } catch (e) { await sleep(300); }
  }
  const t = await chrome.tabs.get(tabId);
  return {title: '?', url: t.url, header: '', notice: '', elements: [], text: '(snapshot failed)'};
}

async function navigate(tabId, url) {
  const cur = (await chrome.tabs.get(tabId)).url;
  const abs = isWeb(cur) ? new URL(url, cur).href : url;
  await chrome.tabs.update(tabId, {url: abs});
  await sleep(100);
  await settle(tabId, 15000);
}

const check = r => { if (typeof r === 'string' && r.startsWith('error:')) throw new Error(r.slice(7)); return r; };

const OPS = {
  async tab_info(tabId) { const t = await chrome.tabs.get(tabId); return {url: t.url, title: t.title}; },
  async open(tabId, a) { await navigate(tabId, a.url); return snapshot(tabId, a); },
  async goto(tabId, a) { await navigate(tabId, a.url); return 'ok'; },
  async snapshot(tabId, a) { return snapshot(tabId, a); },
  async click(tabId, a) { check(await inject(tabId, clickFn, [a.ref])); return snapshot(tabId, a); },
  async type(tabId, a) { check(await inject(tabId, typeFn, [a.ref, String(a.text), !!a.submit])); return snapshot(tabId, a); },
  async select(tabId, a) { check(await inject(tabId, selectFn, [a.ref, String(a.value)])); return snapshot(tabId, a); },
  async describe(tabId, a) { return inject(tabId, describeFn, [String(a.ref), !!a.submit]); },
  // The replay's in-page steps (harness.replay): CSRF token read, live form values, fetch, response render.
  async page_eval(tabId, a) {
    const world = {TOKEN: 'MAIN', FETCH: 'MAIN', FORM: 'ISOLATED', RENDER: 'ISOLATED'}[a.fn];
    if (!world) throw new Error('unknown page function ' + a.fn);
    return inject(tabId, RECALL_JS[a.fn], [a.arg], world);
  },
  async get_cards(tabId, a) { const k = 'recall:' + a.origin; return Object.values((await chrome.storage.local.get(k))[k] || {}); },
  async get_obs(tabId, a) { const k = 'obs:' + a.origin; return ((await chrome.storage.local.get(k))[k] || {}).entries || []; },
  async store_cards(tabId, a) {
    const k = 'recall:' + a.origin, cur = (await chrome.storage.local.get(k))[k] || {};
    let added = 0;
    for (const c of a.cards) if (!cur[c.id]) { cur[c.id] = c; added++; }  // keep the first recording (its stats are the baseline)
    await chrome.storage.local.set({[k]: cur});
    renderMemory();
    return {added, total: Object.keys(cur).length};
  },
  async rec_start(tabId) {
    Object.assign(rec, {active: true, tabId, wr: new Map(), done: [], hooked: [], forms: []});
    try { const h = await inject(tabId, htmlFn); const p = pagesByTab.get(tabId) || []; p.push(h); pagesByTab.set(tabId, p.slice(-30)); } catch (_) {}
    return 'ok';
  },
  async rec_collect(tabId) {
    await sleep(300);  // let late hook messages (response bodies) arrive
    rec.active = false;
    const t = await chrome.tabs.get(tabId);
    const origin = isWeb(t.url) ? new URL(t.url).origin : '';
    const cookies = origin ? (await chrome.cookies.getAll({url: origin})).map(c => ({name: c.name, value: c.value})) : [];
    return {entries: collectEntries(), pages: pagesByTab.get(tabId) || [], cookies, origin};
  },
};

// ------------------------------------------------------------------------------------------- bridge connection
let ws = null, running = false;
const bridgeUrl = async () => params.get('bridge') || (await chrome.storage.local.get('bridgeUrl')).bridgeUrl || DEFAULT_BRIDGE;
const send = m => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); };

async function connect() {
  const url = await bridgeUrl();
  $('#bridge-url').value = url;
  ws = new WebSocket(url);
  ws.onopen = () => setStatus(true);
  ws.onclose = () => { setStatus(false); setRunning(false); setTimeout(connect, 1500); };
  ws.onerror = () => {};
  ws.onmessage = ev => onBridge(JSON.parse(ev.data));
}

async function onBridge(m) {
  if (m.type === 'call') {
    let reply;
    try {
      const tabId = await resolveTab();
      const data = await OPS[m.op](tabId, m.args || {});
      let url = '';
      try { url = (await chrome.tabs.get(tabId)).url; } catch (_) {}
      reply = {type: 'result', id: m.id, ok: true, data, url};
    } catch (e) {
      reply = {type: 'result', id: m.id, ok: false, error: String(e && e.message || e)};
    }
    send(reply);
  } else if (m.type === 'event') onEvent(m);
  else if (m.type === 'confirm') askConfirm(m);
  else if (m.type === 'reply' && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
}

// Panel -> bridge requests (card build for export, speech transcription).
const waiting = new Map();
let reqN = 0;
function ask(msg, timeout = 60000) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== 1) return reject(new Error('bridge offline'));
    const id = 'p' + (++reqN);
    const t = setTimeout(() => { waiting.delete(id); reject(new Error('bridge did not answer')); }, timeout);
    waiting.set(id, r => { clearTimeout(t); r.ok ? resolve(r) : reject(new Error(r.error || 'failed')); });
    send({...msg, id});
  });
}

// ------------------------------------------------------------------------------------------- transcript UI
const log = $('#log');
const rows = new Map();  // tool call id -> row element
let lastInputWasVoice = false;

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function add(node) { log.append(node); log.scrollTop = log.scrollHeight; return node; }
function setStatus(ok) { $('#dot').className = 'dot ' + (ok ? 'on' : 'off'); $('#dot').title = ok ? 'bridge connected' : 'bridge offline'; }
function setRunning(r) { running = r; $('#stop').hidden = !r; $('#send').disabled = r; document.body.classList.toggle('running', r); }
const fmtS = s => (s < 10 ? s.toFixed(1) : Math.round(s)) + ' s';
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

function argSummary(name, a) {
  const q = s => JSON.stringify(String(s).length > 60 ? String(s).slice(0, 59) + '…' : String(s));
  switch (name) {
    case 'browser_open': return a.url;
    case 'browser_click': return a.ref + (a.label ? ' ' + a.label : '');
    case 'browser_type': return `${a.ref} ← ${q(a.text)}${a.submit ? ' ⏎' : ''}`;
    case 'browser_select': return `${a.ref} = ${q(a.value)}`;
    case 'recall_lookup': return q(a.intent);
    case 'recall_replay': return `${a.card_id} ${JSON.stringify(a.params || {})}`;
    case 'done': return a.answer ? q(a.answer) : '';
    default: return JSON.stringify(a).slice(0, 120);
  }
}

const KIND_LABEL = {browser_open: 'open', browser_click: 'click', browser_type: 'type', browser_select: 'select',
                    browser_snapshot: 'look', recall_lookup: 'lookup', recall_replay: 'replay', python: 'python', done: 'done'};

function onEvent(m) {
  switch (m.kind) {
    case 'start': setRunning(true); break;
    case 'user': add(el('div', 'msg user', m.text)); break;
    case 'thinking': if (m.text && m.text.trim()) add(el('div', 'thinking', m.text.trim())); break;
    case 'tool_call': {
      const r = el('div', 'tool ' + (m.name.startsWith('recall') ? 'recall' : m.name.startsWith('browser') ? 'browser' : 'other'));
      const head = el('div', 'head');
      head.append(el('span', 'chip', KIND_LABEL[m.name] || m.name), el('span', 'args', argSummary(m.name, m.args || {})));
      r.append(head, el('div', 'result pending', '…'));
      rows.set(m.id, r); add(r); break;
    }
    case 'tool_result': {
      const r = rows.get(m.id); if (!r) break;
      const res = r.querySelector('.result');
      res.className = 'result' + (m.error ? ' err' : '');
      const text = m.text || '';
      const first = text.split('\n').slice(0, 2).join(' · ');
      if (text.length > first.length + 5) {
        const d = el('details'); d.append(el('summary', null, first.slice(0, 160)), el('pre', null, text)); res.replaceChildren(d);
      } else res.textContent = first || '(ok)';
      r.querySelector('.head').append(el('span', 'ms', m.ms != null ? m.ms + ' ms' : ''));
      break;
    }
    case 'recalled': {
      const r = rows.get(m.id); if (!r) break;
      r.classList.add('recalled');
      r.querySelector('.head').insertBefore(el('span', 'badge recalled', 'recalled'), r.querySelector('.args'));
      if (m.baseline) r.append(el('div', 'saving', baselineText(m.baseline)));
      break;
    }
    case 'blocked': { const r = rows.get(m.id); if (r) r.classList.add('blocked'); break; }
    case 'answer': {
      const a = add(el('div', 'msg answer', m.text || 'Done.'));
      if (lastInputWasVoice && window.speechSynthesis && m.text) speechSynthesis.speak(new SpeechSynthesisUtterance(m.text));
      a.dataset.final = '1'; break;
    }
    case 'summary': {
      const s = m.stats, b = m.baseline;
      const line = el('div', 'summary');
      line.append(el('span', null, `${plural(s.tool_calls, 'tool call')} · ${plural(s.browser_actions, 'browser action')} · ${plural(s.replays, 'replay')} · ${fmtS(s.wall_s)}`));
      if (b) {
        const saved = el('div', 'saved'), dt = Math.max(0, b.wall_s - s.wall_s);
        const first = b.source === 'browsing' ? `by hand while browsing: ~${fmtS(b.wall_s)}`
          : `first time: ${plural(b.tool_calls, 'tool call')}, ${fmtS(b.wall_s)}`;
        const calls = b.source === 'browsing' ? '' : ` ${plural(Math.max(0, b.tool_calls - s.tool_calls), 'tool call')} and`;
        saved.append(el('span', 'badge recalled', 'recalled'), el('span', null, ` ${first} → saved${calls} ${fmtS(dt)}`));
        line.append(saved);
        addSaved(dt);
      }
      if (m.cards_added) line.append(el('div', 'learned', `Learned ${plural(m.cards_added, 'new endpoint card')} for this site.`));
      add(line); break;
    }
    case 'error': add(el('div', 'msg error', m.text)); break;
    case 'end': setRunning(false); break;
  }
}

function baselineText(b) {
  if (b.source === 'browsing') return `Replaces what you did by hand while browsing (~${fmtS(b.wall_s)}).`;
  return `Replaced ${plural(b.browser_actions, 'browser action')} from the first run (${fmtS(b.wall_s)}).`;
}

// "Time saved" counter: sum over replayed tasks of (first time - this time), kept in storage.
const fmtLong = s => (s < 60 ? fmtS(s) : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
async function renderSaved() {
  const st = (await chrome.storage.local.get('stats')).stats || {saved_s: 0, replays: 0};
  $('#saved').textContent = `⏱ ${fmtLong(st.saved_s)} saved`;
  $('#saved').title = `Time saved by ${plural(st.replays, 'replayed task')} vs doing them the first way`;
}
async function addSaved(dt) {
  const st = (await chrome.storage.local.get('stats')).stats || {saved_s: 0, replays: 0};
  st.saved_s = Math.round((st.saved_s + dt) * 10) / 10; st.replays += 1;
  await chrome.storage.local.set({stats: st});
  const s = $('#saved'); s.classList.remove('bump'); void s.offsetWidth; s.classList.add('bump');
}

function askConfirm(m) {
  const box = el('div', 'confirm');
  box.append(el('div', 'q', '⚠ ' + m.text), el('div', 'why', m.reason || ''));
  const yes = el('button', 'allow', 'Allow'), no = el('button', 'deny', 'Deny');
  const answer = ok => { send({type: 'confirm_reply', id: m.id, ok}); box.classList.add('answered'); box.querySelector('.q').textContent += ok ? ' — allowed' : ' — denied'; yes.remove(); no.remove(); };
  yes.onclick = () => answer(true); no.onclick = () => answer(false);
  box.append(yes, no); add(box);
}

async function renderMemory() {
  try {
    const all = await chrome.storage.local.get(null);
    const n = Object.entries(all).filter(([k]) => k.startsWith('recall:')).reduce((s, [, v]) => s + Object.keys(v).length, 0);
    const obs = Object.entries(all).filter(([k]) => k.startsWith('obs:'));
    const ne = obs.reduce((s, [, v]) => s + (v.entries || []).length, 0);
    $('#memory').textContent = `${plural(n, 'card')} · ${plural(ne, 'seen request')} on ${plural(obs.length, 'site')}`;
    const kb = Math.round((await chrome.storage.local.getBytesInUse(null)) / 1024);
    $('#usage').textContent = `Stored: ${kb} KB of ~10 MB. Never stored: cookies, auth headers, passwords, tokens.`;
  } catch (_) {}
}

// ------------------------------------------------------------------------------------------- recording settings
const DEFAULT_SETTINGS = {paused: false, mode: 'deny', allow: [], deny: null};  // deny null: background default list
async function loadSettings() { return {...DEFAULT_SETTINGS, ...((await chrome.storage.local.get('settings')).settings || {})}; }
async function renderSettings() {
  const st = await loadSettings();
  const b = $('#rec-toggle');
  b.textContent = st.paused ? '❚❚ paused' : '● rec';
  b.classList.toggle('paused', st.paused);
  b.title = st.paused ? 'Recording is paused. Click to resume.' : 'Recording request patterns from your browsing. Click to pause.';
  $('#mode').value = st.mode;
  $('#allow').value = (st.allow || []).join('\n');
  if (st.deny) $('#deny').value = st.deny.join('\n');
}
const lines = t => t.split(/[\n,]/).map(x => x.trim()).filter(Boolean);
$('#rec-toggle').onclick = async () => {
  const st = await loadSettings();
  await chrome.storage.local.set({settings: {...st, paused: !st.paused, deny: st.deny || lines($('#deny').value)}});
};
$('#save-settings').onclick = async () => {
  const st = await loadSettings();
  await chrome.storage.local.set({settings: {...st, mode: $('#mode').value, allow: lines($('#allow').value), deny: lines($('#deny').value)}});
  $('#save-settings').textContent = 'Saved'; setTimeout(() => { $('#save-settings').textContent = 'Save'; }, 1200);
};
chrome.storage.onChanged.addListener((ch, area) => {
  if (area !== 'local') return;
  if (ch.settings) renderSettings();
  if (ch.stats) renderSaved();
  if (Object.keys(ch).some(k => k.startsWith('obs:') || k.startsWith('recall:'))) renderMemory();
});

// Export: every card (task cards, plus cards the bridge builds from what was seen while browsing) and the redacted
// entries themselves (the input format of browser-recall's knowledge/cards.js buildCards), as one JSON file.
$('#export').onclick = async () => {
  const all = await chrome.storage.local.get(null), cards = new Map(), entries = {};
  for (const [k, v] of Object.entries(all)) if (k.startsWith('obs:')) entries[v.origin] = v.entries;
  let note = 'cards from tasks and from browsing (built by the bridge)';
  try { for (const c of (await ask({type: 'build_cards', obs: entries}, 120000)).cards) cards.set(c.id, c); }
  catch (e) { note = `cards from tasks only (bridge: ${e.message}); browsing entries are included unbuilt`; }
  for (const [k, v] of Object.entries(all)) if (k.startsWith('recall:')) for (const c of Object.values(v)) cards.set(c.id, c);
  const doc = {format: 'recall-cards/v1', exported: new Date().toISOString(), note,
               card_shape: 'browser-recall knowledge/cards.js buildCards output (= recall_agent harness recorder.py)',
               cards: [...cards.values()], entries};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 1)], {type: 'application/json'}));
  a.download = `recall-cards-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  $('#export').textContent = `Exported ${plural(cards.size, 'card')}`;
  setTimeout(() => { $('#export').textContent = 'Export cards (JSON)'; }, 2500);
};

// ------------------------------------------------------------------------------------------- input: text + voice
async function submitTask(text, voice = false) {
  text = (text || '').trim();
  if (!text || running) return;
  if (!ws || ws.readyState !== 1) { add(el('div', 'msg error', 'Bridge is offline. Start it with: cd demo/bridge && uv run python server.py')); return; }
  lastInputWasVoice = voice;
  let tab = {};
  try { const id = await resolveTab(); const t = await chrome.tabs.get(id); tab = {url: t.url, title: t.title}; }
  catch (e) { add(el('div', 'msg error', String(e.message || e))); return; }
  setRunning(true);
  send({type: 'task', text, tab});
  $('#text').value = '';
}

$('#send').onclick = () => submitTask($('#text').value);
$('#text').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitTask($('#text').value); } });
$('#stop').onclick = () => send({type: 'stop'});
$('#bridge-url').addEventListener('change', async e => { await chrome.storage.local.set({bridgeUrl: e.target.value}); if (ws) ws.close(); });
$('#forget').onclick = async () => {
  if (!confirm('Forget all cards and recorded browsing? This cannot be undone.')) return;
  const all = await chrome.storage.local.get(null);
  await chrome.storage.local.remove(Object.keys(all).filter(k => k.startsWith('recall:') || k.startsWith('obs:') || k === 'stats'));
  renderMemory(); renderSaved();
};

// Voice. Chrome: Web Speech API with a live interim transcript. Brave has no speech service behind that API, so
// there (or after a 'network' error) the panel records the clip and the bridge transcribes it (STT_* env).
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = $('#mic');
let webSpeech = !!SR && !navigator.brave, recog = null, media = null;

function micBlocked(live) {
  live.textContent = 'Microphone blocked. Grant access in the tab that opens, then try again (or type).';
  chrome.tabs.create({url: chrome.runtime.getURL('mic.html')});
}

function listenWebSpeech() {
  recog = new SR();
  recog.lang = navigator.language || 'en-US'; recog.interimResults = true; recog.continuous = false;
  let finalText = '', fallback = false;
  const live = add(el('div', 'msg user interim', '…'));
  recog.onresult = e => {
    let interim = ''; finalText = '';
    for (const r of e.results) (r.isFinal ? (finalText += r[0].transcript) : (interim += r[0].transcript));
    live.textContent = finalText + interim;
  };
  recog.onerror = e => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') micBlocked(live);
    else if (e.error === 'network') { webSpeech = false; fallback = true; }
  };
  recog.onend = () => {
    mic.classList.remove('listening'); recog = null; live.remove();
    if (fallback) listenRecorded();
    else if (finalText.trim()) submitTask(finalText, true);
  };
  mic.classList.add('listening');
  recog.start();
}

async function listenRecorded() {
  const live = add(el('div', 'msg user interim', 'Listening… press the mic again when done.'));
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
  catch (e) { micBlocked(live); return; }
  const chunks = [];
  media = new MediaRecorder(stream, {mimeType: 'audio/webm'});
  media.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  media.onstop = async () => {
    stream.getTracks().forEach(t => t.stop());
    mic.classList.remove('listening'); media = null;
    live.textContent = 'Transcribing…';
    try {
      const buf = new Uint8Array(await new Blob(chunks, {type: 'audio/webm'}).arrayBuffer());
      let bin = ''; for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      const r = await ask({type: 'transcribe', audio: btoa(bin), mime: 'audio/webm'}, 60000);
      live.remove();
      if ((r.text || '').trim()) submitTask(r.text, true);
    } catch (e) { live.textContent = `Could not transcribe (${e.message}). Type the task instead.`; live.classList.remove('interim'); }
  };
  mic.classList.add('listening');
  media.start();
  setTimeout(() => { if (media && media.state === 'recording') media.stop(); }, 20000);
}

mic.onclick = () => {
  if (recog) { recog.stop(); return; }
  if (media) { media.stop(); return; }
  if (webSpeech) listenWebSpeech(); else listenRecorded();
};

renderMemory();
renderSaved();
renderSettings();
connect();

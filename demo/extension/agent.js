// Agent engine (runs in the background service worker): bridge WebSocket client, tool executor on the target tab,
// task-time network recorder, voice (via the offscreen document) and the hub for the on-page overlay (ui.js).
// It used to live in the side panel page; it moved here so the UI can be a floating overlay that takes no space.
//
// Overlay <-> engine: one long-lived port per overlay (name 'ui').
//   ui -> bg   {type: 'hello'} {type: 'task', text, voice} {type: 'stop'} {type: 'confirm_reply', id, ok}
//              {type: 'voice', action: 'start'|'stop'|'cancel'} {type: 'pause', paused} {type: 'open', what: 'options'|'shortcuts'}
//   bg -> ui   {type: 'state', ...snapshot} {type: 'status', connected, paused} {type: 'event', ev}
//              {type: 'voice', state: 'listening'|'transcribing'|'idle'|'final'|'error', text, level}
// A run's events (bridge events plus confirm requests/answers) are kept here so an overlay that mounts mid-task
// (the agent navigated the tab) shows the same state.
(() => {
'use strict';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const DEFAULT_BRIDGE = 'ws://127.0.0.1:8765/ws';
const isWeb = u => /^https?:/.test(u || '');
const UNSCRIPTABLE = /^https:\/\/(chrome\.google\.com\/webstore|chromewebstore\.google\.com)/;

// ------------------------------------------------------------------------------------------- run state + overlay hub
let run = null;            // {id, tabId, url, text, voice, running, events: [], t0}
const ports = new Set();
const pendingConfirms = new Set();
let voiceOwner = null;     // port that started voice input

const post = (p, m) => { try { p.postMessage(m); } catch (_) {} };
const broadcast = m => { for (const p of ports) post(p, m); };
const pushEvent = ev => { if (run) { run.events.push(ev); saveRun(); } broadcast({type: 'event', ev}); };

// Runs are kept (newest 20) for the details page, run.html?id=<id>. Long tool outputs are cut to keep storage small.
const MAX_RUNS = 20, MAX_OUT = 1500;
let saveT = null;
const dirty = new Set();
function saveRun() {
  if (run) dirty.add(run);
  if (saveT) return;
  saveT = setTimeout(async () => {
    saveT = null;
    const batch = [...dirty]; dirty.clear();
    if (!batch.length) return;
    const out = {};
    let ids = (await chrome.storage.local.get('runs')).runs || [];
    for (const r of batch) {
      out['run:' + r.id] = {id: r.id, text: r.text, url: r.url, title: r.title, t0: r.t0, running: r.running, voice: r.voice,
        events: r.events.map(e => (e.kind === 'tool_result' && (e.text || '').length > MAX_OUT
          ? {...e, text: e.text.slice(0, MAX_OUT) + `\n… (${e.text.length - MAX_OUT} more characters)`} : e))};
      ids = [r.id, ...ids.filter(x => x !== r.id)];
    }
    ids.sort((a, b) => parseInt(b, 36) - parseInt(a, 36));
    await chrome.storage.local.set({...out, runs: ids.slice(0, MAX_RUNS)});
    if (ids.length > MAX_RUNS) await chrome.storage.local.remove(ids.slice(MAX_RUNS).map(x => 'run:' + x));
  }, 250);
}

async function snapshotState() {
  const settings = (await chrome.storage.local.get('settings')).settings || {};
  return {type: 'state', connected: !!(ws && ws.readyState === 1), paused: !!settings.paused,
          run: run && {id: run.id, text: run.text, running: run.running, voice: run.voice, t0: run.t0, events: run.events}};
}

chrome.runtime.onConnect.addListener(port => {
  if (port.name !== 'ui') return;
  ports.add(port);
  port.onDisconnect.addListener(() => { ports.delete(port); if (voiceOwner === port) voiceStop(); });
  port.onMessage.addListener(m => onUi(port, m).catch(e => post(port, {type: 'event', ev: {kind: 'error', text: String(e.message || e)}})));
});

async function onUi(port, m) {
  const tabId = port.sender && port.sender.tab ? port.sender.tab.id : null;
  switch (m.type) {
    case 'hello': if (!ws || ws.readyState > 1) connect(); post(port, await snapshotState()); break;
    case 'task': await submitTask(m.text, !!m.voice, tabId); break;
    case 'stop': send({type: 'stop'}); break;
    case 'confirm_reply':
      if (!pendingConfirms.delete(m.id)) return;  // first answer wins (several tabs may show it)
      send({type: 'confirm_reply', id: m.id, ok: !!m.ok});
      pushEvent({kind: 'confirm_done', id: m.id, ok: !!m.ok});
      badgeConfirm();
      break;
    case 'voice': if (m.action === 'start') voiceStart(port); else if (m.action === 'cancel') voiceStop(); else voiceStopAndKeep(); break;
    case 'pause': {
      const s = (await chrome.storage.local.get('settings')).settings || {};
      await chrome.storage.local.set({settings: {...s, paused: !!m.paused}});
      break;
    }
    case 'open': {
      const url = m.what === 'shortcuts' ? 'chrome://extensions/shortcuts'
        : m.what === 'run' ? chrome.runtime.getURL('run.html' + (m.id ? '?id=' + encodeURIComponent(m.id) : ''))
        : chrome.runtime.getURL('options.html');
      const from = port.sender && port.sender.tab;
      chrome.tabs.create(from ? {url, index: from.index + 1, openerTabId: from.id} : {url});
      break;
    }
  }
}

chrome.storage.onChanged.addListener((ch, area) => {
  if (area !== 'local') return;
  if (ch.settings) broadcast({type: 'status', connected: !!(ws && ws.readyState === 1), paused: !!(ch.settings.newValue || {}).paused});
  if (ch.bridgeUrl && ws) ws.close();
});

// A content script asks on load whether to show itself: yes in the tab a task is running in.
chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m && m.type === 'ui_boot' && sender.tab) { reply({show: !!(run && run.running && run.tabId === sender.tab.id)}); return; }
  if (m && m.type === 'bridge_status' && isExtPage(sender)) { reply({connected: !!(ws && ws.readyState === 1), url: wsUrl}); return; }
  if (m && m.type === 'build_cards' && isExtPage(sender)) {
    ask({type: 'build_cards', obs: m.obs}, 120000).then(r => reply({ok: true, cards: r.cards}), e => reply({ok: false, error: e.message}));
    return true;
  }
});
const isExtPage = s => (s.url || '').startsWith(chrome.runtime.getURL(''));

// Summon: toolbar button and keyboard shortcuts. On pages content scripts cannot run on (chrome://, the Web Store)
// the same UI opens in the side panel instead.
async function summon(tab, voice = false) {
  if (!tab) return;
  if (!isWeb(tab.url) || UNSCRIPTABLE.test(tab.url)) {
    chrome.sidePanel.open({windowId: tab.windowId}).catch(() => {});
    return;
  }
  const msg = {type: 'toggle', voice};
  try { await chrome.tabs.sendMessage(tab.id, msg); return; } catch (_) {}
  try {  // tab opened before the extension was (re)loaded: inject the overlay now
    await chrome.scripting.executeScript({target: {tabId: tab.id}, files: ['ui.js']});
    await chrome.tabs.sendMessage(tab.id, msg);
  } catch (_) { chrome.sidePanel.open({windowId: tab.windowId}).catch(() => {}); }
}
chrome.action.onClicked.addListener(tab => summon(tab));
chrome.commands.onCommand.addListener((cmd, tab) => {
  if (cmd === 'toggle-overlay' || cmd === 'voice') summon(tab, cmd === 'voice');
});
chrome.sidePanel.setPanelBehavior({openPanelOnActionClick: false}).catch(() => {});

function badgeConfirm() {
  if (pendingConfirms.size) { chrome.action.setBadgeBackgroundColor({color: '#d97706'}).catch(() => {}); chrome.action.setBadgeText({text: '?'}).catch(() => {}); }
  else {
    chrome.action.setBadgeBackgroundColor({color: '#8e8e93'}).catch(() => {});
    chrome.storage.local.get('settings').then(({settings}) => chrome.action.setBadgeText({text: settings && settings.paused ? 'off' : ''})).catch(() => {});
  }
}

// ------------------------------------------------------------------------------------------- target tab
let targetTabId = null;

async function resolveTab() {
  if (run && run.tabId != null) {
    try { await chrome.tabs.get(run.tabId); return run.tabId; } catch (_) { throw new Error('the tab of this task was closed'); }
  }
  const [active] = await chrome.tabs.query({active: true, lastFocusedWindow: true});
  if (active && isWeb(active.url)) return (targetTabId = active.id);
  // Side panel fallback or a chrome:// page in front: use the last web tab used.
  const tabs = (await chrome.tabs.query({})).filter(t => isWeb(t.url));
  if (targetTabId && tabs.some(t => t.id === targetTabId)) return targetTabId;
  tabs.sort((a, b) => (b.lastAccessed || 0) - (a.lastAccessed || 0));
  if (!tabs.length) throw new Error('No web page is open. Open the site in a tab first.');
  return (targetTabId = tabs[0].id);
}

// ------------------------------------------------------------------------------------------- task recorder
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
  if (tabId == null || !m) return;
  if (m.type === 'page') { const p = pagesByTab.get(tabId) || []; p.push({url: m.url, html: m.html}); pagesByTab.set(tabId, p.slice(-30)); }
  if (!rec.active || tabId !== rec.tabId) return;
  if (m.type === 'net') rec.hooked.push(m.entry);
  if (m.type === 'form') rec.forms.push(m);
});
chrome.tabs.onRemoved.addListener(id => { pagesByTab.delete(id); inflight.delete(id); });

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
let ws = null, wsUrl = '', pinger = null, retry = null;
const send = m => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); };
const setStatus = async () => {
  const s = (await chrome.storage.local.get('settings')).settings || {};
  broadcast({type: 'status', connected: !!(ws && ws.readyState === 1), paused: !!s.paused});
};

async function connect() {
  clearTimeout(retry);
  if (ws && ws.readyState <= 1) return;
  wsUrl = (await chrome.storage.local.get('bridgeUrl')).bridgeUrl || DEFAULT_BRIDGE;
  const sock = ws = new WebSocket(wsUrl);
  sock.onopen = () => {
    setStatus();
    // A message every 20 s keeps the service worker (and so this socket) alive between tasks.
    clearInterval(pinger); pinger = setInterval(() => send({type: 'ping'}), 20000);
  };
  sock.onclose = () => {
    if (ws !== sock) return;
    clearInterval(pinger);
    setStatus();
    if (run && run.running) { run.running = false; pushEvent({kind: 'error', text: 'Lost the connection to the bridge.'}); pushEvent({kind: 'end'}); }
    for (const id of pendingConfirms) pushEvent({kind: 'confirm_done', id, ok: false});
    pendingConfirms.clear(); badgeConfirm();
    retry = setTimeout(connect, 1500);
  };
  sock.onerror = () => {};
  sock.onmessage = ev => onBridge(JSON.parse(ev.data));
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
  } else if (m.type === 'event') evChain = evChain.then(() => onEvent(m), () => onEvent(m));
  else if (m.type === 'confirm') {
    pendingConfirms.add(m.id); badgeConfirm();
    pushEvent({kind: 'confirm', id: m.id, text: m.text, reason: m.reason || ''});
    // Make sure it is seen: show the overlay in the task's tab even if the user closed it.
    if (run && run.tabId != null) chrome.tabs.sendMessage(run.tabId, {type: 'show'}).catch(() => {});
  } else if (m.type === 'reply' && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
}

let evChain = Promise.resolve();  // keep bridge events in order (onEvent awaits storage for the summary)
async function onEvent(m) {
  const ev = {...m}; delete ev.type;
  if (ev.kind === 'summary' && ev.baseline) {
    const dt = Math.max(0, ev.baseline.wall_s - ev.stats.wall_s);
    const st = (await chrome.storage.local.get('stats')).stats || {saved_s: 0, replays: 0};
    st.saved_s = Math.round((st.saved_s + dt) * 10) / 10; st.replays += 1;
    await chrome.storage.local.set({stats: st});
    ev.saved_s = dt; ev.total_saved_s = st.saved_s;
  }
  if (ev.kind === 'start' && run) run.running = true;
  if (ev.kind === 'end' && run) { run.running = false; saveRun(); }
  pushEvent(ev);
}

// Engine -> bridge requests (card build for export, speech transcription).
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

async function submitTask(text, voice, tabId) {
  text = (text || '').trim();
  if (!text) return;
  const fail = t => broadcast({type: 'event', ev: {kind: 'rejected', text: t}});
  if (run && run.running) return fail('A task is already running.');
  if (!ws || ws.readyState !== 1) { connect(); return fail('The bridge is offline. Start it: cd demo/bridge && uv run python server.py'); }
  let tab;
  try {
    run = null;
    const id = tabId != null ? tabId : await resolveTab();
    tab = await chrome.tabs.get(id);
    if (!isWeb(tab.url)) throw new Error('Open a web page first.');
  } catch (e) { return fail(String(e.message || e)); }
  const t0 = Date.now();
  run = {id: t0.toString(36), tabId: tab.id, url: tab.url, title: tab.title, text, voice, running: true, events: [], t0};
  saveRun();
  broadcast(await snapshotState());
  send({type: 'task', text, ask: true, tab: {url: tab.url, title: tab.title}});
}

// ------------------------------------------------------------------------------------------- voice
// The overlay lives in the page, which must not get the microphone. An offscreen extension document records instead
// (Web Speech where the browser has a speech service, else a clip the bridge transcribes: Brave has none).
async function ensureOffscreen() {
  const has = await chrome.offscreen.hasDocument().catch(() => false);
  if (!has) await chrome.offscreen.createDocument({url: 'offscreen.html', reasons: ['USER_MEDIA'], justification: 'Speak a task'});
}
async function voiceStart(port) {
  voiceOwner = port;
  post(port, {type: 'voice', state: 'listening'});
  try { await ensureOffscreen(); chrome.runtime.sendMessage({target: 'offscreen', type: 'start'}).catch(() => {}); }
  catch (e) { post(port, {type: 'voice', state: 'error', text: 'Voice is not available here. Type instead.'}); voiceOwner = null; }
}
function voiceStopAndKeep() { chrome.runtime.sendMessage({target: 'offscreen', type: 'stop'}).catch(() => {}); }
function voiceStop() { voiceOwner = null; chrome.runtime.sendMessage({target: 'offscreen', type: 'cancel'}).catch(() => {}); }

chrome.runtime.onMessage.addListener((m, sender) => {
  if (!m || m.from !== 'offscreen' || !isExtPage(sender)) return;
  const to = voiceOwner;
  if (!to) return;
  if (m.type === 'level' || m.type === 'interim') post(to, {type: 'voice', state: 'listening', level: m.level, text: m.text});
  else if (m.type === 'final') { voiceOwner = null; post(to, {type: 'voice', state: 'final', text: m.text || ''}); }
  else if (m.type === 'blocked') {
    voiceOwner = null;
    post(to, {type: 'voice', state: 'error', text: 'Allow the microphone in the tab that just opened, then try again.'});
    chrome.tabs.create({url: chrome.runtime.getURL('mic.html')});
  } else if (m.type === 'error') { voiceOwner = null; post(to, {type: 'voice', state: 'error', text: m.text || 'Could not hear that. Type instead.'}); }
  else if (m.type === 'audio') {
    post(to, {type: 'voice', state: 'transcribing'});
    ask({type: 'transcribe', audio: m.audio, mime: m.mime}, 60000)
      .then(r => { voiceOwner = null; post(to, {type: 'voice', state: 'final', text: r.text || ''}); })
      .catch(e => { voiceOwner = null; post(to, {type: 'voice', state: 'error', text: `Could not transcribe (${e.message}). Type instead.`}); });
  }
});

connect();
})();

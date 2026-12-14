// Options page: everything that is not "do the task" lives here, off the overlay: bridge URL, recording pause and
// allow/deny lists, memory usage, export and forget.
'use strict';
const $ = s => document.querySelector(s);
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const lines = t => t.split(/[\n,]/).map(x => x.trim()).filter(Boolean);
const DEFAULT_SETTINGS = {paused: false, mode: 'deny', allow: [], deny: null};  // deny null: background default list

async function loadSettings() { return {...DEFAULT_SETTINGS, ...((await chrome.storage.local.get('settings')).settings || {})}; }
async function renderSettings() {
  const st = await loadSettings();
  $('#rec').checked = !st.paused;
  $('#mode').value = st.mode;
  $('#allow').value = (st.allow || []).join('\n');
  if (st.deny) $('#deny').value = st.deny.join('\n');
}
$('#rec').onchange = async () => {
  const st = await loadSettings();
  await chrome.storage.local.set({settings: {...st, paused: !$('#rec').checked, deny: st.deny || lines($('#deny').value)}});
};
$('#save-settings').onclick = async () => {
  const st = await loadSettings();
  await chrome.storage.local.set({settings: {...st, mode: $('#mode').value, allow: lines($('#allow').value), deny: lines($('#deny').value)}});
  $('#save-settings').textContent = 'Saved'; setTimeout(() => { $('#save-settings').textContent = 'Save'; }, 1200);
};

async function renderStatus() {
  const r = await chrome.runtime.sendMessage({type: 'bridge_status'}).catch(() => null);
  const url = (await chrome.storage.local.get('bridgeUrl')).bridgeUrl || 'ws://127.0.0.1:8765/ws';
  if (document.activeElement !== $('#bridge-url')) $('#bridge-url').value = url;
  $('#status').className = 'status ' + (r && r.connected ? 'on' : 'off');
  $('#status').textContent = r && r.connected ? '● connected' : '● offline';
}
$('#bridge-url').addEventListener('change', async e => { await chrome.storage.local.set({bridgeUrl: e.target.value.trim()}); setTimeout(renderStatus, 800); });
setInterval(renderStatus, 2000);

const fmtLong = s => (s < 60 ? `${Math.round(s * 10) / 10} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
async function renderMemory() {
  const all = await chrome.storage.local.get(null);
  const n = Object.entries(all).filter(([k]) => k.startsWith('recall:')).reduce((s, [, v]) => s + Object.keys(v).length, 0);
  const obs = Object.entries(all).filter(([k]) => k.startsWith('obs:'));
  const ne = obs.reduce((s, [, v]) => s + (v.entries || []).length, 0);
  const st = all.stats || {saved_s: 0, replays: 0};
  $('#memory').textContent = `${plural(n, 'card')} from tasks · ${plural(ne, 'seen request')} on ${plural(obs.length, 'site')} · ` +
    `${fmtLong(st.saved_s)} saved by ${plural(st.replays, 'replay')}`;
  const kb = Math.round((await chrome.storage.local.getBytesInUse(null)) / 1024);
  $('#usage').textContent = `Stored: ${kb} KB of ~10 MB. Never stored: cookies, auth headers, passwords, tokens.`;
}
chrome.storage.onChanged.addListener((ch, area) => {
  if (area !== 'local') return;
  if (ch.settings) renderSettings();
  if (ch.stats || Object.keys(ch).some(k => k.startsWith('obs:') || k.startsWith('recall:'))) renderMemory();
});

// Export: every card (task cards, plus cards the bridge builds from what was seen while browsing) and the redacted
// entries themselves (the input format of browser-recall's knowledge/cards.js buildCards), as one JSON file.
$('#export').onclick = async () => {
  const all = await chrome.storage.local.get(null), cards = new Map(), entries = {};
  for (const [k, v] of Object.entries(all)) if (k.startsWith('obs:')) entries[v.origin] = v.entries;
  let note = 'cards from tasks and from browsing (built by the bridge)';
  $('#export').textContent = 'Exporting…';
  const r = await chrome.runtime.sendMessage({type: 'build_cards', obs: entries}).catch(e => ({ok: false, error: e.message}));
  if (r && r.ok) for (const c of r.cards) cards.set(c.id, c);
  else note = `cards from tasks only (bridge: ${r ? r.error : 'no answer'}); browsing entries are included unbuilt`;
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
$('#forget').onclick = async () => {
  if (!confirm('Forget all cards, recorded browsing and task history? This cannot be undone.')) return;
  const all = await chrome.storage.local.get(null);
  await chrome.storage.local.remove(Object.keys(all).filter(k => k.startsWith('recall:') || k.startsWith('obs:') || k.startsWith('run:') || k === 'runs' || k === 'stats'));
  renderMemory();
};
$('#shortcuts').onclick = e => { e.preventDefault(); chrome.tabs.create({url: 'chrome://extensions/shortcuts'}); };
chrome.commands.getAll().then(cs => {
  const c = cs.find(c => c.name === 'toggle-overlay');
  if (c && c.shortcut) $('#key').textContent = c.shortcut;
  else if (c) $('#key').textContent = 'no shortcut set';
}).catch(() => {});

renderSettings(); renderMemory(); renderStatus();

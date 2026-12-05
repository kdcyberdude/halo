// Background: opens the side panel on the toolbar button, and records normal browsing (also while the panel is
// closed) as redacted request entries per site origin, for the bridge to turn into endpoint cards.
//
// Storage (chrome.storage.local):
//   settings          {paused, mode: 'deny'|'allow', allow: [host globs], deny: [host globs]}
//   obs:<origin>      {origin, first, last, n, entries: [redacted entries, see redact.js]}
// Limits: 150 entries per origin (the newest 3 per endpoint shape), 300 origins, ~7 MB in all (least recently seen
// origins go first).
'use strict';
importScripts('redact.js');

chrome.runtime.onInstalled.addListener(() => {
  chrome.sidePanel.setPanelBehavior({openPanelOnActionClick: true}).catch(() => {});
});
chrome.sidePanel.setPanelBehavior({openPanelOnActionClick: true}).catch(() => {});

// Banking, payments, health, government/tax, identity providers and password managers are never recorded.
const DEFAULT_DENY = [
  '*bank*', 'chase.com', 'wellsfargo.com', 'citi.com', 'capitalone.com', 'americanexpress.com', 'discover.com',
  'usbank.com', 'hsbc.*', 'barclays.*', 'revolut.com', 'wise.com', 'n26.com', 'monzo.com', 'schwab.com', 'fidelity.com',
  'vanguard.com', 'etrade.com', 'robinhood.com', 'interactivebrokers.com', '*coinbase*', '*binance*', 'kraken.com',
  '*paypal*', 'stripe.com', 'venmo.com', 'cash.app', '*klarna*', 'affirm.com', 'pay.google.com', 'wallet.google.com',
  '*checkout*', 'pay.*', '*payment*', '*billing*', '*invoice*', '*health*', '*medical*', '*clinic*', '*hospital*',
  '*pharmacy*', 'mychart.*', '*patient*', '*insurance*', '*.gov', '*.gov.*', '*tax*', 'accounts.google.com',
  'myaccount.google.com', 'appleid.apple.com', 'login.microsoftonline.com', 'login.live.com', '*.okta.com',
  '*.auth0.com', '*1password*', '*bitwarden*', '*lastpass*', '*dashlane*',
];
const DEFAULTS = {paused: false, mode: 'deny', allow: [], deny: DEFAULT_DENY};
const MAX_PER_ORIGIN = 150, PER_SHAPE = 3, MAX_ORIGINS = 300, MAX_BYTES = 7e6, TARGET_BYTES = 6e6;

let settings = null;
async function getSettings() {
  if (!settings) {
    const stored = (await chrome.storage.local.get('settings')).settings;
    settings = {...DEFAULTS, ...(stored || {})};
    if (!stored) await chrome.storage.local.set({settings});  // so the panel shows (and can edit) the default deny list
  }
  return settings;
}
const badge = s => chrome.action.setBadgeText({text: s.paused ? 'off' : ''}).catch(() => {});
chrome.storage.onChanged.addListener((ch, area) => {
  if (area === 'local' && ch.settings) { settings = {...DEFAULTS, ...(ch.settings.newValue || {})}; badge(settings); }
});
getSettings().then(badge);

const glob = (p, host) => {
  p = String(p || '').trim().toLowerCase();
  if (!p) return false;
  if (!p.includes('*')) return host === p || host.endsWith('.' + p);
  return new RegExp('^' + p.split('*').map(s => s.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*') + '$').test(host);
};
function allowed(url, s) {
  let host;
  try { const u = new URL(url); if (!/^https?:$/.test(u.protocol)) return false; host = u.hostname.toLowerCase(); } catch (_) { return false; }
  if (s.deny.some(p => glob(p, host))) return false;
  return s.mode === 'allow' ? s.allow.some(p => glob(p, host)) : true;
}

// ------------------------------------------------------------------------------------------- capture
const navT = new Map();   // tabId -> ms when its current page finished loading (time the user spent before acting)
const tabUrl = new Map(); // tabId -> current top-level URL
const docs = new Map();   // requestId -> top-level form POST / query GET being recorded
const userS = (tabId, tMs) => { const n = navT.get(tabId); return n ? Math.round(Math.min(600, Math.max(0.5, (tMs - n) / 1000)) * 10) / 10 : null; };

const F = {urls: ['http://*/*', 'https://*/*'], types: ['main_frame']};
chrome.webRequest.onBeforeRequest.addListener(d => {
  if (d.tabId < 0) return;
  let u; try { u = new URL(d.url); } catch (_) { return; }
  if (d.method === 'GET' && !u.search) return;
  let body = '', ctype = '';
  if (d.requestBody && d.requestBody.formData) {
    const p = new URLSearchParams();
    for (const [k, vs] of Object.entries(d.requestBody.formData)) for (const v of vs) p.append(k, v);
    body = p.toString(); ctype = 'application/x-www-form-urlencoded';
  }
  docs.set(d.requestId, {kind: 'document', method: d.method, url: d.url, headers: ctype ? {'content-type': ctype} : {},
                         body, status: 0, location: '', resp_type: '', resp: '', referer: tabUrl.get(d.tabId) || '',
                         t: d.timeStamp / 1000, user_s: userS(d.tabId, d.timeStamp), tabId: d.tabId});
}, F, ['requestBody']);
chrome.webRequest.onHeadersReceived.addListener(d => {
  const e = docs.get(d.requestId); if (!e) return;
  const h = Object.fromEntries((d.responseHeaders || []).map(x => [x.name.toLowerCase(), x.value || '']));
  e.status = d.statusCode; e.resp_type = h['content-type'] || ''; e.location = h.location || '';
}, F, ['responseHeaders']);
chrome.webRequest.onBeforeRedirect.addListener(d => {  // a redirect ends this hop (a form POST's 303)
  const e = docs.get(d.requestId); if (!e) return;
  docs.delete(d.requestId); e.status = d.statusCode; e.location = d.redirectUrl; keep(e.tabId, e);
}, F);
chrome.webRequest.onCompleted.addListener(d => {
  if (d.tabId >= 0) { navT.set(d.tabId, d.timeStamp); tabUrl.set(d.tabId, d.url); }
  const e = docs.get(d.requestId); if (!e) return;
  docs.delete(d.requestId); e.status = d.statusCode; keep(e.tabId, e);
}, F);
chrome.webRequest.onErrorOccurred.addListener(d => { docs.delete(d.requestId); }, F);
chrome.tabs.onRemoved.addListener(id => { navT.delete(id); tabUrl.delete(id); });

chrome.runtime.onMessage.addListener((m, sender) => {
  const tab = sender.tab;
  if (!tab || tab.id == null || m.type !== 'net' || !m.entry) return;
  const e = m.entry;
  try { if (new URL(e.url).origin !== new URL(tab.url).origin) return; } catch (_) { return; }  // same-origin calls only
  if (!tabUrl.has(tab.id)) tabUrl.set(tab.id, tab.url);
  keep(tab.id, {...e, user_s: userS(tab.id, (e.t || Date.now() / 1000) * 1000)});
});

// ------------------------------------------------------------------------------------------- storage
const queue = new Map();  // origin -> [entries]
let timer = null, chain = Promise.resolve();

async function keep(tabId, raw) {
  const s = await getSettings();
  if (s.paused || !allowed(raw.url, s) || (raw.referer && !allowed(raw.referer, s))) return;
  const e = RecallRedact.entry(raw);
  if (!e) return;
  const origin = new URL(e.url).origin;
  (queue.get(origin) || queue.set(origin, []).get(origin)).push(e);
  if (!timer) timer = setTimeout(() => { timer = null; chain = chain.then(flush, flush); }, 1000);
}

const ID_SEG = /^(\d+|(?=.*\d)[0-9a-f]{8,}|[0-9a-f-]{36})$/i;
function shape(e) {
  const u = new URL(e.url);
  let keys = [];
  try { keys = Object.keys(/json/.test(e.headers['content-type'] || '') ? JSON.parse(e.body || '{}') || {} : Object.fromEntries(new URLSearchParams(e.body))); } catch (_) {}
  return [e.method, u.pathname.split('/').map(s => (ID_SEG.test(s) ? '{id}' : s)).join('/'),
          [...new URLSearchParams(u.search).keys()].sort().join(','), keys.sort().join(',')].join(' ');
}

function cap(entries) {
  const per = new Map();
  for (const e of entries) { const k = shape(e); (per.get(k) || per.set(k, []).get(k)).push(e); }
  const kept = [...per.values()].flatMap(xs => xs.slice(-PER_SHAPE));
  return kept.sort((a, b) => a.t - b.t).slice(-MAX_PER_ORIGIN);
}

async function flush() {
  const batch = [...queue]; queue.clear();
  if (!batch.length) return;
  const keys = batch.map(([o]) => 'obs:' + o);
  const cur = await chrome.storage.local.get(keys), out = {}, now = Date.now();
  for (const [origin, items] of batch) {
    const r = cur['obs:' + origin] || {origin, first: now, n: 0, entries: []};
    r.entries = cap(r.entries.concat(items)); r.n += items.length; r.last = now;
    out['obs:' + origin] = r;
  }
  await chrome.storage.local.set(out);
  await enforceBudget();
}

async function enforceBudget() {
  const all = await chrome.storage.local.get(null);
  const obs = Object.entries(all).filter(([k]) => k.startsWith('obs:')).sort((a, b) => (a[1].last || 0) - (b[1].last || 0));
  let bytes = await chrome.storage.local.getBytesInUse(null);
  const drop = [];
  while (obs.length && (obs.length > MAX_ORIGINS || (bytes > MAX_BYTES && drop.length < 1000))) {
    const [k, v] = obs.shift();
    drop.push(k); bytes -= JSON.stringify(v).length + k.length;
    if (obs.length <= MAX_ORIGINS && bytes <= TARGET_BYTES) break;
  }
  if (drop.length) await chrome.storage.local.remove(drop);
}

// For the panel and tests: flush now (entries otherwise land within ~1 s).
chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m && m.type === 'obs_flush' && !sender.tab) { (chain = chain.then(flush, flush)).then(() => reply({ok: true})); return true; }
});

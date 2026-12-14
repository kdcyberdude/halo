// Browser Recall overlay: a floating, translucent command bar and status pill drawn over the page in a closed shadow
// root (page CSS cannot reach it, it cannot restyle the page, and it takes no layout space). Content script in every
// http(s) tab; also loaded by panel.html, the side-panel fallback for pages content scripts cannot run on.
// All logic lives in the engine (agent.js, background); this file only draws state and sends user intent.
(() => {
'use strict';
const prev = globalThis.__recallUI;
if (prev && prev.alive()) return;
if (prev) prev.teardown();  // left over from before the extension was reloaded

const rt = chrome.runtime;
const PANEL = location.protocol === 'chrome-extension:';
const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const MOD = MAC ? '⌘' : 'Ctrl';
const life = new AbortController();
const on = (t, ev, fn, opt = {}) => t.addEventListener(ev, fn, {...opt, signal: life.signal});
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

// ------------------------------------------------------------------------------------------- state
const S = {
  connected: null, paused: false,
  bar: false, pill: false, menu: false,
  voice: 'idle', level: 0, spokeTask: false, submitting: false,
  run: null, m: null,          // run snapshot from the engine; m = model reduced from its events
  dock: 'br', note: '', lastFocus: null,
};

let host = null, root = null, port = null;
const $ = {};

// ------------------------------------------------------------------------------------------- engine link
function bg(msg) {
  if (!alive()) return teardown();
  if (!port) {
    try { port = rt.connect({name: 'ui'}); } catch (_) { return teardown(); }
    port.onMessage.addListener(onBg);
    port.onDisconnect.addListener(() => {
      port = null;
      if (!alive()) return teardown();
      if (S.run && S.run.running) setTimeout(() => bg({type: 'hello'}), 800);  // engine restarted: resync
    });
    if (msg.type !== 'hello') port.postMessage({type: 'hello'});
  }
  port.postMessage(msg);
}
function alive() { try { return !!rt.id; } catch (_) { return false; } }

function onBg(m) {
  switch (m.type) {
    case 'state': {
      S.connected = m.connected; S.paused = m.paused;
      const fresh = m.run && (!S.run || m.run.t0 !== S.run.t0);
      S.run = m.run; S.m = reduce(m.run);
      if (fresh && m.run.running) {  // a task started (here or in another overlay of this tab): bar -> pill
        if (S.submitting) { S.submitting = false; closeBar(false); }
        showPill();
      }
      if (S.m && S.m.confirm) { showPill(); focusConfirm(); }
      break;
    }
    case 'status': S.connected = m.connected; S.paused = m.paused; break;
    case 'event': {
      const ev = m.ev;
      if (ev.kind === 'rejected') { S.submitting = false; return showNote(ev.text, true); }
      if (!S.run) return;
      S.run.events.push(ev); apply(S.m, ev);
      if (ev.kind === 'end') S.run.running = false;
      if (ev.kind === 'answer' && S.spokeTask && ev.text && window.speechSynthesis) {
        try { speechSynthesis.speak(new SpeechSynthesisUtterance(ev.text)); } catch (_) {}
      }
      if (ev.kind === 'confirm') { showPill(); focusConfirm(); }
      if (ev.kind === 'end') scheduleFade();
      break;
    }
    case 'voice': onVoice(m); break;
  }
  render();
}

const onMsg = m => {
  if (!m) return;
  if (m.type === 'toggle') toggle(!!m.voice);
  else if (m.type === 'show') { showPill(); render(); focusConfirm(); }
};
try { rt.onMessage.addListener(onMsg); } catch (_) {}

// ------------------------------------------------------------------------------------------- model (from events)
const fmtS = s => (s < 1 ? `${Math.max(1, Math.round(s * 1000))} ms` : (s < 10 ? (Math.round(s * 10) / 10).toFixed(1) : String(Math.round(s))) + ' s');
const short = (s, n = 48) => { s = String(s == null ? '' : s).replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
const plainError = t => {
  t = String(t || '');
  const k = Math.max(t.lastIndexOf('Error: '), t.lastIndexOf('Exception: '));  // "model call failed: RuntimeError: X" -> "X"
  if (k >= 0) t = t.slice(t.indexOf(': ', k) + 2);
  t = t.trim();
  const first = (t.match(/^.*?[.!?](\s|$)/) || [t])[0].trim().replace(/[.!?]$/, '');
  return short(first || 'Something went wrong', 90);
};

// The overlay only needs the outcome; run.html shows everything else.
function reduce(run) {
  const m = {tool: null, recalled: false, confirm: null, answer: null, error: null, blocked: false,
             ended: !(run && run.running), wall: null};
  if (run) for (const ev of run.events) apply(m, ev);
  return m;
}
function apply(m, ev) {
  switch (ev.kind) {
    case 'tool_call': m.tool = ev.name; break;
    case 'recalled': m.recalled = true; break;
    case 'blocked': m.blocked = true; break;
    case 'confirm': m.confirm = {id: ev.id, text: ev.text, reason: ev.reason}; break;
    case 'confirm_done': if (m.confirm && m.confirm.id === ev.id) m.confirm = null; break;
    case 'answer': m.answer = ev.text || 'Done'; break;
    case 'summary': m.wall = ev.stats && ev.stats.wall_s; break;
    case 'error': m.error = plainError(ev.text); break;
    case 'end': m.ended = true; m.confirm = null; break;
  }
}

// One line: what is happening, or what happened.
function headline() {
  const m = S.m, r = S.run;
  if (!m || !r) return null;
  if (m.confirm) return {state: 'confirm'};
  if (!m.ended) {
    const step = {recall_lookup: 'Checking memory', browser_open: 'Opening page', browser_type: 'Typing',
                  browser_click: 'Clicking', browser_snapshot: 'Reading page', browser_select: 'Selecting',
                  done: 'Finishing'}[m.tool];
    return m.tool === 'recall_replay' ? {state: 'recalling', text: 'Replaying from memory…'} : {state: 'working', text: short(r.text, 56), meta: step || 'Working'};
  }
  if (m.blocked) return {state: 'blocked', text: short(m.answer || 'Not done: you declined', 70)};
  if (m.error && (!m.answer || /^Stopped/.test(m.answer))) return {state: 'error', text: m.error === 'Stopped' ? 'Stopped' : `Failed: ${m.error}`};
  const text = short((m.answer || 'Done').replace(/\.$/, ''), 70);
  if (m.recalled) return {state: 'recalled', text, meta: m.wall != null ? fmtS(m.wall) : ''};
  return {state: 'done', text, meta: m.wall != null ? fmtS(m.wall) : ''};
}

// ------------------------------------------------------------------------------------------- DOM
const ICON = {
  mic: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M12 14.5a3.5 3.5 0 0 0 3.5-3.5V5.5a3.5 3.5 0 1 0-7 0V11a3.5 3.5 0 0 0 3.5 3.5Zm6-3.5a.9.9 0 0 0-1.8 0 4.2 4.2 0 0 1-8.4 0 .9.9 0 0 0-1.8 0 6 6 0 0 0 5.1 5.93V19H9.5a.9.9 0 0 0 0 1.8h5a.9.9 0 0 0 0-1.8h-1.6v-2.07A6 6 0 0 0 18 11Z"/></svg>',
  more: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="5.5" cy="12" r="1.6" fill="currentColor"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/><circle cx="18.5" cy="12" r="1.6" fill="currentColor"/></svg>',
  go: '<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" d="m9.5 6 6 6-6 6"/></svg>',
  stop: '<svg viewBox="0 0 24 24" width="12" height="12" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="3" fill="currentColor"/></svg>',
  close: '<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" d="M6 6l12 12M18 6 6 18"/></svg>',
  check: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" d="m7.5 12.3 3 3 6-6.3"/></svg>',
  bolt: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path fill="#fff" d="M13.2 5.5 7.8 13h3.6l-.8 5.5 5.6-7.6h-3.7z"/></svg>',
  warn: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path fill="#fff" d="M11 6.5h2l-.3 7.5h-1.4zM12 15.6a1.3 1.3 0 1 1 0 2.6 1.3 1.3 0 0 1 0-2.6z"/></svg>',
  stopped: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" d="M8 12h8"/></svg>',
};

const CSS = `
:host{all:initial}
*{box-sizing:border-box;margin:0;padding:0}
[hidden]{display:none!important}
.ui{--bg:rgba(15,20,22,.90);--bg-well:rgba(7,11,13,.62);--fg:#F8FAFC;--mute:#94A3B8;--faint:#64748B;--fill:rgba(255,255,255,.075);
  --hair:rgba(255,255,255,.12);--hair-hi:rgba(255,255,255,.20);--accent:#2DD4BF;--accent-hi:#5EEAD4;--green:#34D399;--cobalt:#60A5FA;--amber:#FBBF24;--red:#F87171;
  --shadow:0 28px 72px -12px rgba(2,8,12,.68),0 8px 24px -4px rgba(2,8,12,.42),inset 0 1px 0 rgba(255,255,255,.16);
  --ease:cubic-bezier(.2,.85,.25,1);
  --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter","Segoe UI Variable",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
  font:13px/1.4 var(--sans);
  color:var(--fg);-webkit-font-smoothing:antialiased;letter-spacing:-.006em;font-feature-settings:"tnum" 0}
.glass{background:var(--bg);backdrop-filter:blur(42px) saturate(185%);-webkit-backdrop-filter:blur(42px) saturate(185%);
  border:1px solid var(--hair);box-shadow:var(--shadow);pointer-events:auto}
button{font:inherit;color:inherit;background:none;border:0;cursor:pointer;display:inline-grid;place-items:center;border-radius:9px}
button:focus-visible,.focusable:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
kbd{font:500 11px/1 var(--sans);color:var(--mute);border:.5px solid var(--hair);background:var(--fill);border-radius:5px;padding:2px 5px}
.tn{font-variant-numeric:tabular-nums}

/* motion: crisp springy lift */
.fx{transition:opacity .2s var(--ease),transform .22s var(--ease)}
.fx.out{opacity:0;transform:translateY(8px) scale(.98)}
.bar.fx.out{transform:translate(-50%,-8px) scale(.98)}

/* command bar: Apple Spotlight × Raycast Liquid Glass */
.bar{position:fixed;top:17vh;left:50%;transform:translateX(-50%);width:min(688px,calc(100vw - 32px));border-radius:22px;padding:12px 12px 10px;
  background:radial-gradient(120% 80% at 50% -20%,rgba(45,212,191,.11),transparent 62%),var(--bg)}
.brand{display:flex;align-items:center;gap:10px;padding:2px 4px 10px 8px;font-weight:650;letter-spacing:-.035em;font-size:15.5px;color:var(--fg)}
.logo{width:26px;height:18px;transform:skew(-13deg);position:relative;flex:none}
.logo::before,.logo::after{content:"";position:absolute;inset:0 8px 0 0;border:2.5px solid var(--accent);border-radius:50%;box-shadow:0 0 10px rgba(45,212,191,.3)}
.logo::after{inset:0 0 0 8px;border-color:var(--accent-hi)}
.row{display:flex;align-items:center;gap:8px;height:56px;padding:0 8px 0 7px;background:var(--bg-well);border:1px solid var(--hair);border-radius:14px;
  transition:border-color .2s var(--ease),box-shadow .2s var(--ease)}
.row:focus-within{border-color:rgba(45,212,191,.55);box-shadow:0 0 0 3px rgba(45,212,191,.13),inset 0 1px 0 rgba(255,255,255,.04)}
.q{flex:1;min-width:0;height:100%;border:0;outline:0;background:none;color:var(--fg);font:450 17px/1.25 var(--sans);letter-spacing:-.014em}
.q::placeholder{color:var(--faint)}.q{caret-color:var(--accent)}
.mic{position:relative;width:38px;height:38px;border-radius:10px;color:var(--mute);transition:color .15s,background .15s}
.mic:hover{background:var(--fill);color:var(--fg)}
.mic::before{content:"";position:absolute;inset:4px;border-radius:50%;background:var(--red);opacity:0;transform:scale(calc(.7 + var(--lvl,0)*.9));transition:opacity .15s,transform .08s linear}
.mic svg{position:relative}
.mic.on{color:#fff}.mic.on::before{opacity:1}
.mic.busy{color:var(--accent)}
.hint{display:flex;align-items:center;gap:6px;padding:0 15px;height:38px;border-radius:10px;
  background:linear-gradient(180deg,#5EEAD4,#2DD4BF);color:#062823;font-size:13.5px;font-weight:650;letter-spacing:-.01em;
  box-shadow:0 2px 10px rgba(45,212,191,.28),inset 0 1px 0 rgba(255,255,255,.45);
  transition:transform .12s var(--ease),filter .15s,background .15s}
.hint kbd{border:0;color:inherit;padding:0;background:none;font-size:15px;opacity:.85}
.hint:disabled{background:var(--fill);color:var(--faint);box-shadow:none;cursor:default}
.hint:not(:disabled):hover{filter:brightness(1.07)}
.hint:not(:disabled):active{transform:scale(.96)}
.off,.ready{margin-left:auto;display:flex;align-items:center;gap:7px;font-size:11.5px;letter-spacing:.01em;font-weight:500;
  color:var(--mute);background:rgba(255,255,255,.045);border:.5px solid var(--hair);border-radius:999px;padding:3px 10px 3px 8px}
.off i,.ready i{width:6.5px;height:6.5px;border-radius:50%;background:var(--red)}
.ready{color:#A7F3D0;border-color:rgba(52,211,153,.24);background:rgba(16,185,129,.09)}
.ready i{background:var(--green);box-shadow:0 0 0 3px rgba(52,211,153,.22);animation:pulseDot 2.4s ease-in-out infinite}
@keyframes pulseDot{0%,100%{box-shadow:0 0 0 2px rgba(52,211,153,.28)}50%{box-shadow:0 0 0 5px rgba(52,211,153,.06)}}
.more{width:28px;height:28px;border-radius:8px;color:var(--faint);transition:color .15s,background .15s}
.more:hover,.more[aria-expanded=true]{color:var(--fg);background:var(--fill)}
.barfoot{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:8px 6px 1px 8px;font-size:11.5px;color:var(--faint)}
.barfoot-site{display:flex;align-items:center;gap:7px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.barfoot-site b{font-weight:550;color:var(--mute)}
.barfoot-link{font-size:11.5px;font-weight:500;color:var(--mute);padding:2px 7px;border-radius:6px;transition:color .15s,background .15s}
.barfoot-link:hover{color:var(--accent);background:var(--fill)}
.note{padding:9px 8px 2px;font-size:12.5px;color:var(--mute)}
.note.err{color:var(--red)}
.menu{position:absolute;right:10px;top:46px;min-width:218px;border-radius:13px;padding:5px;display:flex;flex-direction:column}
.menu button{justify-content:space-between;display:flex;align-items:center;gap:12px;padding:7px 10px;border-radius:8px;font-size:13px;text-align:left;width:100%;transition:background .12s,color .12s}
.menu button:hover,.menu button:focus-visible{background:var(--accent);color:#062823;outline:0;font-weight:550}
.menu .dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 6px rgba(52,211,153,.5)}
.menu .dot.paused{background:var(--faint);box-shadow:none}
.menu hr{border:0;border-top:.5px solid var(--hair);margin:4px 6px}

/* status pill: crisp 46px Liquid Glass capsule (< 50px for e2e tests) */
.pill{position:fixed;max-width:min(620px,calc(100vw - 40px));border-radius:999px;display:flex;flex-direction:column;overflow:hidden;
  transition:opacity .2s var(--ease),transform .2s var(--ease),box-shadow .35s var(--ease),border-color .35s,border-radius .2s var(--ease)}
.pill.br{right:20px;bottom:20px}.pill.bl{left:20px;bottom:20px}.pill.tr{right:20px;top:20px}.pill.tl{left:20px;top:20px}
.pill.dragging{transition:none;cursor:grabbing;user-select:none}
.pill.s-recalling::after{content:"";position:absolute;inset:0;background:linear-gradient(100deg,transparent 20%,rgba(45,212,191,.16) 50%,transparent 80%);
  transform:translateX(-100%);animation:shimmer 1.3s ease-in-out infinite;pointer-events:none}
@keyframes shimmer{to{transform:translateX(100%)}}
.main{display:flex;align-items:center;gap:10px;height:44px;padding:0 12px 0 15px;cursor:pointer;outline:0;border-radius:inherit;position:relative;z-index:1}
.main:focus-visible{box-shadow:0 0 0 2px var(--accent)}
.ico{flex:none;width:18px;height:18px;display:grid;place-items:center}
.ico svg{width:20px;height:20px}.ico path{fill:#062823}.ico path[stroke]{fill:none;stroke:#062823}
.spin{width:16px;height:16px;border-radius:50%;border:2px solid rgba(255,255,255,.14);border-top-color:var(--accent);animation:spin .75s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.t1{flex:0 1 auto;min-width:0;font-weight:550;font-size:14px;letter-spacing:-.012em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.s-working .t1{color:var(--fg);font-weight:450}
.meta{flex:none;background:rgba(45,212,191,.13);border:.5px solid rgba(45,212,191,.24);padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;color:var(--accent-hi);font-variant-numeric:tabular-nums;letter-spacing:-.005em}
.s-working .meta{background:rgba(96,165,250,.14);border-color:rgba(96,165,250,.28);color:#93C5FD}
.btns{flex:none;display:flex}.go{display:grid;place-items:center;width:24px;position:absolute;right:11px;pointer-events:none;color:var(--faint)}.pill:hover .go,.pill:focus-within .go{display:none}
.btns button{width:24px;height:24px;border-radius:999px;color:var(--faint);transition:color .15s,background .15s,opacity .15s}
.btns button:hover{background:var(--fill);color:var(--fg)}
.x{opacity:0}.pill:hover .x,.pill:focus-within .x{opacity:1}
.s-done .ico,.s-recalled .ico,.s-recalling .ico{color:var(--green)}
.s-error .ico{color:var(--red)}.s-blocked .ico{color:var(--mute)}
.pill.s-recalled{border-color:rgba(52,211,153,.48);
  box-shadow:0 0 0 .5px rgba(52,211,153,.35),0 0 32px -6px rgba(45,212,191,.55),var(--shadow)}
.pill.s-recalling{border-color:rgba(45,212,191,.45)}
.s-recalled .ico,.s-recalling .ico{animation:pop .4s var(--ease)}
@keyframes pop{0%{transform:scale(.4)}60%{transform:scale(1.16)}100%{transform:scale(1)}}

/* confirm card */
.pill.s-confirm{width:min(368px,calc(100vw - 32px));border-radius:18px;border-color:rgba(251,191,36,.52);
  box-shadow:0 0 0 .5px rgba(251,191,36,.38),var(--shadow)}
.confirm{padding:15px 15px 14px;display:grid;grid-template-columns:18px 1fr;column-gap:10px;outline:0}
.confirm .ico{color:var(--amber);margin-top:1px}
.confirm h2{font:600 14px/1.3 var(--sans);letter-spacing:-.01em;overflow-wrap:anywhere}
.confirm p{color:var(--mute);font-size:12.5px;margin-top:3px}
.acts{grid-column:2;display:flex;gap:8px;margin-top:13px}
.acts button{height:30px;padding:0 10px 0 13px;border-radius:9px;gap:8px;display:inline-flex;align-items:center;font-weight:550;font-size:13px}
.deny{background:var(--fill)}
.allow{background:var(--amber);color:#291C0B}
.allow kbd{color:inherit;border-color:rgba(41,28,11,.28)}
.deny:hover{filter:brightness(1.12)}.allow:hover{filter:brightness(1.06)}

/* side-panel fallback */
.ui.panel .bar{position:relative;inset:auto;transform:none;width:auto;margin:10px}
.ui.panel .pill{position:static;max-width:none;margin:0 10px 10px}
.ui.panel .bar.fx.out{transform:none}

@media (max-width:520px){.hint span,.meta,.barfoot{display:none}.main{gap:8px;padding-left:10px}.bar{padding:8px}}
@media (max-width:390px){.brand{font-size:14.5px;gap:6px}.off,.ready{font-size:11px;gap:5px}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important}}
`;

function mount() {
  if (host && host.isConnected) return;
  if (host) { reattach(); return; }
  host = document.createElement('recall-agent');
  for (const [k, v] of Object.entries({position: 'fixed', inset: '0', width: '100vw', height: '100vh', margin: '0', padding: '0',
    border: '0', background: 'transparent', overflow: 'visible', 'pointer-events': 'none', 'z-index': '2147483647',
    display: 'block', 'max-width': 'none', 'max-height': 'none', color: 'inherit', opacity: '1', visibility: 'visible'})) {
    host.style.setProperty(k, v, 'important');
  }
  if (PANEL) host.style.setProperty('position', 'static', 'important');
  host.setAttribute('popover', 'manual');
  root = host.attachShadow({mode: 'closed'});
  try { const sheet = new CSSStyleSheet(); sheet.replaceSync(CSS); root.adoptedStyleSheets = [sheet]; }
  catch (_) { const st = document.createElement('style'); st.textContent = CSS; root.append(st); }

  const ui = h('div', 'ui' + (PANEL ? ' panel' : ''));
  // Command bar
  $.bar = h('div', 'bar glass fx out', null, {role: 'dialog', 'aria-label': 'Browser Recall', hidden: ''});
  const brand = h('div', 'brand');
  $.ready = h('span', 'ready');
  $.ready.append(h('i'), document.createTextNode('Connected'));
  const row = h('div', 'row');
  $.mic = h('button', 'mic', null, {type: 'button', 'aria-label': 'Speak a task (tap to start and stop, or hold)', title: 'Speak · hold to talk'});
  $.mic.innerHTML = ICON.mic;
  $.q = h('input', 'q', null, {type: 'text', placeholder: 'What should I do?', 'aria-label': 'Task', autocomplete: 'off', spellcheck: 'false'});
  $.hint = h('button', 'hint', null, {type: 'button', 'aria-label': 'Run task'});
  $.hint.append(h('span', null, 'Run'), h('kbd', null, '↵'));
  $.off = h('span', 'off', null, {title: 'The bridge is not running: cd demo/bridge && uv run python server.py'});
  $.off.append(h('i'), document.createTextNode('offline'));
  $.more = h('button', 'more', null, {type: 'button', 'aria-label': 'More', 'aria-haspopup': 'menu', 'aria-expanded': 'false'});
  $.more.innerHTML = ICON.more;
  brand.append(h('i', 'logo'), document.createTextNode('Browser Recall'), $.ready, $.off, $.more);
  row.append($.mic, $.q, $.hint);
  $.note = h('div', 'note', null, {role: 'status', hidden: ''});
  $.menu = h('div', 'menu glass', null, {role: 'menu', hidden: ''});
  $.mPause = h('button', null, null, {type: 'button', role: 'menuitem'});
  $.mSettings = h('button', null, null, {type: 'button', role: 'menuitem'});
  $.mSettings.append(h('span', null, 'Settings & export…'));
  $.mKeys = h('button', null, null, {type: 'button', role: 'menuitem'});
  $.mKeys.append(h('span', null, 'Keyboard shortcuts…'));
  $.menu.append($.mPause, h('hr'), $.mSettings, $.mKeys);
  $.barfoot = h('div', 'barfoot');
  $.siteInfo = h('span', 'barfoot-site');
  $.openHistory = h('button', 'barfoot-link', 'History ↗', {type: 'button', tabindex: '-1'});
  $.barfoot.append($.siteInfo, $.openHistory);
  $.bar.append(brand, row, $.barfoot, $.note, $.menu);

  // Status pill
  $.pill = h('div', 'pill glass fx out ' + S.dock, null, {role: 'status', 'aria-live': 'polite', hidden: ''});
  $.main = h('div', 'main', null, {tabindex: '0', role: 'button', 'aria-label': 'Open details'});
  $.ico = h('span', 'ico', null, {'aria-hidden': 'true'});
  $.t1 = h('div', 't1'); $.meta = h('span', 'meta');
  const btns = h('div', 'btns');
  $.x = h('button', 'x', null, {type: 'button'});
  $.go = h('span', 'go', null, {'aria-hidden': 'true'}); $.go.innerHTML = ICON.go;
  btns.append($.x);
  $.main.append($.ico, $.t1, $.meta, btns, $.go);
  $.confirm = h('div', 'confirm', null, {role: 'alertdialog', 'aria-modal': 'false', tabindex: '-1', hidden: ''});
  const cIco = h('span', 'ico'); cIco.innerHTML = ICON.warn;
  const cTxt = h('div');
  $.cTitle = h('h2', null, null, {id: 'ra-ct'}); $.cWhy = h('p', null, null, {id: 'ra-cw'});
  cTxt.append($.cTitle, $.cWhy);
  $.confirm.setAttribute('aria-labelledby', 'ra-ct'); $.confirm.setAttribute('aria-describedby', 'ra-cw');
  const acts = h('div', 'acts');
  $.deny = h('button', 'deny', null, {type: 'button'}); $.deny.append(h('span', null, 'Deny'), h('kbd', null, 'esc'));
  $.allow = h('button', 'allow', null, {type: 'button'}); $.allow.append(h('span', null, 'Allow'), h('kbd', null, `${MOD}↵`));
  acts.append($.deny, $.allow);
  $.confirm.append(cIco, cTxt, acts);
  $.pill.append($.main, $.confirm);

  ui.append($.bar, $.pill);
  root.append(ui);
  wire();
  reattach();
  new MutationObserver(() => { if (!host.isConnected && !life.signal.aborted) reattach(); })
    .observe(document.documentElement, {childList: true});
}

function reattach() {
  if (PANEL) { if (!host.isConnected) document.body.append(host); return; }
  if (!host.isConnected) (document.documentElement || document).append(host);
  raise();
}
// The top layer keeps the overlay above any z-index the page uses. Re-raise to get above a page dialog opened later.
function raise() {
  if (PANEL || !host || !host.showPopover) return;
  try { if (host.matches(':popover-open')) host.hidePopover(); host.showPopover(); } catch (_) {}
}

function h(tag, cls, text, attrs) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  if (attrs) for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

// ------------------------------------------------------------------------------------------- show / hide
function fadeIn(el) {
  el.hidden = false;
  void el.offsetWidth;
  el.classList.remove('out');
}
function fadeOut(el, done) {
  el.classList.add('out');
  setTimeout(() => { if (el.classList.contains('out')) { el.hidden = true; if (done) done(); } }, reduced.matches ? 0 : 170);
}
function maybeIdle() {  // nothing showing: leave the top layer entirely
  if (!S.bar && !S.pill && host && !PANEL && host.matches(':popover-open')) setTimeout(() => {
    if (!S.bar && !S.pill) try { host.hidePopover(); } catch (_) {}
  }, 200);
}

function openBar(voice = false) {
  mount(); raise();
  if (!S.bar) {
    S.bar = true;
    S.lastFocus = document.activeElement;
    S.note = ''; S.menu = false;
    fadeIn($.bar);
  }
  bg({type: 'hello'});
  refreshSiteMemory();
  render();
  $.q.focus({preventScroll: true});
  $.q.select();
  if (voice && S.voice === 'idle') voiceStart();
}
function closeBar(restore = true) {
  if (!S.bar) return;
  if (S.voice === 'listening') bg({type: 'voice', action: 'cancel'});
  S.bar = false; S.menu = false; S.voice = 'idle';
  fadeOut($.bar, maybeIdle);
  if (restore && S.lastFocus && S.lastFocus.focus && root.activeElement) { try { S.lastFocus.focus({preventScroll: true}); } catch (_) {} }
  render();
}
function showPill() {
  mount(); raise();
  cancelFade();
  if (!S.pill) { S.pill = true; fadeIn($.pill); }
  bg({type: 'hello'});
}
function hidePill() {
  if (!S.pill) return;
  S.pill = false;
  if ($.pill.contains(root.activeElement) && S.lastFocus) { try { S.lastFocus.focus({preventScroll: true}); } catch (_) {} }
  fadeOut($.pill, maybeIdle);
}
function toggle(voice) {
  if (PANEL) return openBar(voice);
  if (S.run && S.run.running) {  // one task at a time: summoning during a run brings the pill forward
    showPill(); render();
    return;
  }
  if (S.bar && !voice) closeBar(); else openBar(voice);
}
function showNote(text, err = false) {
  if (!S.bar && !PANEL) openBar();
  S.note = text; $.note.classList.toggle('err', err);
  render();
}

let fadeT = null;
function scheduleFade() {
  cancelFade();
  if (PANEL) return;
  const m = S.m || {};
  const ms = (m.error && !m.answer ? 7000 : 3800) + Math.min(3000, (m.answer || '').length * 30);
  fadeT = setTimeout(() => {
    if ($.pill.matches(':hover') || root.activeElement && $.pill.contains(root.activeElement)) return scheduleFade();
    hidePill();
  }, ms);
}
function cancelFade() { clearTimeout(fadeT); fadeT = null; }

function focusConfirm() {
  if (!S.m || !S.m.confirm || document.visibilityState !== 'visible') return;
  if (!root.activeElement || !$.confirm.contains(root.activeElement)) {
    if (!S.lastFocus || !root.activeElement) S.lastFocus = document.activeElement;
    requestAnimationFrame(() => $.confirm.focus({preventScroll: true}));
  }
}

async function refreshSiteMemory() {
  if (!$.siteInfo || PANEL) { if ($.barfoot) $.barfoot.hidden = PANEL; return; }
  const origin = location.origin;
  const hostName = location.host;
  try {
    const data = await chrome.storage.local.get(['recall:' + origin, 'obs:' + origin]);
    const cards = Object.keys(data['recall:' + origin] || {}).length;
    const obs = ((data['obs:' + origin] || {}).entries || []).length;
    $.siteInfo.replaceChildren(h('b', null, hostName), document.createTextNode(
      cards || obs
        ? ` · ${cards ? `${cards} learned` : ''}${cards && obs ? ' · ' : ''}${obs ? `${obs} observed` : ''}`
        : (S.paused ? ' · recording paused' : ' · observing traffic locally')
    ));
  } catch (_) {
    $.siteInfo.replaceChildren(h('b', null, hostName));
  }
}

// ------------------------------------------------------------------------------------------- render
function render() {
  if (!host) return;
  const ui = root.firstChild;
  // bar
  const listening = S.voice === 'listening', transcribing = S.voice === 'transcribing';
  $.mic.classList.toggle('on', listening);
  $.mic.classList.toggle('busy', transcribing);
  $.mic.setAttribute('aria-pressed', String(listening));
  $.mic.style.setProperty('--lvl', listening ? S.level.toFixed(2) : '0');
  $.q.placeholder = listening ? 'Listening…' : transcribing ? 'Transcribing…' : S.connected === false ? 'Bridge offline' : 'What should I do?';
  $.off.hidden = S.connected !== false;
  $.ready.hidden = !S.connected;
  $.hint.disabled = !$.q.value.trim() || !S.connected || listening || transcribing;
  $.note.hidden = !S.note; $.note.textContent = S.note;
  $.menu.hidden = !S.menu; $.more.setAttribute('aria-expanded', String(S.menu));
  $.mPause.replaceChildren(h('span', null, S.paused ? 'Resume recording' : 'Pause recording'), h('i', 'dot' + (S.paused ? ' paused' : '')));
  $.mPause.title = S.paused ? 'Browsing is not being recorded' : 'Recording request patterns of your browsing (redacted)';

  // pill
  const hl = headline();
  if (!hl) { $.pill.hidden = true; return; }
  if (PANEL) S.pill = true;
  if (S.pill && $.pill.hidden) { $.pill.hidden = false; $.pill.classList.add('out'); void $.pill.offsetWidth; }  // enter from 'out'
  $.pill.className = `pill glass fx ${S.pill ? '' : 'out'} ${S.dock} s-${hl.state}`.replace(/\s+/g, ' ');
  const confirm = hl.state === 'confirm';
  $.main.hidden = confirm; $.confirm.hidden = !confirm;
  if (confirm) {
    const c = S.m.confirm;
    const mm = /^(.*?)\s*\(looks like '([^']+)'\)\??$/.exec(c.text || '');
    const raw = mm ? mm[1] : (c.text || '').replace(/\?$/, '');
    const label = /^(Click|Submit)\b[^"]*"([^"]+)"/.exec(raw);       // Click button "Cancel Order" form=POST /x
    $.cTitle.textContent = label ? `${label[1]} “${short(label[2], 60)}”?` : `${short(raw.replace(/"([^"]+)"/g, '“$1”'), 120)}?`;
    $.cWhy.textContent = mm ? `Looks like a ${mm[2].toLowerCase()}. It only happens if you allow it.` : 'It only happens if you allow it.';
    $.confirm.title = c.text || '';
    return;
  }
  const icon = {working: '<span class="spin"></span>', recalling: ICON.bolt, recalled: ICON.bolt, done: ICON.check,
                error: ICON.warn, blocked: ICON.stopped}[hl.state];
  if ($.ico.dataset.s !== hl.state) { $.ico.innerHTML = icon; $.ico.dataset.s = hl.state; }
  $.t1.textContent = hl.text;
  $.main.title = (hl.state === 'working' ? S.run.text : hl.text) + ' (click for details)';
  $.meta.textContent = hl.state === 'recalled' ? `from memory · ${hl.meta}` : hl.meta || '';
  $.meta.hidden = !hl.meta;
  const running = !S.m.ended;
  $.x.innerHTML = running ? ICON.stop : ICON.close;
  $.x.setAttribute('aria-label', running ? 'Stop the task' : 'Dismiss');
  $.x.title = running ? 'Stop' : 'Dismiss';
  $.x.hidden = PANEL && !running;
}

function openDetails() { if (S.run && S.run.id) bg({type: 'open', what: 'run', id: S.run.id}); }

// ------------------------------------------------------------------------------------------- input + voice
function submit(text, voice = false) {
  text = (text || '').trim();
  if (!text || S.submitting) return;
  if (S.connected === false) return showNote('The bridge is offline. Start it: cd demo/bridge && uv run python server.py', true);
  S.submitting = true; S.spokeTask = voice; S.note = '';
  bg({type: 'task', text, voice});
  setTimeout(() => { S.submitting = false; }, 4000);
}

let micDownAt = 0, micPointer = false;
function voiceStart() { S.voice = 'listening'; S.level = 0; S.note = ''; $.q.value = ''; bg({type: 'voice', action: 'start'}); render(); }
function voiceStop() { if (S.voice === 'listening') { bg({type: 'voice', action: 'stop'}); } }
function onVoice(m) {
  if (m.state === 'listening') { if (S.voice === 'idle') return; S.voice = 'listening'; S.level = m.level || S.level * 0.6; if (m.text) $.q.value = m.text; }
  else if (m.state === 'transcribing') S.voice = 'transcribing';
  else if (m.state === 'final') {
    S.voice = 'idle';
    if ((m.text || '').trim()) { $.q.value = m.text.trim(); submit(m.text, true); }
  } else if (m.state === 'error') { S.voice = 'idle'; showNote(m.text, true); }
}

// ------------------------------------------------------------------------------------------- events
function wire() {
  $.hint.addEventListener('click', () => submit($.q.value));
  $.q.addEventListener('input', () => { if (S.note && !S.submitting) S.note = ''; render(); });
  $.mic.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    micPointer = true; micDownAt = Date.now();
    if (S.voice === 'idle') voiceStart();
    else if (S.voice === 'listening') { micDownAt = 0; voiceStop(); }
  });
  $.mic.addEventListener('pointerup', () => {  // held for a while: push-to-talk, so letting go ends it
    if (micDownAt && Date.now() - micDownAt > 350 && S.voice === 'listening') voiceStop();
    micDownAt = 0;
  });
  $.mic.addEventListener('click', e => {
    if (micPointer) { micPointer = false; return; }  // pointer already handled; this path is the keyboard
    if (S.voice === 'idle') voiceStart(); else voiceStop();
    e.preventDefault();
  });
  $.openHistory.addEventListener('click', () => { bg({type: 'open', what: 'run', id: ''}); closeBar(); });
  $.more.addEventListener('click', () => { S.menu = !S.menu; render(); if (S.menu) $.mPause.focus(); });
  $.mPause.addEventListener('click', () => { bg({type: 'pause', paused: !S.paused}); S.menu = false; render(); $.q.focus(); });
  $.mSettings.addEventListener('click', () => { bg({type: 'open', what: 'options'}); S.menu = false; closeBar(); });
  $.mKeys.addEventListener('click', () => { bg({type: 'open', what: 'shortcuts'}); S.menu = false; closeBar(); });

  $.x.addEventListener('click', () => { if (S.m && !S.m.ended) bg({type: 'stop'}); else hidePill(); });
  $.main.addEventListener('click', e => {  // the pill opens the full details page
    if (e.target.closest('button') || dragMoved) return;
    openDetails();
  });
  $.main.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === $.main) { e.preventDefault(); openDetails(); } });
  $.deny.addEventListener('click', () => answer(false));
  $.allow.addEventListener('click', e => { if (e.isTrusted) answer(true); });
  $.pill.addEventListener('pointerenter', cancelFade);
  $.pill.addEventListener('pointerleave', () => { if (S.m && S.m.ended && S.pill) scheduleFade(); });
  wireDrag();

  // Click outside the bar closes it (unless it is listening).
  on(document, 'pointerdown', e => {
    if (!S.bar || PANEL || e.composedPath().includes(host)) return;
    if (S.voice === 'idle') closeBar(false);
  }, {capture: true});
}

function answer(ok) {
  const c = S.m && S.m.confirm;
  if (!c) return;
  bg({type: 'confirm_reply', id: c.id, ok});
  S.m.confirm = null;
  render();
  if (S.lastFocus) { try { S.lastFocus.focus({preventScroll: true}); } catch (_) {} }
}

function onKey(e) {
  const a = root.activeElement;
  const inPill = a && $.pill.contains(a), inBar = a && $.bar.contains(a);
  if (S.m && S.m.confirm && (inPill || inBar)) {
    if (e.key === 'Escape') { e.preventDefault(); return answer(false); }
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (e.isTrusted) answer(true); return; }
    if (e.key === 'Enter') { e.preventDefault(); return; }  // plain Enter never confirms
    return;
  }
  if (inBar) {
    if (S.menu && e.key === 'Escape') { e.preventDefault(); S.menu = false; render(); return $.more.focus(); }
    if (S.menu && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      e.preventDefault();
      const items = [...$.menu.querySelectorAll('button')], i = items.indexOf(a);
      return items[(i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length].focus();
    }
    if (e.key === 'Escape') {
      e.preventDefault();
      if (S.voice === 'listening') { bg({type: 'voice', action: 'cancel'}); S.voice = 'idle'; return render(); }
      return closeBar();
    }
    if (e.key === 'Enter' && a === $.q && !e.isComposing && !e.shiftKey) { e.preventDefault(); return submit($.q.value); }
    return;
  }
  if (inPill && e.key === 'Escape') {
    e.preventDefault();
    hidePill();
  }
}

// Keys typed in the overlay never reach the page's own shortcuts: a capture listener on window, added at
// document_start (before page scripts), stops them and hands them to onKey. Default actions (typing) still happen.
for (const t of ['keydown', 'keyup', 'keypress']) {
  on(window, t, e => {
    if (!host || e.target !== host) return;
    e.stopImmediatePropagation();
    if (t === 'keydown') onKey(e);
  }, {capture: true});
}

// Drag the pill; it snaps to the nearest corner (remembered).
let dragMoved = false;
function wireDrag() {
  if (PANEL) return;
  let start = null;
  $.main.addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.target.closest('button')) return;
    const r = $.pill.getBoundingClientRect();
    start = {x: e.clientX, y: e.clientY, r}; dragMoved = false;
    $.main.setPointerCapture(e.pointerId);
  });
  $.main.addEventListener('pointermove', e => {
    if (!start) return;
    const dx = e.clientX - start.x, dy = e.clientY - start.y;
    if (!dragMoved && Math.hypot(dx, dy) < 5) return;
    dragMoved = true;
    $.pill.classList.add('dragging');
    $.pill.style.transform = `translate(${dx}px, ${dy}px)`;
  });
  const end = e => {
    if (!start) return;
    const s = start; start = null;
    if (!dragMoved) return;
    const cx = s.r.left + s.r.width / 2 + (e.clientX - s.x), cy = s.r.top + s.r.height / 2 + (e.clientY - s.y);
    const dock = (cy < innerHeight / 2 ? 't' : 'b') + (cx < innerWidth / 2 ? 'l' : 'r');
    const before = $.pill.getBoundingClientRect();
    $.pill.style.transform = '';
    $.pill.classList.remove(S.dock); S.dock = dock; $.pill.classList.add(dock);
    const after = $.pill.getBoundingClientRect();
    $.pill.style.transform = `translate(${before.left - after.left}px, ${before.top - after.top}px)`;
    void $.pill.offsetWidth;
    $.pill.classList.remove('dragging');
    $.pill.style.transform = '';
    try { chrome.storage.local.set({uiDock: dock}); } catch (_) {}
    setTimeout(() => { dragMoved = false; }, 0);
  };
  $.main.addEventListener('pointerup', end);
  $.main.addEventListener('pointercancel', end);
}

// ------------------------------------------------------------------------------------------- boot / teardown
function teardown() {
  life.abort();
  cancelFade();
  try { rt.onMessage.removeListener(onMsg); } catch (_) {}
  if (host) host.remove();
  host = null;
  if (globalThis.__recallUI === api) delete globalThis.__recallUI;
}

// Isolated-world handle (the page cannot see it): lets a re-injected copy replace this one, and tests reach the
// closed shadow root through the extension's own world.
const api = globalThis.__recallUI = {alive, teardown, open: openBar, root: () => root, state: S};

try { chrome.storage.local.get('uiDock').then(r => { if (r && /^[tb][lr]$/.test(r.uiDock || '')) S.dock = r.uiDock; }).catch(() => {}); } catch (_) {}
if (PANEL) {
  const go = () => { mount(); openBar(); };
  if (document.body) go(); else on(document, 'DOMContentLoaded', go);
} else {
  // A task may be running in this tab (the agent navigated it): show its pill again.
  const boot = () => rt.sendMessage({type: 'ui_boot'}).then(r => { if (r && r.show) { showPill(); render(); } }).catch(() => {});
  if (document.readyState === 'loading') on(document, 'DOMContentLoaded', boot); else boot();
}
})();

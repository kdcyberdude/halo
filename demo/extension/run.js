// Task details page (run.html?id=<id>): everything the overlay leaves out. The outcome, timings, the comparison with
// the first time, the recorded request that was replayed, and every step with its raw output. It updates live while a
// task runs. Runs are stored by agent.js (run:<id>, newest 20 in `runs`).
'use strict';
const $ = s => document.querySelector(s);
const params = new URLSearchParams(location.search);
let current = params.get('id');

const fmtS = s => (s === 0 ? '0 ms' : s < .0005 ? '<1 ms' : s < 1 ? `${Math.round(s * 1000)} ms` : (s < 10 ? (Math.round(s * 10) / 10).toFixed(1) : String(Math.round(s))) + ' s');
const cleanErr = t => { t = String(t || ''); const k = Math.max(t.lastIndexOf('Error: '), t.lastIndexOf('Exception: '));
                        return (k >= 0 ? t.slice(t.indexOf(': ', k) + 2) : t).trim(); };
const fmtMs = ms => (ms == null ? '' : ms < 1000 ? `${ms} ms` : fmtS(ms / 1000));
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const short = (s, n) => { s = String(s == null ? '' : s).replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
const quoted = s => { const q = /"([^"]{1,80})"/.exec(String(s || '')); return q ? q[1] : String(s || ''); };
const host = u => { try { return new URL(u).host; } catch (_) { return ''; } };
const when = t => new Date(t).toLocaleString(undefined, {month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit'});
const ago = t => {
  const s = (Date.now() - t) / 1000;
  return s < 60 ? 'just now' : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : when(t);
};
function el(tag, cls, text, attrs) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  if (attrs) for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

const TITLE = {
  recall_lookup: () => 'Checked memory for a recorded request',
  recall_replay: () => 'Replayed a recorded request',
  browser_open: a => `Opened ${a.url}`,
  browser_click: a => (a.label ? `Clicked “${short(quoted(a.label), 60)}”` : 'Clicked'),
  browser_type: a => `Typed “${short(a.text, 60)}”${a.submit ? ' and pressed Enter' : ''}`,
  browser_select: a => `Chose “${short(a.value, 60)}”`,
  browser_snapshot: () => 'Read the page',
  python: () => 'Ran code',
};
function args(name, a) {
  switch (name) {
    case 'recall_lookup': return a.intent ? `intent: ${a.intent}` : '';
    case 'recall_replay': return `${a.card_id}  ${JSON.stringify(a.params || {})}`;
    case 'browser_click': case 'browser_type': case 'browser_select': return a.ref ? `element ${a.ref}` : '';
    case 'browser_open': case 'browser_snapshot': return '';
    default: return JSON.stringify(a).slice(0, 300);
  }
}

function prettyOutput(raw) {
  const s = String(raw || '');
  const idx = s.indexOf('response: ');
  if (idx < 0) return s;
  const head = s.slice(0, idx).trim();
  const tail = s.slice(idx + 10).trim();
  if (tail.startsWith('{') || tail.startsWith('[')) {
    try {
      const parsed = JSON.parse(tail);
      return (head ? head + '\n\n' : '') + JSON.stringify(parsed, null, 2);
    } catch (_) {}
  }
  return s;
}

function buildFetchSnippet(c, replayArgs) {
  const params = (replayArgs && replayArgs.params) || {};
  let path = c.url_pattern || '/';
  const qs = [];
  for (const p of (c.params || [])) {
    const val = params[p.name] != null ? String(params[p.name]) : `<${p.name}>`;
    if (p.source === 'path') path = path.replace(`{${p.name}}`, encodeURIComponent(val));
    else if (p.source === 'query') qs.push(`${encodeURIComponent(p.name)}=${encodeURIComponent(val)}`);
  }
  const url = `${c.origin || ''}${path}${qs.length ? (path.includes('?') ? '&' : '?') + qs.join('&') : ''}`;
  if ((c.method || 'GET').toUpperCase() === 'GET') {
    return `await fetch(${JSON.stringify(url)}, { credentials: 'include' }).then(r => r.json());`;
  }
  const bodyObj = {};
  for (const p of (c.params || [])) if (p.source === 'json' || p.source === 'form') bodyObj[p.name] = params[p.name] ?? `<${p.name}>`;
  return `await fetch(${JSON.stringify(url)}, {\n  method: ${JSON.stringify(c.method)},\n  credentials: 'include',\n  headers: { 'content-type': 'application/json' },\n  body: JSON.stringify(${JSON.stringify(bodyObj, null, 2)})\n}).then(r => r.json());`;
}

// Fold the event stream into what the page shows.
function digest(run) {
  const d = {steps: [], byId: new Map(), answer: null, errors: [], summary: null, recalled: null, blocked: false,
             running: run.running, ended: false};
  for (const ev of run.events || []) {
    switch (ev.kind) {
      case 'thinking': if (ev.text && ev.text.trim()) d.steps.push({type: 'thought', text: ev.text.trim()}); break;
      case 'tool_call': {
        if (ev.name === 'done') break;
        const s = {type: 'tool', name: ev.name, args: ev.args || {}, ms: null, out: null, err: false,
                   cls: ev.name.startsWith('recall') ? 'recall' : ev.name.startsWith('browser') ? 'browser' : 'other'};
        d.byId.set(ev.id, s); d.steps.push(s); break;
      }
      case 'tool_result': { const s = d.byId.get(ev.id); if (s) { s.ms = ev.ms; s.out = ev.text || ''; s.err = !!ev.error; } break; }
      case 'recalled': { const s = d.byId.get(ev.id); if (s) s.recalled = true; d.recalled = ev; break; }
      case 'blocked': { const s = d.byId.get(ev.id); if (s) s.blocked = true; d.blocked = true; break; }
      case 'confirm': d.steps.push({type: 'ask', id: ev.id, text: ev.text, ok: null}); break;
      case 'confirm_done': { const a = d.steps.find(x => x.type === 'ask' && x.id === ev.id); if (a) a.ok = ev.ok; break; }
      case 'answer': d.answer = ev.text; break;
      case 'error': d.errors.push(ev.text); d.steps.push({type: 'error', text: ev.text}); break;
      case 'summary': d.summary = ev; break;
      case 'end': d.ended = true; break;
    }
  }
  if (d.ended) d.running = false;
  d.status = d.running ? 'running' : d.blocked ? 'blocked' : d.errors.length ? 'error' : d.recalled ? 'recalled' : 'done';
  return d;
}
const STATUS = {running: 'Running', blocked: 'Declined', error: 'Failed', recalled: 'From memory', done: 'Done'};

// ------------------------------------------------------------------------------------------- render
function renderRun(run) {
  const d = digest(run), main = $('#main');
  const frag = document.createDocumentFragment();
  document.title = `${short(run.text, 50)} · Browser Recall`;

  const eye = el('div', 'eyebrow');
  const badge = el('span', 'badge ' + d.status);
  if (d.status === 'running') badge.append(el('i', 'spin'));
  badge.append(document.createTextNode(STATUS[d.status]));
  eye.append(badge, el('span', null, [host(run.url), when(run.t0)].filter(Boolean).join(' · ')));
  frag.append(eye);

  const outcome = d.running ? 'Working on it…'
    : d.status === 'error' ? (/^Stopped/.test(d.errors[0]) ? 'Stopped.' : `Failed: ${cleanErr(d.errors[0])}`)
    : d.answer || 'Done.';
  const detailed = d.answer && outcome === d.answer && (outcome.length > 150 || outcome.includes('\n'));
  frag.append(el('h1', null, detailed ? run.text : outcome));
  const ask = el('p', 'ask'); ask.append(document.createTextNode(run.voice ? 'You said ' : 'You asked '), el('q', null, run.text));
  if (detailed) {
    const reply = el('div', 'card response');
    for (const line of outcome.trim().split(/\n+/)) {
      const item = /^(\d+\.)\s+(.+)$/.exec(line.trim());
      const row = el('div', item ? 'answer-row' : 'answer-text');
      if (item) row.append(el('span', 'rank', item[1]));
      const text = el('span');
      // Keep untrusted model output inert. Only style emphasis and inline code.
      for (const part of (item ? item[2] : line).split(/(\*\*[^*]+\*\*|`[^`]+`)/g)) {
        if (/^\*\*[^*]+\*\*$/.test(part)) text.append(el('strong', null, part.slice(2, -2)));
        else if (/^`[^`]+`$/.test(part)) text.append(el('code', null, part.slice(1, -1)));
        else text.append(document.createTextNode(part));
      }
      row.append(text);
      reply.append(row);
    }
    frag.append(reply);
  } else frag.append(ask);

  const st = d.summary && d.summary.stats;
  if (st) {
    const stats = el('div', 'stats');
    const tile = (v, l) => { const t = el('div', 'stat'); t.append(el('b', null, v), el('span', null, l)); stats.append(t); };
    tile(fmtS(st.wall_s), 'total time');
    tile(String(st.tool_calls), plural(st.tool_calls, 'tool call').replace(/^\d+ /, ''));
    tile(String(st.browser_actions), st.browser_actions === 1 ? 'browser action' : 'browser actions');
    tile(String(st.replays), st.replays === 1 ? 'replay' : 'replays');
    if (st.model_s != null) tile(fmtS(st.model_s), 'model time');
    if (st.tokens) tile(st.tokens >= 1000 ? `${(st.tokens / 1000).toFixed(1)}k` : String(st.tokens), 'tokens');
    frag.append(stats);
  }

  const b = d.summary && d.summary.baseline;
  if (st && b) {
    frag.append(el('h2', null, b.source === 'browsing' ? 'Compared with doing it by hand' : 'Compared with the first time'));
    const card = el('div', 'card'), cmp = el('div', 'cmp');
    const row = (label, then, now, fmt) => {
      const max = Math.max(then, now) || 1;
      for (const [lbl, v, cls] of [[`${label}, then`, then, ''], [`${label}, now`, now, 'now']]) {
        const bar = el('div', 'bar ' + cls), i = el('i'); i.style.width = `${(v / max) * 100}%`; bar.append(i);
        cmp.append(el('span', 'lbl', lbl), bar, el('span', 'v', fmt(v)));
      }
    };
    row('Time', b.wall_s, st.wall_s, fmtS);
    if (b.source !== 'browsing' && b.tool_calls != null) row('Steps', b.tool_calls, st.tool_calls, String);
    card.append(cmp);
    const saved = b.wall_s - st.wall_s;
    const fewer = b.source !== 'browsing' && b.tool_calls != null ? b.tool_calls - st.tool_calls : 0;
    const time = saved ? `${fmtS(Math.abs(saved))} ${saved > 0 ? 'faster' : 'slower'}` : 'Same time';
    const steps = fewer ? ' · ' + plural(Math.abs(fewer), fewer > 0 ? 'fewer step' : 'more step') : '';
    card.append(el('div', saved > 0 ? 'win' : 'delta', time + steps +
                                 (d.summary.total_saved_s ? ` · ${fmtS(d.summary.total_saved_s)} saved in total` : '')));
    frag.append(card);
  }

  const c = d.recalled && d.recalled.card;
  if (c) {
    frag.append(el('h2', null, 'Replayed request'));
    const card = el('div', 'card'), head = el('div', 'req-head'), req = el('div', 'req');
    const mLower = String(c.method || 'GET').toLowerCase();
    req.append(el('span', `method m-${mLower}`, c.method));
    const urlSpan = el('span');
    for (const part of String(c.url_pattern || '').split(/(\{[^}]+\})/g)) {
      if (/^\{[^}]+\}$/.test(part)) urlSpan.append(el('span', 'param-seg', part));
      else urlSpan.append(document.createTextNode(part));
    }
    req.append(urlSpan);
    const replayStep = d.steps.find(x => x.type === 'tool' && x.recalled);
    const copyBtn = el('button', 'copy-btn', 'Copy fetch()', {type: 'button'});
    copyBtn.onclick = async () => {
      try {
        await navigator.clipboard.writeText(buildFetchSnippet(c, replayStep && replayStep.args));
        copyBtn.textContent = '✓ Copied'; copyBtn.classList.add('copied');
        setTimeout(() => { copyBtn.textContent = 'Copy fetch()'; copyBtn.classList.remove('copied'); }, 1600);
      } catch (_) {}
    };
    head.append(req, copyBtn);
    card.append(head);
    if (c.params && c.params.length) {
      const chips = el('div', 'chips');
      for (const p of c.params) { const ch = el('span', 'chip', p.name); ch.append(el('em', null, ` · ${p.source}`)); chips.append(ch); }
      card.append(chips);
    }
    const kv = el('dl', 'kv');
    const add = (k, v) => { if (v) kv.append(el('dt', null, k), el('dd', null, v)); };
    const src = d.recalled.baseline && d.recalled.baseline.source === 'browsing' ? 'what you did by hand while browsing' : 'the first time this task ran';
    add('Recorded from', src);
    add('Site', c.origin);
    add('Body', c.body_type);
    add('CSRF token', c.csrf ? 'read fresh from the page' : 'none needed');
    add('Success check', c.success ? JSON.stringify(c.success) : '');
    add('Card', c.id);
    card.append(kv);
    frag.append(card);
  }

  frag.append(el('h2', null, d.running ? 'Steps so far' : 'Steps'));
  const ol = el('ol', 'steps');
  let n = 0;
  for (const s of d.steps) {
    if (s.type === 'thought') { ol.append(el('li', 'note', s.text)); continue; }
    if (s.type === 'ask') {
      const v = s.ok == null ? 'waiting for you' : s.ok ? 'you allowed it' : 'you denied it';
      ol.append(el('li', 'note ask-row', `Asked before: ${s.text.replace(/\s*\(looks like.*$/, '')} (${v})`)); continue;
    }
    if (s.type === 'error') { ol.append(el('li', 'note errrow', s.text)); continue; }
    n++;
    const li = el('li', `step ${s.cls}${s.recalled ? ' recalled' : ''}${s.err ? ' err' : ''}${s.blocked ? ' blocked' : ''}`);
    const body = el('div');
    const title = el('div', 'title', (TITLE[s.name] || (() => s.name))(s.args));
    if (s.recalled) title.append(el('span', 'tag', 'from memory'));
    if (s.blocked) title.append(el('span', 'tag', 'declined'));
    body.append(title);
    const a = args(s.name, s.args);
    if (a) body.append(el('div', 'args', a));
    li.append(el('span', 'num', String(n)), body, el('span', 'ms', s.ms == null ? (d.running ? '…' : '') : fmtMs(s.ms)));
    if (s.out) {
      const det = el('details'), sum = el('summary', null, s.err ? 'Error output' : 'Output');
      det.append(sum, el('pre', null, prettyOutput(s.out)));
      li.append(det);
    }
    ol.append(li);
  }
  if (!n && !d.steps.length) ol.append(el('li', 'note', d.running ? 'Starting…' : 'No steps.'));
  frag.append(ol);

  if (d.summary && d.summary.cards_added) {
    frag.append(el('p', 'ask', `Learned ${plural(d.summary.cards_added, 'request')} from this task: next time it can be replayed.`));
  }
  // keep open outputs open across live redraws
  const open = [...main.querySelectorAll('details')].map(x => x.open);
  main.replaceChildren(frag);
  main.querySelectorAll('details').forEach((x, i) => { if (open[i]) x.open = true; });
}

async function renderHistory() {
  const ids = (await chrome.storage.local.get('runs')).runs || [];
  const docs = await chrome.storage.local.get(ids.map(i => 'run:' + i));
  const nav = $('#history');
  nav.replaceChildren(...ids.map(id => docs['run:' + id]).filter(Boolean).map(r => {
    const d = digest(r), a = el('a', null, null, {href: `run.html?id=${encodeURIComponent(r.id)}`});
    if (r.id === current) a.setAttribute('aria-current', 'page');
    const wall = d.summary && d.summary.stats ? ` · ${fmtS(d.summary.stats.wall_s)}` : '';
    a.append(el('span', 'dot ' + d.status), el('span', 't', r.text), el('span', 's', `${ago(r.t0)}${wall}`));
    a.onclick = e => { e.preventDefault(); current = r.id; history.replaceState(null, '', a.href); load(); };
    return a;
  }));
  return ids;
}

async function load() {
  const ids = await renderHistory();
  if (!current) current = ids[0];
  const run = current && (await chrome.storage.local.get('run:' + current))['run:' + current];
  if (!run) {
    const e = el('div', 'empty');
    e.append(document.createTextNode('No tasks yet. Press '), el('kbd', null, '⌥ Space'), document.createTextNode(' on any page.'));
    $('#main').replaceChildren(e);
    return;
  }
  renderRun(run);
}

chrome.storage.onChanged.addListener((ch, area) => {
  if (area !== 'local') return;
  if (current && ch['run:' + current]) renderRun(ch['run:' + current].newValue);
  if (ch.runs || Object.keys(ch).some(k => k.startsWith('run:'))) renderHistory();
});
load();

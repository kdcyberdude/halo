// Isolated-world relay: forwards hooked fetch/XHR entries, form submissions and the page HTML (used to find where a
// CSRF token comes from) to the side panel and the background recorder. For a hooked request that carries a CSRF
// token it also notes where the page keeps that token (csrf_src), so the stored, redacted entry can still be replayed
// with a fresh token.
(() => {
  const send = m => { try { chrome.runtime.sendMessage(m).catch(() => {}); } catch (_) {} };
  const CSRF_RE = /csrf|xsrf|authenticity|form_key|^_token$/i;
  const srcOf = (field, value) => {
    if (!value) return null;
    const hits = [];
    for (const el of document.querySelectorAll('meta[name], input[name]')) {
      if ((el.tagName === 'META' ? el.content : el.value) !== value) continue;
      const name = el.getAttribute('name'), tag = el.tagName.toLowerCase();
      hits.push([name === field ? 0 : tag === 'meta' ? 1 : 2, `${tag}[name="${name}"]`]);
    }
    if (hits.length) return hits.sort((a, b) => a[0] - b[0])[0][1];
    for (const c of document.cookie.split('; ')) {
      const i = c.indexOf('=');
      try { if (i > 0 && decodeURIComponent(c.slice(i + 1)) === value) return 'cookie:' + c.slice(0, i); } catch (_) {}
    }
    return null;
  };
  const csrfSources = e => {
    const out = {};
    for (const [k, v] of Object.entries(e.headers || {})) if (CSRF_RE.test(k)) { const s = srcOf(k, v); if (s) out[k] = s; }
    let body = null;
    try {
      if (/json/.test((e.headers || {})['content-type'] || '')) body = JSON.parse(e.body || 'null');
      else if (e.body) body = Object.fromEntries(new URLSearchParams(e.body));
    } catch (_) {}
    if (body && typeof body === 'object' && !Array.isArray(body)) {
      for (const [k, v] of Object.entries(body)) if (CSRF_RE.test(k) && typeof v === 'string') { const s = srcOf(k, v); if (s) out[k] = s; }
    }
    return out;
  };
  window.addEventListener('message', e => {
    if (e.source !== window || !e.data || e.data.__recall !== 'net') return;
    const entry = e.data.entry;
    try { entry.csrf_src = csrfSources(entry); } catch (_) {}
    send({type: 'net', entry});
  });
  document.addEventListener('submit', e => {
    try {
      const f = e.target, fd = new FormData(f, e.submitter || undefined), p = new URLSearchParams();
      for (const [k, v] of fd.entries()) if (typeof v === 'string') p.append(k, v);
      send({type: 'form', method: (f.method || 'GET').toUpperCase(), action: f.action || location.href, body: p.toString()});
    } catch (_) {}
  }, true);
  const page = () => send({type: 'page', url: location.href, html: document.documentElement.outerHTML.slice(0, 300000)});
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', page); else page();
})();

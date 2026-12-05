// MAIN-world hook: copies fetch/XHR request and response bodies to the content script (webRequest cannot see bodies
// of responses, and MV3 webRequest is observe-only). Pages see no behaviour change.
(() => {
  if (window.__recallHooked) return;
  window.__recallHooked = true;
  const post = e => { try { window.postMessage({__recall: 'net', entry: e}, '*'); } catch (_) {} };
  const abs = u => { try { return new URL(u, location.href).href; } catch (_) { return String(u); } };
  const bodyText = b => {
    if (b == null) return ['', ''];
    if (typeof b === 'string') return [b, ''];
    if (b instanceof URLSearchParams) return [b.toString(), 'application/x-www-form-urlencoded'];
    if (b instanceof FormData) {
      const p = new URLSearchParams();
      for (const [k, v] of b.entries()) if (typeof v === 'string') p.append(k, v);
      return [p.toString(), 'application/x-www-form-urlencoded'];
    }
    return ['', ''];
  };
  const lower = h => { const o = {}; try { new Headers(h || {}).forEach((v, k) => { o[k.toLowerCase()] = v; }); } catch (_) {} return o; };

  const of = window.fetch;
  window.fetch = async function (input, init) {
    let meta = null;
    try {
      const isReq = input instanceof Request;
      const method = ((init && init.method) || (isReq ? input.method : 'GET')).toUpperCase();
      const headers = lower((init && init.headers) || (isReq ? input.headers : undefined));
      let [body, ctype] = bodyText(init && init.body);
      if (!body && isReq && method !== 'GET' && method !== 'HEAD') { try { body = await input.clone().text(); } catch (_) {} }
      if (ctype && !headers['content-type']) headers['content-type'] = ctype;
      meta = {kind: 'fetch', method, url: abs(isReq ? input.url : input), headers, body, referer: location.href, t: Date.now() / 1000};
    } catch (_) {}
    const res = await of.apply(this, arguments);
    if (meta) {
      try {
        res.clone().text().then(t => post({...meta, status: res.status, location: '',
          resp_type: res.headers.get('content-type') || '', resp: t.slice(0, 2000)})).catch(() => {});
      } catch (_) {}
    }
    return res;
  };

  const X = XMLHttpRequest.prototype, oOpen = X.open, oSet = X.setRequestHeader, oSend = X.send;
  X.open = function (method, url) { this.__r = {method: String(method).toUpperCase(), url: abs(url), headers: {}}; return oOpen.apply(this, arguments); };
  X.setRequestHeader = function (k, v) { if (this.__r) this.__r.headers[String(k).toLowerCase()] = v; return oSet.apply(this, arguments); };
  X.send = function (b) {
    const r = this.__r;
    if (r) {
      const [body, ctype] = bodyText(b);
      if (ctype && !r.headers['content-type']) r.headers['content-type'] = ctype;
      this.addEventListener('loadend', () => {
        let resp = '';
        try { resp = (this.responseType === '' || this.responseType === 'text') ? String(this.responseText || '').slice(0, 2000) : ''; } catch (_) {}
        post({kind: 'xhr', method: r.method, url: r.url, headers: r.headers, body, status: this.status, location: '',
              resp_type: this.getResponseHeader('content-type') || '', resp, referer: location.href, t: Date.now() / 1000});
      });
    }
    return oSend.apply(this, arguments);
  };
})();

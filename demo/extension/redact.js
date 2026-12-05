// What the passive recorder may keep. Loaded by background.js (importScripts) and panel.html.
// Rules: no cookies, auth headers, passwords or tokens are ever stored.
//  - Headers: only content-type, accept and x-requested-with are kept; a CSRF header keeps its name, its value
//    becomes CSRF_MARK (where the page keeps the token is noted separately, so a replay reads a fresh one).
//  - Requests to login / auth / password / token pages, and any request whose body has a password field, are dropped.
//  - Query and body values whose name or shape looks secret become REDACTED.
//  - A JSON response is cut down to what a card's success check uses: its first keys and its boolean values.
//  - Referer and redirect targets keep their path only.
//  - Last check: if anything token-shaped is still in the entry, the whole entry is dropped.
'use strict';

const RecallRedact = (() => {
  const REDACTED = '[redacted]', CSRF_MARK = '[csrf]';
  const CSRF_RE = /csrf|xsrf|authenticity|form_key|^_token$/i;
  const SECRET_KEY = new RegExp([
    'passw', 'passcode', 'passphrase', '^pass$', '^pwd$', 'secret', 'token', 'api[-_]?key', 'apikey', '^auth(?!or)',
    'authoriz', 'bearer', 'session', '^sid$', 'cookie', 'credential', '^otp$', 'one[-_]?time', 'mfa', '2fa', 'totp',
    '^ssn$', 'social[-_]?security', 'cvv', 'cvc', 'card[-_]?(number|num|no)$', '^pan$', 'iban', 'account[-_]?(number|num|no)$',
    'routing', '^pin$', 'signature', '^sig$', 'private[-_]?key', 'jwt', 'refresh', 'nonce', 'verifier', 'saml',
  ].join('|'), 'i');
  const PASSWORD_KEY = /passw|passcode|passphrase|^pwd$|^pass$/i;
  const SECRET_VAL = [
    /eyJ[\w-]{8,}\.[\w-]{8,}/,                       // JWT
    /^(bearer|basic|token|digest)\s+\S{8,}/i,        // Authorization-style values
    /\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}/,      // GitHub tokens
    /github_pat_\w{20,}/,
    /\bsk-[A-Za-z0-9_-]{16,}/,                       // OpenAI-style keys
    /\bxox[abprs]-[\w-]{10,}/,                       // Slack
    /\bAKIA[0-9A-Z]{16}\b/,                          // AWS
    /\bhf_[A-Za-z0-9]{20,}/,                         // Hugging Face
    /\bAIza[\w-]{30,}/,                              // Google API keys
    /\bya29\.[\w-]{20,}/,                            // Google OAuth access tokens
  ];
  // A long opaque value with upper, lower and digits (git SHAs and UUIDs are lowercase and stay readable).
  const looksRandom = v => v.length >= 24 && /^[A-Za-z0-9_\-+/=.~%]+$/.test(v) && /[a-z]/.test(v) && /[A-Z]/.test(v) && /\d/.test(v);
  const secretValue = v => typeof v === 'string' && (looksRandom(v) || SECRET_VAL.some(r => r.test(v)));

  const AUTH_PATH = /(^|[\/._-])(log-?in|log-?out|sign-?in|sign_in|sign-?out|sign-?up|register|oauth2?|auth|authorize|authenticate|sessions?|sso|saml|password|passwords|passwd|2fa|mfa|otp|totp|webauthn|passkeys?|reauth|sudo|verify|verification|tokens?|credentials|api[-_]?keys?|security)([\/._-]|$)/i;
  const AUTH_HOST = /^(login|auth|accounts|account|id|sso|signin|secure)\./i;
  const isAuthUrl = u => {
    try { const x = new URL(u); return AUTH_HOST.test(x.hostname) || AUTH_PATH.test(x.pathname); } catch (_) { return false; }
  };
  // Analytics, telemetry and static assets: never useful as cards.
  const NOISE = /(^|\/)(collect|analytics|telemetry|beacon|track|tracking|metrics|log|logs|logging|events?|rum|pixel|stats|ping|heartbeat|sentry|_private\/browser\/stats)(\/|$|\?)|\.(js|mjs|css|map|png|jpe?g|gif|webp|svg|ico|woff2?|ttf|mp4|webm|mp3)(\?|$)/i;
  const isNoise = u => { try { return NOISE.test(new URL(u).pathname); } catch (_) { return true; } };

  const pathOnly = u => { if (!u) return ''; try { return new URL(u, 'http://x').pathname; } catch (_) { return ''; } };

  function deep(v, key, csrf, depth = 0) {
    if (key && CSRF_RE.test(key)) return typeof v === 'string' ? CSRF_MARK : v;
    if (key && SECRET_KEY.test(key)) return REDACTED;
    if (typeof v === 'string') return secretValue(v) ? REDACTED : v;
    if (depth > 12 || v === null || typeof v !== 'object') return v;
    if (Array.isArray(v)) return v.map(x => deep(x, '', csrf, depth + 1));
    const o = {};
    for (const [k, x] of Object.entries(v)) o[k] = deep(x, k, csrf, depth + 1);
    return o;
  }

  const hasPasswordKey = (v, depth = 0) => v && typeof v === 'object' && depth < 12 &&
    Object.entries(v).some(([k, x]) => PASSWORD_KEY.test(k) || hasPasswordKey(x, depth + 1));

  function redactUrl(u) {
    const x = new URL(u);
    x.pathname = x.pathname.split('/').map(s => (secretValue(decodeURIComponent(s)) ? REDACTED : s)).join('/');
    const q = new URLSearchParams();
    for (const [k, v] of new URLSearchParams(x.search)) q.append(k, CSRF_RE.test(k) ? CSRF_MARK : SECRET_KEY.test(k) || secretValue(v) ? REDACTED : v);
    x.search = q.toString();
    x.hash = '';
    return x.href;
  }

  // The response as the card builder needs it: first 8 keys of a JSON object (values null) plus its booleans.
  function slimResp(text, ctype) {
    if (!/json/.test(ctype || '')) return '';
    let j;
    try { j = JSON.parse(text); } catch (_) { return ''; }
    if (!j || typeof j !== 'object' || Array.isArray(j)) return '';
    const o = {};
    Object.keys(j).slice(0, 8).forEach(k => { o[k] = null; });
    for (const [k, v] of Object.entries(j)) if (typeof v === 'boolean' && !SECRET_KEY.test(k)) o[k] = v;
    return JSON.stringify(o);
  }

  const MAX_BODY = 16000;

  // entry (from the hooks or webRequest) -> what may be stored, or null to drop it.
  function entry(e) {
    if (!e || !/^https?:/.test(e.url || '')) return null;
    if (isAuthUrl(e.url) || (e.referer && isAuthUrl(e.referer)) || isNoise(e.url)) return null;
    const hin = {};
    for (const [k, v] of Object.entries(e.headers || {})) hin[k.toLowerCase()] = String(v);
    const ctype = hin['content-type'] || '';
    const headers = {}, csrf_src = {};
    for (const k of ['content-type', 'accept', 'x-requested-with']) if (hin[k]) headers[k] = hin[k].slice(0, 120);
    for (const k of Object.keys(hin)) {
      if (CSRF_RE.test(k)) {
        headers[k] = CSRF_MARK;
        if (e.csrf_src && e.csrf_src[k]) csrf_src[k] = e.csrf_src[k];
      }
    }
    let body = e.body || '';
    if (body.length > MAX_BODY) return null;
    if (body) {
      if (/json/.test(ctype)) {
        let j;
        try { j = JSON.parse(body); } catch (_) { return null; }
        if (hasPasswordKey(j)) return null;
        body = JSON.stringify(deep(j, '', true));
      } else if (/multipart/.test(ctype)) {
        return null;  // file uploads and the like: not replayed
      } else {
        const p = new URLSearchParams(body), out = new URLSearchParams();
        for (const [k, v] of p) {
          if (PASSWORD_KEY.test(k)) return null;
          out.append(k, deep(v, k, true));
        }
        body = out.toString();
      }
      if (e.csrf_src) for (const [k, s] of Object.entries(e.csrf_src)) if (CSRF_RE.test(k) && !headers[k]) csrf_src[k] = s;
    }
    const out = {
      site: new URL(e.url).host, method: (e.method || 'GET').toUpperCase(), url: redactUrl(e.url), kind: e.kind,
      headers, body, status: e.status || 0, location: pathOnly(e.location), resp_type: (e.resp_type || '').slice(0, 100),
      resp: slimResp(e.resp, e.resp_type), referer: pathOnly(e.referer), t: e.t || Date.now() / 1000,
    };
    if (Object.keys(csrf_src).length) out.csrf_src = csrf_src;
    if (e.user_s != null) out.user_s = e.user_s;
    const s = JSON.stringify(out);
    if (SECRET_VAL.some(r => r.test(s))) return null;
    return out;
  }

  return {entry, redactUrl, isAuthUrl, isNoise, secretValue, REDACTED, CSRF_MARK, CSRF_RE, SECRET_KEY};
})();
if (typeof globalThis !== 'undefined') globalThis.RecallRedact = RecallRedact;

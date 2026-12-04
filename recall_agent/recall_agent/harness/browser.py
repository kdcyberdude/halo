"""Async Playwright wrapper with a compact, ref-based page snapshot."""
from __future__ import annotations

import asyncio
from urllib.parse import urljoin

from playwright.async_api import Browser, BrowserContext, Page, async_playwright

MAX_ELEMENTS = 80
MAX_TEXT = 2500  # chars of main text; whole snapshot stays around 1.5k tokens
MAX_HEADER = 200  # chars of page header/nav text (e.g. "Signed in as <user>")

# Tags every visible interactive element with data-ref="eN" (kept stable within one document)
# and returns [{ref, desc}] plus trimmed main text and header text. Non-link elements also show their DOM id and
# data-* values (e.g. `#sub-3` on a forum's Subscribe button), and submit buttons the form they post to.
_SNAPSHOT_JS = r"""
([maxEl, maxText, maxHeader]) => {
  const sel = 'a[href],button,input:not([type=hidden]),select,textarea,[role=button],[role=link],[onclick],summary';
  window.__refN = window.__refN || 0;
  const vis = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const clip = (s, n) => { s = (s || '').replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
  const label = el => {
    if (el.id) { const l = document.querySelector(`label[for="${CSS.escape(el.id)}"]`); if (l) return l.innerText; }
    const p = el.closest('label'); return p ? p.innerText : '';
  };
  const out = [];
  for (const el of document.querySelectorAll(sel)) {
    if (out.length >= maxEl) break;
    if (el.disabled || !vis(el)) continue;
    if (!el.dataset.ref) el.dataset.ref = 'e' + (++window.__refN);
    const tag = el.tagName.toLowerCase(); let d;
    if (tag === 'a') d = `link "${clip(el.innerText || el.title || el.getAttribute('aria-label'), 60)}" -> ${el.getAttribute('href')}`;
    else if (tag === 'select') {
      const opts = [...el.options].slice(0, 12).map(o => (o.selected ? '*' : '') + clip(o.textContent, 25) + (o.value !== o.textContent.trim() ? `=${clip(o.value, 20)}` : ''));
      d = `select ${el.name || ''} "${clip(label(el) || el.getAttribute('aria-label'), 40)}" [${opts.join(' | ')}${el.options.length > 12 ? ' | …' : ''}]`;
    } else if (tag === 'input' || tag === 'textarea') {
      const t = tag === 'textarea' ? 'textarea' : (el.type || 'text');
      if (t === 'submit' || t === 'button') d = `button "${clip(el.value, 40)}"`;
      else {
        const lab = clip(label(el) || el.getAttribute('aria-label') || el.placeholder, 40);
        const val = (t === 'checkbox' || t === 'radio') ? (el.checked ? ' checked' : ' unchecked') + ` value=${clip(el.value, 20)}` : (el.value ? ` value="${clip(el.value, 40)}"` : '');
        d = `${t} ${el.name || ''} "${lab}"${val}`;
      }
    } else d = `button "${clip(el.innerText || el.value || el.getAttribute('aria-label') || el.title, 50)}"`;
    if (tag !== 'a') {
      const x = [];
      if (el.id) x.push('#' + clip(el.id, 30));
      for (const [k, v] of Object.entries(el.dataset)) if (k !== 'ref' && v && x.length < 3) x.push(`data-${k}=${clip(v, 24)}`);
      if (el.form && el.type === 'submit' && (el.form.getAttribute('method') || '').toLowerCase() === 'post') {
        try { x.push('form=POST ' + new URL(el.form.getAttribute('action') || location.href, location.href).pathname); } catch (e) {}
      }
      if (x.length) d += ' ' + x.join(' ');
    }
    out.push(`[${el.dataset.ref}] ${d}`);
  }
  const main = document.querySelector('main') || document.body;
  let hdr = main === document.body ? [] : [...document.querySelectorAll('header, nav, [role=banner]')].filter(h => !main.contains(h));
  hdr = hdr.filter(h => !hdr.some(o => o !== h && o.contains(h)));
  const header = clip(hdr.map(h => h.innerText).join(' '), maxHeader);
  return {title: document.title, url: location.href, header, elements: out, text: clip(main ? main.innerText : '', maxText)};
}
"""


def render_snapshot(s: dict) -> str:
    header = f"header: {s['header']}\n" if s.get("header") else ""  # absent in older snapshot producers
    return f"title: {s['title']}\nurl: {s['url']}\n{header}elements:\n" + "\n".join(s["elements"]) + f"\ntext:\n{s['text']}"


class BrowserSession:
    """One browser context + page (one per episode)."""

    def __init__(self, context: BrowserContext, page: Page):
        self.context, self.page = context, page
        self._inflight: set = set()
        context.on("request", lambda r: self._inflight.add(r))
        context.on("requestfinished", lambda r: self._inflight.discard(r))
        context.on("requestfailed", lambda r: self._inflight.discard(r))

    async def _settle(self, timeout: float = 5.0):
        """Wait for the page to load and for in-flight requests (e.g. fetches fired by a click) to finish."""
        try:
            await self.page.wait_for_load_state("load", timeout=timeout * 1000)
        except Exception:
            pass
        await asyncio.sleep(0.05)
        t_end = asyncio.get_running_loop().time() + timeout
        while self._inflight and asyncio.get_running_loop().time() < t_end:
            await asyncio.sleep(0.05)

    async def snapshot(self) -> str:
        await self._settle()
        for _ in range(3):  # retry if a navigation destroys the execution context mid-evaluate
            try:
                return render_snapshot(await self.page.evaluate(_SNAPSHOT_JS, [MAX_ELEMENTS, MAX_TEXT, MAX_HEADER]))
            except Exception:
                await self.page.wait_for_timeout(300)
        return f"title: ?\nurl: {self.page.url}\n(snapshot failed)"

    def _loc(self, ref: str):
        return self.page.locator(f'[data-ref="{ref}"]').first

    async def open(self, url: str) -> str:
        await self.page.goto(urljoin(self.page.url, url) if self.page.url.startswith("http") else url)
        return await self.snapshot()

    async def click(self, ref: str) -> str:
        await self._loc(ref).click(timeout=5000)
        return await self.snapshot()

    async def type(self, ref: str, text: str, submit: bool = False) -> str:
        loc = self._loc(ref)
        await loc.fill(text, timeout=5000)
        if submit:
            await loc.press("Enter")
        return await self.snapshot()

    async def select(self, ref: str, value: str) -> str:
        loc = self._loc(ref)
        try:
            await loc.select_option(value=value, timeout=3000)
        except Exception:
            await loc.select_option(label=value, timeout=3000)
        return await self.snapshot()

    async def close(self):
        await self.context.close()


class BrowserPool:
    """Owns the Playwright driver and one Chromium; hands out isolated sessions."""

    def __init__(self, headless: bool = True):
        self.headless = headless
        self._pw = None
        self.browser: Browser | None = None

    async def start(self):
        self._pw = await async_playwright().start()
        self.browser = await self._pw.chromium.launch(headless=self.headless)
        return self

    async def new_session(self, cookies: list[dict] | None = None) -> BrowserSession:
        ctx = await self.browser.new_context(viewport={"width": 1280, "height": 900})
        if cookies:
            await ctx.add_cookies(cookies)
        return BrowserSession(ctx, await ctx.new_page())

    async def stop(self):
        if self.browser:
            await self.browser.close()
        if self._pw:
            await self._pw.stop()

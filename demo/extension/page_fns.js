// Functions injected into the user's tab with chrome.scripting.executeScript. They must be self-contained.
// The snapshot, CSRF token read, replay fetch and response render are the harness's own (recall_js.js, generated).

function clickFn(ref) {
  const el = document.querySelector(`[data-ref="${ref}"]`);
  if (!el) return `error: no element with ref ${ref} (take a new snapshot)`;
  el.scrollIntoView({block: 'center'});
  setTimeout(() => el.click(), 0);  // return before a navigation tears down this document
  return 'ok';
}

function typeFn(ref, text, submit) {
  const el = document.querySelector(`[data-ref="${ref}"]`);
  if (!el) return `error: no element with ref ${ref} (take a new snapshot)`;
  el.focus();
  const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, 'value');
  if (el.isContentEditable) el.textContent = text; else if (setter) setter.set.call(el, text); else el.value = text;
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  if (submit) {
    setTimeout(() => {
      const opts = {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true};
      const go = el.dispatchEvent(new KeyboardEvent('keydown', opts));
      el.dispatchEvent(new KeyboardEvent('keyup', opts));
      if (go && el.form && el.tagName !== 'TEXTAREA') el.form.requestSubmit();
    }, 0);
  }
  return 'ok';
}

function selectFn(ref, value) {
  const el = document.querySelector(`[data-ref="${ref}"]`);
  if (!el) return `error: no element with ref ${ref} (take a new snapshot)`;
  const opts = [...(el.options || [])];
  const o = opts.find(o => o.value === value) || opts.find(o => o.textContent.trim() === value)
    || opts.find(o => o.textContent.trim().toLowerCase() === String(value).toLowerCase());
  if (!o) return `error: no option ${JSON.stringify(value)}; options: ${opts.map(o => o.textContent.trim()).join(' | ')}`;
  el.value = o.value;
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  return 'ok';
}

// What a click (or, with enterSubmit, an Enter in this field) would do, for the confirm-before-irreversible gate: the
// element's own text, labels and link target, plus the form it submits (method, action, and for Enter the form's
// first submit button). Read live, so a ref from an older or diffed snapshot is still described.
function describeFn(ref, enterSubmit) {
  const el = document.querySelector(`[data-ref="${ref}"]`);
  if (!el) return '';
  const bits = [el.innerText, el.value, el.getAttribute('aria-label'), el.title, el.getAttribute('href'), el.name, el.id,
                el.getAttribute('formaction'), el.dataset && JSON.stringify(el.dataset)];
  const f = el.form;
  const submits = el.tagName === 'BUTTON' ? (el.type || 'submit') === 'submit' : el.type === 'submit';
  if (f && (submits || enterSubmit)) {
    bits.push('form', f.getAttribute('method') || 'get', f.getAttribute('action') || location.pathname, f.id, f.getAttribute('aria-label'));
    const first = f.querySelector('button:not([type=button]):not([type=reset]), input[type=submit]');
    if (enterSubmit && first) bits.push(first.innerText || first.value || first.getAttribute('aria-label'));
  }
  return bits.filter(Boolean).map(s => String(s).replace(/\s+/g, ' ').trim().slice(0, 200)).join(' | ');
}

function htmlFn() { return {url: location.href, html: document.documentElement.outerHTML.slice(0, 300000)}; }

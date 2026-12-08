"""The helper file every expert trace writes first (as r.py in the episode's work directory) and imports in each
later script. It is the same text in every trace apart from the BASE lines, so the model learns it once. `view` is the
one way a trace looks at a page: the text the model reads is the text its scripts parse. view(path, tag="body") also
shows the page header (site navigation); page scripts' api('/url', {...}) calls are listed as "JS api /url {...}"
lines. Changes: replay(card, **params) for a recorded request, post(path, **fields) for a form, api(path, **body) for
a JSON endpoint; each returns the first line of the result (status ...). DO NOT EDIT without regenerating every trace."""

HELPER = r'''import html, json, re, subprocess
@BASES@

def recall(*args):
    return subprocess.run(["recall", *args], capture_output=True, text=True).stdout

def view(path, base=BASE, tag="main"):
    """A page as text: one line per row or block, cells joined by ' | ', links as 'text [href]', fields as {name=value}."""
    p = recall("fetch", base + path)
    p = p.split("<" + tag, 1)[-1].partition(">")[2].split("</" + tag + ">")[0]
    js = re.findall(r"\bapi\('([^']+)',?\s*(\{[^}]*\})?", p)
    p = re.sub(r'(?s)<(script|style).*?</\1>|<input[^>]*name="csrf[^>]*>', "", p)
    p = re.sub(r"<option[^>]*>([^<]*)", r"\1 /", p)
    p = re.sub(r'<form[^>]*action="([^"]*)"[^>]*>', r"\nFORM \1 ", p)
    p = re.sub(r'<(?:input|select|textarea)[^>]*name="([^"]*)"(?:[^>]*value="([^"]*)")?[^>]*>', r" {\1=\2} ", p)
    p = re.sub(r'(?s)<a [^>]*href="([^"]*)"[^>]*>(.*?)</a>', r"\2 [\1] ", p)
    p = re.sub(r"(?s)</t[dh]>\s*<t[dh][^>]*>", " | ", p)
    p = re.sub(r"<(tr|li|p|h\d|div|table|ul|ol|nav|br|label)\b", r"\n<\1", p)
    lines = [" ".join(html.unescape(re.sub(r"<[^>]*>", " ", x)).split()) for x in p.split("\n")]
    return "\n".join([x for x in lines if x] + ["JS api %s %s" % x for x in js])

def pages(path, base=BASE):
    """All pages of a list as one text: follows the Next link."""
    out = []
    while path:
        v = view(path, base)
        out.append(v)
        m = re.search(r"Next \[([^\]]+)\]", v)
        path = m.group(1) if m else None
    return "\n".join(out)

def rows(text, n):
    """The lines of a view that have n cells, as lists."""
    return [c for c in (x.split(" | ") for x in text.splitlines()) if len(c) == n]

def replay(card, **params):
    return recall("replay", card, json.dumps(params)).splitlines()[0]

'''

LEGACY_WRITES = r'''
from urllib.parse import urlencode

def post(path, base=BASE, **fields):
    return recall("fetch", base + path, "-X", "POST", "-d", urlencode(fields)).splitlines()[0]

def api(path, base=BASE, **body):
    return recall("fetch", base + path, "-X", "POST", "-d", json.dumps(body)).splitlines()[0]
'''


def helper_text(sites: dict[str, str], main: str, *, browser_first: bool = False) -> str:
    """sites: {name: base url}; main: the task's own site (BASE). Other sites get NAME = "url" lines (e.g. NETWORK)."""
    lines = [f'BASE = "{sites[main]}"'] + [f'{k.upper()} = "{v}"' for k, v in sites.items() if k != main]
    return (HELPER + ("" if browser_first else LEGACY_WRITES)).replace("@BASES@", "\n".join(lines))

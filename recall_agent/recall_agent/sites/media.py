"""Deterministic pictures for the hard set (version 4): product photos, nutrition panels, feeder photos, a trail-cam
clip, business cards, scanned invoices, a whiteboard and a report chart. Each is drawn with Pillow from a spec (a dict
of plain values stored in the site's hard_media table) and depends only on that spec, so a seed always serves the same
bytes. Specs never leave the server: the pages show the picture, and no page or API returns the values drawn in it.

Values are drawn large and apart (no occlusion, no touching objects, no near-threshold bars), so a careful person can
read every one exactly. Fonts: DejaVu, shipped with matplotlib (a declared dependency)."""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFilter, ImageFont


@lru_cache(maxsize=None)
def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / f"{name}{'-Bold' if bold else ''}.ttf"
    return ImageFont.truetype(str(path), size)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    return buf.getvalue()


def _rng(spec: dict) -> Random:
    return Random(repr(sorted((k, repr(v)) for k, v in spec.items())))


def _rotate(img: Image.Image, deg: float, fill) -> Image.Image:
    return img.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=fill)


def _speckle(img: Image.Image, r: Random, n: int, color=(120, 120, 120)) -> None:
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x, y = r.randrange(img.width), r.randrange(img.height)
        d.point((x, y), fill=color)


# ------------------------------------------------------------------------------------------------ motifs (tote prints)
MOTIFS = ("cassette tape", "bicycle", "anchor", "cactus", "sun", "umbrella", "fish", "house")


def _motif(d: ImageDraw.ImageDraw, motif: str, cx: float, cy: float, s: float, ink) -> None:
    w = max(4, int(s * 0.07))
    if motif == "cassette tape":
        d.rounded_rectangle((cx - 1.0 * s, cy - 0.62 * s, cx + 1.0 * s, cy + 0.62 * s), radius=int(0.1 * s), outline=ink, width=w)
        d.rectangle((cx - 0.8 * s, cy - 0.45 * s, cx + 0.8 * s, cy + 0.2 * s), outline=ink, width=w)
        for dx in (-0.42, 0.42):
            d.ellipse((cx + dx * s - 0.17 * s, cy - 0.29 * s, cx + dx * s + 0.17 * s, cy + 0.05 * s), outline=ink, width=w)
            for a in range(0, 360, 60):
                x0, y0 = cx + dx * s, cy - 0.12 * s
                d.line((x0, y0, x0 + 0.13 * s * math.cos(math.radians(a)), y0 + 0.13 * s * math.sin(math.radians(a))), fill=ink, width=max(2, w // 2))
        d.rectangle((cx - 0.2 * s, cy - 0.22 * s, cx + 0.2 * s, cy - 0.02 * s), outline=ink, width=max(2, w // 2))
        d.polygon([(cx - 0.6 * s, cy + 0.62 * s), (cx - 0.48 * s, cy + 0.34 * s), (cx + 0.48 * s, cy + 0.34 * s), (cx + 0.6 * s, cy + 0.62 * s)], outline=ink, width=w)
    elif motif == "bicycle":
        r_ = 0.42 * s
        rear, front, pedal = (cx - 0.68 * s, cy + 0.3 * s), (cx + 0.68 * s, cy + 0.3 * s), (cx - 0.05 * s, cy + 0.3 * s)
        seat, head = (cx - 0.3 * s, cy - 0.35 * s), (cx + 0.42 * s, cy - 0.38 * s)
        for x, y in (rear, front):
            d.ellipse((x - r_, y - r_, x + r_, y + r_), outline=ink, width=w)
            d.ellipse((x - 0.05 * s, y - 0.05 * s, x + 0.05 * s, y + 0.05 * s), fill=ink)
        for a, b in ((rear, pedal), (pedal, seat), (seat, rear), (pedal, head), (seat, head), (head, front)):
            d.line((*a, *b), fill=ink, width=w)
        d.line((seat[0] - 0.14 * s, seat[1] - 0.06 * s, seat[0] + 0.12 * s, seat[1] - 0.06 * s), fill=ink, width=w)
        d.line((head[0], head[1], head[0] - 0.1 * s, head[1] - 0.2 * s), fill=ink, width=w)
        d.line((head[0] - 0.22 * s, head[1] - 0.2 * s, head[0] + 0.05 * s, head[1] - 0.2 * s), fill=ink, width=w)
    elif motif == "anchor":
        d.ellipse((cx - 0.16 * s, cy - 0.95 * s, cx + 0.16 * s, cy - 0.63 * s), outline=ink, width=w)
        d.line((cx, cy - 0.63 * s, cx, cy + 0.8 * s), fill=ink, width=int(w * 1.4))
        d.line((cx - 0.45 * s, cy - 0.45 * s, cx + 0.45 * s, cy - 0.45 * s), fill=ink, width=w)
        d.arc((cx - 0.75 * s, cy - 0.1 * s, cx + 0.75 * s, cy + 0.85 * s), 20, 160, fill=ink, width=int(w * 1.4))
        for sx in (-1, 1):
            tip = (cx + sx * 0.72 * s, cy + 0.25 * s)
            d.polygon([tip, (tip[0] - sx * 0.05 * s, tip[1] - 0.25 * s), (tip[0] + sx * 0.2 * s, tip[1] - 0.12 * s)], fill=ink)
    elif motif == "cactus":
        d.rounded_rectangle((cx - 0.17 * s, cy - 0.85 * s, cx + 0.17 * s, cy + 0.45 * s), radius=int(0.17 * s), outline=ink, width=w)
        d.rounded_rectangle((cx - 0.62 * s, cy - 0.45 * s, cx - 0.36 * s, cy + 0.05 * s), radius=int(0.13 * s), outline=ink, width=w)
        d.line((cx - 0.49 * s, cy + 0.05 * s, cx - 0.49 * s, cy + 0.15 * s, cx - 0.17 * s, cy + 0.15 * s), fill=ink, width=w)
        d.rounded_rectangle((cx + 0.36 * s, cy - 0.6 * s, cx + 0.62 * s, cy - 0.1 * s), radius=int(0.13 * s), outline=ink, width=w)
        d.line((cx + 0.49 * s, cy - 0.1 * s, cx + 0.49 * s, cy, cx + 0.17 * s, cy), fill=ink, width=w)
        d.polygon([(cx - 0.45 * s, cy + 0.45 * s), (cx + 0.45 * s, cy + 0.45 * s), (cx + 0.35 * s, cy + 0.9 * s), (cx - 0.35 * s, cy + 0.9 * s)], outline=ink, width=w)
    elif motif == "sun":
        d.ellipse((cx - 0.42 * s, cy - 0.42 * s, cx + 0.42 * s, cy + 0.42 * s), outline=ink, width=w)
        for a in range(0, 360, 30):
            c, sn = math.cos(math.radians(a)), math.sin(math.radians(a))
            d.line((cx + 0.58 * s * c, cy + 0.58 * s * sn, cx + 0.92 * s * c, cy + 0.92 * s * sn), fill=ink, width=w)
    elif motif == "umbrella":
        d.pieslice((cx - 0.9 * s, cy - 0.75 * s, cx + 0.9 * s, cy + 0.45 * s), 180, 360, outline=ink, width=w)
        for k in range(4):  # scalloped rim
            x0 = cx - 0.9 * s + k * 0.45 * s
            d.arc((x0, cy - 0.27 * s, x0 + 0.45 * s, cy - 0.03 * s), 180, 360, fill=ink, width=w)
        d.line((cx, cy - 0.15 * s, cx, cy + 0.65 * s), fill=ink, width=w)
        d.arc((cx - 0.3 * s, cy + 0.5 * s, cx, cy + 0.8 * s), 0, 180, fill=ink, width=w)
    elif motif == "fish":
        d.ellipse((cx - 0.75 * s, cy - 0.4 * s, cx + 0.45 * s, cy + 0.4 * s), outline=ink, width=w)
        d.polygon([(cx + 0.4 * s, cy), (cx + 0.92 * s, cy - 0.42 * s), (cx + 0.92 * s, cy + 0.42 * s)], outline=ink, width=w)
        d.ellipse((cx - 0.5 * s, cy - 0.14 * s, cx - 0.36 * s, cy), fill=ink)
        d.arc((cx - 0.4 * s, cy - 0.3 * s, cx - 0.05 * s, cy + 0.3 * s), 300, 60, fill=ink, width=max(2, w // 2))
    elif motif == "house":
        d.rectangle((cx - 0.6 * s, cy - 0.15 * s, cx + 0.6 * s, cy + 0.8 * s), outline=ink, width=w)
        d.polygon([(cx - 0.8 * s, cy - 0.1 * s), (cx, cy - 0.85 * s), (cx + 0.8 * s, cy - 0.1 * s)], outline=ink, width=w)
        d.rectangle((cx - 0.15 * s, cy + 0.3 * s, cx + 0.15 * s, cy + 0.8 * s), outline=ink, width=w)
        d.rectangle((cx + 0.25 * s, cy + 0.05 * s, cx + 0.5 * s, cy + 0.3 * s), outline=ink, width=w)
    else:
        raise ValueError(motif)


def tote(spec: dict) -> Image.Image:
    """Product photo of a canvas tote with a print of 1-3 motifs (or a mug with one), drawn apart from each other."""
    r = _rng(spec)
    W, H = 480, 480
    bg = tuple(spec["bg"])
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    for y in range(H):  # soft studio gradient
        k = y / H
        d.line((0, y, W, y), fill=tuple(int(c * (1 - 0.12 * k)) for c in bg))
    fabric, ink = tuple(spec["fabric"]), tuple(spec["ink"])
    if spec.get("item") == "mug":
        d.ellipse((90, 395, 390, 430), fill=tuple(int(c * 0.75) for c in bg))
        d.rounded_rectangle((110, 110, 330, 410), radius=18, fill=fabric, outline=tuple(int(c * 0.8) for c in fabric), width=3)
        d.ellipse((110, 92, 330, 128), fill=tuple(int(c * 0.85) for c in fabric))
        d.arc((300, 170, 400, 330), 270, 90, fill=fabric, width=22)
        _motif(d, spec["motifs"][0], 220, 262, 80, ink)
    else:
        d.ellipse((80, 420, 400, 455), fill=tuple(int(c * 0.75) for c in bg))
        d.arc((150, 40, 330, 230), 180, 360, fill=tuple(int(c * 0.85) for c in fabric), width=16)
        d.polygon([(95, 140), (385, 140), (405, 435), (75, 435)], fill=fabric, outline=tuple(int(c * 0.8) for c in fabric))
        spots = {1: [(240, 292, 95)], 2: [(170, 292, 62), (312, 292, 62)],
                 3: [(170, 236, 54), (312, 236, 54), (241, 360, 54)]}[len(spec["motifs"])]
        for m, (x, y, size) in zip(spec["motifs"], spots):
            _motif(d, m, x + r.randint(-4, 4), y + r.randint(-4, 4), size, ink)
    return _rotate(img, r.uniform(-2.0, 2.0), bg).resize((W, H))


# ------------------------------------------------------------------------------------------------ nutrition panel
def bar_pack(spec: dict) -> Image.Image:
    """Back of a snack-bar wrapper: brand, flavour and a Nutrition Facts panel."""
    r = _rng(spec)
    W, H = 560, 440
    wrap = tuple(spec["wrap"])
    img = Image.new("RGB", (W, H), wrap)
    d = ImageDraw.Draw(img)
    for x in range(0, W, 14):  # crimped wrapper edges
        d.polygon([(x, 0), (x + 7, 16), (x + 14, 0)], fill=tuple(int(c * 0.8) for c in wrap))
        d.polygon([(x, H), (x + 7, H - 16), (x + 14, H)], fill=tuple(int(c * 0.8) for c in wrap))
    y = 30
    for line in _wrap(spec["brand"].upper(), _font(26, bold=True), 205, d):
        d.text((22, y), line, font=_font(26, bold=True), fill=(255, 255, 255))
        y += 34
    y += 6
    for line in _wrap(spec["flavor"], _font(19), 205, d):
        d.text((22, y), line, font=_font(19), fill=(255, 255, 255))
        y += 26
    d.text((22, y + 14), "Net wt. " + spec["weight"], font=_font(15), fill=(255, 255, 255))
    px, py = 250, 34
    d.rectangle((px, py, px + 286, py + 372), fill=(252, 252, 248), outline=(0, 0, 0), width=3)
    y = py + 8
    d.text((px + 12, y), "Nutrition Facts", font=_font(28, bold=True), fill=(0, 0, 0))
    y += 40
    d.text((px + 12, y), f"Serving size 1 bar ({spec['grams']} g)", font=_font(16), fill=(0, 0, 0))
    y += 26
    d.rectangle((px + 10, y, px + 276, y + 8), fill=(0, 0, 0))
    y += 16
    d.text((px + 12, y), "Calories", font=_font(24, bold=True), fill=(0, 0, 0))
    d.text((px + 274, y), str(spec["kcal"]), font=_font(24, bold=True), fill=(0, 0, 0), anchor="ra")
    y += 36
    d.line((px + 10, y, px + 276, y), fill=(0, 0, 0), width=3)
    rows = [("Total Fat", f"{spec['fat']} g", True), ("Sodium", f"{spec['sodium']} mg", True),
            ("Total Carbohydrate", f"{spec['carbs']} g", True), ("Dietary Fiber", f"{spec['fiber']} g", False),
            ("Total Sugars", f"{spec['sugar']} g", False), ("Protein", f"{spec['protein']} g", True)]
    for name, val, bold in rows:
        y += 8
        x0 = px + 12 if bold else px + 30
        d.text((x0, y), name, font=_font(18, bold=bold), fill=(0, 0, 0))
        d.text((px + 274, y), val, font=_font(18, bold=bold), fill=(0, 0, 0), anchor="ra")
        y += 26
        d.line((px + 10, y, px + 276, y), fill=(0, 0, 0), width=1)
    img = _rotate(img, r.uniform(-3.5, 3.5), (236, 236, 232))
    return img.resize((W, H))


def _ell(d: ImageDraw.ImageDraw, box, **kw) -> None:
    x0, y0, x1, y1 = box
    d.ellipse((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), **kw)


# ------------------------------------------------------------------------------------------------ feeder photo
BIRDS = {"cardinal": ((200, 24, 30), (40, 20, 20)), "goldfinch": ((250, 214, 20), (20, 20, 20)),
         "blue jay": ((40, 100, 220), (245, 245, 250)), "sparrow": ((150, 110, 70), (90, 65, 40))}


def _bird(d: ImageDraw.ImageDraw, kind: str, x: float, y: float, k: float, face: int) -> None:
    body, accent = BIRDS[kind]
    d.polygon([(x - face * 46 * k, y - 4 * k), (x - face * 80 * k, y - 18 * k), (x - face * 78 * k, y + 8 * k)], fill=body)  # tail
    _ell(d, (x - 42 * k, y - 22 * k, x + 34 * k, y + 22 * k), fill=body)
    hx = x + face * 34 * k
    _ell(d, (hx - 17 * k, y - 40 * k, hx + 17 * k, y - 6 * k), fill=body)
    if kind in ("cardinal", "blue jay"):  # crest
        d.polygon([(hx - face * 6 * k, y - 36 * k), (hx - face * 22 * k, y - 56 * k), (hx + face * 6 * k, y - 38 * k)], fill=body)
    if kind == "cardinal":
        _ell(d, (hx + face * 2 * k - 7 * k, y - 28 * k, hx + face * 2 * k + 9 * k, y - 12 * k), fill=accent)
    if kind == "goldfinch":
        _ell(d, (hx - 10 * k, y - 42 * k, hx + 10 * k, y - 30 * k), fill=accent)  # black cap
    if kind == "blue jay":
        _ell(d, (x - 26 * k, y - 2 * k, x + 22 * k, y + 20 * k), fill=accent)  # pale belly
    wing = accent if kind == "goldfinch" else tuple(int(c * 0.65) for c in body)
    _ell(d, (x - 26 * k, y - 16 * k, x + 12 * k, y + 8 * k), fill=wing)
    d.polygon([(hx + face * 14 * k, y - 26 * k), (hx + face * 30 * k, y - 21 * k), (hx + face * 14 * k, y - 16 * k)], fill=(240, 150, 30))
    _ell(d, (hx + face * 4 * k - 3 * k, y - 30 * k, hx + face * 4 * k + 3 * k, y - 24 * k), fill=(0, 0, 0))
    for dx in (-8, 6):  # legs
        d.line((x + dx * k, y + 20 * k, x + dx * k, y + 34 * k), fill=(90, 60, 40), width=max(2, int(3 * k)))


def feeder(spec: dict) -> Image.Image:
    """A backyard feeder photo: birds of four species, each fully visible and apart from the others."""
    r = _rng(spec)
    W, H = 760, 500
    img = Image.new("RGB", (W, H), (180, 215, 240))
    d = ImageDraw.Draw(img)
    for y in range(H):
        d.line((0, y, W, y), fill=(int(170 + 50 * y / H), int(210 + 20 * y / H), int(240 - 40 * y / H)))
    d.rectangle((0, 400, W, H), fill=(110, 160, 80))
    for k in range(8):  # shrubs
        x = r.randint(0, W)
        d.ellipse((x - 70, 340, x + 70, 430), fill=(70, 120 + r.randint(0, 30), 60))
    d.rectangle((370, 120, 386, 470), fill=(70, 70, 70))  # pole
    for y0 in (150, 270, 390):  # perches
        d.rectangle((40, y0, W - 40, y0 + 6), fill=(110, 80, 50))
    cells = [(x, row) for row in range(3) for x in (100, 245, 525, 670)]
    r.shuffle(cells)
    assert len(spec["birds"]) <= len(cells)
    for (x, row), kind in zip(cells, spec["birds"]):
        _bird(d, kind, x + r.randint(-6, 6), 150 + row * 120 - 24, 0.85, r.choice((-1, 1)))
    return img


# ------------------------------------------------------------------------------------------------ trail-cam clip (GIF)
def _deer(d, x, y, face):
    c = (140, 95, 55)
    _ell(d, (x - 55, y - 28, x + 55, y + 22), fill=c)
    for dx in (-40, -28, 28, 40):
        d.line((x + dx, y + 10, x + dx + 3, y + 62), fill=(110, 75, 45), width=7)
    nx = x + face * 48
    d.polygon([(nx - 10, y - 10), (nx + 10, y - 14), (nx + face * 22, y - 56), (nx + face * 4, y - 60)], fill=c)
    hx = nx + face * 22
    _ell(d, (hx - 16, y - 72, hx + 16, y - 50), fill=c)
    d.polygon([(hx + face * 12, y - 66), (hx + face * 32, y - 60), (hx + face * 12, y - 54)], fill=c)
    for ex in (-8, 6):
        d.polygon([(hx + ex, y - 70), (hx + ex - 6, y - 88), (hx + ex + 6, y - 74)], fill=(120, 80, 45))
    _ell(d, (x - face * 58 - 7, y - 26, x - face * 58 + 7, y - 12), fill=(245, 245, 240))  # white tail


def _fox(d, x, y, face):
    c = (220, 110, 30)
    _ell(d, (x - 34, y + 8, x + 30, y + 36), fill=c)
    d.polygon([(x - face * 30, y + 18), (x - face * 78, y + 6), (x - face * 72, y + 30)], fill=c)
    _ell(d, (x - face * 82, y + 8, x - face * 70, y + 22), fill=(250, 250, 250))
    for dx in (-22, -12, 14, 24):
        d.line((x + dx, y + 30, x + dx, y + 56), fill=(60, 40, 30), width=5)
    hx = x + face * 36
    _ell(d, (hx - 14, y - 4, hx + 14, y + 20), fill=c)
    d.polygon([(hx + face * 10, y + 2), (hx + face * 28, y + 10), (hx + face * 10, y + 16)], fill=c)
    for ex in (-8, 6):
        d.polygon([(hx + ex - 5, y), (hx + ex, y - 16), (hx + ex + 5, y)], fill=(170, 70, 20))


PASS_FRAMES, MIN_GAP = 10, 6


def trailcam_frames(spec: dict) -> list[Image.Image]:
    """The clip's frames: spec["events"] = [species, direction (1 = left to right), start frame]; spec["n"] frames."""
    r = _rng(spec)
    W, H = 400, 260
    base = Image.new("RGB", (W, H), (150, 190, 140))
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, W, 120), fill=(185, 210, 225))
    for k in range(7):
        x = r.randint(0, W)
        d.rectangle((x, 20, x + 14, 190), fill=(80, 60, 40))
        d.ellipse((x - 40, 0, x + 54, 80), fill=(60, 110 + r.randint(0, 40), 60))
    d.rectangle((0, 190, W, H), fill=(120, 150, 90))
    frames = []
    for f in range(spec["n"]):
        img = base.copy()
        d = ImageDraw.Draw(img)
        for kind, direction, start in spec["events"]:
            k = f - start
            if 0 <= k < PASS_FRAMES:
                x = -60 + (W + 120) * (k + 0.5) / PASS_FRAMES
                x = x if direction == 1 else W - x
                (_deer if kind == "deer" else _fox)(d, x, 150, direction)
        sec = spec["t0"] + f * 2
        d.rectangle((0, H - 22, W, H), fill=(0, 0, 0))
        d.text((6, H - 19), f"{spec['cam']}  {spec['date']}  {sec // 3600 % 24:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}",
               font=_font(13, mono=True), fill=(255, 255, 255))
        frames.append(img)
    return frames


def trailcam(spec: dict) -> bytes:
    frames = trailcam_frames(spec)
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=350, loop=0, optimize=False)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ business cards
def cards(spec: dict) -> Image.Image:
    """A phone photo of business cards laid out on a desk."""
    r = _rng(spec)
    W, H = 1000, 700
    img = Image.new("RGB", (W, H), (150, 105, 70))
    d = ImageDraw.Draw(img)
    for y in range(0, H, 9):  # wood grain
        d.line((0, y + r.randint(-2, 2), W, y + r.randint(-2, 2)), fill=(140 + r.randint(-8, 8), 98, 64), width=2)
    n = len(spec["cards"])
    cols = 2 if n <= 4 else 3
    cw, ch = (440, 250) if cols == 2 else (300, 200)
    for i, c in enumerate(spec["cards"]):
        card = Image.new("RGB", (cw, ch), (250, 248, 240))
        cd = ImageDraw.Draw(card)
        band = tuple(c["color"])
        cd.rectangle((0, 0, cw, 14), fill=band)
        big = cols == 2
        cd.text((18, 26), c["company"], font=_font(20 if big else 16, bold=True), fill=band)
        cd.text((18, 70 if big else 58), c["name"], font=_font(26 if big else 20, bold=True), fill=(20, 20, 20))
        cd.text((18, 106 if big else 86), c["title"], font=_font(17 if big else 14), fill=(60, 60, 60))
        size = 17 if big else 14
        while cd.textlength(c["email"], font=_font(size, mono=True)) > cw - 30:
            size -= 1
        assert size >= 11, c["email"]
        cd.text((18, 160 if big else 122), c["email"], font=_font(size, mono=True), fill=(20, 20, 20))
        cd.text((18, 190 if big else 146), c["phone"], font=_font(17 if big else 14, mono=True), fill=(20, 20, 20))
        card = _rotate(card, r.uniform(-5, 5), (150, 105, 70))
        col, row = i % cols, i // cols
        x = 30 + col * (W - 60) // cols + r.randint(0, 10)
        y = 30 + row * (H - 60) // 2 + r.randint(0, 10)
        img.paste(card, (x, y))
    return img


# ------------------------------------------------------------------------------------------------ scanned invoice
def invoice(spec: dict) -> Image.Image:
    r = _rng(spec)
    W, H = 720, 940
    page = Image.new("RGB", (W, H), (250, 249, 244))
    d = ImageDraw.Draw(page)
    d.text((48, 48), spec["vendor"], font=_font(30, bold=True), fill=(25, 25, 60))
    d.text((48, 90), spec["address"], font=_font(15), fill=(70, 70, 70))
    d.text((W - 48, 52), "INVOICE", font=_font(34, bold=True), fill=(25, 25, 25), anchor="ra")
    y = 160
    for k, v in (("Invoice No.", spec["number"]), ("Invoice date", spec["issued"]), ("Due date", spec["due"]),
                 ("Bill to", spec["bill_to"])):
        d.text((48, y), k, font=_font(18, bold=True), fill=(30, 30, 30))
        d.text((240, y), v, font=_font(18, mono=k != "Bill to"), fill=(30, 30, 30))
        y += 34
    y += 26
    d.rectangle((48, y, W - 48, y + 34), fill=(225, 228, 235))
    for x, t in ((58, "Description"), (350, "Qty"), (520, "Unit"), (W - 58, "Amount")):
        d.text((x, y + 7), t, font=_font(16, bold=True), fill=(20, 20, 20), anchor="ra" if t in ("Unit", "Amount") else "la")
    y += 44
    for desc, qty, unit in spec["lines"]:
        d.text((58, y), desc, font=_font(16), fill=(30, 30, 30))
        d.text((350, y), str(qty), font=_font(16, mono=True), fill=(30, 30, 30))
        d.text((520, y), f"{unit / 100:,.2f}", font=_font(16, mono=True), fill=(30, 30, 30), anchor="ra")
        d.text((W - 58, y), f"{qty * unit / 100:,.2f}", font=_font(16, mono=True), fill=(30, 30, 30), anchor="ra")
        y += 32
    y += 10
    d.line((300, y, W - 48, y), fill=(40, 40, 40), width=2)
    y += 16
    d.text((310, y), "Amount due", font=_font(22, bold=True), fill=(20, 20, 20))
    d.text((W - 58, y), f"${spec['total'] / 100:,.2f}", font=_font(22, bold=True), fill=(20, 20, 20), anchor="ra")
    d.text((48, H - 90), f"Payment terms: net {spec['terms']} days. Please quote the invoice number with your payment.",
           font=_font(14), fill=(80, 80, 80))
    if spec.get("paid"):  # a rubber stamp over the totals
        st = Image.new("RGBA", (360, 150), (0, 0, 0, 0))
        sd = ImageDraw.Draw(st)
        sd.rounded_rectangle((6, 6, 354, 144), radius=16, outline=(200, 30, 30, 210), width=8)
        sd.text((180, 52), "PAID", font=_font(64, bold=True), fill=(200, 30, 30, 210), anchor="mm")
        sd.text((180, 112), spec["paid"], font=_font(22, bold=True), fill=(200, 30, 30, 210), anchor="mm")
        st = st.rotate(r.uniform(12, 22), resample=Image.BICUBIC, expand=True)
        page.paste(st, (150, y + 70), st)
    _speckle(page, r, 900)
    img = Image.new("RGB", (W + 40, H + 40), (205, 205, 200))
    img.paste(_rotate(page, r.uniform(-1.4, 1.4), (205, 205, 200)).resize((W, H)), (20, 20))
    return img.filter(ImageFilter.GaussianBlur(0.4))


# ------------------------------------------------------------------------------------------------ whiteboard
NOTE_COLORS = {"pink": (255, 160, 190), "yellow": (255, 236, 110), "green": (160, 230, 150), "blue": (150, 200, 255)}


def _wrap(text: str, font, width: int, d) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def whiteboard(spec: dict) -> Image.Image:
    """A photo of a retro whiteboard: sticky notes (text, owner, colour by legend); done notes are struck through."""
    r = _rng(spec)
    W, H = 1100, 780
    img = Image.new("RGB", (W, H), (120, 120, 125))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 20, W - 20, H - 20), fill=(246, 247, 248))
    d.text((50, 40), spec["title"], font=_font(30, bold=True), fill=(20, 40, 140))
    lx, ly = W - 250, 40
    d.text((lx, ly), "Legend", font=_font(20, bold=True), fill=(20, 40, 140))
    for k, (color, label) in enumerate(spec["legend"]):
        yy = ly + 34 + k * 34
        d.rectangle((lx, yy, lx + 26, yy + 26), fill=NOTE_COLORS[color], outline=(80, 80, 80))
        d.text((lx + 38, yy + 2), f"= {label}", font=_font(20), fill=(20, 40, 140))
    d.text((lx, ly + 34 + len(spec["legend"]) * 34 + 8), "struck out = done", font=_font(17), fill=(20, 40, 140))
    font = _font(19)
    for i, n in enumerate(spec["notes"]):
        note = Image.new("RGB", (220, 170), NOTE_COLORS[n["color"]])
        nd = ImageDraw.Draw(note)
        y = 14
        for line in _wrap(n["text"], font, 196, nd):
            nd.text((12, y), line, font=font, fill=(30, 30, 30))
            if n.get("done"):
                tw = nd.textlength(line, font=font)
                nd.line((8, y + 12, 16 + tw, y + 12), fill=(10, 10, 10), width=4)
            y += 26
        nd.text((208, 140), f"— {n['owner']}", font=_font(19, bold=True), fill=(30, 30, 30), anchor="rm")
        note = _rotate(note, r.uniform(-4, 4), (246, 247, 248))
        col, row = i % 3, i // 3
        img.paste(note, (50 + col * 255 + (row % 2) * 12, 105 + row * 215 + r.randint(0, 10)))
    return img


# ------------------------------------------------------------------------------------------------ report chart
def chart(spec: dict) -> Image.Image:
    """Horizontal bar chart (weeks of cover per SKU) with a dashed reorder line; no value labels on the bars."""
    W, H = 900, 140 + 44 * len(spec["bars"])
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((24, 18), spec["title"], font=_font(22, bold=True), fill=(30, 30, 30))
    d.text((24, 50), spec["subtitle"], font=_font(15), fill=(90, 90, 90))
    x0, x1, y0 = 300, W - 40, 90
    vmax = spec["vmax"]

    def X(v):
        return x0 + (x1 - x0) * v / vmax
    yb = y0 + 44 * len(spec["bars"])
    for v in range(vmax + 1):
        d.line((X(v), y0 - 6, X(v), yb), fill=(225, 225, 225), width=1)
        d.text((X(v), yb + 8), str(v), font=_font(14), fill=(80, 80, 80), anchor="ma")
    d.text(((x0 + x1) / 2, yb + 30), spec["axis"], font=_font(15), fill=(80, 80, 80), anchor="ma")
    for k, (label, v) in enumerate(spec["bars"]):
        y = y0 + 44 * k
        d.text((x0 - 12, y + 16), label, font=_font(15), fill=(30, 30, 30), anchor="rm")
        d.rectangle((x0, y + 6, X(v), y + 30), fill=(70, 120, 190))
    lx = X(spec["line"])
    for yy in range(y0 - 10, yb, 12):
        d.line((lx, yy, lx, yy + 7), fill=(210, 30, 30), width=3)
    d.text((lx + 6, y0 - 26), spec["line_label"], font=_font(14, bold=True), fill=(210, 30, 30))
    d.line((x0, y0 - 6, x0, yb), fill=(60, 60, 60), width=2)
    return img


# ------------------------------------------------------------------------------------------------ phone snapshot of a tote
def snapshot(spec: dict) -> Image.Image:
    """A phone photo of a tote (spec["tote"], the product photo's spec) on a market table: rotated, scaled, warmer light."""
    r = _rng(spec)
    W, H = 900, 680
    img = Image.new("RGB", (W, H), (120, 84, 52))
    d = ImageDraw.Draw(img)
    for y in range(0, H, 14):  # planks
        d.line((0, y, W, y + r.randint(-3, 3)), fill=(100 + r.randint(-10, 10), 70, 44), width=3)
    for _ in range(6):  # other stuff on the table, away from the bag
        x = r.choice((r.randint(10, 150), r.randint(720, 860)))
        y = r.randint(20, H - 140)
        d.rounded_rectangle((x, y, x + r.randint(40, 90), y + r.randint(40, 110)), radius=8,
                            fill=(r.randint(60, 220), r.randint(60, 220), r.randint(60, 220)))
    bag = tote(dict(spec["tote"], bg=[118, 82, 50])).resize((440, 440))  # the studio backdrop is gone: bag on the table
    bag = bag.point(lambda v: min(255, int(v * 0.93 + 6)))
    bag = _rotate(bag, spec["angle"], (120, 84, 52))
    img.paste(bag, ((W - bag.width) // 2 + r.randint(-20, 20), (H - bag.height) // 2 + r.randint(-10, 10)))
    return img.filter(ImageFilter.GaussianBlur(0.6))


# ------------------------------------------------------------------------------------------------ receipts photo
def receipts(spec: dict) -> Image.Image:
    """A photo of 1-3 paper receipts on a desk; each: header (business, kind), date, lines, optional tip, TOTAL."""
    r = _rng(spec)
    W, H = 1000, 140 + max(280 + 30 * (len(x["lines"]) + bool(x.get("tip"))) for x in spec["receipts"])
    img = Image.new("RGB", (W, H), (70, 78, 90))
    n = len(spec["receipts"])
    for i, rc in enumerate(spec["receipts"]):
        pw, ph = 280, 150 + 30 * (len(rc["lines"]) + bool(rc.get("tip"))) + 130
        p = Image.new("RGB", (pw, ph), (252, 251, 246))
        d = ImageDraw.Draw(p)
        y = 18
        d.text((pw // 2, y), rc["business"], font=_font(19, bold=True), fill=(20, 20, 20), anchor="ma")
        y += 30
        d.text((pw // 2, y), rc["kind"].upper(), font=_font(15, bold=True), fill=(60, 60, 60), anchor="ma")
        y += 28
        d.text((16, y), f"Date: {rc['date']}", font=_font(15, mono=True), fill=(20, 20, 20))
        y += 34
        for desc, cents in rc["lines"]:
            d.text((16, y), desc, font=_font(15, mono=True), fill=(20, 20, 20))
            d.text((pw - 16, y), f"{cents / 100:.2f}", font=_font(15, mono=True), fill=(20, 20, 20), anchor="ra")
            y += 30
        if rc.get("tip"):
            d.text((16, y), "Tip", font=_font(15, mono=True), fill=(20, 20, 20))
            d.text((pw - 16, y), f"{rc['tip'] / 100:.2f}", font=_font(15, mono=True), fill=(20, 20, 20), anchor="ra")
            y += 30
        d.line((16, y + 4, pw - 16, y + 4), fill=(40, 40, 40), width=2)
        y += 16
        d.text((16, y), "TOTAL", font=_font(19, bold=True), fill=(10, 10, 10))
        d.text((pw - 16, y), f"${rc['total'] / 100:,.2f}", font=_font(19, bold=True), fill=(10, 10, 10), anchor="ra")
        y += 40
        d.text((pw // 2, y), "Thank you!", font=_font(14), fill=(80, 80, 80), anchor="ma")
        _speckle(p, r, 250)
        p = _rotate(p, r.uniform(-4, 4), (70, 78, 90))
        x = 30 + i * (W - 60) // max(n, 3) + r.randint(0, 20)
        img.paste(p, (x, 30 + r.randint(0, 20)))
    return img.filter(ImageFilter.GaussianBlur(0.35))


# ------------------------------------------------------------------------------------------------ warehouse shelf
def shelf(spec: dict) -> Image.Image:
    """A photo of 3-4 shelf bins; each bin holds 1-12 boxes in a grid of 3 columns (no stacking behind) above a printed
    bin label with the SKU."""
    r = _rng(spec)
    bins = spec["bins"]
    W, H = 300 * len(bins) + 40, 640
    img = Image.new("RGB", (W, H), (205, 208, 212))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 520, W, 548), fill=(230, 120, 30))  # shelf beam
    for i, b in enumerate(bins):
        x0 = 30 + 300 * i
        d.rectangle((x0 - 8, 60, x0 + 268, 520), outline=(150, 150, 155), width=4)
        col = tuple(b["color"])
        for k in range(b["count"]):
            row, c = divmod(k, 3)
            bx = x0 + 10 + c * 86 + r.randint(-2, 2)
            by = 520 - (row + 1) * 104 + 6
            d.rectangle((bx, by, bx + 72, by + 90), fill=col, outline=tuple(int(v * 0.6) for v in col), width=3)
            d.line((bx + 36, by, bx + 36, by + 90), fill=tuple(min(255, int(v * 1.25)) for v in col), width=6)
        d.rectangle((x0 + 20, 556, x0 + 240, 620), fill=(255, 255, 255), outline=(30, 30, 30), width=2)
        d.text((x0 + 130, 566), b["sku"], font=_font(24, bold=True, mono=True), fill=(10, 10, 10), anchor="ma")
        d.text((x0 + 130, 598), "BIN " + b["bin"], font=_font(13, mono=True), fill=(60, 60, 60), anchor="ma")
    d.text((20, 16), spec["title"], font=_font(20, bold=True), fill=(40, 40, 40))
    _speckle(img, r, 600)
    return img.filter(ImageFilter.GaussianBlur(0.4))


# ------------------------------------------------------------------------------------------------ crash screenshot
def screenshot(spec: dict) -> Image.Image:
    """A desktop screenshot of the app with a crash dialog: error code, version and build appear only here."""
    r = _rng(spec)
    W, H = 960, 600
    img = Image.new("RGB", (W, H), tuple(spec["wallpaper"]))
    d = ImageDraw.Draw(img)
    d.rectangle((40, 30, W - 40, H - 40), fill=(248, 248, 250), outline=(120, 120, 130))
    d.rectangle((40, 30, W - 40, 62), fill=(225, 226, 232))
    d.text((60, 38), spec["window"], font=_font(15, bold=True), fill=(40, 40, 40))
    for k in range(9):  # app content behind the dialog
        y = 90 + 46 * k
        d.rectangle((70, y, 70 + r.randint(200, 760), y + 18), fill=(222, 226, 236))
    dw, dh = 520, 280
    x0, y0 = (W - dw) // 2 + r.randint(-30, 30), (H - dh) // 2 + r.randint(-20, 20)
    d.rectangle((x0 + 6, y0 + 6, x0 + dw + 6, y0 + dh + 6), fill=(150, 150, 160))
    d.rectangle((x0, y0, x0 + dw, y0 + dh), fill=(255, 255, 255), outline=(90, 90, 100), width=2)
    d.ellipse((x0 + 24, y0 + 30, x0 + 74, y0 + 80), fill=(210, 40, 40))
    d.text((x0 + 49, y0 + 55), "!", font=_font(34, bold=True), fill=(255, 255, 255), anchor="mm")
    d.text((x0 + 94, y0 + 32), spec["headline"], font=_font(19, bold=True), fill=(20, 20, 20))
    d.text((x0 + 94, y0 + 64), spec["detail"], font=_font(14), fill=(70, 70, 70))
    d.text((x0 + 94, y0 + 112), f"Error code: {spec['code']}", font=_font(20, bold=True, mono=True), fill=(20, 20, 20))
    d.text((x0 + 94, y0 + 148), f"Version {spec['version']} (build {spec['build']})", font=_font(16, mono=True), fill=(40, 40, 40))
    d.text((x0 + 94, y0 + 176), spec["os"], font=_font(14, mono=True), fill=(90, 90, 90))
    for k, label in enumerate(("Send report", "Close")):
        bx = x0 + dw - 260 + 130 * k
        d.rounded_rectangle((bx, y0 + dh - 54, bx + 116, y0 + dh - 20), radius=6, fill=(235, 236, 240), outline=(140, 140, 150))
        d.text((bx + 58, y0 + dh - 37), label, font=_font(14), fill=(30, 30, 30), anchor="mm")
    return img


# ------------------------------------------------------------------------------------------------ dispatch
KINDS = {"tote": tote, "bar_pack": bar_pack, "feeder": feeder, "cards": cards, "invoice": invoice,
         "whiteboard": whiteboard, "chart": chart, "snapshot": snapshot, "receipts": receipts, "shelf": shelf,
         "screenshot": screenshot}


@lru_cache(maxsize=256)
def _render_cached(kind: str, spec_json: str) -> tuple[bytes, str]:
    import json
    spec = json.loads(spec_json)
    if kind == "trailcam":
        return trailcam(spec), "image/gif"
    return _png(KINDS[kind](spec)), "image/png"


def render(kind: str, spec_json: str) -> tuple[bytes, str]:
    """(bytes, media type) of one stored picture."""
    return _render_cached(kind, spec_json)

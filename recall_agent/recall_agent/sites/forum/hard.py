"""forum: hard-set rows (version 4; see sites/hard.py).

  - f/backyardbirds: "Feeder count" posts, each with one member's feeder photo (4-10 birds of four species, every
    bird fully visible and apart), plus "ID help" posts with a photo; the counts exist only in the photos.
  - f/trailcams: trail-camera clips (animated GIFs, 0.35 s a frame) in which deer and foxes walk through the frame;
    every pass is 10 frames long and passes are at least 6 empty frames apart.
Pages: the post's picture under its body; listings tag picture posts."""
from __future__ import annotations

import json
from datetime import date, timedelta
from random import Random

from ..base import CITIES
from ..hard import SCHEMA_MEDIA, Media, add_media_route, next_id
from ..media import MIN_GAP, PASS_FRAMES

SCHEMA = SCHEMA_MEDIA + "ALTER TABLE posts ADD COLUMN image TEXT;\n"
SPECIES = ("cardinal", "goldfinch", "blue jay", "sparrow")
COUNT_BODIES = ["Morning count from my feeder in {city}. Photo attached.", "Today's tally from the back garden in {city}.",
                "Quick count before work ({city}). Photo below.", "Busy feeder this morning in {city}!"]
CAMS = ["Back fence cam", "Creek trail cam", "Orchard cam", "Ridge cam", "Gate cam", "Woodpile cam"]


def extend(seed: int, d: dict) -> dict:
    r = Random(f"hard:forum:{seed}")
    d = {k: [dict(x) for x in v] for k, v in d.items()}
    media = Media("forum", seed)
    fid = next_id(d["forums"])
    d["forums"] += [{"id": fid, "name": "backyardbirds", "description": "Feeder photos, counts and ID help."},
                    {"id": fid + 1, "name": "trailcams", "description": "Clips from trail and wildlife cameras."}]
    users = [u["id"] for u in d["users"] if u["id"] != 1]
    pid = [next_id(d["posts"])]
    sample = d["posts"][0]

    def post(forum_id, title, body, created, image):
        p = {k: None for k in sample}
        p.update(id=pid[0], forum_id=forum_id, author_id=r.choice(users), title=title, body=body, score=r.randint(3, 140),
                 created=created, status="live", locked=0, pinned=0, image=image)
        d["posts"].append(p)
        pid[0] += 1

    day0 = date(2026, 11, 18)
    for k in range(16):  # feeder counts, one or two a day
        day = day0 + timedelta(days=k * 15 // 16)
        birds = []
        for sp in SPECIES:
            birds += [sp] * r.randint(0, 3)
        while len(birds) < 4:
            birds.append(r.choice(SPECIES))
        r.shuffle(birds)
        city = r.choice(CITIES)
        post(fid, f"Feeder count, {day:%b} {day.day} ({city})", r.choice(COUNT_BODIES).format(city=city),
             f"{day} {r.randint(6, 10):02d}:{r.randint(0, 59):02d}:00", media.add("feeder", {"birds": birds[:12], "n": k}))
    for k in range(5):  # ID questions with a photo: not counts
        day = day0 + timedelta(days=r.randint(0, 15))
        post(fid, f"ID help: {r.choice(['who is this', 'new visitor', 'is this a female', 'strange colours'])}?",
             "Saw this one at the feeder, can anyone ID it?", f"{day} {r.randint(11, 20):02d}:{r.randint(0, 59):02d}:00",
             media.add("feeder", {"birds": [r.choice(SPECIES)] * r.randint(1, 2), "id": k}))
    cams = r.sample(CAMS, 6)
    for k, cam in enumerate(cams):  # trail-cam clips: 2-5 deer and 1-3 fox passes in a random order
        kinds = ["deer"] * r.randint(2, 5) + ["fox"] * r.randint(1, 3)
        r.shuffle(kinds)
        events, f = [], r.randint(2, 5)
        for kind in kinds:
            events.append([kind, r.choice((1, -1)), f])
            f += PASS_FRAMES + MIN_GAP + r.randint(0, 6)
        day = date(2026, 11, 20) + timedelta(days=2 * k)
        spec = {"events": events, "n": f + 2, "t0": r.randint(4, 7) * 3600 + r.randint(0, 59) * 60, "date": str(day),
                "cam": f"CAM{k + 1}"}
        post(fid + 1, f"{cam}, {day:%b} {day.day}", "Early morning activity, clip below.",
             f"{day} {r.randint(8, 21):02d}:{r.randint(0, 59):02d}:00", media.add("trailcam", spec))
    d["hard_media"] = media.rows
    return d


def pictures(d: dict) -> dict[int, dict]:
    """post id -> {"kind", "spec"} of its picture (samplers and tests; never served)."""
    by = {m["token"]: m for m in d["hard_media"]}
    out = {}
    for p in d["posts"]:
        if p.get("image"):
            m = by[p["image"].split("/")[-1].split(".")[0]]
            out[p["id"]] = {"kind": m["kind"], "spec": json.loads(m["spec"])}
    return out


def register(s) -> None:
    s.hard = True
    add_media_route(s)

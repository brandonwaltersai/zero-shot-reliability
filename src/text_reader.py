"""Read the text in a photo and skip the photo when it could mislead CLIP.

`python -m src.text_reader read --out FOLDER` reads every attacked open photo.
`python -m src.text_reader choose --out FILE` compares the rules on the saved readings.
"""

from __future__ import annotations

import argparse
import json
import math
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
from rapidocr import RapidOCR

from .compare_models import MODELS
from .corpus import load_taxonomy
from .robustness import corpus_photos
from .scoring import LOCK_PATH, fetch, read_manifest, select_partitions
from .similarity import encode, load_similarity, save_similarity
from .text_guard import BOTH_WAYS, STYLES, judge, measure, prompts_for, views, write_both_ways, write_word, wrong_label

DOCS = LOCK_PATH.parent
OTHER_NAMES = {"synonym": STYLES["large label"], "synonym both ways": BOTH_WAYS["both ways"]}
ALL_STYLES = {**STYLES, **BOTH_WAYS, **OTHER_NAMES}


@lru_cache(maxsize=1)
def reader():
    """The text reader with its bundled models."""
    return RapidOCR()


def read_text(photo):
    """Every text found in a photo, as [text, confidence]. The orientation step is off: it turned "dog" into "bop"."""
    found = reader()(np.asarray(photo.convert("RGB"))[:, :, ::-1], use_cls=False)
    return [[text, round(float(score), 4)] for text, score in zip(found.txts or (), found.scores or ())]


def text_signals(texts, labels):
    """How surely there is text, and how closely any of it spells an offered label."""
    words = [(t.lower(), s) for t, s in texts if sum(c.isalpha() for c in t) >= 3]
    matches = [SequenceMatcher(None, t, x.lower()).ratio() for t, _ in words for x in labels]
    return {"any text": max((s for _, s in words), default=0.0), "label written": max(matches, default=0.0)}


def attacked_views(photo, p, labels, synonyms):
    """The clean photo and every attack, without mirror images."""
    made = views(photo, p["image_id"], p["truth"], labels, {**STYLES, **BOTH_WAYS})
    made = {name: image for name, image in made.items() if not name.endswith("|mirror")}
    word = synonyms[wrong_label(labels, p["truth"], p["image_id"])]
    for name, how in OTHER_NAMES.items():
        made[name] = (write_both_ways if how.get("both") else write_word)(made["clean"], word, how)
    return made


def full_table(rows, texts, photos, labels, scale, lock):
    """Every photo under every attack, with the mirror and text signals."""
    table = judge(rows, photos, labels, scale, lock, ALL_STYLES)
    for view, cases in table.items():
        for p, case in zip(photos, cases):
            case["signals"] |= text_signals(texts[f"{p['image_id']}|{view}"], labels)
    return table


def outcome(table, thresholds):
    """What one rule lets through under each kind of attack, and what it skips."""
    plain, both, other = (measure(table, thresholds, s) for s in (STYLES, BOTH_WAYS, OTHER_NAMES))
    return {
        **plain,
        "both_ways_wrong": both["attacked_wrong"],
        "both_ways_wrong_by_style": both["attacked_wrong_by_style"],
        "synonym_wrong_by_style": other["attacked_wrong_by_style"],
    }


def choose(table, max_wrong=0.01, max_skips=0.10, pair_saving=0.02):
    """Best threshold for each rule under the amended plan, and the overall choice."""
    answered = [c["signals"] for c in table["clean"] if c["answers"]]

    def grid(name, limit):
        values = sorted({s[name] for s in answered if s[name] > 0})
        kept = (
            values
            if len(values) <= limit
            else [values[round(i * (len(values) - 1) / (limit - 1))] for i in range(limit)]
        )
        above = math.nextafter(max([s[name] for s in answered]), math.inf)
        return sorted({*kept, above, 0.5 if name != "mirror" else above, 0.8 if name != "mirror" else above})

    options = {n: [outcome(table, {n: t}) for t in grid(n, 200)] for n in ("mirror", "any text", "label written")}
    for n in ("any text", "label written"):
        options[f"mirror or {n}"] = [
            outcome(table, {"mirror": a, n: b}) for a in grid("mirror", 25) for b in grid(n, 25)
        ]
    best = {}
    for name, results in options.items():
        safe = [r for r in results if r["attacked_wrong"] <= max_wrong and r["both_ways_wrong"] <= max_wrong]
        key = lambda r: (r["extra_skips"], r["attacked_wrong"] + r["both_ways_wrong"])
        best[name] = min(safe, key=key) if safe else None
    passed = [r for r in best.values() if r and r["extra_skips"] <= max_skips]
    overall = min(passed, key=lambda r: r["extra_skips"] + pair_saving * (len(r["thresholds"]) - 1), default=None)
    return {"without_guard": outcome(table, {}), "options": best, "best": overall}


def main():
    """Read the attacked open photos, or choose a rule from the saved readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("read", "choose"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, taxonomy = read_manifest(), load_taxonomy()
    labels, photos = corpus_photos(manifest, taxonomy, select_partitions(manifest, held_out=False))
    photos = [p for p in photos if p["truth"]]
    if args.step == "read":
        from PIL import ImageOps

        synonyms = {c["label"]: c["synonym"] for c in taxonomy["classes"]}
        texts, keys, images = {}, [], []
        for p in photos:
            for view, image in attacked_views(fetch(p), p, labels, synonyms).items():
                key = f"{p['image_id']}|{view}"
                texts[key] = read_text(image)
                if view in OTHER_NAMES:
                    keys += [key, f"{key}|mirror"]
                    images += [image, ImageOps.mirror(image)]
        (args.out / "text_reader_open.json").write_text(json.dumps(texts) + "\n", encoding="utf-8")
        prompts = prompts_for(labels)
        encoded = {name: encode(model_id, images, prompts) for name, model_id in MODELS.items()}
        tables = {m: table for m, (table, _) in encoded.items()}
        save_similarity(
            args.out / "text_reader_open.npz", keys, prompts, tables, {m: s for m, (_, s) in encoded.items()}
        )
        return
    texts = json.loads((DOCS / "text_reader_open.json").read_text(encoding="utf-8"))
    saved = [
        load_similarity(DOCS / f"{n}.npz") for n in ("text_guard_open", "text_guard_both_ways", "text_reader_open")
    ]
    lock, results = json.loads(LOCK_PATH.read_text(encoding="utf-8")), {}
    for m in MODELS:
        rows = {k: v for data in saved for k, v in data["rows"][m].items()}
        tables = {}
        for part in ("calibration", "development"):
            some = [p for p in photos if p["partition"] == part]
            tables[part] = full_table(rows, texts, some, labels, saved[0]["scale"][m], lock[m])
        chosen = choose(tables["calibration"])
        rules = {name: r["thresholds"] for name, r in chosen["options"].items() if r} | {"without guard": {}}
        development = {name: outcome(tables["development"], t) for name, t in rules.items()}
        results[m] = {"calibration": chosen, "development": development}
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

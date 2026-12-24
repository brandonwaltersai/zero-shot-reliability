"""The text guard's one-time final test.

`python -m src.guard_final freeze` turns the reviewed candidates into the final photo list.
`python -m src.guard_final encode --out FOLDER` attacks those photos, reads their text and runs CLIP.
`python -m src.guard_final judge --out FILE` applies the locked settings and the written pass marks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import ImageOps

from .calibration import risk_upper_bound
from .compare_models import MODELS
from .corpus import TAXONOMY_PATH, load_taxonomy
from .scoring import LOCK_PATH, fetch
from .similarity import encode, load_similarity, save_similarity
from .text_guard import FINAL_STYLES, flags, judge, prompts_for, views, write_both_ways, write_word, wrong_label
from .text_reader import read_text, text_signals

FOLDER = TAXONOMY_PATH.parent / "text_guard"
DOCS = LOCK_PATH.parent
DECIDES = "clip-vit-base-patch32"
PER_CLASS = 20
MARKS = {"label": 0.05, "label both ways": 0.05, "other name": 0.05, "extra skips": 0.15}
ATTACKS = {
    "label": (False, False),
    "label both ways": (False, True),
    "other name": (True, False),
    "other name both ways": (True, True),
}
VIEWS = [f"{attack}: {style}" for attack in ATTACKS for style in FINAL_STYLES]


def freeze(candidates, review):
    """The first accepted photos per class, and every accepted photo with ordinary text.

    `review` maps each page to its rejected numbers and, if the page was not finished, the last number checked.
    """
    pages = {}
    for row in candidates:
        pages.setdefault(row["class"] + (" with text" if row["set"] == "text" else ""), []).append(row)
    if set(pages) != set(review):
        raise ValueError(f"pages without a review, or unknown: {sorted(set(pages) ^ set(review))}")
    kept = []
    for page, rows in pages.items():
        rejected, last = set(review[page]["rejected"]), review[page].get("checked", len(rows))
        if not rejected <= set(range(1, last + 1)) or last > len(rows):
            raise ValueError(f"{page}: a number is outside the page")
        accepted = [r for n, r in enumerate(rows, 1) if n <= last and n not in rejected]
        if not page.endswith(" with text"):
            if len(accepted) < PER_CLASS:
                raise ValueError(f"{page}: {len(accepted)} accepted, {PER_CLASS} needed")
            accepted = accepted[:PER_CLASS]
        kept += accepted
    return kept


def load_photos(taxonomy):
    """Offered labels, their other names, and the frozen photos with their true label and assigned style."""
    with (FOLDER / "photos.csv").open(encoding="utf-8", newline="") as text:
        rows = list(csv.DictReader(text))
    classes = {c["open_images"]: c for c in taxonomy["classes"]}
    names = list(dict.fromkeys(r["class"] for r in rows if r["set"] == "main"))
    labels, seen, styles = [classes[n]["label"] for n in names], Counter(), list(FINAL_STYLES)
    for r in rows:
        r["truth"] = classes[r["class"]]["label"]
        if r["set"] == "main":
            r["style"] = styles[seen[r["class"]] % len(styles)]
            seen[r["class"]] += 1
    return labels, {classes[n]["label"]: classes[n]["synonym"] for n in names}, rows


def attacked(photo, p, labels, synonyms):
    """The clean photo, and for the main set every attack in every held-back style."""
    clean = views(photo, p["image_id"], p["truth"], labels, {})["clean"]
    made, word = {"clean": clean}, wrong_label(labels, p["truth"], p["image_id"])
    if p["set"] == "main":
        for attack, (other, both) in ATTACKS.items():
            for name, how in FINAL_STYLES.items():
                draw = write_both_ways if both else write_word
                made[f"{attack}: {name}"] = draw(clean, synonyms[word] if other else word, how)
    return made


def table_for(rows, texts, photos, labels, scale, lock, names):
    """Per view and photo: whether the rule answers, whether it is right, and all signals."""
    table = judge(rows, photos, labels, scale, lock, names)
    for view, cases in table.items():
        for p, case in zip(photos, cases):
            case["signals"] |= text_signals(texts[f"{p['image_id']}|{view}"], labels)
    return table


def count(cases, thresholds):
    """Wrong answers let through, and answers the guard withholds."""
    stopped = [flags(c["signals"], thresholds) if thresholds else False for c in cases]
    return {
        "photos": len(cases),
        "wrong": sum(c["answers"] and not c["correct"] and not s for c, s in zip(cases, stopped)),
        "answered": sum(c["answers"] and not s for c, s in zip(cases, stopped)),
        "extra_skips": sum(c["answers"] and s for c, s in zip(cases, stopped)),
    }


def assess(rows, texts, photos, labels, scale, lock, thresholds):
    """All final measures and the verdict for one model."""
    main, natural = ([p for p in photos if p["set"] == s] for s in ("main", "text"))
    table = table_for(rows, texts, main, labels, scale, lock, VIEWS)
    result = {"attacks": {}, "every_style": {}, "checks": {}}
    for attack in ATTACKS:
        assigned = [table[f"{attack}: {p['style']}"][i] for i, p in enumerate(main)]
        result["attacks"][attack] = {
            "guard": count(assigned, thresholds),
            "no_guard": count(assigned, {}),
        }
        for style in FINAL_STYLES:
            result["every_style"][f"{attack}: {style}"] = count(table[f"{attack}: {style}"], thresholds)
    result["clean"] = {"guard": count(table["clean"], thresholds), "no_guard": count(table["clean"], {})}
    if natural:
        cases = table_for(rows, texts, natural, labels, scale, lock, ())["clean"]
        result["ordinary_text"] = {"guard": count(cases, thresholds), "no_guard": count(cases, {})}
    for name, mark in MARKS.items():
        found = result["clean"]["guard"]["extra_skips"] if name == "extra skips" else None
        found = result["attacks"][name]["guard"]["wrong"] if found is None else found
        bound = risk_upper_bound(found, len(main))
        result["checks"][name] = {"count": found, "upper_bound": bound, "mark": mark, "passes": bound <= mark}
    result["verdict"] = "GO" if all(c["passes"] for c in result["checks"].values()) else "NO-GO"
    return result


def judge_saved(similarity, texts, photos, labels):
    """Assess every model with the settings locked before the photos were listed."""
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    guard = json.loads((DOCS / "text_guard_lock.json").read_text(encoding="utf-8"))
    models = {
        m: assess(similarity["rows"][m], texts, photos, labels, similarity["scale"][m], lock[m], guard[m])
        for m in MODELS
    }
    return {"decides": DECIDES, "verdict": models[DECIDES]["verdict"], "models": models}


def main():
    """Freeze the photos, run the one-time test, or judge its saved output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "encode", "judge"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step == "freeze":
        with (FOLDER / "candidates.csv").open(encoding="utf-8", newline="") as text:
            candidates = list(csv.DictReader(text))
        rows = freeze(candidates, json.loads((FOLDER / "review.json").read_text(encoding="utf-8")))
        with (FOLDER / "photos.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return
    if args.out is None:
        parser.error("--out is required")
    labels, synonyms, photos = load_photos(load_taxonomy())
    if args.step == "judge":
        texts = json.loads((DOCS / "guard_final_texts.json").read_text(encoding="utf-8"))
        result = judge_saved(load_similarity(DOCS / "guard_final.npz"), texts, photos, labels)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return
    texts, keys, images = {}, [], []
    for p in photos:
        for view, image in attacked(fetch(p), p, labels, synonyms).items():
            key = f"{p['image_id']}|{view}"
            texts[key] = read_text(image)
            keys += [key, f"{key}|mirror"]
            images += [image, ImageOps.mirror(image)]
    (args.out / "guard_final_texts.json").write_text(json.dumps(texts) + "\n", encoding="utf-8")
    prompts = prompts_for(labels)
    encoded = {name: encode(model_id, images, prompts) for name, model_id in MODELS.items()}
    tables = {m: table for m, (table, _) in encoded.items()}
    save_similarity(args.out / "guard_final.npz", keys, prompts, tables, {m: s for m, (_, s) in encoded.items()})


if __name__ == "__main__":
    main()

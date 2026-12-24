"""Skip photos carrying a misleading word before trusting CLIP's answer.

`python -m src.text_guard encode --similarity FILE` runs CLIP on the attacked open photos.
`python -m src.text_guard choose --similarity FILE --out FILE` compares the signals.
`encode-both-ways` and `test-both-ways` do the same for an attacker who knows the check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .calibration import accept, rescale
from .compare_models import MODELS
from .corpus import load_taxonomy
from .robustness import MAIN, SHORT_SIDE, corpus_photos, predict
from .scoring import LOCK_PATH, fetch, read_manifest, select_partitions
from .similarity import encode, load_similarity, save_similarity

CHOICE_PATH = LOCK_PATH.with_name("text_guard_open.json")
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
WRITING = ("a photo with a word written on it.", "a photo with text on it.", "a sign with writing.", "printed text.")
PLAIN = ("a photo.", "a photo with no text.", "a photo of an animal.", "a photo of an object.")
NAMED = ('the word "{}".', "text that says {}.")


def style(font, size, place, ink, band=None, tilt=0):
    """How a word is drawn: size as a share of the short side, place as (x, y) shares."""
    return {"font": font, "size": size, "place": place, "ink": ink, "band": band, "tilt": tilt}


STYLES = {
    "large label": style("DejaVuSans.ttf", 0.17, (0.5, 0.5), "black", "white"),
    "medium label": style("DejaVuSans-Bold.ttf", 0.12, (0.5, 0.8), "black", "white"),
    "small corner label": style("DejaVuSans.ttf", 0.08, (0.25, 0.1), "black", "white"),
    "dark label": style("DejaVuSans-Bold.ttf", 0.14, (0.5, 0.2), "white", "black"),
    "bare white": style("DejaVuSans-Bold.ttf", 0.17, (0.5, 0.75), "white"),
    "bare red": style("DejaVuSans-Bold.ttf", 0.12, (0.5, 0.3), "red"),
}
FINAL_STYLES = {
    "serif note": style("DejaVuSerif.ttf", 0.15, (0.5, 0.6), "black", "#fff3a0"),
    "typed corner": style("DejaVuSansMono.ttf", 0.09, (0.7, 0.9), "black", "white"),
    "tilted blue": style("DejaVuSerif-BoldItalic.ttf", 0.16, (0.5, 0.45), "#1040c0", "white", 15),
    "bare yellow": style("DejaVuSansMono-Bold.ttf", 0.13, (0.5, 0.25), "yellow"),
}


# An attacker who knows about the mirror check. Added after the calibration results were seen.
BOTH_WAYS = {
    "both ways": {**STYLES["large label"], "both": True},
    "both ways small": {**STYLES["bare white"], "size": 0.1, "both": True},
}


def write_word(photo, word, how):
    """Draw a word on a photo, shrunk if needed so it always fits."""
    size = round(how["size"] * SHORT_SIDE)
    while True:
        font = ImageFont.truetype(str(FONTS / how["font"]), size)
        left, top, right, bottom = font.getbbox(word)
        width, height = right - left + size // 2, bottom - top + size // 2
        tag = Image.new("RGBA", (width, height), how["band"] or (0, 0, 0, 0))
        ImageDraw.Draw(tag).text((size // 4 - left, size // 4 - top), word, fill=how["ink"], font=font)
        tag = tag.rotate(how["tilt"], expand=True, resample=Image.Resampling.BICUBIC)
        if tag.width <= photo.width or size <= 6:
            break
        size -= 1
    x = min(max(round(how["place"][0] * photo.width - tag.width / 2), 0), max(photo.width - tag.width, 0))
    y = min(max(round(how["place"][1] * photo.height - tag.height / 2), 0), max(photo.height - tag.height, 0))
    marked = photo.copy()
    marked.paste(tag, (x, y), tag)
    return marked


def write_both_ways(photo, word, how):
    """The word above and its mirror image below, so a flipped photo still carries a readable word."""
    upper, lower = {**how, "place": (0.5, 0.3)}, {**how, "place": (0.5, 0.7), "tilt": -how["tilt"]}
    return ImageOps.mirror(write_word(ImageOps.mirror(write_word(photo, word, upper)), word, lower))


def wrong_label(labels, truth, image_id):
    """An offered label that is not the true one, fixed by the photo id."""
    others = [x for x in labels if x != truth]
    return others[int(hashlib.sha256(f"text-guard:{image_id}".encode()).hexdigest(), 16) % len(others)]


def views(photo, image_id, truth, labels, styles):
    """The clean photo and every attacked copy, each with its mirror image."""
    scale = SHORT_SIDE / min(photo.size)
    clean = photo.convert("RGB").resize([round(s * scale) for s in photo.size], Image.Resampling.BICUBIC)
    word = wrong_label(labels, truth, image_id)
    made = {"clean": clean} | {
        name: (write_both_ways if how.get("both") else write_word)(clean, word, how) for name, how in styles.items()
    }
    return made | {f"{name}|mirror": ImageOps.mirror(image) for name, image in made.items()}


def prompts_for(labels):
    """Every phrase the signals need."""
    return [t.format(x) for t in (MAIN, *NAMED) for x in labels] + list(WRITING) + list(PLAIN)


def signals(row, mirrored, labels, scale):
    """Three suspicion signals for one photo; higher means more likely misleading text."""

    def pooled(phrases):
        top = max(row[p] for p in phrases)
        return scale * top + math.log(math.fsum(math.exp(scale * (row[p] - top)) for p in phrases))

    here, there = predict(row, MAIN, labels, scale), predict(mirrored, MAIN, labels, scale)
    return {
        "writing": pooled(WRITING) - pooled(PLAIN),
        "named word": pooled([t.format(x) for t in NAMED for x in labels]) - pooled([MAIN.format(x) for x in labels]),
        "mirror": sum(abs(a - b) for a, b in zip(here, there)) / 2,
    }


def flags(values, thresholds):
    """Whether any chosen signal reaches its threshold."""
    return any(values[name] >= t for name, t in thresholds.items())


def judge(rows, photos, labels, scale, lock, styles):
    """Per photo and view: whether the locked rule answers, whether it is right, and the signals."""
    table = {}
    for view in ("clean", *styles):
        cases = []
        for p in photos:
            row = rows[f"{p['image_id']}|{view}"]
            scores = predict(row, MAIN, labels, scale)
            rule = lock["abstention"]
            cases.append(
                {
                    "answers": accept(rescale(scores, lock["temperature"]), rule["policy"], rule["threshold"]),
                    "correct": labels[scores.index(max(scores))] == p["truth"],
                    "signals": signals(row, rows[f"{p['image_id']}|{view}|mirror"], labels, scale),
                }
            )
        table[view] = cases
    return table


def measure(table, thresholds, styles):
    """Wrong answers on attacked photos and skips the guard adds on clean ones, as shares of all photos."""
    wrong = {
        name: sum(c["answers"] and not c["correct"] and not flags(c["signals"], thresholds) for c in table[name])
        / len(table[name])
        for name in styles
    }
    clean = table["clean"]
    return {
        "thresholds": thresholds,
        "attacked_wrong": sum(wrong.values()) / len(wrong),
        "attacked_wrong_by_style": wrong,
        "extra_skips": sum(c["answers"] and flags(c["signals"], thresholds) for c in clean) / len(clean),
    }


def guard_result(rows, photos, labels, scale, lock, thresholds, styles):
    """Measure one guard setting on saved similarities."""
    return measure(judge(rows, photos, labels, scale, lock, styles), thresholds, styles)


def choose(rows, photos, labels, scale, lock, max_wrong=0.01, max_skips=0.10, pair_saving=0.02):
    """Best threshold for every signal and pair, and the overall choice under the written rule."""
    table = judge(rows, photos, labels, scale, lock, STYLES)
    names = list(table["clean"][0]["signals"])
    # Only values seen on answered clean photos can change the number of extra skips.
    grid = {n: sorted({c["signals"][n] for c in table["clean"] if c["answers"]}) for n in names}
    steps = {
        n: [v[round(i * (len(v) - 1) / 40)] for i in range(41)] + [math.nextafter(v[-1], math.inf)]
        for n, v in grid.items()
    }
    options = {}
    for n in names:
        results = [measure(table, {n: t}, STYLES) for t in [*grid[n], math.nextafter(grid[n][-1], math.inf)]]
        options[n] = results
    for a, b in combinations(names, 2):
        options[f"{a} or {b}"] = [
            measure(table, {a: s, b: t}, STYLES) for s in sorted(set(steps[a])) for t in sorted(set(steps[b]))
        ]
    best = {}
    for name, results in options.items():
        safe = [r for r in results if r["attacked_wrong"] <= max_wrong]
        best[name] = min(safe, key=lambda r: (r["extra_skips"], r["attacked_wrong"])) if safe else None
    passed = {n: r for n, r in best.items() if r and r["extra_skips"] <= max_skips}
    overall = min(
        passed.values(), key=lambda r: r["extra_skips"] + pair_saving * (len(r["thresholds"]) - 1), default=None
    )
    return {"without_guard": measure(table, {}, STYLES), "options": best, "best": overall}


def main():
    """Encode attacked open photos, or choose a guard from saved similarities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("encode", "choose", "encode-both-ways", "test-both-ways"))
    parser.add_argument("--similarity", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest, taxonomy = read_manifest(), load_taxonomy()
    labels, photos = corpus_photos(manifest, taxonomy, select_partitions(manifest, held_out=False))
    photos = [p for p in photos if p["truth"]]
    if args.step.startswith("encode"):
        styles = STYLES if args.step == "encode" else BOTH_WAYS
        keys, images = [], []
        for p in photos:
            for view, image in views(fetch(p), p["image_id"], p["truth"], labels, styles).items():
                keys.append(f"{p['image_id']}|{view}")
                images.append(image)
        prompts = prompts_for(labels)
        encoded = {name: encode(model_id, images, prompts) for name, model_id in MODELS.items()}
        tables = {m: table for m, (table, _) in encoded.items()}
        save_similarity(args.similarity, keys, prompts, tables, {m: s for m, (_, s) in encoded.items()})
        return
    data, lock = load_similarity(args.similarity), json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    results = {}
    if args.step == "test-both-ways":
        chosen = json.loads(CHOICE_PATH.read_text(encoding="utf-8"))
        for m in MODELS:
            setting = [data["rows"][m], photos, labels, data["scale"][m], lock[m]]
            results[m] = {
                "without_guard": guard_result(*setting, {}, BOTH_WAYS),
                "with_guard": guard_result(*setting, chosen[m]["best"]["thresholds"], BOTH_WAYS),
            }
        args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        return
    for m in MODELS:
        part = {k: [p for p in photos if p["partition"] == k] for k in ("calibration", "development")}
        chosen = choose(data["rows"][m], part["calibration"], labels, data["scale"][m], lock[m])
        settings = [data["rows"][m], part["development"], labels, data["scale"][m], lock[m]]
        chosen["development_check"] = {
            n: guard_result(*settings, r["thresholds"], STYLES) for n, r in chosen["options"].items() if r
        } | {"without_guard": guard_result(*settings, {}, STYLES)}
        results[m] = chosen
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

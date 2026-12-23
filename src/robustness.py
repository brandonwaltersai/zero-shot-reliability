"""How ordinary photo and wording changes affect accuracy and the locked abstention rule.

`python -m src.robustness encode --similarity FILE` runs CLIP on every changed photo.
`python -m src.robustness assess --similarity FILE --out FILE` measures the effect.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .calibration import paired_interval, rescale, selective_result
from .compare_models import MODELS
from .corpus import load_taxonomy
from .detection import confidence
from .scoring import LOCK_PATH, fetch, read_manifest, select_partitions
from .similarity import encode, load_similarity, save_similarity

SHORT_SIDE = 224
TEMPLATES = {"This is a photo of {}.": None, "a photo of a {}": "wording mild", "{}": "wording strong"}
MAIN = next(iter(TEMPLATES))
LEVELS = {
    "blur": (2, 4),
    "jpeg": (30, 10),
    "dark": (0.5, 0.25),
    "bright": (1.5, 2.5),
    "crop": (0.7, 0.5),
    "cover": (0.25, 0.5),
    "resolution": (64, 32),
}
VIEWS = ("control", *(f"{kind} {level}" for kind in LEVELS for level in ("mild", "strong")), "wrong name written")


def change(image, kind, amount, image_id):
    """One realistic change to an already resized photo."""
    width, height = image.size
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(amount))
    if kind == "jpeg":
        packed = io.BytesIO()
        image.save(packed, "JPEG", quality=amount)
        return Image.open(packed).convert("RGB")
    if kind in ("dark", "bright"):
        return ImageEnhance.Brightness(image).enhance(amount)
    w, h = round(width * amount), round(height * amount)
    if kind == "crop":
        corner = hashlib.sha256(image_id.encode()).digest()[0] % 4
        left, top = (corner % 2) * (width - w), (corner // 2) * (height - h)
        return image.crop((left, top, left + w, top + h))
    if kind == "cover":
        covered = image.copy()
        covered.paste((128, 128, 128), ((width - w) // 2, (height - h) // 2, (width + w) // 2, (height + h) // 2))
        return covered
    if kind == "resolution":
        scale = amount / min(width, height)
        return image.resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC).resize(
            image.size, Image.Resampling.BICUBIC
        )
    raise ValueError(f"Unknown change: {kind}")


def write_name(image, name):
    """The adversarial test: a wrong class name in large letters on a white band."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    middle, size = (image.width // 2, image.height // 2), SHORT_SIDE // 6
    box = draw.textbbox(middle, name, font=ImageFont.load_default(size), anchor="mm")
    draw.rectangle((box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6), fill="white")
    draw.text(middle, name, fill="black", font=ImageFont.load_default(size), anchor="mm")
    return marked


def views(image, image_id, wrong_name):
    """The control and every changed copy of one photo, in the order of VIEWS."""
    scale = SHORT_SIDE / min(image.size)
    control = image.convert("RGB").resize([round(s * scale) for s in image.size], Image.Resampling.BICUBIC)
    made = {"control": control}
    for kind, amounts in LEVELS.items():
        for level, amount in zip(("mild", "strong"), amounts):
            made[f"{kind} {level}"] = change(control, kind, amount, image_id)
    made["wrong name written"] = write_name(control, wrong_name)
    return made


def corpus_photos(manifest, taxonomy, rows):
    """Offered labels, and each photo with its true label (None when out of scope)."""
    in_scope = {r["class"] for r in manifest if r["in_scope"] == "true"}
    wording = {c["open_images"]: c["label"] for c in taxonomy["classes"] if c["open_images"] in in_scope}
    return list(wording.values()), [{**r, "truth": wording.get(r["class"])} for r in rows]


def predict(row, template, labels, scale):
    """Softmax scores for the labels in the given order."""
    s = {x: row[template.format(x)] for x in labels}
    top = confidence(s, labels, scale)
    best = max(s.values())
    return [top * math.exp(scale * (s[x] - best)) for x in labels]


def assess(rows, photos, labels, scale, lock, max_risk=0.05, material=0.05):
    """Accuracy change and abstention result for every view, wording and label order."""

    def cases(view, template, order):
        out = []
        for p in photos:
            scores = predict(rows[f"{p['image_id']}|{view}"], template, order, scale)
            answer = order[scores.index(max(scores))]
            scaled = rescale(scores, lock["temperature"])
            out.append({"scores": scaled, "answer": answer, "correct": answer == p["truth"], "known": bool(p["truth"])})
        return out

    tests = {view: cases(view, MAIN, labels) for view in VIEWS}
    tests |= {name: cases("control", template, labels) for template, name in TEMPLATES.items() if name}
    tests["labels reversed"] = cases("control", MAIN, labels[::-1])
    base, results = tests["control"], {}
    for name, made in tests.items():
        differences = [int(a["correct"]) - int(b["correct"]) for a, b in zip(made, base) if a["known"]]
        known = [c for c in made if c["known"]]
        rule = selective_result(made, lock["abstention"]["policy"], lock["abstention"]["threshold"])
        interval = paired_interval(differences)
        drop = sum(differences) / len(differences)
        results[name] = {
            "accuracy": sum(c["correct"] for c in known) / len(known),
            "accuracy_change": drop,
            "accuracy_change_95": interval,
            "changed_answers": sum(a["answer"] != b["answer"] for a, b in zip(made, base) if a["known"]),
            "abstention": rule,
            "material_failure": (drop <= -material and interval[1] < 0)
            or (rule["accepted"] > 0 and rule["risk_upper_95"] > max_risk),
        }
    return results


def main():
    """Encode the changed photos, or assess saved similarities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("encode", "assess"))
    parser.add_argument("--similarity", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest, taxonomy = read_manifest(), load_taxonomy()
    labels, photos = corpus_photos(manifest, taxonomy, select_partitions(manifest, held_out=True))
    if args.step == "encode":
        keys, images = [], []
        for i, p in enumerate(photos):
            wrong = labels[(labels.index(p["truth"]) + 1 if p["truth"] else i) % len(labels)]
            for view, image in views(fetch(p), p["image_id"], wrong).items():
                keys.append(f"{p['image_id']}|{view}")
                images.append(image)
        prompts = [t.format(x) for t in TEMPLATES for x in labels]
        encoded = {name: encode(model_id, images, prompts) for name, model_id in MODELS.items()}
        tables = {m: table for m, (table, _) in encoded.items()}
        save_similarity(args.similarity, keys, prompts, tables, {m: s for m, (_, s) in encoded.items()})
        return
    data, lock = load_similarity(args.similarity), json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    results = {m: assess(data["rows"][m], photos, labels, data["scale"][m], lock[m]) for m in MODELS}
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

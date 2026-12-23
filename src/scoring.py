"""Score the frozen corpus with CLIP and save every score.

`python -m src.scoring --out scores.csv` scores the development and calibration photos.
`--held-out` scores the held-out photos and is refused until the settings are locked.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from .compare_models import MODELS
from .corpus import PIXELS_URL, TAXONOMY_PATH, corrupted, label_sets, load_taxonomy
from .zero_shot import run_zero_shot

LOCK_PATH = Path(__file__).resolve().parents[1] / "docs" / "locked_settings.json"
FIELDS = ("image_id", "model", "condition", "scores")


def read_manifest(path=TAXONOMY_PATH.with_name("manifest.csv")):
    """Rows of the frozen manifest."""
    with Path(path).open(encoding="utf-8", newline="") as text:
        return list(csv.DictReader(text))


def select_partitions(manifest, held_out, lock=LOCK_PATH):
    """Photos to score. Held-out photos stay closed until the settings file exists."""
    if held_out and not Path(lock).exists():
        raise PermissionError(f"Held-out photos are closed until {Path(lock).name} is committed")
    return [r for r in manifest if (r["partition"] == "held_out") == held_out]


def plan(manifest, rows, taxonomy):
    """One job per photo and condition, with its labels and accepted answers."""
    in_scope = {r["class"] for r in manifest if r["in_scope"] == "true"}
    active = [c for c in taxonomy["classes"] if c["open_images"] in in_scope]
    jobs = []
    for row in rows:
        if row["in_scope"] == "true":
            sets = label_sets(active, row["class"])
            sets |= {kind: sets["coarse_complete"] for kind in ("blur", "jpeg")}
        else:
            sets = {"coarse_complete": ([c["label"] for c in active], [])}
        jobs += [
            {"image_id": row["image_id"], "condition": name, "labels": labels, "expected": expected}
            for name, (labels, expected) in sets.items()
        ]
    return jobs


def write_scores(path, results):
    """Save scores in label order; labels are rebuilt from the taxonomy when reading."""
    with Path(path).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({**r, "scores": " ".join(f"{s:.7g}" for s in r["scores"])})


def read_scores(path, manifest, taxonomy):
    """Saved scores joined to their partition, true label and correctness."""
    photos = {r["image_id"]: r for r in manifest}
    with Path(path).open(encoding="utf-8", newline="") as text:
        saved = list(csv.DictReader(text))
    used = {s["image_id"] for s in saved}
    jobs = plan(manifest, [r for r in manifest if r["image_id"] in used], taxonomy)
    known = {(j["image_id"], j["condition"]): j for j in jobs}
    cases = []
    for s in saved:
        job = known[s["image_id"], s["condition"]]
        scores = [float(x) for x in s["scores"].split()]
        if len(scores) != len(job["labels"]):
            raise ValueError(f"{s['image_id']} {s['condition']}: score count does not match the labels")
        answers = [i for i, label in enumerate(job["labels"]) if label in job["expected"]]
        cases.append(
            {
                "image_id": s["image_id"],
                "model": s["model"],
                "condition": s["condition"],
                "partition": photos[s["image_id"]]["partition"],
                "class": photos[s["image_id"]]["class"],
                "in_scope": photos[s["image_id"]]["in_scope"] == "true",
                "scores": scores,
                "true": answers[0] if answers else None,
                "correct": scores.index(max(scores)) in answers,
            }
        )
    return cases


def fetch(row):
    """Download one photo, retrying dropped connections, and confirm it is the reviewed file."""
    with requests.Session() as session:
        for prefix in ("https://", "http://"):
            session.mount(prefix, HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1)))
        response = session.get(PIXELS_URL.format(**row), timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != row["sha256"]:
        raise ValueError(f"{row['image_id']} no longer matches the manifest")
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def main():
    """Score the open partitions, or the held-out one once settings are locked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    manifest, taxonomy = read_manifest(), load_taxonomy()
    rows = select_partitions(manifest, args.held_out)
    results = []
    for row in rows:
        clean = fetch(row)
        views = corrupted(clean, taxonomy["corruptions"])
        for job in plan(manifest, [row], taxonomy):
            for model, model_id in MODELS.items():
                table = run_zero_shot(views.get(job["condition"], clean), job["labels"], model_id=model_id)
                by_label = dict(zip(table["label"], table["score"]))
                results.append({**job, "model": model, "scores": [by_label[x] for x in job["labels"]]})
    write_scores(args.out, results)


if __name__ == "__main__":
    main()

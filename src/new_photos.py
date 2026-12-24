"""List new photos for the text guard's final test, for review by eye.

`python -m src.new_photos --out FOLDER` writes candidates.csv and prints how many photos exist.
`python -m src.new_photos --review FOLDER` turns that list into numbered thumbnail pages.
No model is run here, so the choice cannot depend on what CLIP or the text reader finds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from .corpus import IMAGE_URLS, LABEL_URLS, NAMES_URL, PIXELS_URL, REJECTED_PATH, TABLES
from .corpus import dhash, download, hash_distance, load_taxonomy, read_tables, rejection, review_page, verified_labels
from .scoring import read_manifest

SEED = "zero-shot-reliability-text-guard-v1"
ALL_NAMES_URL = f"{TABLES}/v7/oidv7-class-descriptions.csv"
TEXT_CLASSES = (
    "Text,Font,Signage,Sign,Street sign,Traffic sign,Stop sign,Billboard,Poster,Banner,Neon sign,Logo,"
    "Advertising,Vehicle registration plate,Handwriting,Graffiti"
).split(",")
MAIN_CANDIDATES = {"Laptop": 80, "Elephant": 32}
OTHER_CANDIDATES, TEXT_CANDIDATES = 25, 14


def candidates(taxonomy, active, text_names, present, absent, metadata, used, fetch):
    """Seeded candidates for both sets: new photographers only, no near duplicates.

    `used` holds the corpus rows and the rejected ids, which cannot return.
    """
    ordered = sorted(present, key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest())
    authors, prints = {r["author_url"] for r in used["rows"]}, [r["dhash"] for r in used["rows"]]
    gone = {r["image_id"] for r in used["rows"]} | set(used["rejected"])
    rows, census = [], {}
    for group in ("main", "text"):
        for name in active:
            limit = TEXT_CANDIDATES if group == "text" else MAIN_CANDIDATES.get(name, OTHER_CANDIDATES)
            counts, picked = Counter(), 0
            for image_id in ordered:
                found = present[image_id]
                if name not in found or image_id in gone or (group == "text" and not found & text_names):
                    continue
                meta = metadata.get(image_id)
                if rejection(
                    meta, name, active, found - text_names, absent[image_id] - text_names, taxonomy["ancestors"]
                ):
                    continue
                if meta["AuthorProfileURL"] in authors:
                    continue
                counts["available"] += 1
                if picked == limit:
                    continue
                data = fetch(meta["Subset"], image_id)
                fingerprint = dhash(data)
                if any(hash_distance(p, fingerprint) <= taxonomy["near_duplicate_distance"] for p in prints):
                    continue
                picked += 1
                gone.add(image_id)
                authors.add(meta["AuthorProfileURL"])
                prints.append(fingerprint)
                rows.append(
                    {
                        "image_id": image_id,
                        "subset": meta["Subset"],
                        "class": name,
                        "set": group,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "dhash": fingerprint,
                        "source_url": meta["OriginalLandingURL"],
                        "license": meta["License"],
                        "author": " ".join(meta["Author"].split()),
                        "author_url": meta["AuthorProfileURL"],
                        "title": " ".join(meta["Title"].split()),
                    }
                )
            census[f"{group}: {name}"] = dict(counts, listed=picked)
    return rows, census


def write_pages(folder, taxonomy):
    """One page per class, then one page of photos with ordinary text; numbering restarts per class."""
    with (folder / "candidates.csv").open(encoding="utf-8", newline="") as text:
        rows = list(csv.DictReader(text))
    wording = {c["open_images"]: c["label"] for c in taxonomy["classes"]}
    names = list(dict.fromkeys(r["class"] for r in rows))
    labels, text_parts = [wording[n] for n in names], []
    for name in names:
        page = review_page(name, [r for r in rows if r["class"] == name and r["set"] == "main"], labels, wording[name])
        (folder / f"{wording[name]}.md").write_text(page, encoding="utf-8")
        group = [r for r in rows if r["class"] == name and r["set"] == "text"]
        if group:
            page = review_page(f"{name} with text", group, labels, wording[name])
            text_parts.append(page.replace(f"a real {name} with text,", f"a real {name}, has no readable writing,"))
    (folder / "with-text.md").write_text("\n".join(text_parts), encoding="utf-8")


def main():
    """List the candidates from the live tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        write_pages(args.review, load_taxonomy())
        return
    taxonomy, corpus = load_taxonomy(), read_manifest()
    active = list(dict.fromkeys(r["class"] for r in corpus if r["in_scope"] == "true"))
    names = []
    for url, wanted in ((NAMES_URL, None), (ALL_NAMES_URL, set(TEXT_CLASSES))):
        with download(url) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
            names += [(row[0], row[1]) for row in csv.reader(text) if wanted is None or row[1] in wanted]
    text_names = {name for _, name in names} & set(TEXT_CLASSES)
    print("TEXT CLASSES FOUND", sorted(text_names))
    wider = {**taxonomy, "out_of_scope": [*taxonomy["out_of_scope"], *text_names]}
    wider["ancestors"] = {**taxonomy["ancestors"], **{n: [] for n in text_names}}
    present, absent = verified_labels(wider, names, read_tables(LABEL_URLS))
    metadata = {r["ImageID"]: r for r in read_tables(IMAGE_URLS) if r["ImageID"] in present}

    def fetch(subset, image_id):
        with download(PIXELS_URL.format(subset=subset, image_id=image_id)) as image:
            return image.read()

    used = {"rows": corpus, "rejected": json.loads(REJECTED_PATH.read_text(encoding="utf-8"))}
    rows, census = candidates(taxonomy, active, text_names, present, absent, metadata, used, fetch)
    print("CENSUS", json.dumps(census, indent=1))
    with (args.out / "candidates.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

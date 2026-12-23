"""Build and check the versioned evaluation corpus from Open Images human-verified labels.

`python -m src.corpus --out manifest.csv` downloads the published tables, selects images
by the rules in corpus/taxonomy.json and writes a manifest. No model is run here, so
selection cannot depend on what CLIP predicts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import requests
from PIL import Image

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "corpus" / "taxonomy.json"
PARTITIONS = ("development", "calibration", "held_out")
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
TABLES = "https://storage.googleapis.com/openimages"
NAMES_URL = f"{TABLES}/v7/oidv7-class-descriptions-boxable.csv"
LABEL_URLS = [f"{TABLES}/v7/oidv7-{s}-annotations-human-imagelabels.csv" for s in ("val", "test")]
IMAGE_URLS = [f"{TABLES}/2018_04/{s}/{s}-images-with-rotation.csv" for s in ("validation", "test")]
PIXELS_URL = "https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg"


class Shortfall(ValueError):
    """Classes that cannot meet their quota; `census` holds the counts for every class."""

    def __init__(self, names, census):
        super().__init__("; ".join(f"{n}: {census[n]['selected']} usable images" for n in names) + " (below quota)")
        self.census = census


def load_taxonomy(path=TAXONOMY_PATH):
    """Read the class list, quotas and label wording."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def label_sets(active, name):
    """Candidate labels and accepted answers for one class under every test condition.

    Accepted answers are fixed here, before any model output exists. An omitted set keeps
    its accepted answer, which is then absent from the labels: that makes it out of scope.
    """
    entry = next(c for c in active if c["open_images"] == name)
    label, coarse = entry["label"], [c["label"] for c in active]
    broader = list(dict.fromkeys(c["broader"] for c in active))
    return {
        "coarse_complete": (coarse, [label]),
        "coarse_omitted": ([x for x in coarse if x != label], [label]),
        "near_complete": ([label] + entry["near"], [label]),
        "near_omitted": (list(entry["near"]), [label]),
        "overlap": (coarse + broader, [label, entry["broader"]]),
        "synonym": ([c["synonym"] for c in active], [entry["synonym"]]),
    }


def dhash(data):
    """64-bit difference hash of an encoded image, as hex."""
    small = Image.open(io.BytesIO(data)).convert("L").resize((9, 8))
    px = small.tobytes()
    bits = [px[r * 9 + c] > px[r * 9 + c + 1] for r in range(8) for c in range(8)]
    return f"{sum(bit << i for i, bit in enumerate(bits)):016x}"


def hash_distance(a, b):
    """Number of differing bits between two hex hashes."""
    return (int(a, 16) ^ int(b, 16)).bit_count()


def verified_labels(taxonomy, names, rows):
    """Map each image to its human-verified present and absent class names."""
    wanted = {c["open_images"] for c in taxonomy["classes"]} | set(taxonomy["out_of_scope"])
    wanted |= {a for n in wanted for a in taxonomy["ancestors"][n]}
    by_id = {label_id: name for label_id, name in names if name in wanted}
    missing = wanted - set(by_id.values())
    if missing:
        raise ValueError(f"Classes not in the Open Images list: {sorted(missing)}")
    present, absent = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["LabelName"] in by_id:
            target = {1.0: present, 0.0: absent}[float(row["Confidence"])]
            target[row["ImageID"]].add(by_id[row["LabelName"]])
    return present, absent


def rejection(meta, name, active, present, absent, ancestors):
    """Why this image cannot represent `name`, or None if it can."""
    others = [n for n in active if n != name]
    if present & absent or absent & {name, *ancestors[name]}:
        return "conflicting labels"
    if present & set(others):
        return "another class present"
    if any(not absent & {n, *ancestors[n]} for n in others):
        return "absence not verified"
    if meta is None:
        return "no metadata"
    if meta["License"] != LICENSE:
        return "licence"
    if not meta["AuthorProfileURL"]:
        return "no author"
    if meta["Rotation"] not in ("0", "0.0"):
        return "rotation"
    return None


def build(taxonomy, names, label_rows, image_rows, fetch):
    """Select the corpus and return (manifest rows, census).

    `fetch(subset, image_id)` returns image bytes. Candidates are visited in a seeded hash
    order. A class that misses its quota is replaced by the next unused reserve class.
    """
    present, absent = verified_labels(taxonomy, names, label_rows)
    metadata = {r["ImageID"]: r for r in image_rows if r["ImageID"] in present}
    ordered = sorted(present, key=lambda i: hashlib.sha256(f"{taxonomy['seed']}:{i}".encode()).hexdigest())
    size = taxonomy["active_classes"]
    active = [c["open_images"] for c in taxonomy["classes"][:size]]
    reserves = [c["open_images"] for c in taxonomy["classes"][size:]]
    cache, census = {}, {}

    def select(name, in_scope, taken):
        quota = taxonomy["quota"]["in_scope" if in_scope else "out_of_scope"]
        slots = [p for p in PARTITIONS for _ in range(quota[p])]
        counts, picked = Counter(), []
        for image_id in ordered:
            if name not in present[image_id]:
                continue
            counts["verified present"] += 1
            meta = metadata.get(image_id)
            reason = rejection(meta, name, active, present[image_id], absent[image_id], taxonomy["ancestors"])
            if reason:
                counts[reason] += 1
                continue
            counts["eligible"] += 1
            if len(picked) == len(slots):
                continue
            if any(r["author_url"] == meta["AuthorProfileURL"] for r in taken + picked):
                counts["author already used"] += 1
                continue
            if image_id not in cache:
                data = fetch(meta["Subset"], image_id)
                cache[image_id] = (hashlib.sha256(data).hexdigest(), dhash(data))
            sha256, fingerprint = cache[image_id]
            if any(
                hash_distance(r["dhash"], fingerprint) <= taxonomy["near_duplicate_distance"] for r in taken + picked
            ):
                counts["near duplicate"] += 1
                continue
            picked.append(
                {
                    "image_id": image_id,
                    "subset": meta["Subset"],
                    "class": name,
                    "in_scope": str(in_scope).lower(),
                    "partition": slots[len(picked)],
                    "sha256": sha256,
                    "dhash": fingerprint,
                    "source_url": meta["OriginalLandingURL"],
                    "license": meta["License"],
                    "author": meta["Author"],
                    "author_url": meta["AuthorProfileURL"],
                    "title": meta["Title"],
                }
            )
        census[name] = dict(counts, selected=len(picked))
        if len(picked) < len(slots):
            short.append(name)
        return picked

    while True:
        rows, short = [], []
        for name in active:
            rows += select(name, True, rows)
        for name in taxonomy["out_of_scope"]:
            rows += select(name, False, rows)
        if short:
            if len(short) > len(reserves) or not set(short) <= set(active):
                raise Shortfall(short, census)
            for name in short:
                print(f"{name} has {census[name]['selected']} usable images; replaced by {reserves[0]}")
                active[active.index(name)] = reserves.pop(0)
            continue
        check_manifest(rows, taxonomy)
        return rows, census


def check_manifest(rows, taxonomy):
    """Raise unless quotas are exact and no image, author or near-duplicate repeats."""
    found = Counter((r["class"], r["in_scope"], r["partition"]) for r in rows)
    classes = {(r["class"], r["in_scope"]) for r in rows}
    quota = {"true": taxonomy["quota"]["in_scope"], "false": taxonomy["quota"]["out_of_scope"]}
    expected = {(name, scope, p): quota[scope][p] for name, scope in classes for p in PARTITIONS}
    sizes = Counter(scope for _, scope in classes)
    if found != expected or sizes != {"true": taxonomy["active_classes"], "false": len(taxonomy["out_of_scope"])}:
        raise ValueError(f"Manifest does not match the quota: {dict(found)}")
    for field in ("image_id", "author_url", "sha256"):
        repeated = [v for v, n in Counter(r[field] for r in rows).items() if n > 1]
        if repeated:
            raise ValueError(f"Repeated {field}: {repeated}")
    for a, b in combinations(rows, 2):
        if hash_distance(a["dhash"], b["dhash"]) <= taxonomy["near_duplicate_distance"]:
            raise ValueError(f"Near duplicates: {a['image_id']} and {b['image_id']}")


def download(url):
    """GET a URL into a rewound temporary file, raising on any HTTP error."""
    out = tempfile.TemporaryFile()
    with requests.get(url, timeout=60, stream=True) as response:
        response.raise_for_status()
        for chunk in response.iter_content(1 << 20):
            out.write(chunk)
    out.seek(0)
    return out


def read_tables(urls):
    """Yield dict rows from published CSV tables."""
    for url in urls:
        with download(url) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
            yield from csv.DictReader(text)


def main():
    """Build the manifest from the live tables and print the census either way."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def fetch(subset, image_id):
        with download(PIXELS_URL.format(subset=subset, image_id=image_id)) as image:
            return image.read()

    with download(NAMES_URL) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
        names = [(row[0], row[1]) for row in csv.reader(text)]
    try:
        rows, census = build(load_taxonomy(), names, read_tables(LABEL_URLS), read_tables(IMAGE_URLS), fetch)
    except Shortfall as short:
        print("CENSUS", json.dumps(short.census, indent=1))
        raise
    print("CENSUS", json.dumps(census, indent=1))
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

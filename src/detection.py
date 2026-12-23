"""Signals for noticing that the right answer is not among the offered labels.

`python -m src.detection --similarity docs/similarity_open.npz --out docs/detection_open.json`
repeats the analysis on the open partitions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .compare_models import MODELS
from .corpus import load_taxonomy
from .scoring import plan, read_manifest
from .similarity import load_similarity

SIGNALS = ("confidence", "similarity", "open vocabulary share", "strict vocabulary share")


def build_vocabulary(names, taxonomy, strict):
    """General words that compete with the offered labels; parent categories never do.

    The strict version also drops every name sharing a word with a corpus class.
    """
    parents = {a for chain in taxonomy["ancestors"].values() for a in chain}
    classes = [t for c in taxonomy["classes"] for t in (c["open_images"], c["label"])] + taxonomy["out_of_scope"]
    banned = {word for name in classes for word in name.lower().split()} if strict else set()
    return [n for n in names if n not in parents and not banned & set(n.lower().split())]


def top_similarity(similarity, offered):
    """Raw similarity of the best offered label."""
    return max(similarity[label] for label in offered)


def confidence(similarity, offered, scale):
    """Top softmax score over the offered labels: the baseline."""
    top = top_similarity(similarity, offered)
    return 1 / math.fsum(math.exp(scale * (similarity[x] - top)) for x in offered)


def share(similarity, offered, vocabulary, scale):
    """Share of softmax weight the offered labels keep against the vocabulary."""
    same = {x.lower() for x in offered}
    rivals = [similarity[w] for w in vocabulary if w.lower() not in same]
    top = max(top_similarity(similarity, offered), max(rivals))
    ours = math.fsum(math.exp(scale * (similarity[x] - top)) for x in offered)
    return ours / (ours + math.fsum(math.exp(scale * (r - top)) for r in rivals))


def wins(positive, negative):
    """Pairwise comparison table: 1 where the answerable case scores higher, 0.5 on ties."""
    a, b = np.asarray(positive, float)[:, None], np.asarray(negative, float)[None, :]
    return (a > b) + 0.5 * (a == b)


def auroc(positive, negative):
    """Chance that a random answerable case scores above a random unanswerable one."""
    return float(wins(positive, negative).mean())


def paired_auroc_interval(new, old, positive_photos, negative_photos, draws=10000, seed=20261223):
    """95% bootstrap interval of AUROC(new) - AUROC(old), resampling whole photos."""
    difference = wins(*new) - wins(*old)
    photos = sorted(set(positive_photos) | set(negative_photos))
    place = {p: i for i, p in enumerate(photos)}
    counts = np.random.default_rng(seed).multinomial(len(photos), [1 / len(photos)] * len(photos), size=draws)
    a = counts[:, [place[p] for p in positive_photos]].astype(float)
    b = counts[:, [place[p] for p in negative_photos]].astype(float)
    values = ((a @ difference) * b).sum(axis=1) / (a.sum(axis=1) * b.sum(axis=1))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def keep_threshold(values, keep):
    """Highest threshold that still accepts at least the `keep` share of these values."""
    ordered = sorted(values, reverse=True)
    return ordered[math.ceil(keep * len(ordered)) - 1]


def comparisons(jobs):
    """Answerable and unanswerable jobs for the two planned comparisons."""
    by = {c: [j for j in jobs if j["condition"] == c] for c in {j["condition"] for j in jobs}}
    main_labels, outside = (
        [j for j in by["coarse_complete"] if bool(j["expected"]) == known] for known in (True, False)
    )
    return {
        "similar labels": (by["near_complete"], by["near_omitted"]),
        "main labels": (main_labels, by["coarse_omitted"] + outside),
    }


def analyse(data, manifest, taxonomy, partition, keep=0.9, locked=None):
    """AUROC of every signal on both comparisons, and what one threshold per signal lets through.

    Thresholds keep `keep` of answerable cases, unless `locked` gives them as {model: {signal: threshold}}.
    """
    jobs = plan(manifest, [r for r in manifest if r["partition"] == partition], taxonomy)
    offered = {label for j in jobs for label in j["labels"]}
    names = [t for t in data["texts"] if t not in offered]
    vocabulary = {strict: build_vocabulary(names, taxonomy, strict) for strict in (False, True)}
    results = {"vocabulary_size": {"open": len(vocabulary[False]), "strict": len(vocabulary[True])}}
    for model in MODELS:
        rows, scale = data["rows"][model], data["scale"][model]
        measure = {
            "confidence": lambda s, o: confidence(s, o, scale),
            "similarity": top_similarity,
            "open vocabulary share": lambda s, o: share(s, o, vocabulary[False], scale),
            "strict vocabulary share": lambda s, o: share(s, o, vocabulary[True], scale),
        }
        values, result = {}, {}
        for comparison, sides in comparisons(jobs).items():
            photos = [[j["image_id"] for j in side] for side in sides]
            for name in SIGNALS:
                values[comparison, name] = [
                    [measure[name](rows[j["image_id"]], j["labels"]) for j in side] for side in sides
                ]
            base = values[comparison, "confidence"]
            result[comparison] = {
                name: {
                    "auroc": auroc(*values[comparison, name]),
                    "gain_over_confidence_95": paired_auroc_interval(values[comparison, name], base, *photos),
                }
                for name in SIGNALS
            }
        for name in SIGNALS:
            answerable = [v for c in comparisons(jobs) for v in values[c, name][0]]
            threshold = locked[model][name] if locked else keep_threshold(answerable, keep)
            for comparison in comparisons(jobs):
                good, bad = (np.mean(np.asarray(side) >= threshold) for side in values[comparison, name])
                result[comparison][name] |= {
                    "threshold": threshold,
                    "answerable_kept": good,
                    "unanswerable_let_through": bad,
                }
        results[model] = result
    return results


def main():
    """Analyse saved open-partition similarities and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--similarity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, manifest, taxonomy = load_similarity(args.similarity), read_manifest(), load_taxonomy()
    results = {p: analyse(data, manifest, taxonomy, p) for p in ("calibration", "development")}
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

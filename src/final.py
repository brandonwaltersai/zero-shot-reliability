"""Lock every setting, then judge the held-out photos once.

`python -m src.final lock` writes docs/locked_settings.json from the open photos.
`python -m src.final judge` applies those settings to the saved held-out scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .calibration import choose_settings, rescale, selective_result, summarize
from .compare_models import MODELS
from .corpus import load_taxonomy
from .detection import analyse
from .scoring import LOCK_PATH, read_manifest, read_scores
from .similarity import load_similarity

DOCS = LOCK_PATH.parent
DETECTOR = "strict vocabulary share"
CONDITIONS = ("coarse_complete", "near_complete", "overlap", "synonym", "blur", "jpeg")
MAX_RISK, MIN_COVERAGE = 0.05, 0.70


def build_lock(scores, similarity, manifest, taxonomy):
    """Every setting per model, chosen on the calibration photos; no qualifying rule is stored as None."""
    detection = analyse(similarity, manifest, taxonomy, "calibration")
    lock = {}
    for model in MODELS:
        settings = choose_settings(scores, model, MAX_RISK, MIN_COVERAGE)
        policy = settings["policy"]
        lock[model] = {
            "temperature": settings["temperature"],
            "abstention": policy and {k: policy[k] for k in ("policy", "threshold")},
            "detector": {
                "signal": DETECTOR,
                "thresholds": {name: v["threshold"] for name, v in detection[model]["similar labels"].items()},
            },
        }
    return lock


def by_class(cases):
    """Correct and total per class; descriptive only, the groups are small."""
    table = defaultdict(lambda: {"correct": 0, "photos": 0})
    for c in cases:
        table[c["class"]]["correct"] += c["correct"]
        table[c["class"]]["photos"] += 1
    return dict(sorted(table.items()))


def evaluate(scores, similarity, manifest, taxonomy, lock, partition):
    """Every planned measure and verdict for one partition, with nothing fitted."""
    locked = {m: lock[m]["detector"]["thresholds"] for m in MODELS}
    detection = analyse(similarity, manifest, taxonomy, partition, locked=locked)
    results = {}
    for model in MODELS:
        temperature, rule = lock[model]["temperature"], lock[model]["abstention"]
        mine = [c for c in scores if c["model"] == model and c["partition"] == partition]
        groups = {k: [c for c in mine if c["condition"] == k and c["in_scope"]] for k in CONDITIONS}
        calibration = {k: summarize(rows, temperature) for k, rows in groups.items()}
        everything = [c for c in mine if c["condition"] == "coarse_complete"]
        scaled = [{**c, "scores": rescale(c["scores"], temperature)} for c in everything]
        abstention = selective_result(scaled, rule["policy"], rule["threshold"]) if rule else None
        gain = {k: detection[model][k][DETECTOR]["gain_over_confidence_95"] for k in ("similar labels", "main labels")}
        passed = {
            "calibration": calibration["coarse_complete"]["log_loss_change_95"][1] < 0,
            "abstention": abstention is not None
            and abstention["accepted"] > 0
            and abstention["risk_upper_95"] <= MAX_RISK
            and abstention["coverage"] >= MIN_COVERAGE,
            "missing_answer_detection": gain["similar labels"][0] > 0 and gain["main labels"][1] >= 0,
        }
        results[model] = {
            "verdicts": {k: "GO" if ok else "NO-GO" for k, ok in passed.items()},
            "calibration": calibration,
            "answer_everything": selective_result(scaled, "confidence", 0.0),
            "abstention": abstention,
            "detection": detection[model],
            "by_class": {k: by_class(groups[k]) for k in ("coarse_complete", "near_complete")},
        }
    return results


def main():
    """Write the lock, or judge the held-out photos with it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lock", "judge"))
    step = parser.parse_args().step
    manifest, taxonomy = read_manifest(), load_taxonomy()
    part = "open" if step == "lock" else "held_out"
    scores = read_scores(DOCS / f"scores_{part}.csv", manifest, taxonomy)
    similarity = load_similarity(DOCS / f"similarity_{part}.npz")
    if step == "lock":
        path, result = LOCK_PATH, build_lock(scores, similarity, manifest, taxonomy)
    else:
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        path, result = DOCS / "final.json", evaluate(scores, similarity, manifest, taxonomy, lock, "held_out")
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

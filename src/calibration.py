"""Calibration and abstention measurements on saved scores; no model or network needed.

A case holds `scores` in label order, `true` (index of the correct label, or None when no
offered label is correct) and `correct` (whether the top label is an accepted answer).

`python -m src.calibration --scores docs/scores_open.csv --out docs/calibration_open.json`
repeats the analysis on the open partitions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from .compare_models import MODELS
from .corpus import load_taxonomy
from .scoring import read_manifest, read_scores
from .selective import validate_scores

POLICIES = ("confidence", "margin", "entropy", "combined")


def rescale(scores, temperature):
    """Apply a softmax temperature to scores that are already a softmax output."""
    logs = [math.log(max(s, 1e-45)) / temperature for s in scores]
    top = max(logs)
    weights = [math.exp(x - top) for x in logs]
    return [w / sum(weights) for w in weights]


def log_loss_each(cases):
    """Negative log of the score given to the true label, per case."""
    return [-math.log(max(c["scores"][c["true"]], 1e-45)) for c in cases]


def log_loss(cases):
    """Mean negative log-likelihood of the true label."""
    return math.fsum(log_loss_each(cases)) / len(cases)


def brier(cases):
    """Mean multi-class Brier score, from 0 (perfect) to 2."""
    return sum(sum((s - (i == c["true"])) ** 2 for i, s in enumerate(c["scores"])) for c in cases) / len(cases)


def calibration_error(cases, bins=10):
    """Expected calibration error of the top score, using bins of equal size."""
    pairs = sorted((max(c["scores"]), c["correct"]) for c in cases)
    edges = [round(i * len(pairs) / bins) for i in range(bins + 1)]
    groups = [pairs[a:b] for a, b in zip(edges, edges[1:]) if b > a]
    return sum(abs(sum(p for p, _ in g) - sum(ok for _, ok in g)) for g in groups) / len(pairs)


def fit_temperature(cases, low=0.05, high=20.0):
    """Temperature with the lowest log-loss; the loss is convex in 1/T, so ternary search finds it."""
    a, b = 1 / high, 1 / low
    loss = lambda inverse: log_loss([{**c, "scores": rescale(c["scores"], 1 / inverse)} for c in cases])
    for _ in range(80):
        left, right = a + (b - a) / 3, b - (b - a) / 3
        if loss(left) < loss(right):
            b = right
        else:
            a = left
    return 2 / (a + b)


def paired_interval(differences, draws=10000, seed=20261222):
    """95% bootstrap interval of a mean, resampling photos."""
    rng, n = random.Random(seed), len(differences)
    means = sorted(math.fsum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def risk_upper_bound(errors, accepted, level=0.95):
    """One-sided exact (Clopper-Pearson) upper bound on the error rate of accepted cases."""
    if errors == accepted:
        return 1.0
    low, high = errors / accepted, 1.0
    for _ in range(60):
        p = (low + high) / 2
        tail = math.fsum(math.comb(accepted, k) * p**k * (1 - p) ** (accepted - k) for k in range(errors + 1))
        low, high = (p, high) if tail > 1 - level else (low, p)
    return high


def signal(scores, policy):
    """Certainty from 0 to 1 used by a policy; higher means more certain."""
    ranked = validate_scores(scores)
    if policy == "confidence":
        return ranked[0]
    if policy == "margin":
        return ranked[0] - ranked[1]
    certainty = 1 + sum(s * math.log(s) for s in ranked if s > 0) / math.log(len(ranked))
    if policy == "entropy":
        return certainty
    if policy == "combined":
        return min(ranked[0], ranked[0] - ranked[1], certainty)
    raise ValueError(f"Unknown policy: {policy}")


def accept(scores, policy, threshold):
    """Whether the policy answers instead of abstaining."""
    return signal(scores, policy) >= threshold


def selective_result(cases, policy, threshold):
    """Coverage, risk and its upper bound; accepting an unanswerable case is an error."""
    taken = [c["correct"] for c in cases if accept(c["scores"], policy, threshold)]
    errors = taken.count(False)
    return {
        "policy": policy,
        "threshold": threshold,
        "accepted": len(taken),
        "errors": errors,
        "coverage": len(taken) / len(cases),
        "risk": errors / len(taken) if taken else None,
        "risk_upper_95": risk_upper_bound(errors, len(taken)) if taken else None,
    }


def choose_policy(cases, max_risk, min_coverage):
    """Widest-coverage policy and threshold meeting both limits, simplest policy first on ties."""
    best = None
    for policy in POLICIES:
        for threshold in sorted({signal(c["scores"], policy) for c in cases}):
            result = selective_result(cases, policy, threshold)
            if result["coverage"] < min_coverage:
                break
            if result["risk_upper_95"] <= max_risk:
                if best is None or result["accepted"] > best["accepted"]:
                    best = result
                break
    return best


def choose_settings(cases, model, max_risk=0.05, min_coverage=0.70):
    """Temperature and abstention policy for one model, using calibration photos only."""
    if any(c["partition"] == "held_out" for c in cases):
        raise ValueError("held-out rows must not be used to choose settings")
    rows = [
        c
        for c in cases
        if c["model"] == model and c["partition"] == "calibration" and c["condition"] == "coarse_complete"
    ]
    temperature = fit_temperature([c for c in rows if c["in_scope"]])
    scaled = [{**c, "scores": rescale(c["scores"], temperature)} for c in rows]
    return {"temperature": temperature, "policy": choose_policy(scaled, max_risk, min_coverage)}


def summarize(cases, temperature):
    """Calibration measures before and after scaling, for cases whose label set has the answer."""
    scaled = [{**c, "scores": rescale(c["scores"], temperature)} for c in cases]
    change = [b - a for a, b in zip(log_loss_each(cases), log_loss_each(scaled))]
    measures = {"log_loss": log_loss, "brier": brier, "calibration_error": calibration_error}
    return {
        "photos": len(cases),
        "accuracy": sum(c["correct"] for c in cases) / len(cases),
        "before": {name: f(cases) for name, f in measures.items()},
        "after": {name: f(scaled) for name, f in measures.items()},
        "log_loss_change": math.fsum(change) / len(change),
        "log_loss_change_95": paired_interval(change),
    }


def analyse_open(cases, model):
    """Chosen settings and every planned measure for one model on the open partitions."""
    settings = choose_settings(cases, model)
    result = {**settings, "calibration": {}}
    mine = [c for c in cases if c["model"] == model]
    for partition in ("calibration", "development"):
        for condition in ("coarse_complete", "near_complete", "overlap", "synonym", "blur", "jpeg"):
            rows = [c for c in mine if (c["partition"], c["condition"]) == (partition, condition) and c["in_scope"]]
            result["calibration"][f"{partition} / {condition}"] = summarize(rows, settings["temperature"])
    everything = [c for c in mine if (c["partition"], c["condition"]) == ("calibration", "coarse_complete")]
    result["answer_everything"] = selective_result(everything, "confidence", 0.0)
    result["confident_when_answer_missing"] = {}
    for condition in ("coarse_omitted", "near_omitted"):
        rows = [c for c in mine if (c["partition"], c["condition"]) == ("calibration", condition)]
        result["confident_when_answer_missing"][condition] = {
            "photos": len(rows),
            "raw_top_score_at_least_0.5": sum(max(c["scores"]) >= 0.5 for c in rows),
            "raw_top_score_at_least_0.8": sum(max(c["scores"]) >= 0.8 for c in rows),
        }
    return result


def main():
    """Analyse saved open-partition scores and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = read_scores(args.scores, read_manifest(), load_taxonomy())
    args.out.write_text(json.dumps({m: analyse_open(cases, m) for m in MODELS}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

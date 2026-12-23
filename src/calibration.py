"""Calibration and abstention measurements on saved scores; no model or network needed.

A case holds `scores` in label order, `true` (index of the correct label, or None when no
offered label is correct) and `correct` (whether the top label is an accepted answer).
"""

from __future__ import annotations

import math
import random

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

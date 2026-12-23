"""Offline evaluation of selective classification; no model downloads."""
import math

def validate_scores(scores):
    values = [float(x) for x in scores]
    if len(values) < 2 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("Expected at least two finite probabilities in [0, 1]")
    if not math.isclose(sum(values), 1.0, abs_tol=1e-5):
        raise ValueError("Probabilities must sum to one")
    return sorted(values, reverse=True)

def make_case(labels, scores, expected):
    """Build an evaluate_policy case from one prediction and its ground-truth labels.

    `correct` is derived from the top-scoring label, so it cannot disagree with the
    scores. `known_in_scope` is an oracle read from ground truth, not a detector.
    """
    labels, scores = list(labels), [float(x) for x in scores]
    validate_scores(scores)
    if len(labels) != len(scores) or not expected:
        raise ValueError("Need one score per label and at least one expected label")
    top1 = labels[scores.index(max(scores))]
    return {"scores": scores, "correct": top1 in expected,
            "known_in_scope": any(x in labels for x in expected)}

def evaluate_policy(cases, threshold=0.5, gap=0.1, require_scope=True):
    """Cases contain scores, correct (bool), and optional known_in_scope (bool or None).

    Scope is externally established, never inferred from confidence.
    Unknown scope (missing or None) abstains. Risk is None when nothing is accepted.
    require_scope=False measures the confidence rule alone, as a comparison baseline.
    """
    if not 0 <= threshold <= 1 or not 0 <= gap <= 1:
        raise ValueError("Thresholds must be in [0, 1]")
    total = accepted = errors = 0
    for case in cases:
        scores = validate_scores(case["scores"])
        scope = case.get("known_in_scope")
        if type(case["correct"]) is not bool or not (scope is None or type(scope) is bool):
            raise ValueError("Correctness must be a boolean; scope a boolean or None")
        total += 1
        if (scope or not require_scope) and scores[0] >= threshold and scores[0]-scores[1] >= gap:
            accepted += 1
            errors += int(not case["correct"])
    if not total:
        raise ValueError("Evaluation requires at least one case")
    return {"total": total, "accepted": accepted, "errors": errors,
            "coverage": accepted / total, "risk": errors / accepted if accepted else None}

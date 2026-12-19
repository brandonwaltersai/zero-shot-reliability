"""Offline evaluation of selective classification; no model downloads."""
import math

def validate_scores(scores):
    values = [float(x) for x in scores]
    if len(values) < 2 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("Expected at least two finite probabilities in [0, 1]")
    if not math.isclose(sum(values), 1.0, abs_tol=1e-5):
        raise ValueError("Probabilities must sum to one")
    return sorted(values, reverse=True)

def evaluate_policy(cases, threshold=0.5, gap=0.1):
    """Cases contain scores, correct (bool), and optional known_in_scope (bool).
    
    Scope is externally established, never inferred from confidence.
    Unknown scope defaults to abstention. Risk is None when nothing is accepted.
    """
    if not 0 <= threshold <= 1 or not 0 <= gap <= 1:
        raise ValueError("Thresholds must be in [0, 1]")
    total = accepted = errors = 0
    for case in cases:
        scores = validate_scores(case["scores"])
        if type(case["correct"]) is not bool or type(case.get("known_in_scope", False)) is not bool:
            raise ValueError("Correctness and scope must be booleans")
        total += 1
        if case.get("known_in_scope", False) and scores[0] >= threshold and scores[0]-scores[1] >= gap:
            accepted += 1
            errors += int(not case["correct"])
    if not total:
        raise ValueError("Evaluation requires at least one case")
    return {"total": total, "accepted": accepted, "errors": errors,
            "coverage": accepted / total, "risk": errors / accepted if accepted else None}

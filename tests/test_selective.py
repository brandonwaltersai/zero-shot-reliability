import pytest
from src.selective import validate_scores, evaluate_policy

@pytest.mark.parametrize("scores", [[], [1], [float("nan"), 0], [-0.1, 1.1], [0.4, 0.4]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        validate_scores(scores)

def test_unsorted_scores():
    assert validate_scores([0.1, 0.9]) == [0.9, 0.1]

def test_scope_and_risk():
    cases = [
        {"scores": [0.9, 0.1], "correct": True, "known_in_scope": True},
        {"scores": [0.805, 0.195], "correct": False, "known_in_scope": False},
        {"scores": [0.8, 0.2], "correct": False, "known_in_scope": True},
        {"scores": [0.51, 0.49], "correct": True, "known_in_scope": True},
    ]
    assert evaluate_policy(cases) == {"total": 4, "accepted": 2, "errors": 1, "coverage": 0.5, "risk": 0.5}

def test_unknown_scope_abstains():
    result = evaluate_policy([{"scores": [0.99, 0.01], "correct": False}])
    assert result["coverage"] == 0
    assert result["risk"] is None

def test_empty_evaluation():
    with pytest.raises(ValueError):
        evaluate_policy([])

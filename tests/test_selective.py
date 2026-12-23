import pytest
from src.selective import evaluate_policy, make_case, validate_scores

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

def test_scope_none_is_unknown_and_abstains():
    result = evaluate_policy([{"scores": [0.99, 0.01], "correct": True, "known_in_scope": None}])
    assert result["accepted"] == 0

def test_make_case_derives_correctness_and_scope():
    assert make_case(["dog", "cat"], [0.1, 0.9], ["cat"]) == {
        "scores": [0.1, 0.9], "correct": True, "known_in_scope": True}
    omitted = make_case(["car", "airplane"], [0.195, 0.805], ["dog"])
    assert omitted["correct"] is False and omitted["known_in_scope"] is False

@pytest.mark.parametrize("args", [(["a"], [0.9, 0.1], ["a"]), (["a", "b"], [0.9, 0.1], [])])
def test_make_case_rejects_incomplete_input(args):
    with pytest.raises(ValueError):
        make_case(*args)

def test_confidence_only_baseline_accepts_the_out_of_scope_error():
    cases = [make_case(["car", "airplane"], [0.195, 0.805], ["dog"])]
    assert evaluate_policy(cases, require_scope=False)["risk"] == 1.0
    assert evaluate_policy(cases)["accepted"] == 0

import json
from pathlib import Path

import pytest

from src.corpus import load_taxonomy
from src.final import build_lock, evaluate
from src.scoring import read_manifest, read_scores
from src.similarity import load_similarity

DOCS = Path(__file__).resolve().parents[1] / "docs"
PRIMARY = "clip-vit-base-patch32"


@pytest.fixture(scope="module")
def open_data():
    manifest, taxonomy = read_manifest(), load_taxonomy()
    scores = read_scores(DOCS / "scores_open.csv", manifest, taxonomy)
    return scores, load_similarity(DOCS / "similarity_open.npz"), manifest, taxonomy


def test_rehearsal_on_calibration_photos_repeats_the_published_open_results(open_data):
    lock = build_lock(*open_data)
    result = evaluate(*open_data, lock, "calibration")[PRIMARY]
    assert (result["abstention"]["accepted"], result["abstention"]["errors"]) == (192, 4)
    saved = json.loads((DOCS / "detection_open.json").read_text())["calibration"][PRIMARY]
    for comparison in ("similar labels", "main labels"):
        for name, expected in saved[comparison].items():
            assert result["detection"][comparison][name]["auroc"] == pytest.approx(expected["auroc"])
            assert result["detection"][comparison][name]["threshold"] == pytest.approx(expected["threshold"])


def test_verdicts_follow_the_written_pass_marks(open_data):
    lock = build_lock(*open_data)
    verdicts = evaluate(*open_data, lock, "calibration")[PRIMARY]["verdicts"]
    assert verdicts == {"calibration": "GO", "abstention": "GO", "missing_answer_detection": "GO"}
    strict = json.loads(json.dumps(lock))
    strict[PRIMARY]["abstention"]["threshold"] = 0.0
    assert evaluate(*open_data, strict, "calibration")[PRIMARY]["verdicts"]["abstention"] == "NO-GO"


def test_no_qualifying_rule_is_locked_and_judged_as_no_go(open_data, monkeypatch):
    monkeypatch.setattr("src.final.MIN_COVERAGE", 1.0)
    lock = build_lock(*open_data)
    assert lock[PRIMARY]["abstention"] is None
    result = evaluate(*open_data, lock, "calibration")[PRIMARY]
    assert result["abstention"] is None and result["verdicts"]["abstention"] == "NO-GO"
    assert result["verdicts"]["calibration"] == "GO"


def test_locked_thresholds_are_used_not_refitted(open_data):
    lock = build_lock(*open_data)
    detection = evaluate(*open_data, lock, "development")[PRIMARY]["detection"]["similar labels"]
    name = "strict vocabulary share"
    assert detection[name]["threshold"] == lock[PRIMARY]["detector"]["thresholds"][name]


def test_committed_lock_matches_the_open_data(open_data):
    committed = json.loads((DOCS / "locked_settings.json").read_text())
    rebuilt = build_lock(*open_data)
    for model, settings in rebuilt.items():
        assert committed[model]["temperature"] == pytest.approx(settings["temperature"])
        assert committed[model]["abstention"]["policy"] == settings["abstention"]["policy"]
        assert committed[model]["abstention"]["threshold"] == pytest.approx(settings["abstention"]["threshold"])
        assert committed[model]["detector"]["signal"] == settings["detector"]["signal"]
        assert committed[model]["detector"]["thresholds"] == pytest.approx(settings["detector"]["thresholds"])


def test_published_final_results_come_from_the_locked_settings_and_saved_scores():
    manifest, taxonomy = read_manifest(), load_taxonomy()
    scores = read_scores(DOCS / "scores_held_out.csv", manifest, taxonomy)
    assert {c["partition"] for c in scores} == {"held_out"}
    lock = json.loads((DOCS / "locked_settings.json").read_text())
    result = evaluate(scores, load_similarity(DOCS / "similarity_held_out.npz"), manifest, taxonomy, lock, "held_out")
    published = json.loads((DOCS / "final.json").read_text())
    for model, expected in published.items():
        assert result[model]["verdicts"] == expected["verdicts"]
        for key in ("accepted", "errors"):
            assert result[model]["abstention"][key] == expected["abstention"][key]

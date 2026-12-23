import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src.images import validate_candidate_labels, validate_images
from src.zero_shot import confidence_metrics, flag_low_confidence
from PIL import Image


def test_validate_candidate_labels_dedupes_case_insensitive():
    labels = validate_candidate_labels(["Cat", "cat", "  Dog  ", "dog"])
    assert labels == ["Cat", "Dog"]


def test_validate_candidate_labels_rejects_too_few():
    with pytest.raises(ValueError):
        validate_candidate_labels(["cat"])


def test_validate_images_drops_tiny_images():
    good = Image.new("RGB", (10, 10))
    tiny = Image.new("RGB", (1, 1))
    images, sources = validate_images([good, tiny], ["good.jpg", "tiny.jpg"])
    assert sources == ["good.jpg"]
    assert len(images) == 1


def test_confidence_metrics_confident_prediction():
    df = pd.DataFrame({"label": ["cat", "dog", "car"], "score": [0.94, 0.04, 0.02]})
    m = confidence_metrics(df)
    assert m["top1"] == pytest.approx(0.94)
    assert m["gap"] == pytest.approx(0.90)
    assert m["entropy"] < 0.5


def test_confidence_metrics_ambiguous_prediction():
    df = pd.DataFrame({"label": ["feral cat", "tabby cat", "stray cat"], "score": [0.35, 0.33, 0.32]})
    m = confidence_metrics(df)
    assert m["gap"] < 0.05
    assert m["entropy"] > 1.0


def test_flag_low_confidence_catches_ambiguous_case():
    metrics = {"top1": 0.35, "top2": 0.33, "gap": 0.02, "entropy": 1.09}
    flags = flag_low_confidence(metrics)
    assert flags["needs_review"] is True


def test_flag_low_confidence_does_not_catch_confidently_wrong_case():
    """The known failure mode this repo documents: a confidently-wrong answer
    from an incomplete label set clears the default threshold."""
    metrics = {"top1": 0.509, "top2": 0.256, "gap": 0.253, "entropy": 1.30}
    flags = flag_low_confidence(metrics)
    assert flags["needs_review"] is False


@pytest.mark.parametrize("scores", [[float("nan")] * 3, [], [1.0], [0.9, 0.9]])
def test_confidence_metrics_rejects_invalid_scores(scores):
    df = pd.DataFrame({"label": [str(i) for i in range(len(scores))], "score": scores})
    with pytest.raises(ValueError):
        confidence_metrics(df)


def test_confidence_metrics_ignores_row_order():
    m = confidence_metrics(pd.DataFrame({"label": ["a", "b"], "score": [0.1, 0.9]}))
    assert m["top1"] == pytest.approx(0.9)
    assert m["gap"] == pytest.approx(0.8)


def test_guardrail_fails_closed_on_nan():
    nan = float("nan")
    assert flag_low_confidence({"top1": nan, "gap": nan})["needs_review"] is True


def test_validate_images_rejects_mismatched_sources():
    with pytest.raises(ValueError):
        validate_images([Image.new("RGB", (9, 9))] * 3, ["a", "b"])


def test_compare_models_rejects_ground_truth_for_unknown_image():
    from src.compare_models import compare_models

    with pytest.raises(ValueError, match="Cat"):
        compare_models([Image.new("RGB", (9, 9))], ["cat", "dog"], {"Cat": ["cat"]}, image_names=["cat"])


@pytest.mark.slow
def test_run_zero_shot_end_to_end():
    """Full pipeline on a real image and real CLIP model -- downloads ~600MB, network required."""
    from src.images import load_images_from_urls
    from src.zero_shot import run_zero_shot

    images, _ = load_images_from_urls(
        ["https://raw.githubusercontent.com/DeGirum/PySDKExamples/main/images/Cat.jpg"]
    )
    df = run_zero_shot(images[0], ["cat", "dog", "car"])
    assert df.iloc[0]["label"] == "cat"
    assert df.iloc[0]["score"] > 0.5


@pytest.mark.slow
def test_mismatched_labels_experiment_reproduces_documented_failure():
    """Regression test for the documented finding: real CLIP (patch32), 3 real images,
    network required. Confirms at least one confidently-wrong case still evades the
    default guardrail -- if this ever stops being true, the README's claim is stale."""
    from src.experiments import run_mismatched_labels

    results = run_mismatched_labels()
    assert set(results.keys()) == {"cat", "dog", "elephant"}
    for r in results.values():
        assert 0.0 <= r["metrics"]["top1"] <= 1.0
    missed_guardrail = [r for r in results.values() if not r["flags"]["needs_review"]]
    assert len(missed_guardrail) >= 1


@pytest.mark.slow
def test_compare_models_keys_results_by_image_identity_not_position():
    """Regression test for a real bug this caught on review: compare_models used to key
    expected_by_image by integer position, which would silently misalign if images were
    ever reordered. Real CLIP (patch32 only, already cached), 2 real images, network required."""
    from src.compare_models import compare_models
    from src.images import load_images_from_urls
    from src.experiments import IMAGE_URLS

    names = ["dog", "cat"]  # deliberately reversed vs. IMAGE_URLS insertion order
    images, _ = load_images_from_urls([IMAGE_URLS[n] for n in names])
    df = compare_models(
        images,
        ["cat", "dog", "car"],
        expected_by_image={"cat": ["cat"], "dog": ["dog"]},
        model_ids={"clip-vit-base-patch32": "openai/clip-vit-base-patch32"},
        image_names=names,
    )
    assert set(df["image"]) == {"cat", "dog"}
    assert df.set_index("image").loc["dog", "correct"]
    assert df.set_index("image").loc["cat", "correct"]


@pytest.mark.slow
def test_compare_models_rejects_mismatched_image_names_length():
    from src.compare_models import compare_models
    from src.images import load_images_from_urls
    from src.experiments import IMAGE_URLS

    images, _ = load_images_from_urls([IMAGE_URLS["cat"]])
    with pytest.raises(ValueError):
        compare_models(images, ["cat", "dog"], image_names=["cat", "dog"])


@pytest.mark.slow
def test_label_sensitivity_experiment_shows_near_miss_effect_on_at_least_one_subject():
    """Regression test for the label-sensitivity finding: real CLIP (patch32), 3 real
    images x 2 label sets each, network required."""
    from src.experiments import run_label_sensitivity

    results = run_label_sensitivity()
    assert set(results.keys()) == {"cat", "dog", "elephant"}
    for r in results.values():
        assert 0.0 <= r["coarse"]["top1"] <= 1.0
        assert 0.0 <= r["near_miss"]["top1"] <= 1.0
    confidence_dropped = [name for name, r in results.items() if r["near_miss"]["top1"] < r["coarse"]["top1"]]
    assert len(confidence_dropped) >= 1


@pytest.mark.slow
def test_real_inference_matches_committed_baseline():
    """Real CLIP, both checkpoints, all six images: every score behind docs/results.md."""
    import json

    from src.experiments import run_baseline

    path = Path(__file__).resolve().parents[1] / "docs" / "baseline.json"
    expected, actual = json.loads(path.read_text()), run_baseline()
    assert actual["policies"] == expected["policies"]
    assert len(actual["predictions"]) == len(expected["predictions"])
    for got, want in zip(actual["predictions"], expected["predictions"]):
        assert got["scores"] == pytest.approx(want["scores"], abs=0.005)
        assert {k: v for k, v in got.items() if k != "scores"} == {k: v for k, v in want.items() if k != "scores"}

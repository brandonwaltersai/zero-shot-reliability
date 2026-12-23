import numpy as np
import pytest

from src.detection import (
    auroc,
    build_vocabulary,
    comparisons,
    keep_threshold,
    paired_auroc_interval,
    share,
    top_similarity,
)
from src.similarity import load_similarity, save_similarity

NAMES = ["Cat", "Cat furniture", "Sea lion", "Animal", "Lynx", "Taxi", "Carnivore", "Scarf"]
TAXONOMY = {
    "classes": [{"open_images": "Cat", "label": "cat"}, {"open_images": "Lion", "label": "lion"}],
    "out_of_scope": [],
    "ancestors": {"Cat": ["Carnivore", "Animal"], "Lion": ["Animal"]},
}


def test_vocabulary_drops_parents_and_strict_drops_class_words():
    assert build_vocabulary(NAMES, TAXONOMY, strict=False) == [
        "Cat",
        "Cat furniture",
        "Sea lion",
        "Lynx",
        "Taxi",
        "Scarf",
    ]
    assert build_vocabulary(NAMES, TAXONOMY, strict=True) == ["Lynx", "Taxi", "Scarf"]


def test_share_falls_when_an_outside_word_fits_better():
    similarity = {"cat": 0.30, "dog": 0.20, "Lynx": 0.22, "Dog": 0.99}
    good = share(similarity, ["cat", "dog"], ["Lynx", "Dog"], scale=100)
    bad = share(similarity, ["dog"], ["Lynx", "Dog", "cat"], scale=100)
    assert good > 0.99 and bad < 0.01
    assert top_similarity(similarity, ["cat", "dog"]) == 0.30


def test_auroc_known_values():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1, 2], [1, 2]) == 0.5
    assert auroc([1], [2, 0]) == 0.5


def test_paired_interval_detects_a_better_signal_and_ignores_an_identical_one():
    rng = np.random.default_rng(1)
    photos = [str(i) for i in range(150)]
    weak_pos, weak_neg = rng.normal(0.2, 1, 150), rng.normal(0, 1, 150)
    strong_pos, strong_neg = rng.normal(2, 1, 150), rng.normal(0, 1, 150)
    low, high = paired_auroc_interval((strong_pos, strong_neg), (weak_pos, weak_neg), photos, photos, draws=500)
    assert 0 < low < high
    same = paired_auroc_interval((weak_pos, weak_neg), (weak_pos, weak_neg), photos, photos, draws=500)
    assert same == (0, 0)


def test_keep_threshold_keeps_the_requested_share():
    values = list(range(100))
    assert sum(v >= keep_threshold(values, 0.9) for v in values) == 90


def test_similarity_file_round_trip(tmp_path):
    path = tmp_path / "s.npz"
    table = np.array([[0.31234, -0.05], [0.2, 0.1]])
    save_similarity(path, ["p", "q"], ["cat", "dog"], {"m": table}, {"m": 100.0})
    data = load_similarity(path)
    assert data["photos"] == ["p", "q"] and data["scale"]["m"] == 100.0
    assert data["rows"]["m"]["p"]["cat"] == pytest.approx(0.31234, abs=2e-5)


def test_comparisons_pair_photos_and_send_out_of_scope_to_the_unanswerable_side():
    jobs = [
        {"image_id": "a", "condition": c, "labels": [c], "expected": ["cat"]}
        for c in ("near_complete", "near_omitted", "coarse_complete", "coarse_omitted")
    ] + [{"image_id": "x", "condition": "coarse_complete", "labels": ["cat"], "expected": []}]
    ids = {name: [[j["image_id"] for j in side] for side in sides] for name, sides in comparisons(jobs).items()}
    assert ids == {"similar labels": [["a"], ["a"]], "main labels": [["a"], ["a", "x"]]}

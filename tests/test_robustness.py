import numpy as np
import pytest
from PIL import Image

from src.robustness import TEMPLATES, VIEWS, assess, views

LABELS = ["cat", "dog", "car"]


def photo():
    ramp = np.linspace(0, 255, 400 * 300 * 3).reshape(300, 400, 3).astype(np.uint8)
    return Image.fromarray(ramp)


def test_every_view_is_repeatable_and_differs_from_the_control():
    first, second = views(photo(), "abc", "dog"), views(photo(), "abc", "dog")
    assert list(first) == list(VIEWS)
    for name, image in first.items():
        assert image.tobytes() == second[name].tobytes()
        assert name == "control" or image.tobytes() != first["control"].tobytes()


def test_views_have_the_planned_geometry():
    made = views(photo(), "abc", "dog")
    width, height = made["control"].size
    assert min(width, height) == 224
    assert made["crop strong"].size == (round(width * 0.5), round(height * 0.5))
    centre = made["cover strong"].getpixel((width // 2, height // 2))
    assert centre == (128, 128, 128) and made["cover strong"].getpixel((2, 2)) == made["control"].getpixel((2, 2))


def fake(best):
    """Similarities where photo p's best label is best[view][p]; everything else is far below."""
    rows = {}
    for view in VIEWS:
        for p, label in best.get(view, best["control"]).items():
            rows[f"{p}|{view}"] = {t.format(x): 0.35 if x == label else 0.10 for t in TEMPLATES for x in LABELS}
    return rows


PHOTOS = [{"image_id": f"p{i}", "truth": "cat"} for i in range(60)] + [{"image_id": "out", "truth": None}]
LOCK = {"temperature": 1.0, "abstention": {"policy": "confidence", "threshold": 0.5}}


def test_assess_measures_a_known_drop_and_flags_it():
    good = {p["image_id"]: "cat" for p in PHOTOS}
    bad = {k: "dog" if i % 2 else v for i, (k, v) in enumerate(good.items())}
    result = assess(fake({"control": good, "blur strong": bad}), PHOTOS, LABELS, 100.0, LOCK)
    assert result["control"]["accuracy"] == 1.0 and result["control"]["abstention"]["errors"] == 1
    drop = result["blur strong"]
    assert drop["accuracy_change"] == pytest.approx(-0.5) and drop["accuracy_change_95"][1] < 0
    assert drop["material_failure"] and drop["changed_answers"] == 30
    assert result["blur mild"]["accuracy_change"] == 0


def test_label_order_changes_nothing():
    good = {p["image_id"]: "cat" for p in PHOTOS}
    result = assess(fake({"control": good}), PHOTOS, LABELS, 100.0, LOCK)
    assert result["labels reversed"]["changed_answers"] == 0 and result["labels reversed"]["accuracy_change"] == 0

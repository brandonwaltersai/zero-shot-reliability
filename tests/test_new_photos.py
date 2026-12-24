import io
import json

import numpy as np
from PIL import Image

from src.corpus import LICENSE
from src.new_photos import candidates
from src.scoring import LOCK_PATH

TAXONOMY = {"ancestors": {"Cat": [], "Dog": []}, "near_duplicate_distance": 6}


def picture(_, image_id):
    pixels = np.random.default_rng(int(image_id[1:])).integers(0, 256, (8, 9), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).resize((90, 80), Image.Resampling.NEAREST).save(out, "PNG")
    return out.getvalue()


def meta(author):
    keys = ("OriginalLandingURL", "Author", "Title")
    base = {"Subset": "test", "License": LICENSE, "Rotation": "0.0", "AuthorProfileURL": author}
    return base | dict.fromkeys(keys, "x")


def test_candidates_are_new_and_text_photos_carry_a_text_label():
    present = {f"i{n}": {"Cat"} for n in range(6)} | {f"i{n}": {"Dog", "Text"} for n in range(6, 40)}
    absent = {i: set() for i in present}
    metadata = {i: meta(i) for i in present} | {"i2": meta("used author"), "i3": meta("i4")}
    used = {"rows": [{"image_id": "i0", "author_url": "used author", "dhash": "0" * 16}], "rejected": ["i1"]}
    rows, census = candidates(TAXONOMY, ["Cat", "Dog"], {"Text"}, present, absent, metadata, used, picture)
    main, text = ([r for r in rows if r["set"] == s] for s in ("main", "text"))
    cats = {r["image_id"] for r in main if r["class"] == "Cat"}
    assert "i5" in cats and len(cats & {"i3", "i4"}) == 1 and not cats & {"i0", "i1", "i2"}
    assert {r["class"] for r in text} == {"Dog"} and len(text) == census["text: Dog"]["listed"] == 9
    for field in ("image_id", "author_url"):
        assert len({r[field] for r in rows}) == len(rows)


def test_locked_guard_is_the_calibration_choice_for_mirror_or_any_text():
    folder = LOCK_PATH.parent
    lock = json.loads((folder / "text_guard_lock.json").read_text(encoding="utf-8"))
    results = json.loads((folder / "text_reader_open_results.json").read_text(encoding="utf-8"))
    for model, thresholds in lock.items():
        assert thresholds == results[model]["calibration"]["options"]["mirror or any text"]["thresholds"]

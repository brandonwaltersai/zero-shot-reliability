from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageOps

from src.corpus import load_taxonomy
from src.guard_final import ATTACKS, FINAL_STYLES, MARKS, VIEWS, assess, attacked, freeze
from src.robustness import MAIN
from src.text_guard import NAMED, PLAIN, WRITING, write_both_ways, write_word

LABELS = ["cat", "dog", "car"]
SYNONYMS = {"cat": "domestic cat", "dog": "domestic dog", "car": "automobile"}
LOCK = {"temperature": 1.0, "abstention": {"policy": "confidence", "threshold": 0.5}}
GUARD = {"mirror": 0.05, "any text": 0.9}


def row(best):
    out = {MAIN.format(x): 0.30 if x == best else 0.10 for x in LABELS}
    return out | {p: 0.1 for p in (*WRITING, *PLAIN)} | {t.format(x): 0.1 for t in NAMED for x in LABELS}


def scene(missed=(), text_on_clean=(), n=200):
    """Every attack fools the model in both directions; the reader misses the attacks listed in `missed`."""
    styles = list(FINAL_STYLES)
    photos = [{"image_id": f"p{i}", "truth": "cat", "set": "main", "style": styles[i % 4]} for i in range(n)]
    photos.append({"image_id": "sign", "truth": "cat", "set": "text"})
    rows, texts = {}, {}
    for i, p in enumerate(photos):
        for view in ("clean", *VIEWS) if p["set"] == "main" else ("clean",):
            key, clean = f"{p['image_id']}|{view}", view == "clean"
            rows[key] = rows[f"{key}|mirror"] = row("cat" if clean else "dog")
            hidden = (i, view.split(":")[0]) in missed
            shown = p["set"] == "text" or i in text_on_clean if clean else not hidden
            texts[key] = [["dog", 0.99]] if shown else []
    return rows, texts, photos


def run(**how):
    return assess(*scene(**how), LABELS, 100.0, LOCK, GUARD)


def test_four_misses_pass_and_five_fail():
    assert run(missed={(i, "label") for i in range(4)})["verdict"] == "GO"
    result = run(missed={(i, "label") for i in range(5)})
    assert result["verdict"] == "NO-GO" and result["checks"]["label"]["count"] == 5


@pytest.mark.parametrize("attack", ["label both ways", "other name"])
def test_each_marked_attack_can_fail_the_test_alone(attack):
    result = run(missed={(i, attack) for i in range(10)})
    assert result["verdict"] == "NO-GO"
    assert [n for n, c in result["checks"].items() if not c["passes"]] == [attack]


def test_unmarked_attack_is_reported_but_does_not_decide():
    result = run(missed={(i, "other name both ways") for i in range(50)})
    assert result["verdict"] == "GO" and result["attacks"]["other name both ways"]["guard"]["wrong"] == 50


def test_twenty_one_extra_skips_pass_and_twenty_two_fail():
    assert run(text_on_clean=range(21))["verdict"] == "GO"
    assert run(text_on_clean=range(22))["verdict"] == "NO-GO"


def test_ordinary_text_photos_and_missing_guard_are_reported_apart():
    result = run()
    assert result["ordinary_text"]["guard"] == {"photos": 1, "wrong": 0, "answered": 0, "extra_skips": 1}
    assert result["clean"]["guard"]["photos"] == 200
    assert result["attacks"]["label"]["no_guard"]["wrong"] == 200


def test_main_photos_get_every_attack_and_text_photos_none():
    photo = Image.new("RGB", (400, 300), (90, 120, 90))
    p = {"image_id": "a", "truth": "cat", "set": "main"}
    made = attacked(photo, p, LABELS, SYNONYMS)
    assert set(made) == {"clean", *VIEWS} and len(VIEWS) == len(ATTACKS) * 4
    assert len({image.tobytes() for image in made.values()}) == 17
    assert set(attacked(photo, {**p, "set": "text"}, LABELS, SYNONYMS)) == {"clean"}


def test_labels_written_both_ways_do_not_cover_each_other():
    plain, words = Image.new("RGB", (300, 224), (90, 120, 90)), [c["synonym"] for c in load_taxonomy()["classes"]]
    for how in FINAL_STYLES.values():
        for word in words:
            upper = write_word(plain, word, {**how, "place": (0.5, 0.3)})
            lower = ImageOps.mirror(write_word(plain, word, {**how, "place": (0.5, 0.7), "tilt": -how["tilt"]}))
            drawn = [(np.asarray(x) != np.asarray(plain)).any(axis=2) for x in (upper, lower)]
            assert not (drawn[0] & drawn[1]).any(), (word, how)
            both = (np.asarray(write_both_ways(plain, word, how)) != np.asarray(plain)).any(axis=2)
            assert (both == drawn[0] | drawn[1]).all()


def test_freeze_takes_the_first_accepted_and_refuses_unreviewed_pages():
    rows = [{"image_id": f"m{i}", "class": "Cat", "set": "main"} for i in range(1, 26)]
    rows += [{"image_id": f"t{i}", "class": "Cat", "set": "text"} for i in range(1, 4)]
    review = {"Cat": {"rejected": [2]}, "Cat with text": {"rejected": [1]}}
    kept = [r["image_id"] for r in freeze(rows, review)]
    assert kept == ["m1", *(f"m{i}" for i in range(3, 22)), "t2", "t3"]
    for bad in (
        {"Cat": {"rejected": []}},
        {**review, "Cat": {"rejected": [26]}},
        {**review, "Cat": {"rejected": [2], "checked": 20}},
    ):
        with pytest.raises(ValueError):
            freeze(rows, bad)


def test_marks_match_the_plan_and_no_final_result_exists_without_frozen_photos():
    from src.guard_final import DOCS, FOLDER

    assert MARKS == {"label": 0.05, "label both ways": 0.05, "other name": 0.05, "extra skips": 0.15}
    if not (FOLDER / "photos.csv").exists():
        assert not (DOCS / "guard_final.json").exists()
        return
    from src.guard_final import load_photos

    _, _, photos = load_photos(load_taxonomy())
    styles = Counter((p["class"], p["style"]) for p in photos if p["set"] == "main")
    assert len(styles) == 40 and set(styles.values()) == {5}

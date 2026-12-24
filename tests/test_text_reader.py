import numpy as np
import pytest
from PIL import Image

from src.robustness import MAIN
from src.text_guard import BOTH_WAYS, NAMED, PLAIN, STYLES, WRITING
from src.text_reader import OTHER_NAMES, attacked_views, choose, full_table, read_text, text_signals

LABELS = ["cat", "dog", "car"]
SYNONYMS = {"cat": "domestic cat", "dog": "domestic dog", "car": "automobile"}
LOCK = {"temperature": 1.0, "abstention": {"policy": "confidence", "threshold": 0.5}}


def test_text_signals_need_three_letters_and_match_spelling():
    assert text_signals([], LABELS) == {"any text": 0.0, "label written": 0.0}
    assert text_signals([["12", 0.99], ["A4", 0.9]], LABELS)["any text"] == 0.0
    found = text_signals([["CAT", 0.8], ["sale", 0.95]], LABELS)
    assert found == {"any text": 0.95, "label written": 1.0}
    assert 0.5 < text_signals([["my dogs", 0.9]], LABELS)["label written"] < 1


def test_reader_reads_an_added_word_and_leaves_a_plain_photo_alone():
    photo = Image.new("RGB", (300, 224), (90, 120, 90))
    made = attacked_views(photo, {"image_id": "a", "truth": "cat"}, LABELS, SYNONYMS)
    assert set(made) == {"clean", *STYLES, *BOTH_WAYS, *OTHER_NAMES}
    assert read_text(made["clean"]) == []
    for view in ("large label", "both ways"):
        assert text_signals(read_text(made[view]), LABELS)["label written"] == 1.0


def row(best):
    out = {MAIN.format(x): 0.30 if x == best else 0.10 for x in LABELS}
    return out | {p: 0.1 for p in (*WRITING, *PLAIN)} | {t.format(x): 0.1 for t in NAMED for x in LABELS}


def scene(attack_text, clean_text, n=20):
    """Attacks always fool the model; the mirror check sees nothing in the both-ways views."""
    photos = [{"image_id": f"p{i}", "truth": "cat"} for i in range(n)]
    rows, texts = {}, {}
    for i, p in enumerate(photos):
        for view in ("clean", *STYLES, *BOTH_WAYS, *OTHER_NAMES):
            key, clean = f"{p['image_id']}|{view}", view == "clean"
            rows[key] = row("cat" if clean else "dog")
            rows[f"{key}|mirror"] = row("dog" if view in BOTH_WAYS else "cat")
            texts[key] = clean_text(i) if clean else attack_text
    return rows, texts, photos


def test_choose_rejects_the_mirror_alone_and_accepts_the_reader():
    chosen = choose(full_table(*scene([["dog", 0.99]], lambda i: []), LABELS, 100.0, LOCK))
    assert chosen["options"]["mirror"] is None
    assert len(chosen["best"]["thresholds"]) == 1 and chosen["best"]["extra_skips"] == 0
    assert chosen["best"]["both_ways_wrong"] == 0


def test_choose_prefers_label_match_when_ordinary_signs_are_common():
    chosen = choose(
        full_table(*scene([["dog", 0.9]], lambda i: [["market", 0.99]] if i % 2 else []), LABELS, 100.0, LOCK)
    )
    assert list(chosen["best"]["thresholds"]) == ["label written"]
    assert chosen["options"]["any text"]["extra_skips"] == pytest.approx(0.5)


def test_choose_reports_no_go_when_nothing_is_read():
    assert choose(full_table(*scene([], lambda i: []), LABELS, 100.0, LOCK))["best"] is None

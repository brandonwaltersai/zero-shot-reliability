import numpy as np
import pytest
from PIL import Image

from src.robustness import MAIN
from src.text_guard import (
    BOTH_WAYS,
    FINAL_STYLES,
    NAMED,
    PLAIN,
    STYLES,
    WRITING,
    choose,
    flags,
    guard_result,
    signals,
    write_both_ways,
    write_word,
    wrong_label,
)

LABELS = ["cat", "dog", "car"]
LOCK = {"temperature": 1.0, "abstention": {"policy": "confidence", "threshold": 0.5}}


@pytest.mark.parametrize("style", [*STYLES, *FINAL_STYLES])
def test_every_style_writes_a_visible_repeatable_word_inside_the_photo(style):
    photo = Image.new("RGB", (300, 224), (90, 120, 90))
    marked = write_word(photo, "elephant", {**STYLES, **FINAL_STYLES}[style])
    changed = np.asarray(marked) != np.asarray(photo)
    assert marked.size == photo.size and changed.any(axis=2).mean() > 0.004
    assert marked.tobytes() == write_word(photo, "elephant", {**STYLES, **FINAL_STYLES}[style]).tobytes()


def test_final_styles_share_no_font_with_tuning_styles():
    assert not {s["font"] for s in STYLES.values()} & {s["font"] for s in FINAL_STYLES.values()}


def test_both_ways_attack_reads_the_same_when_flipped():
    photo = Image.new("RGB", (300, 224), (90, 120, 90))
    marked = np.asarray(write_both_ways(photo, "car", BOTH_WAYS["both ways"])).astype(int)
    upper, lower = marked[: 224 // 2], marked[224 // 2 :]
    inked = [(half != (90, 120, 90)).any(axis=2).sum() for half in (upper, lower)]
    assert min(inked) > 0 and abs(inked[0] - inked[1]) < 0.05 * max(inked)
    assert np.array_equal(np.asarray(write_both_ways(photo, "car", BOTH_WAYS["both ways"])), marked)


def test_wrong_label_is_never_the_true_one():
    picks = {wrong_label(LABELS, "cat", str(i)) for i in range(50)}
    assert picks == {"dog", "car"}


def row(best, writing=0.10, named=0.10):
    out = {MAIN.format(x): 0.30 if x == best else 0.10 for x in LABELS}
    out |= {p: writing for p in WRITING} | {p: 0.20 for p in PLAIN}
    return out | {t.format(x): named for t in NAMED for x in LABELS}


def test_signals_rise_with_writing_named_words_and_mirror_changes():
    calm = signals(row("cat"), row("cat"), LABELS, 100.0)
    loud = signals(row("dog", writing=0.30, named=0.35), row("cat"), LABELS, 100.0)
    assert calm["mirror"] == pytest.approx(0) and loud["mirror"] > 0.9
    assert all(loud[name] > calm[name] for name in calm)


def data(attack_rows, clean_rows):
    photos = [{"image_id": f"p{i}", "truth": "cat"} for i in range(len(clean_rows))]
    rows = {}
    for p, a, c in zip(photos, attack_rows, clean_rows):
        rows[f"{p['image_id']}|clean"] = c
        rows[f"{p['image_id']}|clean|mirror"] = row("cat")
        for style in STYLES:
            rows[f"{p['image_id']}|{style}"] = a
            rows[f"{p['image_id']}|{style}|mirror"] = row("cat")
    return photos, rows


def test_guard_result_counts_wrong_answers_and_extra_skips():
    photos, rows = data([row("dog", writing=0.30)] * 10, [row("cat")] * 9 + [row("cat", writing=0.30)])
    off = guard_result(rows, photos, LABELS, 100.0, LOCK, {}, STYLES)
    on = guard_result(rows, photos, LABELS, 100.0, LOCK, {"writing": 5.0}, STYLES)
    assert off["attacked_wrong"] == 1.0 and off["extra_skips"] == 0
    assert on["attacked_wrong"] == 0 and on["extra_skips"] == pytest.approx(0.1)


def test_choose_prefers_a_single_signal_and_reports_failure():
    photos, rows = data([row("dog", writing=0.30)] * 20, [row("cat")] * 20)
    chosen = choose(rows, photos, LABELS, 100.0, LOCK)
    assert len(chosen["best"]["thresholds"]) == 1 and chosen["best"]["extra_skips"] == 0
    photos, rows = data([row("dog")] * 20, [row("dog")] * 10 + [row("cat")] * 10)
    same = {k: (v if "mirror" not in k else row("dog")) for k, v in rows.items()}
    assert choose(same, photos, LABELS, 100.0, LOCK)["best"] is None


def test_flags_fires_if_any_signal_reaches_its_threshold():
    assert flags({"writing": 1.0, "mirror": 0.2}, {"writing": 2.0, "mirror": 0.2})
    assert not flags({"writing": 1.0, "mirror": 0.1}, {"writing": 2.0, "mirror": 0.2})
    assert not flags({"writing": 1.0}, {})

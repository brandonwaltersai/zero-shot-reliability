import hashlib
import io
import json
import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from PIL import Image

from src.calibration import (
    POLICIES,
    accept,
    calibration_error,
    choose_policy,
    choose_settings,
    fit_temperature,
    log_loss,
    paired_interval,
    rescale,
    risk_upper_bound,
    selective_result,
)
from src.corpus import load_taxonomy
from src.scoring import fetch, plan, read_manifest, read_scores, select_partitions, write_scores


def case(scores, true):
    return {"scores": scores, "true": true, "correct": true is not None and scores[true] == max(scores)}


def test_rescale_matches_softmax_of_scaled_logits():
    logits, t = [3.0, 1.0, -2.0], 2.5
    soft = lambda z: [math.exp(x) / sum(math.exp(y) for y in z) for x in z]
    assert rescale(soft(logits), t) == pytest.approx(soft([x / t for x in logits]))


def test_fit_temperature_recovers_a_known_overconfidence():
    # 80% of answers are right, so the best top score for two labels is 0.8.
    cases = [case([0.99, 0.01], 0)] * 80 + [case([0.99, 0.01], 1)] * 20
    t = fit_temperature(cases)
    assert rescale([0.99, 0.01], t)[0] == pytest.approx(0.8, abs=1e-3)
    assert log_loss([{**c, "scores": rescale(c["scores"], t)} for c in cases]) < log_loss(cases)


def test_calibration_error_known_values():
    assert calibration_error([case([0.8, 0.2], 0)] * 8 + [case([0.8, 0.2], 1)] * 2, bins=1) == pytest.approx(0.0)
    assert calibration_error([case([0.9, 0.1], 1)] * 10, bins=2) == pytest.approx(0.9)


@pytest.mark.parametrize("errors, accepted, bound", [(0, 59, 0.0495), (5, 210, 0.0494), (6, 210, 0.0555)])
def test_risk_upper_bound_matches_clopper_pearson(errors, accepted, bound):
    assert risk_upper_bound(errors, accepted) == pytest.approx(bound, abs=2e-4)


def test_selective_result_counts_an_unanswerable_accept_as_an_error():
    cases = [case([0.9, 0.1], 0), case([0.95, 0.05], None), case([0.6, 0.4], 0)]
    result = selective_result(cases, "confidence", 0.8)
    assert (result["accepted"], result["errors"], result["coverage"]) == (2, 1, pytest.approx(2 / 3))
    assert selective_result(cases, "confidence", 1.0)["risk"] is None


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_prefers_the_confident_prediction(policy):
    sharp, flat = [0.98, 0.01, 0.01], [0.4, 0.35, 0.25]
    assert accept(sharp, policy, 0.5) and not accept(flat, policy, 0.5)


def test_choose_policy_takes_the_widest_coverage_that_meets_the_limit():
    cases = [case([0.99, 0.01], 0)] * 100 + [case([0.9, 0.1], 0)] * 50 + [case([0.7, 0.3], 1)] * 30
    chosen = choose_policy(cases, max_risk=0.05, min_coverage=0.7)
    assert chosen["policy"] == "confidence" and chosen["accepted"] == 150 and chosen["errors"] == 0


def test_choose_policy_reports_no_go():
    assert choose_policy([case([0.9, 0.1], 1)] * 50, max_risk=0.05, min_coverage=0.7) is None


def test_paired_interval_is_repeatable_and_brackets_the_mean():
    low, high = paired_interval([0.1, 0.2, 0.3, 0.4] * 25)
    assert low < 0.25 < high and (low, high) == paired_interval([0.1, 0.2, 0.3, 0.4] * 25)


MANIFEST = [
    {"image_id": i, "class": c, "in_scope": s, "partition": p}
    for i, c, s, p in (
        ("a", "Cat", "true", "calibration"),
        ("b", "Clock", "false", "calibration"),
        ("c", "Dog", "true", "held_out"),
    )
]
TAXONOMY = {
    "classes": [
        {"open_images": n, "label": n.lower(), "synonym": "a " + n, "broader": "animal", "near": ["fox"]}
        for n in ("Cat", "Dog")
    ]
}


def test_held_out_photos_need_locked_settings(tmp_path):
    lock = tmp_path / "locked.json"
    assert {r["image_id"] for r in select_partitions(MANIFEST, False, lock)} == {"a", "b"}
    with pytest.raises(PermissionError):
        select_partitions(MANIFEST, True, lock)
    lock.write_text("{}")
    assert {r["image_id"] for r in select_partitions(MANIFEST, True, lock)} == {"c"}


def test_fetch_survives_a_dropped_connection_and_checks_the_file(monkeypatch):
    data = io.BytesIO()
    Image.new("RGB", (9, 9)).save(data, "PNG")
    dropped = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not dropped:
                dropped.append(True)
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data.getvalue())))
            self.end_headers()
            self.wfile.write(data.getvalue())

        def log_message(self, *args):
            """Keep test output quiet."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("src.scoring.PIXELS_URL", f"http://127.0.0.1:{server.server_port}/{{image_id}}")
    row = {"image_id": "a", "sha256": hashlib.sha256(data.getvalue()).hexdigest()}
    assert fetch(row).size == (9, 9) and dropped
    with pytest.raises(ValueError, match="no longer matches"):
        fetch({**row, "sha256": "0"})
    server.shutdown()


def test_plan_covers_every_condition_and_marks_out_of_scope():
    jobs = plan(MANIFEST, MANIFEST[:2], TAXONOMY)
    assert {j["condition"] for j in jobs if j["image_id"] == "a"} == {
        "coarse_complete",
        "coarse_omitted",
        "near_complete",
        "near_omitted",
        "overlap",
        "synonym",
        "blur",
        "jpeg",
    }
    (outside,) = [j for j in jobs if j["image_id"] == "b"]
    assert outside["condition"] == "coarse_complete" and outside["expected"] == []


def test_scores_round_trip_with_the_true_label(tmp_path):
    path = tmp_path / "scores.csv"
    jobs = [
        j
        for j in plan(MANIFEST, MANIFEST[:2], TAXONOMY)
        if j["condition"] in ("coarse_complete", "coarse_omitted", "overlap")
    ]
    write_scores(path, [{**j, "model": "m", "scores": [1 / len(j["labels"])] * len(j["labels"])} for j in jobs])
    rows = {(r["image_id"], r["condition"]): r for r in read_scores(path, MANIFEST, TAXONOMY)}
    assert rows["a", "coarse_complete"]["true"] == 0
    assert rows["a", "coarse_omitted"]["true"] is None
    assert rows["b", "coarse_complete"]["true"] is None and rows["b", "coarse_complete"]["correct"] is False
    assert rows["a", "coarse_complete"]["partition"] == "calibration"


def test_settings_come_only_from_calibration_photos():
    rows = [
        {
            **case([0.99, 0.01], 0 if i % 5 else 1),
            "model": "m",
            "condition": "coarse_complete",
            "partition": "calibration",
            "in_scope": True,
        }
        for i in range(100)
    ]
    base = choose_settings(rows, "m")
    noise = [{**r, "partition": "development", "true": 1, "correct": False} for r in rows]
    assert choose_settings(rows + noise, "m") == base
    assert base["policy"] is None and base["temperature"] > 1


def test_held_out_rows_are_refused_when_choosing_settings():
    row = {
        **case([0.9, 0.1], 0),
        "model": "m",
        "condition": "coarse_complete",
        "partition": "held_out",
        "in_scope": True,
    }
    with pytest.raises(ValueError, match="held-out"):
        choose_settings([row], "m")


def test_committed_open_results_come_from_the_committed_scores():
    docs = Path(__file__).resolve().parents[1] / "docs"
    cases = read_scores(docs / "scores_open.csv", read_manifest(), load_taxonomy())
    assert {c["partition"] for c in cases} == {"calibration", "development"}
    saved = json.loads((docs / "calibration_open.json").read_text())
    for model, expected in saved.items():
        settings = choose_settings(cases, model)
        assert settings["temperature"] == pytest.approx(expected["temperature"])
        for key in ("policy", "accepted", "errors"):
            assert settings["policy"][key] == expected["policy"][key]

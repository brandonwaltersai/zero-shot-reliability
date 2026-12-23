import csv
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.corpus import (
    LICENSE,
    PARTITIONS,
    Shortfall,
    build,
    check_manifest,
    corrupted,
    label_sets,
    load_taxonomy,
    review_page,
    write_review,
)

TAXONOMY = load_taxonomy(Path(__file__).resolve().parents[1] / "corpus" / "taxonomy.json")
SMALL = {
    "seed": "test",
    "near_duplicate_distance": 6,
    "active_classes": 2,
    "quota": {
        "in_scope": {"development": 1, "calibration": 1, "held_out": 1},
        "out_of_scope": {"development": 1, "calibration": 1, "held_out": 1},
    },
    "ancestors": {"Cat": ["Animal"], "Car": ["Vehicle"], "Dog": ["Animal"], "Clock": []},
    "classes": [{"open_images": n, "label": n.lower()} for n in ("Cat", "Car", "Dog")],
    "out_of_scope": ["Clock"],
}
NAMES = ["Cat", "Car", "Dog", "Clock", "Animal", "Vehicle"]


def noise(image_id):
    """A distinct deterministic image per id, standing in for the network."""
    data = hashlib.sha256(image_id.encode()).digest() * 3
    out = io.BytesIO()
    Image.frombytes("L", (9, 8), data[:72]).resize((90, 80), Image.NEAREST).save(out, "PNG")
    return out.getvalue()


class Source:
    """In-memory Open Images tables plus an image store."""

    def __init__(self):
        self.labels, self.images, self.bytes = [], [], {}

    def add(self, image_id, present, absent, **meta):
        self.labels += [
            {"ImageID": image_id, "LabelName": "/m/" + n, "Confidence": c}
            for names, c in ((present, "1"), (absent, "0"))
            for n in names
        ]
        self.images.append(
            {
                "ImageID": image_id,
                "Subset": "test",
                "OriginalLandingURL": "https://x/" + image_id,
                "License": LICENSE,
                "AuthorProfileURL": "https://x/author/" + image_id,
                "Author": image_id,
                "Title": "t",
                "Rotation": "0.0",
                **meta,
            }
        )
        self.bytes[image_id] = noise(image_id)

    def build(self, taxonomy=SMALL, rejected=(), accepted=None):
        return build(
            taxonomy,
            [("/m/" + n, n) for n in NAMES],
            self.labels,
            self.images,
            lambda subset, image_id: self.bytes[image_id],
            rejected,
            accepted,
        )


@pytest.fixture
def source():
    s = Source()
    for i in range(3):
        s.add(f"cat{i}", ["Cat"], ["Vehicle"])
        s.add(f"car{i}", ["Car"], ["Cat"])
        s.add(f"clock{i}", ["Clock"], ["Animal", "Vehicle"])
    return s


def test_build_fills_every_partition_and_is_deterministic(source):
    rows, *_ = source.build()
    assert {(r["class"], r["partition"]) for r in rows} == {(c, p) for c in ("Cat", "Car", "Clock") for p in PARTITIONS}
    assert [r["in_scope"] for r in rows if r["class"] == "Clock"] == ["false"] * 3
    source.labels.reverse()
    source.images.reverse()
    assert source.build()[0] == rows


@pytest.mark.parametrize(
    "present, absent, meta, reason",
    [
        (["Cat", "Car"], [], {}, "another class present"),
        (["Cat"], ["Cat", "Vehicle"], {}, "conflicting labels"),
        (["Cat"], ["Animal", "Vehicle"], {}, "conflicting labels"),
        (["Cat"], ["Vehicle"], {"License": "https://other"}, "licence"),
        (["Cat"], ["Vehicle"], {"AuthorProfileURL": ""}, "no author"),
        (["Cat"], ["Vehicle"], {"Rotation": "90.0"}, "rotation"),
        (["Cat"], ["Vehicle"], {"AuthorProfileURL": "https://x/author/car0"}, "author already used"),
    ],
)
def test_unusable_images_are_excluded_and_counted(source, present, absent, meta, reason):
    source.add("bad", present, absent, **meta)
    taxonomy = {**SMALL, "quota": {**SMALL["quota"], "in_scope": {"development": 1, "calibration": 1, "held_out": 9}}}
    with pytest.raises(Shortfall) as error:
        source.build({**taxonomy, "classes": SMALL["classes"][:2]})
    census = error.value.census
    assert set(census) == {"Cat", "Car", "Clock"}
    assert census["Car" if reason == "author already used" else "Cat"][reason] == 1


def test_unlabelled_other_class_is_accepted_for_review(source):
    source.labels = [r for r in source.labels if r["Confidence"] == "1"]
    assert len(source.build()[0]) == 9


def test_reviewer_rejection_is_replaced_by_the_next_candidate(source):
    source.add("cat3", ["Cat"], [])
    before = {r["image_id"] for r in source.build()[0] if r["class"] == "Cat"}
    out = sorted(before)[0]
    after = {r["image_id"] for r in source.build(rejected=[out])[0] if r["class"] == "Cat"}
    assert after == {"cat0", "cat1", "cat2", "cat3"} - {out}


def test_rejecting_an_unknown_image_is_an_error(source):
    with pytest.raises(ValueError, match="typo"):
        source.build(rejected=["typo"])


def test_review_page_numbers_every_image_and_escapes_author_text(source):
    source.images[0]["Author"] = "<script>|x"
    rows = [r for r in source.build()[0] if r["class"] == "Cat"]
    page = review_page("Cat", rows, ["cat", "car"])
    assert all(f"<b>{i}</b>" in page and r["image_id"] in page for i, r in enumerate(rows, 1))
    assert "<script>" not in page


def test_review_pages_show_only_photos_not_yet_accepted(source, tmp_path):
    rows, *_ = source.build()
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "old.md").write_text("stale")
    accepted = [r["image_id"] for r in rows if r["image_id"] != "cat1"]
    extra = next(r for r in rows if r["image_id"] == "cat1")
    write_review(manifest, tmp_path / "review", SMALL, accepted, [{**extra, "image_id": "extra"}])
    assert [p.name for p in (tmp_path / "review").iterdir()] == ["replacements.md"]
    page = (tmp_path / "review" / "replacements.md").read_text(encoding="utf-8")
    assert "cat1" in page and "extra" in page and "cat0" not in page


def test_spares_are_the_next_candidates_for_classes_still_under_review(source):
    for i in range(3, 24):
        source.add(f"cat{i}", ["Cat"], [])
    rows, _, none = source.build()
    assert none == []
    accepted = [r["image_id"] for r in rows if r["class"] != "Cat"]
    again, _, spares = source.build(accepted=accepted)
    assert again == rows
    assert {(r["class"], r["partition"]) for r in spares} == {("Cat", "spare")} and len(spares) == 15
    first = [r["image_id"] for r in rows if r["class"] == "Cat"]
    after = source.build(rejected=first)[0]
    assert [r["image_id"] for r in after if r["class"] == "Cat"] == [r["image_id"] for r in spares[:3]]


def test_accepted_photos_are_used_before_unreviewed_ones(source):
    source.add("cat3", ["Cat"], [])
    unused = {"cat0", "cat1", "cat2", "cat3"} - {r["image_id"] for r in source.build()[0]}
    assert unused <= {r["image_id"] for r in source.build(accepted=unused)[0]}


def test_near_duplicate_by_another_author_is_excluded(source):
    source.bytes["cat1"] = source.bytes["cat0"]
    with pytest.raises(Shortfall, match="Cat"):
        source.build({**SMALL, "classes": SMALL["classes"][:2]})


def test_short_class_is_replaced_by_the_next_reserve(source):
    source.labels = [r for r in source.labels if r["ImageID"] != "car0"]
    for i in range(3):
        source.add(f"dog{i}", ["Dog"], ["Cat"])
    for i in range(3):
        source.labels.append({"ImageID": f"cat{i}", "LabelName": "/m/Dog", "Confidence": "0"})
    rows, *_ = source.build()
    assert {r["class"] for r in rows} == {"Cat", "Dog", "Clock"}


def test_unknown_class_name_is_rejected(source):
    with pytest.raises(ValueError, match="Unicorn"):
        source.build({**SMALL, "out_of_scope": ["Unicorn"], "ancestors": {**SMALL["ancestors"], "Unicorn": []}})


@pytest.mark.parametrize("field", ["image_id", "author_url", "sha256", "dhash"])
def test_check_manifest_rejects_leakage(source, field):
    rows, *_ = source.build()
    rows[1][field] = rows[0][field]
    with pytest.raises(ValueError):
        check_manifest(rows, SMALL)


def test_check_manifest_rejects_a_missing_image(source):
    rows, *_ = source.build()
    with pytest.raises(ValueError, match="quota"):
        check_manifest(rows[1:], SMALL)


def test_approved_corpus_size():
    quota = TAXONOMY["quota"]
    n_in, n_out = TAXONOMY["active_classes"], len(TAXONOMY["out_of_scope"])
    assert {p: (n_in * quota["in_scope"][p], n_out * quota["out_of_scope"][p]) for p in PARTITIONS} == {
        "development": (100, 20),
        "calibration": (200, 30),
        "held_out": (300, 50),
    }


@pytest.mark.parametrize("name", [c["open_images"] for c in TAXONOMY["classes"]])
def test_label_sets_keep_or_omit_the_true_class_as_named(name):
    active = TAXONOMY["classes"][: TAXONOMY["active_classes"]]
    entry = next(c for c in TAXONOMY["classes"] if c["open_images"] == name)
    if entry not in active:
        active = active[:-1] + [entry]
    sets = label_sets(active, name)
    assert set(sets) == {"coarse_complete", "coarse_omitted", "near_complete", "near_omitted", "overlap", "synonym"}
    for key, (labels, expected) in sets.items():
        assert len(labels) == len({x.lower() for x in labels}) >= 2
        assert expected and bool(set(labels) & set(expected)) is not key.endswith("omitted")


def test_committed_manifest_meets_the_quota_without_leakage():
    path = Path(__file__).resolve().parents[1] / "corpus" / "manifest.csv"
    with path.open(encoding="utf-8", newline="") as text:
        check_manifest(list(csv.DictReader(text)), TAXONOMY)


def test_corrupted_copies_are_repeatable_and_degraded():
    clean = Image.open(io.BytesIO(noise("x"))).convert("RGB").resize((448, 300))
    first, second = corrupted(clean, TAXONOMY["corruptions"]), corrupted(clean, TAXONOMY["corruptions"])
    assert set(first) == {"blur", "jpeg"}
    for kind, image in first.items():
        assert min(image.size) == 224
        assert image.tobytes() == second[kind].tobytes() != clean.resize(image.size).tobytes()


def test_frozen_manifest_holds_only_reviewed_photos():
    folder = Path(__file__).resolve().parents[1] / "corpus"
    data = (folder / "manifest.csv").read_bytes()
    assert hashlib.sha256(data).hexdigest() in (folder / "README.md").read_text(encoding="utf-8")
    ids = {r["image_id"] for r in csv.DictReader(io.StringIO(data.decode("utf-8")))}
    assert ids <= set(json.loads((folder / "accepted.json").read_text()))
    assert not ids & set(json.loads((folder / "rejected.json").read_text()))

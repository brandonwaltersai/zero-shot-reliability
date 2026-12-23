"""Reproduces the experiments documented in docs/results.md.

Run directly (`python -m src.experiments`) to regenerate the numbers --
everything in the results doc traces back to this file, not an ad hoc run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compare_models import MODELS, compare_models
from .images import load_images_from_urls, validate_candidate_labels
from .selective import evaluate_policy, make_case
from .zero_shot import confidence_metrics, flag_low_confidence, run_zero_shot

# Pinned to commits so the evidence images cannot change underneath the results.
IMAGE_URLS = {
    "cat": "https://raw.githubusercontent.com/DeGirum/PySDKExamples/30c9a54bf79a7cae33643a417167bb763e4f57ee/images/Cat.jpg",
    "dog": "https://github.com/pytorch/hub/raw/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg",
    "airliner": "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/bc69043e2862758a1906c6a24a792bb28c6bb2ff/n02690373_airliner.JPEG",
    "cab": "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/bc69043e2862758a1906c6a24a792bb28c6bb2ff/n02930766_cab.JPEG",
    "pizza": "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/bc69043e2862758a1906c6a24a792bb28c6bb2ff/n07873807_pizza.JPEG",
    "elephant": "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/bc69043e2862758a1906c6a24a792bb28c6bb2ff/n02504458_African_elephant.JPEG",
}

COARSE_LABELS = [
    "cat", "dog", "airplane", "car", "pizza", "elephant",
    "tiger", "lion", "house pet", "wild animal", "vehicle", "food",
]

EXPECTED_BY_IMAGE = {
    "cat": ["cat"], "dog": ["dog"], "airliner": ["airplane"],
    "cab": ["car"], "pizza": ["pizza"], "elephant": ["elephant"],
}

NEAR_MISS_LABELS = {
    "cat": ["tabby cat", "house cat", "domestic cat", "kitten", "calico cat",
            "orange cat", "stray cat", "feral cat", "siamese cat", "persian cat"],
    "dog": ["golden retriever", "labrador", "puppy", "terrier", "hound",
            "sheepdog", "poodle", "mixed breed dog", "stray dog", "working dog"],
    "elephant": ["african elephant", "asian elephant", "bull elephant", "elephant calf",
                 "elephant herd", "tusker", "young elephant", "wild elephant",
                 "savanna elephant", "forest elephant"],
}

MISMATCHED_LABELS = ["car", "airplane", "building", "mountain", "ocean", "furniture"]


def run_model_comparison():
    """Experiment 1: two CLIP checkpoints, six diverse images, coarse labels."""
    image_names = list(IMAGE_URLS.keys())
    images, _ = load_images_from_urls([IMAGE_URLS[name] for name in image_names])
    labels = validate_candidate_labels(COARSE_LABELS)
    return compare_models(images, labels, expected_by_image=EXPECTED_BY_IMAGE, image_names=image_names)


def run_label_sensitivity():
    """Experiment 2: same image/model, coarse vs. near-miss labels, per subject."""
    results = {}
    for name in NEAR_MISS_LABELS:
        images, _ = load_images_from_urls([IMAGE_URLS[name]])
        img = images[0]
        coarse = confidence_metrics(run_zero_shot(img, COARSE_LABELS))
        near_miss = confidence_metrics(run_zero_shot(img, NEAR_MISS_LABELS[name]))
        results[name] = {"coarse": coarse, "near_miss": near_miss}
    return results


def run_mismatched_labels():
    """Experiment 3: label set that omits the true class entirely, per image."""
    results = {}
    for name in ("cat", "dog", "elephant"):
        images, _ = load_images_from_urls([IMAGE_URLS[name]])
        img = images[0]
        df = run_zero_shot(img, MISMATCHED_LABELS)
        metrics = confidence_metrics(df)
        results[name] = {
            "top1_label": df.iloc[0]["label"],
            "metrics": metrics,
            "flags": flag_low_confidence(metrics),
        }
    return results


def run_baseline():
    """Every documented prediction with its full score distribution, plus policy results.

    Near-miss predictions stay unscored: no ground truth was defined for them.
    """
    names = list(IMAGE_URLS)
    images = dict(zip(names, load_images_from_urls([IMAGE_URLS[n] for n in names])[0], strict=True))
    base = "clip-vit-base-patch32"
    plan = [(m, n, "coarse", COARSE_LABELS) for m in MODELS for n in names]
    plan += [(base, n, "near_miss", NEAR_MISS_LABELS[n]) for n in NEAR_MISS_LABELS]
    plan += [(base, n, "true_class_omitted", MISMATCHED_LABELS) for n in ("cat", "dog", "elephant")]

    predictions, groups = [], {}
    for model, name, label_set, labels in plan:
        df = run_zero_shot(images[name], labels, model_id=MODELS[model])
        row = {"model": model, "image": name, "label_set": label_set, "top1": df.loc[0, "label"],
               "scores": {k: round(float(v), 6) for k, v in zip(df["label"], df["score"])}}
        if label_set != "near_miss":
            case = make_case(df["label"], df["score"], EXPECTED_BY_IMAGE[name])
            row.update(correct=case["correct"], in_scope=case["known_in_scope"])
            if label_set == "coarse":
                groups.setdefault(f"{model} / in-scope only", []).append(case)
            if model == base:
                groups.setdefault(f"{model} / in-scope + omitted class", []).append(case)
        predictions.append(row)

    policies = {
        "unconditional": {"threshold": 0, "gap": 0, "require_scope": False},
        "confidence_only": {"require_scope": False},
        "oracle_scope_and_confidence": {},
    }
    return {
        "predictions": predictions,
        "policies": {g: {p: evaluate_policy(c, **kw) for p, kw in policies.items()} for g, c in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, help="write the full baseline here and skip the tables")
    args = parser.parse_args()
    if args.json:
        args.json.write_text(json.dumps(run_baseline(), indent=1) + "\n")
        raise SystemExit

    print("=== Model comparison ===")
    print(run_model_comparison().to_string())
    print("\n=== Label sensitivity ===")
    for name, r in run_label_sensitivity().items():
        print(name, r)
    print("\n=== Mismatched labels ===")
    for name, r in run_mismatched_labels().items():
        print(name, r)

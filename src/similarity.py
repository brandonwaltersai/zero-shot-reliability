"""Raw CLIP similarity between each open photo and every label or vocabulary word.

`python -m src.similarity --out similarity.npz` encodes each photo and each text once.
Texts use the same "This is a photo of ..." template as the zero-shot pipeline.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from transformers import CLIPModel, CLIPProcessor

from .compare_models import MODELS
from .corpus import NAMES_URL, download, load_taxonomy
from .scoring import fetch, plan, read_manifest, select_partitions
from .zero_shot import MODEL_REVISIONS

STEP = 2e-5


def save_similarity(path, photos, texts, tables, scales):
    """Save similarities as 16-bit steps of 0.00002, small enough to commit."""
    arrays = {f"table/{m}": np.round(np.asarray(t) / STEP).astype(np.int16) for m, t in tables.items()}
    arrays |= {f"scale/{m}": np.array(s) for m, s in scales.items()}
    np.savez_compressed(path, photos=np.array(photos), texts=np.array(texts), **arrays)


def load_similarity(path):
    """Read saved similarities as {model: {photo: {text: similarity}}}."""
    with np.load(path) as data:
        photos, texts = data["photos"].tolist(), data["texts"].tolist()
        models = [k.removeprefix("table/") for k in data.files if k.startswith("table/")]
        rows = {
            m: {
                p: dict(zip(texts, (line * STEP).tolist())) for p, line in zip(photos, data[f"table/{m}"].astype(float))
            }
            for m in models
        }
        return {"photos": photos, "texts": texts, "rows": rows, "scale": {m: float(data[f"scale/{m}"]) for m in models}}


def encode(model_id, photos, prompts):
    """Cosine similarity of every photo with every prompt, and the model's own logit scale."""
    revision = MODEL_REVISIONS[model_id]
    model = CLIPModel.from_pretrained(model_id, revision=revision).eval()
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)

    def run(some_texts, some_photos):
        inputs = processor(text=some_texts, images=some_photos, return_tensors="pt", padding=True)
        out = model(**inputs)
        return out.text_embeds.detach().numpy(), out.image_embeds.detach().numpy()

    text_side = np.concatenate([run(prompts[i : i + 64], photos[:1])[0] for i in range(0, len(prompts), 64)])
    image_side = np.concatenate([run(prompts[:1], photos[i : i + 16])[1] for i in range(0, len(photos), 16)])
    return image_side @ text_side.T, float(model.logit_scale.detach().exp())


def main():
    """Encode the open partitions, or the held-out one once settings are locked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    manifest, taxonomy = read_manifest(), load_taxonomy()
    rows = select_partitions(manifest, args.held_out)
    with download(NAMES_URL) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
        names = [row[1] for row in csv.reader(text) if row[0].startswith("/m/")]
    offered = {label for job in plan(manifest, rows, taxonomy) for label in job["labels"]}
    texts = sorted(offered) + sorted(set(names) - offered)
    photos = [fetch(r) for r in rows]
    prompts = [f"This is a photo of {t}." for t in texts]
    encoded = {name: encode(model_id, photos, prompts) for name, model_id in MODELS.items()}
    save_similarity(
        args.out,
        [r["image_id"] for r in rows],
        texts,
        {m: table for m, (table, _) in encoded.items()},
        {m: scale for m, (_, scale) in encoded.items()},
    )


if __name__ == "__main__":
    main()

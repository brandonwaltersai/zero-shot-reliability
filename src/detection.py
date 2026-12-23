"""Signals for noticing that the right answer is not among the offered labels."""

from __future__ import annotations

import math

import numpy as np


def build_vocabulary(names, taxonomy, strict):
    """General words that compete with the offered labels; parent categories never do.

    The strict version also drops every name sharing a word with a corpus class.
    """
    parents = {a for chain in taxonomy["ancestors"].values() for a in chain}
    classes = [t for c in taxonomy["classes"] for t in (c["open_images"], c["label"])] + taxonomy["out_of_scope"]
    banned = {word for name in classes for word in name.lower().split()} if strict else set()
    return [n for n in names if n not in parents and not banned & set(n.lower().split())]


def top_similarity(similarity, offered):
    """Raw similarity of the best offered label."""
    return max(similarity[label] for label in offered)


def confidence(similarity, offered, scale):
    """Top softmax score over the offered labels: the baseline."""
    top = top_similarity(similarity, offered)
    return 1 / math.fsum(math.exp(scale * (similarity[x] - top)) for x in offered)


def share(similarity, offered, vocabulary, scale):
    """Share of softmax weight the offered labels keep against the vocabulary."""
    same = {x.lower() for x in offered}
    rivals = [similarity[w] for w in vocabulary if w.lower() not in same]
    top = max(top_similarity(similarity, offered), max(rivals))
    ours = math.fsum(math.exp(scale * (similarity[x] - top)) for x in offered)
    return ours / (ours + math.fsum(math.exp(scale * (r - top)) for r in rivals))


def wins(positive, negative):
    """Pairwise comparison table: 1 where the answerable case scores higher, 0.5 on ties."""
    a, b = np.asarray(positive, float)[:, None], np.asarray(negative, float)[None, :]
    return (a > b) + 0.5 * (a == b)


def auroc(positive, negative):
    """Chance that a random answerable case scores above a random unanswerable one."""
    return float(wins(positive, negative).mean())


def paired_auroc_interval(new, old, positive_photos, negative_photos, draws=10000, seed=20261223):
    """95% bootstrap interval of AUROC(new) - AUROC(old), resampling whole photos."""
    difference = wins(*new) - wins(*old)
    photos = sorted(set(positive_photos) | set(negative_photos))
    place = {p: i for i, p in enumerate(photos)}
    counts = np.random.default_rng(seed).multinomial(len(photos), [1 / len(photos)] * len(photos), size=draws)
    a = counts[:, [place[p] for p in positive_photos]].astype(float)
    b = counts[:, [place[p] for p in negative_photos]].astype(float)
    values = ((a @ difference) * b).sum(axis=1) / (a.sum(axis=1) * b.sum(axis=1))
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def keep_threshold(values, keep):
    """Highest threshold that still accepts at least the `keep` share of these values."""
    ordered = sorted(values, reverse=True)
    return ordered[math.ceil(keep * len(ordered)) - 1]

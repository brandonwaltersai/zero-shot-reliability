# Results

CLIP zero-shot image classification, CPU inference, six public stock
images spanning distinct categories (cat, dog, airliner, cab, pizza,
African elephant — one canonical image per class from
[imagenet-sample-images](https://github.com/EliSchwartz/imagenet-sample-images)
plus two common CLIP-demo photos). Reproducible via
[`src/experiments.py`](../src/experiments.py) — every number below traces
to that file, not an ad hoc run.

## 1) Model comparison — six images, twelve coarse labels

| Model | Image | Top-1 | Score | Correct? |
|---|---|---|---:|---|
| clip-vit-base-patch32 | cat | cat | 0.704 | ✓ |
| clip-vit-base-patch32 | dog | dog | 0.822 | ✓ |
| clip-vit-base-patch32 | airliner | airplane | 0.863 | ✓ |
| clip-vit-base-patch32 | cab | car | 0.750 | ✓ |
| clip-vit-base-patch32 | pizza | pizza | 0.982 | ✓ |
| clip-vit-base-patch32 | elephant | elephant | 0.960 | ✓ |
| clip-vit-base-patch16 | cat | cat | 0.660 | ✓ |
| clip-vit-base-patch16 | dog | dog | 0.969 | ✓ |
| clip-vit-base-patch16 | airliner | airplane | 0.977 | ✓ |
| clip-vit-base-patch16 | cab | **vehicle** | 0.529 | ✗ (exact-match) |
| clip-vit-base-patch16 | pizza | pizza | 0.978 | ✓ |
| clip-vit-base-patch16 | elephant | elephant | 0.922 | ✓ |

patch32 gets 6/6 exact string matches; patch16 gets 5/6 — but its one
"miss" is calling the cab photo "vehicle" instead of "car," which isn't
really wrong, it's a different valid label for the same object. That's
itself a finding: measuring "accuracy" against one expected string
undercounts a model that's giving a defensible answer at a different
level of the label hierarchy. Model size doesn't cleanly predict which
model is more confident on a given image either — patch16 is far more
confident on the dog (0.969 vs. 0.822) but less confident on the cat
(0.660 vs. 0.704).

## 2) Label sensitivity — same image, same model, coarse vs. near-miss labels

`clip-vit-base-patch32`, coarse label set (12 broad categories) vs. ten
overlapping near-miss labels specific to that subject (e.g. cat breeds
for the cat photo):

| Image | Coarse top1 / gap / entropy | Near-miss top1 / gap / entropy |
|---|---|---|
| cat | 0.704 / 0.579 / 1.01 | 0.521 / 0.310 / 1.21 |
| dog | 0.822 / 0.692 / 0.64 | 0.582 / 0.289 / 1.15 |
| elephant | 0.960 / 0.923 / 0.18 | 0.926 / 0.895 / 0.39 |

The confidence drop is large on 2 of 3 subjects and far weaker on the third:
cat loses 0.18 and dog 0.24, while the elephant barely moves (0.960 → 0.926).
Entropy tells a different story: it rises 1.2× for the cat, 1.8× for the dog
and 2.1× for the elephant, whose starting entropy was very low.

> **Correction (December 2026).** This section used to say cat and dog lost
> "~0.24–0.28" and "roughly double[d] their entropy". The table never
> supported that; its measurements are unchanged and have been reproduced.
> It also credited the elephant result to an unambiguous photo. The top label
> there is "elephant herd" (0.926) and the photo does show a herd, so that
> label set contains one clearly best answer. The dog set, by contrast, has no
> label for the dog's apparent spitz/Samoyed type. The three sets therefore
> differ in completeness as well as granularity, and this experiment cannot
> separate the two.

**The
label-sensitivity effect is real but not universal — its size depends on
how genuinely visually ambiguous the near-miss labels are for the
specific image, not a fixed property of "adding more labels."**

## 3) Confidently wrong: label set missing the true class

Same three images, one label set that omits the correct answer entirely
(`car, airplane, building, mountain, ocean, furniture`) — a stand-in for
an incomplete label taxonomy, a realistic real-world failure mode:

| Image | Top-1 (wrong) | Score | Guardrail catches it? |
|---|---|---:|---|
| cat | car | 0.509 | **No** |
| dog | airplane | **0.805** | **No** |
| elephant | furniture | 0.414 | Yes |

The default guardrail (`top1 < 0.50` or `gap < 0.10`) catches the
elephant case but misses both the cat and — more strikingly — the dog,
where the model returns "airplane" for a photo of a dog at **80.5%
confidence**, comfortably clearing the threshold. Two out of three
confidently-wrong answers from an incomplete label set pass a
confidence-based safety check undetected. This isn't a threshold-tuning
problem (a higher `top1_threshold` would eventually catch the dog case
too, at the cost of also flagging plenty of correct high-confidence
answers) — it's a category of failure that confidence alone cannot
distinguish from genuine certainty, because from the model's perspective
there genuinely is no better answer inside the label set it was given.

## 4) Baseline policies — same predictions, measured risk and coverage

Real inference, reproduced in CI on 22 December 2026; full scores in
[`baseline.json`](baseline.json). All 33 values in the tables above matched.
Risk is errors ÷ accepted, using the exact-match labels from experiment 1.

| Predictions | Policy | Accepted | Errors | Coverage | Risk |
|---|---|---:|---:|---:|---:|
| patch32, 6 in scope + 3 true class omitted | Accept everything | 9/9 | 3 | 1.00 | 0.33 |
| same | Confidence only (0.50 / 0.10) | 8/9 | 2 | 0.89 | 0.25 |
| same | Oracle scope + confidence | 6/9 | 0 | 0.67 | 0.00 |
| patch16, 6 in scope | Accept everything | 6/6 | 1 | 1.00 | 0.17 |
| same | Confidence only | 5/6 | 0 | 0.83 | 0.00 |

The oracle row reads scope from the ground truth. It is an upper bound on what
a scope signal could add, **not a detector and not a deployable result**. With
at most nine predictions, no row estimates population risk: zero errors in six
still allows a true error rate up to about 39% (one-sided 95% bound).

## Why this pairing

Same three-part structure as the other benchmarks in this portfolio:
hold everything fixed except one variable, and let the real numbers show
where the convenient assumption ("high confidence = trustworthy," "more
labels always means more confusion") breaks — and, honestly, where it
doesn't (the elephant case in experiment 2).

# Missing-answer detection: results on the open photos

Real CLIP encoding in GitHub Actions, [run 51328127733](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51328127733), 23 December 2026. Similarities are in [`similarity_open.npz`](similarity_open.npz), all measures in [`detection_open.json`](detection_open.json). The [plan](missing-answer-plan.md) was committed first. Recomputed confidence matches the earlier pipeline scores to within 0.0005.

**These are not final results.** The 350 held-out photos have not been scored.

## Can each signal tell that the answer is missing?

AUROC on the 230 calibration photos. 0.5 is guessing, 1.0 is perfect. Brackets: 95% interval of the gain over confidence.

| Signal | ViT-B/32, similar labels (deciding) | ViT-B/32, main labels | ViT-B/16, similar labels | ViT-B/16, main labels |
|---|---|---|---|---|
| Confidence (baseline) | 0.675 | 0.973 | 0.731 | 0.984 |
| Similarity | 0.741 [+0.031, +0.105] | 0.952 [-0.037, -0.006] | 0.750 [-0.013, +0.053] | 0.952 [-0.049, -0.017] |
| Strict vocabulary share | 0.736 [+0.021, +0.108] | 0.969 [-0.017, +0.007] | 0.768 [+0.001, +0.079] | 0.969 [-0.031, -0.003] |
| Open vocabulary share | 0.811 [+0.095, +0.183] | 0.981 [-0.002, +0.019] | 0.831 [+0.065, +0.139] | 0.977 [-0.020, +0.003] |

## In practice

Unanswerable ViT-B/32 cases still let through when the threshold keeps 90% of answerable ones. Lower is better.

| Signal | Similar labels | Main labels |
|---|---:|---:|
| Confidence | 61.5% | 22.2% |
| Similarity | 60.0% | 9.6% |
| Strict vocabulary share | 65.0% | 1.3% |
| Open vocabulary share | 49.0% | 0.9% |

## What this shows

- Comparing the offered labels with a general vocabulary carries information that confidence misses.
- The gain is largest when the vocabulary can name the missing answer. Without that, it is modest.
- **No signal is good enough to stand alone when the labels are similar.** The best one still lets about half of the unanswerable cases through.

## A flaw in the plan

The plan picks the candidate by the deciding comparison alone. That selects similarity over strict vocabulary share by 0.741 to 0.736, which is within noise. On the main labels similarity is worse than confidence by an interval that excludes zero, so on this evidence it would be expected to fail the plan's second check. Strict vocabulary share does not have that problem for ViT-B/32, the deciding model, though it does for ViT-B/16.

The choice rule has not been changed. Any change would be made after seeing these calibration results and must be recorded as such, before the held-out photos are scored.

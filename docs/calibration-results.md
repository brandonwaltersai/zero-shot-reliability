# Calibration and abstention: results on the open photos

Real CLIP inference in GitHub Actions, [run 51247821980](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51247821980), 22 December 2026. Scores are in [`scores_open.csv`](scores_open.csv), all measures in [`calibration_open.json`](calibration_open.json). The [plan](calibration-plan.md) was committed first.

**These are not final results.** Settings were chosen on the calibration photos, so numbers there are optimistic. The 350 held-out photos have not been scored.

## Calibration

Log-loss on the 200 in-scope calibration photos, before and after one temperature per model. Lower is better.

| Labels offered | ViT-B/32 accuracy | ViT-B/32 log-loss (T = 0.25) | ViT-B/16 accuracy | ViT-B/16 log-loss (T = 0.44) |
|---|---:|---|---:|---|
| Ten main labels (used for fitting) | 99.0% | 0.069 to 0.025 | 98.5% | 0.062 to 0.030 |
| Similar labels | 76.5% | **0.747 to 2.152** | 82.0% | **0.737 to 1.277** |
| Main plus broader labels | 99.0% | 0.238 to 0.227 | 99.0% | 0.259 to 0.260 |
| Synonyms | 96.0% | 0.114 to 0.168 | 97.5% | 0.073 to 0.051 |
| Blurred | 87.0% | 0.379 to 0.514 | 91.5% | 0.288 to 0.292 |
| Compressed | 95.5% | 0.186 to 0.254 | 96.0% | 0.148 to 0.150 |

- With ten clearly different labels CLIP is slightly underconfident, so the fitted temperature sharpens its scores.
- **Correction, 23 December 2026:** for main plus broader labels, log-loss counts only the specific label although accuracy also accepts the broader one. Counting both, it goes from 0.067 to 0.024 for ViT-B/32 and from 0.059 to 0.029 for ViT-B/16, an improvement.
- With similar labels CLIP is already overconfident, and the same temperature makes that worse. The 95% intervals of the change exclude zero for both models.
- **One temperature did not carry over between label sets here.** Published work found that it can. This corpus differs: the fitting labels are very easy, and only 2 or 3 of the 200 answers were wrong, so the fit rests on little evidence.
- Typical similar-label errors for ViT-B/32 across calibration and development photos: bicycles called unicycles (15 of 30), laptops called tablet computers (9 of 30), horses called mules (8 of 30).

## Abstention

All 230 calibration photos, 30 of them out of scope.

| Model | Rule | Answered | Errors | Coverage | Risk | Upper bound on risk |
|---|---|---:|---:|---:|---:|---:|
| ViT-B/32 | Answer everything | 230 | 32 | 100% | 13.9% | 18.2% |
| ViT-B/32 | Entropy, chosen by the plan | 192 | 4 | 83.5% | 2.1% | 4.7% |
| ViT-B/16 | Answer everything | 230 | 33 | 100% | 14.3% | 18.7% |
| ViT-B/16 | Entropy, chosen by the plan | 199 | 4 | 86.5% | 2.0% | 4.5% |

All four rules performed almost the same. Entropy won by one photo for each model, which is not evidence that it is better.

## When the right answer is not offered

| Labels offered | Model | Raw top score 0.5 or more | Raw top score 0.8 or more |
|---|---|---:|---:|
| Main labels without the true one | ViT-B/32 | 77 of 200 | 14 of 200 |
| Main labels without the true one | ViT-B/16 | 63 of 200 | 13 of 200 |
| Similar labels without the true one | ViT-B/32 | 158 of 200 | 80 of 200 |
| Similar labels without the true one | ViT-B/16 | 151 of 200 | 68 of 200 |

This repeats the first study's finding on far more photos: a confident score does not show that the right answer was offered. It is worst when the labels on offer are similar to the missing one.

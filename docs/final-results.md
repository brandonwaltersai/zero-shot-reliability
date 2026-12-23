# Final held-out results

350 photos the settings had never seen: 300 of the ten main classes and 50 out of scope. Real CLIP inference in GitHub Actions, [run 51353228751](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51353228751), 23 December 2026. Settings were locked first in [`locked_settings.json`](locked_settings.json) and judged once by [`src/final.py`](../src/final.py). All measures are in [`final.json`](final.json).

An earlier start, run 51352316777, lost its connection while downloading photos and stopped before any model ran. Only download retries were added before the second start.

## Verdicts

| Question | Pass mark | ViT-B/32 (decides) | ViT-B/16 |
|---|---|---|---|
| Does one temperature improve calibration? | 95% interval of the log-loss change below zero | **NO-GO**: -0.029 [-0.055, +0.005] | GO: -0.026 [-0.044, -0.003] |
| Can a simple rule keep risk low at useful coverage? | Upper bound on risk at most 5%, coverage at least 70% | **GO**: bound 3.6%, coverage 83.7% | GO: bound 4.0%, coverage 83.4% |
| Can a signal spot a missing answer better than confidence? | AUROC gain above zero on similar labels, no clear loss on main labels | **GO**: 0.734 against 0.643 | GO: 0.760 against 0.700 |

## Calibration

| Labels offered | ViT-B/32 accuracy | Log-loss change | ViT-B/16 accuracy | Log-loss change |
|---|---:|---|---:|---|
| Ten main labels (deciding) | 98.7% | -0.029 [-0.055, +0.005] | 97.3% | -0.026 [-0.044, -0.003] |
| Similar labels | 74.0% | **+0.855 [+0.560, +1.198]** | 81.3% | **+0.328 [+0.166, +0.514]** |
| Main plus broader labels | 97.3% | +0.051 [-0.043, +0.161] | 97.7% | +0.030 [-0.026, +0.093] |
| Synonyms | 96.3% | +0.018 [-0.030, +0.078] | 95.7% | +0.013 [-0.019, +0.051] |
| Blurred | 90.0% | +0.122 [+0.002, +0.261] | 92.3% | +0.002 [-0.049, +0.062] |
| Compressed | 96.7% | +0.019 [-0.057, +0.115] | 96.3% | -0.032 [-0.056, -0.005] |

Positive means worse.

> **Correction, 23 December 2026.** In the "main plus broader labels" row, accuracy accepts the broader answer ("animal" for a cat) but log-loss counts only the specific one. ViT-B/32 chose an accepted broader label 18 times and ViT-B/16 26 times. Counting every accepted answer, the changes are -0.020 [-0.044, +0.007] and -0.020 [-0.040, +0.005]. That row did not decide any verdict. The locked measure and [`final.json`](final.json) are unchanged.

The temperature should not be used to report probabilities: it did not pass for the deciding model, and it clearly makes scores less honest when labels are similar.

## Abstention

| Model | Rule | Answered | Errors | Coverage | Risk | Upper bound |
|---|---|---:|---:|---:|---:|---:|
| ViT-B/32 | Answer everything | 350 | 54 | 100% | 15.4% | 19.0% |
| ViT-B/32 | Locked entropy rule | 293 | 5 | 83.7% | 1.7% | 3.6% |
| ViT-B/16 | Answer everything | 350 | 58 | 100% | 16.6% | 20.2% |
| ViT-B/16 | Locked entropy rule | 292 | 6 | 83.4% | 2.1% | 4.0% |

All five ViT-B/32 errors were out-of-scope photos. The rule let through 5 of those 50.

**This pass covers one setting: the ten main labels, with one photo in seven out of scope.** Looked at afterwards, not planned, and not a verdict: applied to similar labels, the same ViT-B/32 rule answered 60% of answerable cases with 8.9% risk. When the true label was removed it still answered 41.7% of cases with similar labels and 23.7% with main labels, all of them wrong.

## Missing answers

AUROC, and the share of unanswerable cases let through at the locked threshold, for ViT-B/32.

| Signal | Similar labels | Let through | Main labels | Let through |
|---|---:|---:|---:|---:|
| Confidence | 0.643 | 63.3% | 0.978 | 24.3% |
| Similarity | 0.722 | 57.7% | 0.948 | 6.0% |
| **Strict vocabulary share (deciding)** | **0.734** | 67.3% | 0.979 | 1.4% |
| Open vocabulary share | 0.811 | 48.7% | 0.990 | 1.1% |

The signal separates cases better than confidence does. It is not a safety control when labels are similar: at the locked threshold about two thirds of unanswerable cases still pass.

## Limits

- Ten common classes, reviewed by one person, with laptop photos clearer than typical ones.
- Out-of-scope photos came from five classes. Results depend on that mix.
- CLIP may have seen these public photos in training.
- 30 photos per class is too few for class-level claims.
- These photos are now used. New settings need new photos for a fair test.

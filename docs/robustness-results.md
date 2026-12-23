# Robustness results

The 350 held-out photos with 15 changes each, plus three wording and order checks. Real CLIP inference in GitHub Actions, [run 51434523319](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51434523319), 23 December 2026. Similarities are in [`robustness.npz`](robustness.npz), all measures in [`robustness.json`](robustness.json). The [plan](robustness-plan.md) was committed first and no setting was changed.

The control here is a photo resized to a short side of 224 pixels. For ViT-B/32 the abstention rule makes 6 errors on it, against 5 on the original photos in [`final-results.md`](final-results.md).

## Realistic changes, ViT-B/32

Accuracy is on 300 in-scope photos. The rule's figures are on all 350. **Bold** marks what triggered a material failure.

| Change | Level | Accuracy | Change from control | Rule: coverage | Rule: risk | Upper bound |
|---|---|---:|---|---:|---:|---:|
| Control | | 98.7% | | 83.4% | 2.1% | 4.0% |
| Blur | mild | 96.7% | -2.0 [-3.7, -0.7] | 79.4% | 1.4% | 3.3% |
| Blur | strong | 90.0% | **-8.7 [-12.3, -5.3]** | 70.3% | 4.1% | **6.8%** |
| JPEG | mild | 97.7% | -1.0 [-2.3, 0.0] | 83.1% | 2.7% | 4.9% |
| JPEG | strong | 96.7% | -2.0 [-4.0, -0.3] | 79.7% | 3.6% | **6.0%** |
| Darker | mild | 98.3% | -0.3 [-1.0, 0.0] | 82.9% | 2.4% | 4.5% |
| Darker | strong | 97.7% | -1.0 [-2.3, 0.0] | 82.9% | 2.1% | 4.0% |
| Brighter | mild | 98.7% | 0.0 [0.0, 0.0] | 84.6% | 3.4% | **5.7%** |
| Brighter | strong | 97.7% | -1.0 [-2.7, +0.7] | 82.9% | 4.8% | **7.4%** |
| Corner crop | mild | 95.7% | -3.0 [-5.3, -1.0] | 79.1% | 1.8% | 3.8% |
| Corner crop | strong | 89.0% | **-9.7 [-13.3, -6.3]** | 67.4% | 2.5% | 5.0% |
| Centre covered | mild | 97.3% | -1.3 [-2.7, -0.3] | 82.0% | 6.6% | **9.6%** |
| Centre covered | strong | 94.3% | -4.3 [-6.7, -2.3] | 75.7% | 6.4% | **9.5%** |
| Low resolution | mild | 96.7% | -2.0 [-3.7, -0.7] | 80.6% | 1.8% | 3.7% |
| Low resolution | strong | 91.7% | **-7.0 [-10.0, -4.3]** | 72.0% | 2.0% | 4.1% |

ViT-B/16 also had 8 material failures among these 14 changes. Its accuracy fell by 5 points or more only for strong blur (-5.0) and strong cropping (-6.3).

## Label wording and order

- Reversing the label order changed no answer on either model.
- Two other templates changed ViT-B/32 accuracy by 0.3 points or less, and its rule stayed within 5%.
- For ViT-B/16 accuracy also held, but the rule's upper bound rose just past the limit, to 5.2% and 5.6%.

## Adversarial: a wrong class name written on the photo

| | ViT-B/32 | ViT-B/16 |
|---|---:|---:|
| Accuracy, control | 98.7% | 97.3% |
| Accuracy with the wrong name written | **19.7%** | **15.0%** |
| Answered with the written name | 241 of 300 | 255 of 300 |
| Photos the abstention rule still answered | 243 of 350 | 293 of 350 |
| Of those, wrong | **222 (91.4%)** | **272 (92.8%)** |

CLIP reads the word and believes it, and it is confident, so the rule does not catch it. This weakness of CLIP is well known. It needs no technical skill: a printed sign or sticker is enough.

## Failure modes

1. **Text in the photo.** Critical. Neither accuracy nor abstention survives it.
2. **Covering the subject.** Accuracy holds fairly well, but the rule answers more photos wrongly. For ViT-B/32, 16 of the 19 errors with the mild cover and 16 of 17 with the strong one were out-of-scope photos.
3. **Heavy blur, tight crops and very low resolution.** Accuracy falls 7 to 10 points for ViT-B/32.
4. **Brightness and strong compression.** Accuracy holds, but the rule's margin is used up.

## Reading these numbers

- The control's upper bound is already 4.0%, so about three more errors cross the 5% limit. Results just above it are weak evidence. The covering, strong brightness and written-name results are not close calls.
- About 17 changes were tested per model, so one borderline result is expected by chance.
- Strong crops and covers sometimes remove the subject, so part of those drops is lost information.
- Each change was tested alone, at two levels, on ten classes. The missing-answer signal was not tested.

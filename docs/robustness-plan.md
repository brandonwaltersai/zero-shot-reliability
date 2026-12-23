# Robustness plan

Written on 23 December 2026, before any score below existed. Known beforehand: the blur (radius 4) and JPEG (quality 10) results in [`final-results.md`](final-results.md).

## Question

How much do ordinary changes to a photo or to the label wording degrade accuracy, and does the locked abstention rule still hold?

This is a measurement, not a contest. No setting is chosen or changed, so the 350 held-out photos can be used again with the settings locked in [`locked_settings.json`](locked_settings.json). No new pass is claimed for the system.

## Changes tested

Every photo is first resized to a short side of 224 pixels. That resized photo is the control.

| Group | Change | Mild | Strong |
|---|---|---|---|
| Realistic | Blur radius | 2 | 4 |
| Realistic | JPEG quality | 30 | 10 |
| Realistic | Darker, brightness times | 0.5 | 0.25 |
| Realistic | Brighter, brightness times | 1.5 | 2.5 |
| Realistic | Crop to one corner, share of each side kept | 70% | 50% |
| Realistic | Grey square over the centre, share of each side | 25% | 50% |
| Realistic | Low resolution, short side reduced to | 64 | 32 |
| Label wording | Template | "a photo of a ..." | the bare label |
| Label order | Labels reversed | | must change nothing |
| Adversarial | Name of a wrong class written across the photo | | one level |

A crop or cover can remove the subject completely. Such photos stay in and count as errors if answered wrongly, so those rows mix lost robustness with lost information.

The corner is picked from a hash of the photo id. The wrong name is the next class in the list. The adversarial test is reported apart from the realistic ones.

Synonyms and similar labels were already measured in the final results and are not repeated.

## Measures

- Accuracy on the 300 in-scope photos, with the change from the control and its 95% paired bootstrap interval (photos resampled, 10,000 draws, fixed seed).
- Coverage, errors and risk of the locked abstention rule on all 350 photos.

A change is called a **material failure** if accuracy falls by 5 points or more with an interval that excludes zero, or if the 95% upper bound on the rule's risk rises above 5%. About 17 changes are tested per model, so one borderline result is expected by chance.

The missing-answer signal is not tested here.

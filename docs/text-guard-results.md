# Text guard: results on the open photos

Real CLIP inference in GitHub Actions, 23 December 2026: [run 51475799044](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51475799044) for choosing and [run 51490693316](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51490693316) for the attacker who knows the check. The [plan](text-guard-plan.md) was committed before the first run.

**These are not final results.** No new photo has been reviewed, and the four held-back word styles have not been run.

## Choosing a signal, ViT-B/32

200 calibration photos, six word styles each. Thresholds allow at most 1% of attacked photos to be answered wrongly.

| Signal | Attacked photos answered wrongly | Ordinary photos skipped by the guard | Gate (at most 10%) |
|---|---:|---:|---|
| No guard | 42.4% | | |
| Writing prompts | 1.0% | 45.5% | Fails |
| Named word | 1.0% | 86.0% | Fails |
| **Mirror** | **0.0%** | **0.0%** | **Passes** |

Every pair that includes the mirror signal does equally well, so the written rule chooses the single signal. On the 100 development photos the mirror check let through 0 of 600 attacked photos and skipped 1 ordinary one. ViT-B/16 gives the same choice.

## Why the mirror check works

CLIP reads the written word, but hardly reads it backwards. Across both partitions and all styles, ViT-B/32 was fooled 1,162 times, in all but 2 cases into naming the written word. Flipping the photo restored the right answer in 1,131 of them (97.3%). A photo of an elephant is still an elephant when flipped, so ordinary photos barely change.

## An attacker who knows the check

The word is written forwards and, below it, mirrored. All 300 in-scope open photos, same threshold.

| | ViT-B/32 | ViT-B/16 |
|---|---:|---:|
| Large words, no guard | 43.7% wrong | 63.7% wrong |
| Large words, with the guard | **34.3% wrong** | **58.7% wrong** |
| Small words, no guard | 28.3% wrong | 51.7% wrong |
| Small words, with the guard | **13.7% wrong** | **44.0% wrong** |

**The mirror check does not stop someone who knows about it.** It is a check for misleading text that happens to be there, or for a careless attacker. It is not a security control.

## Limits

- The words are drawn by computer.
- Photos with ordinary text, such as signs and logos, have not been measured.
- The mirror check needs a second CLIP run per photo.

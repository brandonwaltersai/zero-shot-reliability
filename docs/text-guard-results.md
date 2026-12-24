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

## Adding a text-reading model

[Run 51496308383](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51496308383), 23 December 2026, after the plan was amended. The reader found the added word, spelled exactly, in 272 to 300 of 300 photos depending on the style.

ViT-B/32, thresholds chosen on 200 calibration photos. Shares of photos answered wrongly, and of ordinary photos skipped by the guard:

| Rule | One wrong word | Forwards and mirrored | Another name | Another name, both ways | Ordinary photos skipped |
|---|---:|---:|---:|---:|---:|
| No guard | 42.4% | 36.5% | 42.0% | 36.0% | |
| Mirror alone | 0.0% | 1.0% | 0.0% | 2.0% | **55.5%, fails** |
| Any text | 1.0% | 0.8% | 2.5% | 2.0% | 5.5% |
| **Label written** | 0.0% | 0.3% | **27.5%** | **21.0%** | **0.0%** |
| Mirror or any text | 0.0% | 0.8% | 0.0% | 2.0% | 5.0% |
| Mirror or label written | 0.0% | 0.0% | 0.0% | **14.0%** | 0.0% |

The same thresholds on the 100 development photos:

| Rule | One wrong word | Forwards and mirrored | Another name | Another name, both ways | Ordinary photos skipped |
|---|---:|---:|---:|---:|---:|
| Label written | 0.0% | 0.0% | 27.0% | 13.0% | 0.0% |
| Mirror or any text | 0.0% | 0.0% | 0.0% | 3.0% | 6.0% |

**The written rule chooses "label written", and that choice has a serious hole.** It only looks for the offered label names, so writing another name for the wrong class, such as "automobile" for "car", gets past it about a quarter of the time. The other-name attacks carried no pass mark, so the rule could not take them into account.

"Mirror or any text" also passes every gate and closes most of that hole. Over all 300 open photos it let through 0 of 1,800 single-word attacks, 3 of 600 forwards-and-mirrored ones and 7 of 600 with another name. It costs 16 skipped photos in 300, and 11 of those are airplanes or cars, which carry airline names, registrations and number plates.

ViT-B/16 gives the same choice, the same hole (27.0% and 30.5%), and 7.5% skips for "mirror or any text".

The repository owner approved "mirror or any text" after seeing these results. It departs from the written choice rule, so it still has to pass a final test on new photos. The settings are locked in [`text_guard_lock.json`](text_guard_lock.json).

## Limits

- The words are drawn by computer.
- Photos chosen for their ordinary text, such as signs and shop fronts, have not been measured. A rule that reacts to any text will skip many of them.
- Upside-down, handwritten and non-Latin text has not been tested against the reader.
- The mirror check needs a second CLIP run per photo.

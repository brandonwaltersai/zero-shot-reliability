# Release readiness

Closing record for Project Mastery 2027, Pillar III, 23 December 2026.

## Decision

| Use | Decision |
|---|---|
| As a documented, repeatable evaluation of CLIP | **GO** |
| Locked abstention rule with ViT-B/32, on clear, unobstructed photos without added text, using the ten tested labels | **GO** |
| Temperature-scaled scores as probabilities | **NO-GO** |
| Missing-answer signal as the only safeguard | **NO-GO** |
| Any setting where someone can put text in the picture | **NO-GO** |
| Other labels, similar labels, covered or heavily degraded photos | **NO-GO** until measured |

Nothing here is deployed. The rule needs a person to handle the photos it skips.

## Phases

| Phase | Outcome |
|---|---|
| I. Repository | All 33 published values reproduced. Guardrail accepted invalid scores: fixed |
| II. Corpus | 700 photos passed review by eye, 195 rejected. Tiger and giraffe replaced by laptop |
| III. Calibration | NO-GO for the deciding model |
| IV. Abstention | GO for the tested setting |
| V. Missing answers | GO against confidence, not sufficient alone |
| VI. Robustness | Written text defeats the system. Covering, brightness and strong degradation break the 5% limit |
| VII. Shared standard | Twelve points. Found that the complaint service accepts 43.9% of complaints from a category it was never taught |
| VIII. Closure | This record |

## Kept on purpose

- `src/selective.py` and `src/calibration.py` both measure risk and coverage. The first reproduces the original study's fixed two-threshold rule. The second supports the locked rules. Merging them would change code behind published results.
- Plans and pre-test results stay next to the final ones, including the plan amendment and the failed calibration.

## Known limits

- Ten common classes, one reviewer, five kinds of out-of-scope photo.
- The accepted clock, cat and dog photos were not confirmed as free of laptops.
- Laptop photos are clearer than typical ones, because most candidates were rejected.
- CLIP may have seen these public photos in training.
- The photos are hosted by Open Images. If they disappear, saved scores still reproduce every verdict, but CLIP cannot be rerun.
- The 350 final photos are used. New settings need new photos.

## Demonstrated skills

Each is backed by a file in this repository: evaluation design with written pass marks, leakage-checked data curation, calibration measurement, selective prediction with exact risk bounds, open-set detection, robustness and adversarial testing, reproducible CI evidence, and reporting negative results.

## Next justified milestone

**Detect text in a photo before trusting the answer.** It addresses the most severe failure found. It needs a pass mark set first and new photos, both with and without natural text such as signs, so that it does not simply reject every photo containing a word.

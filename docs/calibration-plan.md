# Calibration and abstention plan

Written on 22 December 2026, before any CLIP score existed for the [evaluation corpus](../corpus/README.md). It makes the targets there exact.

## Data

- Settings are chosen on the 230 calibration photos. The 120 development photos are for finding bugs. The 350 held-out photos stay closed: `src/scoring.py` refuses to load them until `docs/locked_settings.json` exists.
- CLIP ViT-B/32 is the primary model because it is the repository's default. ViT-B/16 is reported second and does not change the decision.

## Calibration

- One temperature per model, fitted by lowest log-loss on the 200 in-scope calibration photos with the ten coarse labels.
- The same temperature is then measured on every other label condition without refitting.
- Reported: log-loss (deciding), Brier score, expected calibration error of the top score (10 equal-size bins) and accuracy.
- Pass: held-out log-loss falls and the 95% bootstrap interval of the paired difference excludes zero. Photos are resampled, 10,000 draws, fixed seed.

## Abstention

- Population: all photos in the partition with the ten coarse labels, including the out-of-scope ones. Answering an out-of-scope photo counts as an error.
- Policies, simplest first: top score, top-two margin, normalized entropy, and all three combined (the lowest of the three signals). Each uses calibrated scores and one threshold.
- Choice: the policy and threshold with the widest calibration coverage whose one-sided 95% exact upper bound on risk is at most 5%, at coverage of at least 70%. The simpler policy wins ties. If none qualifies, the result is NO-GO.
- Trying several thresholds makes the calibration result optimistic, so only the held-out result counts.

## Not covered

Omitted-label sets are scored now to measure how confidence behaves when the answer is missing. Detecting that case with a new signal is a separate study.

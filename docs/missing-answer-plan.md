# Missing-answer detection plan

Written on 23 December 2026, before the similarity scores below were computed. Known beforehand: the confidence results in [`calibration-results.md`](calibration-results.md), including that confidence is weakest when the labels on offer are similar to the missing one.

## Question

Can a lightweight signal tell that the right answer is not among the labels on offer, better than CLIP's own top score does?

## Signals

All use the two existing CLIP models. No new model is added.

1. **Confidence (baseline):** the top softmax score over the offered labels.
2. **Similarity:** the raw cosine similarity between the photo and its best offered label. Softmax removes this absolute level.
3. **Vocabulary share:** the offered labels compete against a fixed general vocabulary, and the signal is the share of softmax weight the offered labels keep. If some ordinary word fits the photo much better than every offered label, the share falls. This follows the published idea of adding negative labels to CLIP.

The vocabulary is the public list of about 600 Open Images object names, not a list written for this test. Removed from it: any name equal to an offered label, and the parent categories named in `corpus/taxonomy.json` (such as Animal), because they fit a right answer too.

The list contains the names of the corpus classes, so it could name the missing answer directly. Two versions are therefore measured:

- **Open vocabulary:** the list as above.
- **Strict vocabulary:** also without every name sharing a word with a corpus class. This is the deciding version, because it cannot name the missing answer by its class name.

## Test

- **Deciding comparison:** similar labels with the true one against similar labels without it, for the same photos.
- **Second comparison:** the ten main labels with the true one against the same set without it, plus the out-of-scope photos.
- **Measure:** AUROC, the chance that a random answerable case scores above a random unanswerable one. 0.5 is guessing.
- ViT-B/32 decides. ViT-B/16 is reported.

## Choice and pass mark

- The candidate is whichever of similarity and strict vocabulary share has the higher calibration AUROC on the deciding comparison for ViT-B/32.
- It passes on the held-out photos if its AUROC exceeds confidence and the 95% paired bootstrap interval (photos resampled, 10,000 draws, fixed seed) excludes zero. On the second comparison it must not be worse than confidence by an interval that excludes zero.
- For practical use, one threshold per model is set to keep 90% of answerable calibration cases across both comparisons. The share of unanswerable cases it still lets through is reported.
- If no candidate beats confidence on the calibration photos, the result is NO-GO and no held-out claim is made.

## Held-out use

The held-out photos are scored once, after the calibration temperature, abstention rule and this signal are all locked.

## Amendment, 23 December 2026, before any held-out score existed

The candidate is now **strict vocabulary share**. The original rule selected raw similarity by 0.741 to 0.736 on the calibration photos, a difference within noise, although similarity was worse than confidence on the second comparison. This change was made after seeing the calibration results and approved by the repository owner. The pass marks did not change. Similarity and the open vocabulary are still reported but decide nothing.

All settings are in [`locked_settings.json`](locked_settings.json). The judging code, [`src/final.py`](../src/final.py), was committed with them and rehearsed on the open photos only.

# Model card: CLIP with a skip rule

| | |
|---|---|
| Model | `openai/clip-vit-base-patch32`, not retrained. ViT-B/16 is reported for comparison |
| Revision | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Added here | One temperature and one entropy threshold, in [`locked_settings.json`](locked_settings.json) |
| Owner | Brandon Walters |
| Status | Research evaluation. Not deployed |

## Intended use

Sorting clear, unobstructed photos without added text into ten labels: cat, dog, airplane, car, pizza, elephant, lion, horse, bicycle, laptop. A person handles the photos it skips.

## Not for

- Photos where someone could add writing
- Other labels, or labels that are close to each other
- Covered, very blurred, tightly cropped or very low-resolution photos
- Any use that reads the score as a probability
- Identifying people, or decisions about them. Neither was tested

## Results on 350 photos it had never seen

| Measure | Result |
|---|---:|
| Accuracy on the ten labels, no skipping | 98.7% |
| Errors when answering everything, one photo in seven out of scope | 15.4% |
| Errors among answered photos with the skip rule | 1.7% (upper bound 3.6%) |
| Photos answered | 83.7% |
| Accuracy when a wrong word is written on the photo | 19.7% |
| Photos still answered when the right label is missing | 23.7%, or 41.7% with similar labels |

Details: [final results](final-results.md), [robustness](robustness-results.md).

## Data

700 Open Images photos, each checked by one person, split into development, calibration and a final set used once. Rules and limits are in the [corpus protocol](../corpus/README.md). CLIP may have seen these public photos in training. No fairness or privacy evaluation was done.

Risks and release effects: [risk register](nist-ai-rmf.md#risk-register-and-traceability).

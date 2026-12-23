# Evaluation corpus v1.0.0 (frozen 22 December 2026)

All 700 photos in [`manifest.csv`](manifest.csv) passed review by eye. SHA-256 of the manifest: `066208cb373b0cfd6ef2b890f843946a617775f2625eae340b4b8f7329ff5d75`. Any change to it needs a new version and an entry in the change log.

This protocol is written before any CLIP output exists for these images. Class names, label wording, accepted answers and quotas are in [`taxonomy.json`](taxonomy.json); selection rules are in [`src/corpus.py`](../src/corpus.py).

## Questions

1. Do CLIP scores match how often the model is right?
2. Can a simple abstention rule keep risk low at useful coverage?
3. Does any signal detect a missing label better than confidence does?

## Acceptance targets, set on 22 December 2026

- **Calibration:** held-out log-loss improves on uncalibrated scores and the 95% bootstrap interval of the difference excludes zero. Brier score and calibration error are also reported.
- **Selective prediction:** the one-sided 95% upper bound on held-out risk is at most 5%, at coverage of at least 70%. Otherwise the result is NO-GO.
- **Missing-label detection:** held-out AUROC improves on maximum confidence and the 95% interval of the paired difference excludes zero.

## Partitions

| Partition | In scope (10 classes) | Out of scope (5 classes) | Used for |
|---|---:|---:|---|
| Development | 100 | 20 | Writing and debugging evaluation code |
| Calibration | 200 | 30 | Fitting one temperature per model, choosing thresholds |
| Held-out | 300 | 50 | One final run, after thresholds are committed |

## Selection rules

- Source: the validation and test splits of [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), using human-verified labels only.
- An image represents a class only if that class is verified present and no other in-scope class is verified present.
- A person then checks every selected photo by eye. A photo is rejected if it does not clearly show the real thing it is labelled as, is a drawing, toy or statue, or shows another in-scope class. This applies to out-of-scope photos too.
- Rejected ids go in [`rejected.json`](rejected.json) and the next candidate takes the place. Photos that passed are in [`accepted.json`](accepted.json). The corpus is frozen only when every photo in the manifest is accepted.
- Each photographer contributes at most one image. Near-duplicates (difference hash within 6 of 64 bits) are excluded.
- Images are listed as CC BY 2.0. The manifest records author, title, source and licence. Image files are not redistributed.
- A class that misses its quota is replaced by the next reserve class in `taxonomy.json`.

## Label conditions

Each class is tested with the ten coarse labels and with five similar alternatives, each with and without the true label. This separates label similarity from label completeness, which the first experiments mixed. Two further conditions test overlapping broader labels and synonyms.

Two input conditions reuse the same photos in the same partition, so they add no leakage:

- **Corrupted:** each photo is resized to a short side of 224 pixels, then blurred (radius 4) or saved as JPEG at quality 10.
- **Unknown scope:** scope is withheld from the policy, which must then abstain.

## Limits

- Open Images lists the licence without guaranteeing it, and the labels can contain errors.
- The five similar alternatives are not verified absent from each image.
- CLIP's training data is not public, so it may have seen these photos.
- 30 held-out images per class is too few for class-level claims.
- Absence of other classes rests on one person's review of thumbnails, so small or hidden objects can be missed.

- Laptop joined the ten classes after most photos were reviewed. The accepted guitar and pizza photos were rechecked for laptops. Clock, cat and dog photos were due the same recheck but it was not confirmed, and the other classes were judged unlikely to show one and were not rechecked.

## Change log

- **22 December 2026, before any CLIP run on these images:** the first rule required every other in-scope class to be verified absent. The [first build](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51221204215) found no image that met it for any class, because Open Images verifies only a few labels per image. The rule was replaced with the review by eye above. Targets, classes and quotas did not change.
- **22 December 2026, before any CLIP run on these images:** first review of 640 photos, 41 rejected. During the review the rule was tightened to exclude artwork and wrong objects from every class.
- **22 December 2026, before any CLIP run on these images:** tiger was removed. At least 6 of the first 15 tiger photos appeared to show other cats, and only 10 spares existed. This was a judgement from those 15 photos, not a full count of the class.
- **22 December 2026, before any CLIP run on these images:** giraffe, the first reserve, had 45 usable images in the [third build](https://github.com/brandonwaltersai/zero-shot-reliability/actions/runs/51236110619), below the quota of 60, so the build used laptop, the last reserve. The first review did not look for laptops, so photos accepted in it need a second look for that class.
- **22 December 2026, before any CLIP run on these images:** 30 of the first 60 laptop photos were rejected, mostly close-ups and scenes with no clear laptop. Later review pages include spare candidates in the same seeded order; the earliest ones that pass are used, so extra candidates do not change how photos are chosen.
- **22 December 2026, before any CLIP run on these images:** after 140 laptop candidates, 97 had been rejected. The laptops that remain are likely clearer than typical photos labelled laptop in Open Images, so laptop results may look better than they would on unfiltered photos.
- **22 December 2026, before any CLIP run on these images:** photos that passed review are now used, in seeded order, before unreviewed ones. The one-photo-per-photographer rule had pushed 5 unreviewed photos into the list although enough reviewed ones existed.

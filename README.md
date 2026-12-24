# Zero-Shot Image Classification Reliability

![tests](https://github.com/brandonwaltersai/zero-shot-reliability/actions/workflows/tests.yml/badge.svg)

When can you trust CLIP's answer, and when should the system say "I don't know"? This project measures that on 700 hand-reviewed photos, with rules fixed before the final test and scored once.

## What it found

Final test: 350 photos the settings had never seen, 50 of them showing none of the offered labels. CLIP ViT-B/32.

| Question | Verdict | Result |
|---|---|---|
| Can it skip uncertain photos and stay reliable? | **GO** | Errors fell from 15.4% to 1.7% while still answering 83.7% of photos (upper bound 3.6%) |
| Can it notice a missing answer better than confidence does? | **GO** | AUROC 0.734 against 0.643 when labels are similar |
| Does rescaling the scores make confidence honest? | **NO-GO** | No reliable gain, and clearly worse when labels are similar |

**The GO is narrow.** It covers clear, unobstructed photos without added text, using the ten tested labels. Outside that:

- Writing a wrong word on the photo cut accuracy from 98.7% to 19.7%, and the skip rule still answered.
- With similar labels, such as "bicycle" and "unicycle", accuracy fell to 74.0%.
- When the right label was missing and the others were similar, the skip rule still answered 41.7% of the time.

The missing-answer signal beats confidence but still lets about two thirds of those cases through, so it is not a safety control.

## Read more

| Topic | Document |
|---|---|
| Final verdicts | [Final results](docs/final-results.md) |
| Blur, crops, lighting, covering, written words | [Robustness](docs/robustness-results.md) |
| Photos, review and rules | [Evaluation corpus](corpus/README.md) |
| Release decision and limits | [Release readiness](docs/release-readiness.md) |
| Standard shared with two other projects | [Assurance standard](docs/assurance-standard.md) |
| Intended use and limits | [Model card](docs/model-card.md) |
| Risk register, mapped to the NIST AI RMF | [NIST mapping](docs/nist-ai-rmf.md) |
| Results before the final test | [Calibration](docs/calibration-results.md), [missing answers](docs/missing-answer-results.md) |
| The original six-image study | [First study](docs/results.md) |

## The original study

The project began with six images and two CLIP models. It found that when the true label is missing, CLIP can still be confident: a dog photo was called "airplane" at **80.5%**, and the default guardrail missed 2 of 3 such cases. It also found that changing the label set changes confidence by very different amounts per image. Those results are preserved in [`docs/results.md`](docs/results.md), and CI checks them against real inference.

## Code

| File | Purpose |
|---|---|
| `src/zero_shot.py`, `src/compare_models.py`, `src/experiments.py`, `src/images.py` | CLIP inference and the original study |
| `src/selective.py` | Score validation, and the original study's risk and coverage |
| `src/corpus.py` | Builds and checks the photo list |
| `src/scoring.py`, `src/similarity.py` | Run CLIP on the corpus and save every score |
| `src/calibration.py`, `src/detection.py` | Calibration, abstention and missing-answer measures |
| `src/final.py` | Locks the settings and judges the held-out photos |
| `src/robustness.py` | Changed photos and wording |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch -c constraints.txt
pip install -r requirements.txt -c constraints.txt
python -m pytest tests/ -m "not slow"   # no model download
python -m pytest tests/                 # includes real CLIP inference
python -m src.final judge               # recomputes the final verdicts from saved scores
```

The `evidence` workflow repeats any CLIP measurement by hand from the Actions tab.

## Stack

Python · transformers (CLIP) · PyTorch (CPU) · pandas

## Author

Brandon Walters: [LinkedIn](https://www.linkedin.com/in/bw172b29208/)

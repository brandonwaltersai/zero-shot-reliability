# NIST AI RMF mapping, risk register and evidence

Written on 24 December 2026. It covers the three Project Mastery repositories and adds no software: each repository keeps its own code, and the [shared assurance standard](assurance-standard.md) stays the working rule set. This page shows which risks those rules address, what was measured, and what is missing.

**This is a self-made engineering mapping. It is not a conformity assessment, and nobody independent has reviewed it.** The framework is voluntary.

## Which NIST documents

| Document | Status on 24 December 2026 | Used for |
|---|---|---|
| [AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) (NIST AI 100-1, January 2023) | Latest final version | All three systems. Every identifier below comes from it |
| [Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) (NIST AI 600-1, July 2024) | Published companion to 1.0 | Documents only. CLIP and the complaint classifier pick from fixed labels and generate nothing |
| [SI RMF 2.0](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.2400-101.ipd.pdf) (NIST SP 2400-101, 9 December 2026) | **Public draft**, comments until 8 February 2027 | Watched, not used. It keeps the four functions and says changes are meant to be backwards compatible |

Recheck the identifiers when 2.0 is final. NIST also plans to revise the Playbook then.

## What each function means here

| Function | Engineering practice | Evidence | Missing |
|---|---|---|---|
| GOVERN | Pass marks written before measuring; one owner; merges and releases approved by the owner | [Standard](assurance-standard.md), plans in this folder | A second person. The owner also builds and reviews |
| MAP | Intended use, limits and failure cases written down | [Model card](model-card.md), [complaints model card](https://github.com/brandonwaltersai/ai-service-delivery/blob/main/docs/model_card.md), [documents threat model](https://github.com/brandonwaltersai/rag-capstone-qa/blob/main/docs/threat-model.md) | Input from real users |
| MEASURE | Repeatable tests with separate final data, error bounds and deliberate attacks | Tables below | Privacy, fairness and environmental impact are not measured |
| MANAGE | GO or NO-GO with named conditions; automatic quality floor; rollback procedure | [Release readiness](release-readiness.md), [complaints lifecycle](https://github.com/brandonwaltersai/ai-service-delivery/blob/main/docs/service_lifecycle.md) | Monitoring in use (MEASURE 2.4, MANAGE 4.1). Nothing is deployed |

## Measured evidence by domain

"Not measured" is a gap, not a pass. Figures come from different tests and cannot be compared across columns.

| Domain | Images (Pillar III) | Documents (Pillar I) | Complaints (Pillar II) |
|---|---|---|---|
| Predictive reliability | Accuracy 98.7% with the main labels, 74.0% with similar ones. Precision, recall and F1 not reported | Best model: 8 of 12 answers exactly right | Macro F1 0.789, on June data 0.781 |
| Uncertainty | Calibration NO-GO. Brier 0.026, calibration error 0.040, before rescaling | Not measured | Calibration error 0.021, on June data 0.031 |
| Robustness | 14 realistic photo changes. Strong blur, crops and low resolution cost 7 to 10 points | Small synthetic tests only | Off-topic text only. Typing errors not measured |
| Unsupported answers | Label missing: 23.7% still answered, 41.7% with similar labels | Best model answered 4 of 4 unanswerable questions | Unknown category: 43.9% accepted |
| Groundedness | Not applicable | 25 of 25 excerpts exact, though all 4 unanswerable questions got irrelevant ones | Not applicable |
| Security | Wrong word on the photo: accuracy 19.7% | User separation and login tested. Injection filter matches known patterns only | No login. Deliberate attacks not measured |
| Reproducibility | Photo checksums, fixed model revisions, saved scores | Data and model hashes, repeated runs | Data checksums, seeds, model ID |
| Operations | Not measured | 400 normal requests succeeded in one local test. No capacity claim | Restart and missing-model recovery tested in CI. Local timing only |
| Regression | CI recomputes the published verdicts and checks real CLIP output against a baseline | CI runs the test suite and a retrieval benchmark | CI fails below macro F1 0.75 |

Sources: [final results](final-results.md), [robustness](robustness-results.md); documents [unit selection](https://github.com/brandonwaltersai/rag-capstone-qa/blob/main/docs/document-intelligence-unit-selection-results.md) and [closure](https://github.com/brandonwaltersai/rag-capstone-qa/blob/main/docs/engineering-consolidation-closure.md); complaints [retraining](https://github.com/brandonwaltersai/ai-service-delivery/blob/main/docs/retraining_2026.md) and [lifecycle](https://github.com/brandonwaltersai/ai-service-delivery/blob/main/docs/service_lifecycle.md).

## Risk register and traceability

Each row links a risk to its NIST reference, evidence, control and release effect. The owner of every risk is the repository owner. **Severity** is a judgement about harm in the intended use if the control is missing. **Status** follows the evidence: *open* means a measured failure without a working control, *limited* means a control that works only in part or was tested only in part, *controlled* means the mark was met for the stated use.

| ID | Risk | NIST | Evidence | Control | Severity | Status | Release effect |
|---|---|---|---|---|---|---|---|
| I1 | Text in a photo decides the answer | MEASURE 2.7 | [222 of 243 answered photos wrong](robustness-results.md) | None on `main`. A guard is being tested on a branch | High | Open | NO-GO where anyone can add text |
| I2 | Uncertain photo answered anyway | MEASURE 2.5, 2.6 | [Risk 1.7%, bound 3.6%](final-results.md) | Locked skip rule | High | Controlled | GO for clear photos and the ten labels |
| I3 | The right label is not offered | MAP 2.2, MEASURE 2.5 | [41.7% still answered with similar labels](final-results.md) | Skip rule and missing-answer signal, both partial | High | Open | NO-GO for similar or changed labels |
| I4 | Scores read as probabilities | MEASURE 2.9 | [Calibration failed](final-results.md) | Documented warning | Medium | Limited | Scores are not published as probabilities |
| I5 | Covered or degraded photos | MEASURE 2.5 | [Bound up to 9.6% when covered](robustness-results.md) | None | Medium | Open | NO-GO for such photos |
| D1 | Answer to a question the documents do not cover | MEASURE 2.5; 600-1 Confabulation, MS-2.5-003 | 4 of 4 answered | None that passed on held-out questions | High | Open | NO-GO for production |
| D2 | Wrong or invented source | 600-1 Confabulation, MS-2.5-003 | 25 of 25 excerpts exact, enforced by code | Exact-quote check | High | Controlled | Shows origin, not relevance |
| D3 | Instructions hidden in a document | MEASURE 2.7; 600-1 Information Security, MS-2.7-007 | Tested only on patterns the filter was written for | Pattern filter in research code, not in the application | High | Open | NO-GO for untrusted documents |
| D4 | One user sees another's documents | MEASURE 2.7, 2.10 | Separation tests in CI, no outside security review | Storage and search separated per user | High | Limited | Local reference use only |
| C1 | Complaint from an unknown category routed as known | MAP 2.2, MEASURE 2.5 | 56.1% flagged against a 90% mark | Review rule, partial | High | Open | Human review required |
| C2 | Wrong category accepted without review | MEASURE 2.5 | Accepted accuracy 90.8%, on June data 89.8% against 90% | Confidence and known-word rule | Medium | Limited | NO-GO for unattended routing |
| C3 | A worse model is released | MANAGE 2.4, 4.2 | Smoke check fails below macro F1 0.75 | Automatic floor, rollback procedure | Medium | Controlled | Blocks the release |
| C4 | Personal data in complaints | MEASURE 2.10 | 17 training rows masked. Service input not checked | Warning only | High | Open | No sensitive data in the service |
| A1 | A pretrained model or library changes | MANAGE 3.1, 3.2 | Model revisions and versions fixed. Python packages here and in complaints are not hash-locked | Version pins, checks against saved results | Medium | Limited | None |
| A2 | Builder and reviewer are the same person | MEASURE 1.3 | One photo reviewer, no independent test custody | Written pass marks, single-use final data | Medium | Open | Limits every claim to self-assessed |
| A3 | Unfair results across groups of people | MEASURE 2.11 | Not measured | None | Unknown | Open | No claim made |

## Generative AI Profile, documents system

| Profile risk | Position |
|---|---|
| Confabulation | In scope: D1, D2 |
| Information Security | In scope: D3, D4 |
| Data Privacy | In scope, partly covered by D4 |
| Value Chain and Component Integration | In scope: A1 |
| Human-AI Configuration, Information Integrity, Harmful Bias or Homogenization, Intellectual Property | Relevant, not measured |
| Environmental Impacts | Not measured. Small local models |
| CBRN Information or Capabilities; Dangerous, Violent, or Hateful Content; Obscene, Degrading, and/or Abusive Content | Low exposure, because answers are exact excerpts from supplied documents. Not tested |

## Release criteria

A system or change gets a GO only if all of these hold. They restate the shared standard and add the register.

1. Pass marks were written before measuring, and the final data was used once.
2. The one-sided 95% bound meets the mark, not just the observed rate.
3. Every *open* high-severity risk that applies to the intended use is excluded from the claim in writing.
4. CI passes on the released commit.
5. The owner approves.

## Next work, by risk

1. **I1:** finish the text guard's final test on newly reviewed photos.
2. **D1 and A2:** run the planned 50-question document pilot with an independent reviewer. It is the most useful single step, since it addresses two open risks.
3. **C1:** score the real excluded category, "Debt or credit management".
4. **D3:** build injection cases the filter was not written for.
5. Image speed and memory, and precision, recall and F1 from saved scores. Cheap, but no release decision waits on them.

A shared evaluation package is not planned. The three systems use different data types, and no duplicated code has caused a defect.

## Keeping this current

Change the register in the same pull request as the result that changes a status. A row without evidence stays *open*.

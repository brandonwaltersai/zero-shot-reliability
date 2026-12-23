# Shared assurance standard, version 1.0

For the three Project Mastery pillars: document answers ([rag-capstone-qa](https://github.com/brandonwaltersai/rag-capstone-qa)), complaint triage ([ai-service-delivery](https://github.com/brandonwaltersai/ai-service-delivery)) and image classification (this repository). It is a document, not a package. Each repository keeps its own code, because the three systems share questions but not data types.

Points 1 to 6 come from the six-point standard already in ai-service-delivery's [reliability assessment](https://github.com/brandonwaltersai/ai-service-delivery/blob/main/docs/reliability_assessment.md), lightly reworded. Points 7 to 12 were added because a result in one of the pillars showed the need.

## The standard

1. **Decide first.** Write pass marks before measuring, and report every failure.
2. **Tune and test on different data.** Final test data is scored once. After that, a new setting needs new data.
3. **Report coverage with accuracy.** Neither means much alone.
4. **Show each class or category** next to any total, with its size.
5. **Make it repeatable.** Record data checksums, seeds, versions and model revisions.
6. **Call small or self-written tests indicative.** They guide work. They do not support a release claim.
7. **Test the missing answer.** Include cases where no available answer is right, both far from and close to the real options. Answering one is an error.
8. **Give the upper bound, not just the rate.** Use the one-sided 95% exact bound on errors among accepted cases. With no errors at all, showing 5% takes 59 accepted cases and showing 1% takes about 300.
9. **Keep outcomes apart.** A security rejection, a crash and a deliberate "I don't know" are three results. Only the last is a correct abstention.
10. **Do not let one check stand in for another.** Confidence is not correctness. An exact quote shows where text came from, not that it answers the question.
11. **Change the input on purpose.** Test ordinary changes and at least one deliberate attack, and report them apart.
12. **Limit the claim to what was tested.** A GO names its conditions. Everything outside them is NO-GO until measured.

## Why the new points are there

| Point | Evidence |
|---|---|
| 7 | Images: with the true label removed, the abstention rule still answered 23.7% of photos, and 41.7% when the other labels were similar. Complaints: see below. Documents: Qwen answered all 4 held-out questions it should have declined |
| 8 | Images: an observed risk of 1.7% has a bound of 3.6%. Documents: zero false answers in 16 still allows 17% |
| 9 | Documents: SmolLM2 gave no false answers only because all 16 of its outputs were rejected |
| 10 | Documents: all 25 Qwen excerpts were exact quotes, yet 8 of its 16 responses were not the right answer. Images: scores of 0.8 or more on wrong labels |
| 11 | Images: writing a wrong word on the photo cut accuracy from 98.7% to 19.7%, and the rule still answered |
| 12 | Images: the rule passed on clear photos and failed when the subject was covered |

## New measurement: a complaint category the model was never taught

Run on 23 December 2026 against ai-service-delivery at `58ee3b6`, without changing that repository. Each of its nine categories was left out of training in turn, and that category's test complaints were scored with the released review rule (confidence 0.71 and at least 5 known words). With all categories present the run gives 75.3% coverage and 90.8% accepted accuracy, matching the published figures.

**7,252 of 16,513 complaints (43.9%) were accepted automatically, although no correct category existed.** 3,313 of them (20.1%) scored 0.90 or more.

| Category left out | Complaints | Accepted | Share |
|---|---:|---:|---:|
| Money transfer/virtual currency | 1,518 | 1,070 | 70.5% |
| Checking or savings account | 3,181 | 1,892 | 59.5% |
| Credit card | 3,316 | 1,549 | 46.7% |
| Vehicle loan or lease | 910 | 404 | 44.4% |
| Credit reporting | 379 | 145 | 38.3% |
| Payday/title/personal loan | 656 | 244 | 37.2% |
| Student loan | 630 | 216 | 34.3% |
| Debt collection | 4,750 | 1,424 | 30.0% |
| Mortgage | 1,173 | 308 | 26.3% |

This was not planned in advance and sets no pass mark. It is a stress test: real unknown categories are rarer, and may be less similar to the known ones. The threshold was not refitted for each run. That project's evaluations found one real uncovered category, "Debt or credit management" (142 complaints in the June archive), and excluded it, so its behaviour is not yet known. Script and counts: [`cross-pillar/`](cross-pillar/).

## Where each pillar stands

Based on the files in each repository on 23 December 2026. "Not found" means not found in the documents and code read, not proof that it does not exist.

| Point | Documents (`4577c3a`) | Complaints (`58ee3b6`) | Images |
|---|---|---|---|
| 1 Decide first | Met | Met | Met |
| 2 Separate data | Met for the studies read; new independent questions still needed | Met; June is now used | Met; held-out photos are now used |
| 3 Coverage with accuracy | Met | Met | Met |
| 4 Per class | Per category planned; tests are very small | Met | Met, descriptive |
| 5 Repeatable | Met | Met | Met |
| 6 Label small tests | Met | Met | Met |
| 7 Missing answer | Tested; no model passed | **Gap**, measured here: 43.9% accepted | Tested; weak when labels are similar |
| 8 Upper bound | Required by its contract; reports read give rates | Intervals given; June accepted accuracy 89.1% to 90.3% against a 90% mark | Met |
| 9 Outcomes apart | Met; this is where the point comes from | Not applicable: one review flag | Not applicable: one abstention |
| 10 No stand-ins | Met | Met | Met |
| 11 Change the input | Injection tested on patterns it was written for; reworded questions fail | Off-topic probes only; typing errors and attacks not found | Met |
| 12 Limit the claim | Met: production NO-GO | Met: local reference with human review | Met |

## Release decisions under this standard

| Pillar | Decision |
|---|---|
| Documents | **NO-GO** for production, unchanged. Quoting with sources is sound. Deciding whether a question can be answered is not yet shown on independent questions |
| Complaints | **GO as a local reference with human review**, unchanged. NO-GO for unattended routing |
| Images | **GO for clear, unobstructed photos without added text, using the ten tested labels.** NO-GO elsewhere |

## Next step for each pillar

1. **Documents:** run the planned 50-question independent pilot. Nothing measured in-house can replace it.
2. **Complaints:** the left-out-category test is proposed for its assessment under the existing 90% mark for out-of-place input, which it fails at 56.1% flagged. Next, score the excluded "Debt or credit management" complaints.
3. **Images:** detect text in photos before trusting an answer.

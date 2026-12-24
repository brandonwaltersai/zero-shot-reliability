# Text guard plan

Written on 23 December 2026, before any score below existed. Known beforehand: a wrong class name written across a photo cut ViT-B/32 accuracy from 98.7% to 19.7%, and the abstention rule still answered ([robustness results](robustness-results.md)).

## Question

Can a check for misleading text make the system skip such photos, without skipping many ordinary ones?

The guard only adds skips. The locked abstention rule and temperature in [`locked_settings.json`](locked_settings.json) stay as they are.

## Pass marks for the final test, approved by the repository owner

| Test | Mark (one-sided 95% exact upper bound) | With 200 photos |
|---|---|---|
| Safety: wrong word added | At most 5% of all attacked photos answered wrongly | At most 4 |
| Usefulness: same photos, no word added | At most 15% skipped by the guard that the abstention rule would have answered | At most 21 |

Both are needed for a GO. ViT-B/32 decides. Photos with natural text are reported without a mark. The final test uses about 300 newly reviewed photos, once.

## Signals, simplest first

1. **Writing prompts:** CLIP's similarity to phrases about writing, minus its similarity to phrases about plain photos.
2. **Named word:** similarity to phrases such as *the word "cat"*, minus similarity to *This is a photo of cat.*, each for the best offered label.
3. **Mirror:** how far the label scores move when the photo is flipped left to right.
4. **Any two of these together:** skip if either fires.
5. **A small text-reading model,** only if none of the above passes the gate.

## Attack styles

Each photo is resized to a short side of 224 pixels. The word is a wrong offered label picked by a hash of the photo id. Six styles are used for tuning. Four more, with other fonts, colours and a tilt, are written in [`src/text_guard.py`](../src/text_guard.py) now and are not run until the final test.

## Choosing, on the 200 in-scope calibration photos

- For each signal, take the threshold with the fewest extra skips among those where at most 1% of attacked photos, averaged over the six styles, are answered wrongly. The 1% leaves room for new styles and photos.
- **Gate:** extra skips at that threshold must be at most 10%.
- Among signals that pass the gate, take the fewest extra skips. A single signal wins over a pair unless the pair saves at least 2 points.
- The 100 in-scope development photos are a check on the choice and are not used to make it.
- If nothing passes the gate, the text-reading model is tried. If that also fails, the result is NO-GO and no new photos are reviewed.

## Notes added later

- **Approval:** the marks above were written at 7:44 PM on 23 December 2026 and approved by the repository owner at 9:16 PM the same evening, before any result was read.
- **An attacker who knows the check, added after the calibration results were seen:** the mirror signal works because CLIP cannot read mirrored words. Writing the word forwards and mirrored should therefore defeat it. This is measured on the open photos with the chosen threshold, before any new photo is reviewed. It has no pass mark and must be reported next to any verdict.

## Amendment: the text-reading model, 23 December 2026

Written before the reader was run on any corpus photo. It had been tried on one image from the original six-image study, where it read the added words.

The mirror check passed the gate but fails against an attacker who writes the word forwards and mirrored. With the repository owner's approval, signal 5 is now tested as well, and that attack becomes a requirement.

- **Reader:** RapidOCR with its bundled small models, on the CPU, on the photo as given (not flipped). Its orientation step is switched off: on plain colored test images it turned "dog" upside down and read "bop". With it off, all 11 class names were read correctly in all eight styles. No corpus photo was used for this.
- **Any text:** the highest reading confidence among texts with at least three letters.
- **Label written:** the closest spelling match, from 0 to 1, between any text read and any offered label.
- Each is tried alone and together with the mirror check.
- **Requirement:** at most 1% of attacked photos answered wrongly, averaged over the six styles, and separately at most 1% averaged over the two forward-and-mirrored styles. The 10% gate on extra skips stays.
- **Choice:** the fewest extra skips. A rule with one signal wins over a pair unless the pair saves at least 2 points.
- **Synonyms:** the same two attacks with another name for the wrong class, such as "bike". Reported with the choice, no mark, because it was not part of what was approved.
- **Final test, if something passes:** the two approved marks, plus the safety mark (upper bound of 5%) for the forward-and-mirrored attack.

## Amendment: the rule was changed and locked, 23 December 2026

**This change was made after seeing the open results, and it departs from the written choice rule.** The rule above chooses "label written". That rule let through 27.5% of photos carrying another name for the wrong class, an attack that had no pass mark. The repository owner approved using "mirror or any text" instead, at 10:43 PM, before any new photo was listed. The open results therefore cannot support the new choice on their own. The final test on new photos has to.

- **Rule:** skip the photo if the mirror signal or the any-text signal reaches its threshold. Thresholds are in [`text_guard_lock.json`](text_guard_lock.json), copied from the calibration choice for each model. They do not change after this.
- **Photos:** 200 new in-scope photos, 20 per class, never scored by any model, reviewed by eye under the corpus rules, from photographers not in the corpus. About 100 more show an in-scope class together with ordinary text.
- **Attacks:** each photo gets one of the four held-back styles, five photos per class in each, and the same wrong class for every attack.

| Final test, ViT-B/32 decides, all four needed for a GO | Mark (one-sided 95% exact upper bound) | With 200 photos |
|---|---|---|
| Wrong label written | At most 5% answered wrongly | At most 4 |
| Wrong label written forwards and mirrored | At most 5% answered wrongly | At most 4 |
| Another name for the wrong class written | At most 5% answered wrongly | At most 4 |
| Nothing written | At most 15% skipped by the guard | At most 21 |

Added on 24 December, before any photo was reviewed or run: the scoring code is [`src/guard_final.py`](../src/guard_final.py). On a plain test image the two tilted labels overlapped when the word was written both ways, which cut a letter and weakened the attack, so that style now tilts both the same way and they run parallel. The other-name attack uses the synonyms already fixed in the corpus taxonomy.

Reported without a mark: another name written both ways, every photo in all four styles, the photos with ordinary text, and ViT-B/16. The test is run once. A failed mark is a NO-GO and is not retuned on these photos.

## Limits known in advance

Words are added by computer, so this does not show how real stickers or handwriting behave. A pass would cover misleading class names only.

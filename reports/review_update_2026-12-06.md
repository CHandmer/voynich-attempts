# Review update (2026-12-06): what changed after the word-order correction

**What this is.** A short addendum to `review_update_2026-12-04.md`. It covers only what this week's work changed. Sources are NOTES entries dated 2026-12-05 and 2026-12-06. GPT replicated or audited every number cited here, including the two generator results (GPT audit 3c31d099).

## Headline

- **Odds unchanged at about 37% message, 63% meaningless procedure.** No registered test this week moved them.
- **The key number for word order was wrong in meaning.**
  - Census W9 (0.034 bits/pair) measures where words sit on the line, not which word follows which.
  - With the line-edge words held fixed, the previous word predicts the next word's body at **0.010 (ZL) / 0.004 (Takahashi)**. Timm's generator gives 0.035 and the Latin Bible 0.097.
  - The gross row's genuine conditional excess is only 0.0015 (GPT).
- **What neighbouring words *do* share** (interior pairs, replicated on Takahashi, strictly adjacent: lag-2 is about 0):
  - a strong glyph junction, where the last glyph predicts the next first glyph (W3 0.189 bits, 5x Latin);
  - length agreement (W4 0.072), about 75% of it carried by the junction glyphs;
  - prefix and suffix length agreement (W6 0.062, W8 0.032);
  - line-level reuse of common words (W5pp 0.0038, about 95% from the top 200 word types).
- **Nothing on either side reproduces that profile jointly** (registered yardstick, 2026-12-06):
  - 55 generator runs, 3 Bibles, 24 letter-level cipher plants, 36 padded recipe codebooks: no MATCH.
  - Single parts are easy: GrilleS gets the junction, Timm gets the line reuse, and the grilles get length agreement. So does an untuned junction-aware filler habit on a codebook.

## Leaf changes since 2026-12-04

| Leaf | 12-04 | Now | Why |
|---|---|---|---|
| **F3** weak, adjacency-specific word order | Supported | **Restated: no detectable word-identity order; adjacency coupling is glyph-level and shape-level** | Gross W9 is positional. Interior W9 is about 0, and held-out word pairs add at most about 0.01 bits/word (GLM round 7). The "W9 with low W2" puzzle was an artifact. |
| **D2** Timm & Schinner | Disfavoured | **Disfavoured (worse)** | On interior pairs Timm overshoots word order (0.035 vs 0.010) and near-copies (W2 z 10-16), and lacks the junction and length coupling. |
| **D4** meaningless procedure (family) | Not found | **Not found (2 fitted generators miss; cap reached)** | No generator matches the corrected profile. The never-tuned-rows yardstick is retired (4 of its 5 rows are about 0 in the VMS). **Correction:** the minimal candidate was not "matching by design". Built on Casey's go, fitted on half the folios and scored on the other half (unaudited): **Dstream** (glyph chain across the space plus line cache, 36k bits) misses W4/W6/W8 entirely. **Dshape** (prefix/core/suffix grammar chained across the space plus cache, 88k bits) gets W8 and most of W6, but stays short on W4 on all 5 seeds (0.028-0.047 vs 0.070). MISS, 5/5 PARTIAL. W3 and W5pp are fitted directly, so their match is not evidence. GPT audit (3c31d099): reproduces; on 20 fresh seeds W4 is short 16 times, and 1 seed passes everything. The split was by folio, not leaf, which favours the generator. |
| **B5** nomenclator / codebook | Not found, underpowered | **Not found; no tool can open it** | Interior W9 is reachable with about a third filler (4/18 keys at matched coverage, 0/18 at half). All 36 plain codebooks miss the junction, length and line-reuse rows by 5-9 floors. An untuned junction-aware filler habit supplies the junction but not length agreement. Its line reuse comes with a W1 overshoot. The W2 and W5 strikes from 12-04 were artifacts. **Heavy-filler solver (GPT, Casey's go): the plant gate FAILED.** It found 0/24 keys and 1 of 25,040 words. Even given the true dictionary, its score separated poorly. There was no VMS run. |
| **B4** letter-level verbose cipher | Disfavoured within scope | **Unchanged** | 24 cipher plants miss the junction and length rows (they shatter the vocabulary). Bacon's biliteral on 22 binary features: no clean message (the registered verdict is VOID because the 5%-noise plant was missed). |

## Measurement tools added this week

- **Key-sophistication yardstick** (GPT, audited). No key type fits arbitrary Latin to the VMS with one key; genuine glyph keys cost 100-200 bits and transfer fully. Per-page or per-line keys are forcing. This is the standard for any claimed reading.
- **Corrected neighbour yardstick** (`scripts/yardstick2.py`): interior rows, edge-fixed and page/position nulls, gates against a negative control, and a ZL-to-Takahashi noise floor.

## Lessons recorded

- A within-line shuffle moves line-edge words into the interior. Any interior statistic needs an edge-fixed null, and a permuted-VMS negative control must give about 0 first. This caused three wrong readings in one day, all caught and withdrawn.
- A plug-in MI under a swap null is biased when the swap changes cell occupancy. Stratify on the conditioning variable (GPT).
- Rows matched by design, on either side, are not evidence.

## What could move the odds now

1. ~~A mechanism for the joint profile with few free choices~~: **done.** Two fitted generators were built and both missed; the registered cap is reached. A further variant would be iterating to the target.
2. ~~A slot-table / nomenclator solver with heavy nulls~~: **done.** It failed its plant gate. A different solver design would be a new decision for Casey.
3. **Gemini's margin-sign search: done** (GPT audit). Known columns were re-found only by the tuned detector, nothing new was found, and 308 of 467 candidates are uninspected. **The tall-letter retest is pending.**
4. **Open, and Casey's call:** what next, now that both big builds are closed.

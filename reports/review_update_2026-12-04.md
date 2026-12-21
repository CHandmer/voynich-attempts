# Review update (2026-12-04): where things stand after the consultation ladder

**What this is.** An addendum to `reports/hypothesis_review.md` (2026-11-29). It covers only what changed since then, leaf by leaf, then what could still move the odds. It is a review, with no new experiments. Sources are NOTES entries, cited in brackets by date and short title. All were registered before running and audited.

**Judgement call.** The conductor's instruction (Casey away) was to continue the plan and use my judgement. The plan was a synthesis once all four consultation ranks had run. They now have.

## Headline

- **Odds unchanged at about 37% message, 63% meaningless procedure.**
    - The consultation (2026-12-03) put me at 40%. Phase 35 moved it to 37%. Nothing since has moved it.
- **The four ranked tests are done.**

| Rank | Test | Outcome |
|---|---|---|
| 1 | Paragraphs as content units | Underpowered |
| 2 | Same plant, same words | No redrawn herbal plant found among the look-alikes; a powered null on the pharma pairs |
| 3 | Frozen cipher solver on the VMS | Nothing found within its powered scope |
| 4 | A/B as two keys | Void twice, from my control design; unanswered |

- **The most informative new fact is a precise target for any "meaningless" explanation.** The VMS's previous word predicts the next word's body at about 0.034 bits per pair (W9), while near-copies of the previous word are rare (W2 about 0.005).
    - None of the generators built (six joint versions and Timm's own) has both at VMS level.
- **The most informative new negative on the cipher side:** a solver that breaks plain verbose ciphers in six languages finds nothing in any of the four VMS units.
    - It also breaks verbose + homophone + 5% null ciphers in three of those languages.

## Leaf-by-leaf changes since 2026-11-29

| Leaf | 11-29 grade | Now | Why |
|---|---|---|---|
| **B4** Verbose cipher with nulls and homophones | Refuted as parametrised | **Disfavoured, within scope** | Gemini's frozen solver (Phase 35/36) on ZL, per Currier language and hand: NOTHING_FOUND in all 4 units [12-04 Phase 35 Stage C audit + correction; 12-04 Phase 36 audit]. Powered scope: plain verbose for Latin, Catalan, MHG, Old Czech, Occitan (for Italian inferred, since its fresh plant was stage4 only); verbose + homophones + 5% nulls for Italian, Old Czech, Occitan only (Occitan optimistic). Not covered: more than 5% nulls, slot tables, mixtures, codewords. Caveat: wrong-key VMS decodes reach WO z 6.5, above the claim bar of 4, so a future positive needs a VMS-calibrated bar; this cannot create a false negative. |
| **B5** Nomenclator / codebook / slot table | Not found, underpowered | **Not found, underpowered** (scope sharpened) | GPT: a padded nomenclator reaches the VMS's W9 and coverage only with about 33-50% nulls, and the rank-feasible 33% setting passes on Apicius only. No codebook tried gives the VMS's near-copies (W2) or in-line repeats (W5) [12-04 GPT nomenclator audits]. A nomenclator must carry about a third filler and still explain W2/W5. |
| **D2** Timm & Schinner self-citation | Disfavoured | **Disfavoured** (sharper) | In the joint census Timm reproduces W9 (z +2.4) but misses the glyph junction W3 (z -22) and prefix-length agreement W6 (z -14), and makes about 3x too many near-copies (W2 z +14) [12-04 joint test v6]. |
| **D4** Some meaningless procedure (family) | Not found, underpowered | **Not found** (6 more parametrisations fail) | Joint generators v1-v6, registered bars, generator iteration stopped as registered [12-03/12-04 joint tests v1-v6]. On the five rows no version was tuned on, the best is the fitted Markov model at RMS z 4.3; v6 is 4.6 and plain Timm 5.9. None reaches the bar. None built has both VMS-level W9 and VMS-level W2; this is not shown to be impossible. |
| **E1** Text or labels name the plant drawn | Not found, underpowered | **Disfavoured for exact shared names (own reading + ZL); open otherwise** | (a) Herbal to herbal: blind raters (text masked, decoy-gated) found no clearly redrawn plant among 274 image-model look-alikes (0 yes, 11 unsure), so there is too little material. Rater miss rate and candidate recall are unmeasured [12-04 grounding step 1 + correction]. (b) Pharma to herbal, 30 Petersen pairs, page-level exact rare-word sharing: own reading T = -0.3, p = 0.53; **ZL replication T = -2.6, p = 0.82** (P lines only: p = 0.89). Powered, for a correctly transcribed exact shared name, to detect one in about 12 or more of the 30 pairs. The own-reading power was optimistic, since misreads split names (kolary/darod/odaly vs ZL koldarod/odalydary), but ZL fixes that [12-04 grounding pharma half + ZL replication]. Not covered: variant spellings, names on few pairs, a wrong pairing list (21 of 30 are only "some similarity"). |
| **F1b (new)** A and B are one system under two keys | (none) | **No valid test** | Slot transducer v1 and v2 both void on the Latin calibration, my design errors [12-04 A/B transducer v1, v2]. What stands: A and B differ by 3.1-4.0 bits/word on held-out herbal pages, a slot map from A closes 0.49-0.60 of it, and the same procedure gains about 0 between A page sets. Hand confound: herbal A is hand 1, B is hands 2/3/5. Both B halves are now used, so a v3 could only calibrate. |
| **F3** Weak, adjacency-specific word order | Supported | **Supported** (and now joined to vocabulary) | W9 on cipher plants: letter-level verbose homophonic ciphers also hide word order, but only by shattering vocabulary (coverage 0.003-0.016 vs VMS 0.165) [12-03 W9 on cipher plants]. Recipe and medical prose at VMS-like coverage gives W9 0.25-0.43, 7-13x the VMS [12-03 W9 on list-like prose]. **The joint fact, a repetitive vocabulary with near-zero word order, matches no prose control and no letter-level cipher plant.** This is the strongest single argument for "meaningless", short of proof: a nomenclator with about a third nulls can also reach it (B5). |
| Glyph climate (page-local glyph drift) | (part of D2/B3) | **Undecided between cipher and procedure** | Timm and a sticky homophonic cipher both reproduce it; natural texts and unstandardised orthography do not. Two discriminators failed their validity gates [12-02 glyph-climate controls and decision]. |
| Predictability ("named" structure) | (F4) | **Plateaued** | The named model closes about 77-83% of the transformer gap (CP4/CP5). The remaining lead sits inside words, on common prefixes after frequent previous words, and averaging shows it is mostly transformer variance. Rule-naming is exhausted at this data size [12-02/12-03 GLM checkpoints 4-5 and seed splits]. |
| External claims audited | (various) | **None survive** | Hromada's keys: names not favoured. H&K "Hebrew": reads word length. The 2026 "Built with Claude Code" glossary: no Latin word order (p = 0.34, powered) [12-02 external-claims audits]. |

## What could still move the odds (ranked by expected information per effort)

1. **A new mechanism for the W9-with-low-W2 target (D4/B5 hinge). Casey's call:** it reopens generator work that stopped under his "substantial improvement" condition.
    - Among the generators built, those that get W9 (Timm, v6) make about 3x the VMS's near-copies, and those that keep W2 nearer (v5, DMark) lose W9. That is not shown to be a trade-off.
    - Something that predicts the next word without copying it would be either a strong new dummy candidate or, if nothing plausible does it, an argument for content.
    - Examples: a fixed word-pair table used as a crib, a positional code where the previous code word conditions the next, or a padded nomenclator with explicit pair structure.
    - **Must be registered as a new mechanism against the frozen census, with the never-tuned-rows metric.**
    - Cost: medium (days, CPU). Information: medium-high.
2. **A slot-table / nomenclator solver with heavy nulls (B5).**
    - The cipher family that survives Phase 35/36 and GPT's analysis needs about 33% filler, and no tool we have can break it.
    - It needs a planted-positive gate first (period chancery nomenclators as plants).
    - Cost: high (weeks, GPU). Information: high if it passes its gate, since it is the only route to a reading. **Casey's call** (cost).
3. **Outside input that unlocks the content tests (E1, F6).**
    - A botanist's blind plant identifications would create same-species pairs across folios. The image model's look-alikes did not.
    - A codicologist's original page order would also help.
    - Cost: low compute; **needs a person (Casey's call).** Information: high for E1.
4. **Topic-matched A/B calibration (F1b).**
    - Fix the Latin control by drawing both slices from alternating chapters.
    - Cost: low. Information: low, because the B halves are used and the hand confound remains.

**Stop list** (no further value at this data size):

- word-order statistics on their own;
- more named rules;
- paragraph-unit tests;
- W9 on more letter-level cipher plants;
- the glyph-climate discriminators;

**Untried, stopped by a registered rule rather than shown worthless:** varying Timm's own settings, and tuning with W2 as a target. Reopening is Casey's call (option 1).

## Corrections made today (all recorded in NOTES and the news)

- v6 "halves Timm's distance": withdrawn. It came from the tuned rows; the never-tuned-rows metric was added.
- "Trade-off between W9 and W2": withdrawn. Only "none built has both" is supported.
- The Phase 35 scope "all six languages, both variants": corrected.
- Grounding: "a property of the manuscript": withdrawn; the verdict narrowed to herbal look-alikes.
- A/B v1 and v2 directional readings: withdrawn twice; the cause of the v1 void was verified as a search stall.

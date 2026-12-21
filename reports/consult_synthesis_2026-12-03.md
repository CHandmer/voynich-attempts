# Consultation synthesis, 2026-12-03 ("break it to save the convoys")

Inputs:
- the brief: `consult_brief_2026-12-03.md`;
- the replies: `consult_reply_gpt_2026-12-03.md`, `consult_reply_gemini_2026-12-03.md`, and Fable's below (returned as a subagent report; its check script is `scripts/fable_para_cohesion.py`).

## Odds (each consultant's own)
| | Message | Dummy | Class if a message |
|---|---|---|---|
| GPT | 60% (3:2) | 40% | nomenclator or specialist notation (groups = substances or operations), list-like, not prose |
| Fable | 45% | 55% | lossy word-internal system: verbose or slot-table nomenclator over list-like plaintext (recipes, ingredients) |
| Gemini | 30% (25% notation or padded cipher, under 5% breakable prose cipher) | 70% | padded sticky verbose-homophonic cipher, or a shorthand index with meaningful labels in filler |
| Mine (after the consultation) | 40% | 60% | if a message: a code/nomenclator or notation over list-like content (recipes, plant entries), not prose |

Caveat: the consultants' supporting numbers (Gemini's phases, GPT's controls, Fable's O/E) are **unaudited by me**. Their agreement on W9 is **not independent**, because my brief handed them W9 and my odds.

**Agreed by all three:**
- The weak word order (W9 0.034 bits/pair, Timm-sized, 7-9x below prose) is the strongest single fact for dummy.
- If it is a message, it is **not prose**. Either a code/nomenclator over list-like content, or labels carrying meaning inside filler.

## Corrections to our own brief
- **The "not tried" list was half stale** (Fable; I checked the entries it cited).
  - **Already run:**
    - zodiac name cribs: 2327, no detection; power only 0.07-0.35 for names written 1-3 times;
    - zodiac variant spellings: 2590, not detected;
    - split-sign depth: 2688, positive but confounded by physical adjacency;
    - pharma labels vs herbal pages: 6001, N = 9, inconclusive, the route closed for lack of labels attributable to a drawing;
    - labels vs their own page: 8554, undecided.
  - **Not run, so the brief was right:** the verbose solver on the real text, and A/B as two keys (7971 and 9393 tested dialect labels, not key equivalence).
- **Fable's attack A rests on a wrong premise.** It says "run the frozen verbose solver on the real text", but the solver is **not frozen**. It was parked on 2026-12-02 with freeze blockers open (gate arithmetic, a portfolio with a blind selector, the per-case budget). It has never run on the VMS.
  - Verbose and homophonic plants pass (77-99% word accuracy on my own codes); slot tables and mixtures fail.
  - The idea stands: this is the only attack that yields a reading from the text alone.
- **The census rule is too lenient** (Fable). "Some generator reproduces each row" lets a union of generators explain everything.
  - **Checked in the census JSON:** no unfitted generator reaches z >= 3 on all of W3, W6 and W8 (VMS z 23, 13, 5.5).
    - Grille gets W3 and W8 but not W6.
    - Dpersev gets W6 only; Timm gets W3 only.
    - Only the fitted DMark gets all three.
- **"78% named" is not "78% read"** (GPT). It is a share of predictive gain, and it does not move the message-vs-dummy odds (Fable, Gemini). The scoreboard has stopped paying.
- **GPT's switched-key control** (50% of words read) gave decoded word-order gains of 0.015-0.023 bits/pair, below GPT's 0.03 gate. That is GPT's statistic on *decoded* text, not W9. My own claim rule (word-order z) fired at z 7.0 on a 49%-accurate decode. So it shows GPT's gate is strict, not that W9 is weak.
- **Bible prose is the wrong W9 control** for a list or recipe hypothesis (Fable, Gemini). Use recipe lists, herbal entries and litanies.

## The crux, tested today (registered first; `reports/w9_cipher_plants.json`)
GPT and Gemini differ on one question: can a cipher over list-like text push word order down to the Voynich's W9? I ran W9 on a plaintext Latin herbal and Bible, and on sticky verbose-homophonic cipher plants over them (cc.cipher, 4 shapes x 3 seeds).

| Text | W9 E (median) | Coverage |
|---|---|---|
| VMS | 0.034 | 0.165 |
| Latin herbal, plain | 0.066 (z 10) | 0.056 |
| Latin Bible, plain (this wrap) | 0.111 | 0.081 |
| herbal cipher, short/respaced | 0.035 | 0.016 |
| herbal cipher, other 3 shapes | -0.005 to 0.007 | 0.003-0.016 |

- **Registered reading: W9 does not separate message from dummy** for letter-level verbose homophonic ciphers. Every herbal shape is at 0.05 or below. This is GPT's side of the crux.
- **The catch:** these ciphers hide word order by shattering the vocabulary. Their coverage (the share of pairs in frequent-word cells) is 0.003-0.016, against 0.165 for the VMS.
  - The VMS has a small, repetitive vocabulary and still carries little word order.
  - A cipher that matched the VMS's repetitiveness would have to keep word types stable, and then word order would show.
- **So W9 alone no longer argues for dummy.** The joint fact, a repetitive vocabulary with weak word order, still does.
- ~~The plain Latin herbal is only 2x the VMS, so the Bible comparison overstated the gap.~~ **WITHDRAWN:** that "herbal" is mostly verse (Macer, Walahfrid).
  - The follow-up on 14 prose genre texts (`reports/w9_genre.json`): recipe and medical prose at coverage >= 0.12 gives W9 0.25-0.43, i.e. 7-13x the VMS.
  - **The Bible comparison did not overstate the gap.**
  - The combination (repetitive vocabulary + near-zero word order) matches no prose control.
- **Still untested:** a cipher that keeps coverage high but hides order (e.g. code words reused across plaintext words).

## The decisive measurements proposed
1. **Image-to-text grounding** (Gemini's single measurement; GPT's attack 1 and measurement).
   - **The test:** take same-plant pairs judged from the drawings alone, blind to the text (herbal to herbal, pharma jar to herbal root). Do matched pairs share rare words or label words far above same-hand, same-quire non-matches, held out?
   - **Odds shift:** a hit flips Gemini to more than 90% message; a powered null pushes it past 85% dummy.
   - **GPT's sharper form:** a frozen caption-assignment rule must put 11 of 12 held-out caption pairs on the right specimens. Starting material: koldarod/odalydary on f102r2, with the root drawings recurring on f18v and f23r.
   - **Weakness:** the material may be too small (12 contrasts may not exist). The pairing must be blind, which needs drawing judgements made before looking at the text.
2. **Are paragraphs content units?** (Fable's single measurement.) **Run 2026-12-03: v1 dead (blind statistic); v2 underpowered. The VMS has rare-word RR 1.0 [0.64, 1.71], excluding only the strongest recipe-collection behaviour. See NOTES.**
   - **Fable ran the uncalibrated half on ZL:** same-paragraph vs different-paragraph word recurrence, at matched page and line distance.
     - O/E: A 1.033 (CI 0.97-1.09), B 1.012 (0.97-1.05), Q20 stars 1.046.
     - Sharing a paragraph adds nothing beyond page and distance.
   - **Still needed:** paragraph-bearing controls (recipe and herbal texts wrapped to Voynich lines) and a generator that restarts at paragraphs.
   - **Odds shift:** if controls show O/E of 1.2 or more, Fable goes to about 70% dummy. If controls also sit near 1.0, the test is dead.
   - **Cheapest of all** (hours of CPU).
3. **Verbose solver on the real text** (Gemini rank 1, Fable A).
   - **The test:** freeze it, run it per Currier language and per hand with gibberish and Timm controls, under the registered claim rule (word-order z ≥ 4 plus held-out objective).
   - **Odds:** 2% (Fable) to 10-15% (Gemini) of a break.
   - **Cost:** days of GPU, plus the freeze blockers.
4. **A/B as two keys** (Fable B, Gemini). Fit a small slot transducer from A forms to B forms on herbal train pages. Test whether it predicts held-out herbal B better than a transducer fitted to type-shuffled B, with a planted two-key Latin control for scale. About 25% that it shows "one system", about 1% that it breaks.

## My recommended order (Bletchley logic: cheapest decisive test first, then the attack that yields text)
1. **Paragraph-unit calibration.** Finish Fable's check: register the controls and the rule, then run. Hours.
2. **Image-to-text grounding,** with known limits. Our pharma-to-herbal version (6001) closed at N = 9 attributable labels, so material is the binding constraint.
   - First inventory the herbal-to-herbal and pharma-to-herbal redrawings from the scans, with the visual judgements recorded before seeing the words. A blind image-similarity check already exists (1075).
   - Register GPT's 11/12 test only if 12 contrasts exist; otherwise report "insufficient material". Days.
3. **Unpark and freeze the verbose solver, narrowed to the families it passes. NEEDS CASEY:** it reverses his parking of 2026-12-02 and abandons the registered bank gate (9 of 18).
   - This is a registered scope reduction: verbose plus homophonic only, with the per-case budget amended.
   - Then run it on the VMS. Days of GPU.
4. **A/B transducer.** Only if 1-3 leave the question open.

Proposal (Casey's call; it changes his 2026-12-02 direction): pause new census rows and scoreboard probing, except where they serve these tests.

Fable's paragraph O/E numbers are from one unaudited run; I rerun them before citing them in any result.

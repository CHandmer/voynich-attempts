# Review update (2026-12-12): verdict on the word-dictionary line

**What this is.** A dated addendum to `review_update_2026-12-06.md`. Its scope is narrow: the attempt from 12-10 to 12-12 to recover a word-for-word dictionary by search, and Casey's four follow-up lines (a)-(d).

- Not covered here: the numeral tests (12-07 to 12-09) and the margin-sign and tall-letter work. Their entries are in NOTES.
- Sources: the NOTES entries dated 12-10 to 12-12, each with its pre-registration, result and any amendment.
- **Not yet audited by GPT.**

## Verdict

- **The word-dictionary search stops, as registered. This is a limit of our tools, not evidence about the manuscript.** No decode of the Voynich was computed in any of this work, because every test plant failed its gate first.
- **Odds unchanged at about 37% message, 63% meaningless procedure.**
- **The tool limit, in one sentence:** our best score rises with correctness once a key is roughly a quarter to half right (with words fixed, and except against keys optimised for the same score: on Latin such a key, with 0 words right, ties the truth), but no score we have built can steer a search to it from the 0-22% that frequency guesses give.
- **Scope of that statement:**
    - one-to-one word keys (one Voynich word = one plaintext word);
    - four enciphered medieval recipe and medicine texts (Italian, French, Middle English, Latin);
    - word order weakened to Voynich-like levels (75% of each line shuffled);
    - one local language model (Qwen3-8B-Base), with Bible-sized reference corpora;
    - the 100 most frequent word types;
    - in the whole-key curves, wrong entries were the true words swapped within bands of five frequency ranks.
- Other key types, other models and other genres are not covered.

## What we learned, in order

1. **Search with a word-pair model (12-10).**
    - The gate failed on all 12 plants.
    - With a reference model from the same work, a half-right key climbs to 85% (German). With a model from a different text in the same language, which is the real Voynich situation, the score pulls keys away from the truth.
2. **A neural model as the score (12-10).**
    - The 1.7B and 8B models were not accepted.
    - Keys that choose common, predictable words score at or above the truth.
    - The first diagnosis (the gap rendering) was withdrawn: it rested on a block-construction bug.
3. **The order-gain score (12-10 to 12-11).** It asks how much better the decoded words read in their real order than shuffled.
    - The sign is right, and it is continuous.
    - It is flat below about 40% correct, and failed its registered bars.
4. **Search guided by that score (12-11). Failed on every plant.**
    - Climbs from frequency starts ended at 0-17% correct.
    - Offered the true word, the search rejected it every time (60/60 on Italian and French).
    - On Latin, putting in the true word lowered the score every time (48/48). There, the best key found (0% correct) beat the truth on the full objective.
5. **Casey's four lines (12-11):**

    | line | result |
    |---|---|
    | (a) picture coherence | a key fitted to deliberately wrong section labels scores twice the true key |
    | (b) the dictionary search valued on all the text | failed on 3/3 plants run |
    | (c) a new entropy component (word-bigram smoothing) | adds nothing; the scoreboard is unchanged |
    | (d) the six-statistic screen on every open Wikipedia | 0 of 324 languages fit under a plain word key; the best is 3/6 |

6. **Casey's known-words idea (12-11 to 12-12):** can a handful of correct words be told apart from a consistent wrong mapping?
    - **At 100 known words: yes.** The true key beats a fully scrambled one by 0.07-0.10 in rank fraction (CIs above 0).
    - **At 0-30 known words:** underpowered (73 test words against 240 registered). Against dictionary decoys, the paired difference at 30 known words was +0.071 [0.008, 0.135]; against in-text decoys nothing was detected.
    - A powered rerun (below): **detected at 30 known words, marginal and not replicated (+0.044, CI 0.007-0.080); not detected at 10.**
7. **Casey's genetic-algorithm idea (12-12).** We first measured the quantity a genetic algorithm selects on: the whole-key score as a function of how much of the key is right.

    | score | slope from a poor start | truth above the wrong keys searches find | flat on nonsense |
    |---|---|---|---|
    | raw likelihood (v1) | rises overall; at 25% clear only on Middle English, and the token-count effect may explain the rest | **no: both wrong keys beat the truth on 4/4** | **no** (+0.05, CI excludes 0) |
    | minus each word's standalone likelihood (v2) | **no: negative** (-0.025) | 3 of 4 (Italian by 0.0006) | trend not detected (+0.05, CI -0.06 to 0.16) |
    | order gain on partial keys (v3) | **no gain detected at 25%** (0.004, upper bound 0.015, against 0.19-0.29 at 100%) | 4/4 against frequency-built keys (Latin the close case: 0.19 against 0.17, no interval); **a key optimised for order gain ties the truth on Latin with 0 correct** | yes (-0.007, CI -0.043 to 0.030) |

    - Conjecture, not tested: order evidence may come from neighbouring pairs, which need both words right (at 25% right, about 6% of pairs). The gain correlates slightly better with the square of the share correct than with the share (0.83-0.98 against 0.70-0.92, on 11 keys per text), which does not discriminate.
    - **The genetic algorithm was not built.** On v1 it would converge on a frequency-matched wrong key; on v3 it would have nothing to select on until a key is a quarter to half right.

## Powered rerun of the known-words test (12-12)

**Registered beforehand.** For each test word, the true word competes with 30 decoy words drawn from the same text. Test words have frequency rank 30 or below, about 120 per text and 480 in all. The control is the same test run under a consistently wrong mapping: words swapped within bands of 5 frequency ranks. Statistic: the fraction of decoys that score above the true word, where 0.5 is chance and lower is better. The context score is how much the known words raise each candidate.

- **Valid:** with no known words, the true word sits at chance (0.506, CI 0.479-0.530). The selection bias in the earlier version is gone.
- **Wrong mapping minus right mapping, pooled over 4 texts** (above 0 means the right mapping is preferred):

    | known words | context score | plain likelihood |
    |---|---|---|
    | 10 | +0.031 [-0.007, 0.069] | -0.015 [-0.051, 0.022] |
    | 30 | **+0.044 [0.007, 0.080]** | +0.017 [-0.020, 0.055] |

    - Per text at 30 known words: Italian -0.01, French +0.04, Middle English +0.06, Latin +0.09 (only Latin's CI clears 0 alone).
    - Nonsense control (Dstream): 0.50 and 0.48, at chance.
- **Reading: detected at 30 known words, marginal, not replicated.** With 30 correct words known, the context they give ranks the right reading of another word a little higher (0.455 against 0.5) than a consistent wrong mapping would. The edge is about 4 points of rank.
    - It is small: the true word comes top only 4.4% of the time (chance 3.2%).
    - It only just clears zero, it is one of 4 comparisons, and the nonsense control's interval (0.43-0.53) overlaps the true key's 0.455.
    - At 10 known words it is not detected.
- **The genetic search stays closed by the registration, not by this result.** The whole-key curves scored fully filled keys. Growing a key word by word from gaps, which the registered GA design allowed, was never scored as a search.

## Blind-reader controls (12-12, owed since 12-10)

**Registered beforehand.** 26 blinded passages from the same 4 test texts, each with the Voynich-like shuffle and the top 100 types decoded. Each passage was rated alone by 2 fresh LLM judges for the probability that it is "substantially correct". Keys: truth, 50% and 25% of bands right, 0% (scrambled), frequency-matched and word-pair-search keys, plus two keys on Dstream nonsense.

- **Wrong decodes are rejected reliably.** None of 14 wrong passages was rated above 15; AUC truth vs wrong is 0.94.
- **True decodes are barely recognised:**
  - only 1 of 4 rated 50 or more (Italian, 55);
  - the true French decode got 7.5, below its own half-right key;
  - judges reject the true text on grammar, which the word-order shuffle destroys.
- **Partly right keys look like wrong ones.** The 25% key rated above the 0% key on only 2 of 4 texts (bar 3). **Fails as registered.**
- **Reading:** a reader's judgement fails where the scores fail. It does not raise false alarms, but it cannot tell a partly right key from a wrong one, and at Voynich-like word order it often misses the true one. The 12-10 result (4 of 4) relied on unshuffled text and side-by-side sets.

## Casey's neutral-word search (12-12, evening)

**Casey's idea:** show every undecoded word as one neutral word ("blick") instead of a gap, and run the permutation search. **Registered beforehand:** a score check, then a 400-step annealing search on each test text, with a pass bar of a 15-point gain in correct words on 3 of 4 texts.

- **The neutral word gives plain likelihood a small slope** at 25% correct (+0.026, CI 0.009-0.043). Plain likelihood still ranks the true key below both frequency-built wrong keys on all 4 texts, so the search used the order score.
- **The search failed on all 4 texts.** It raised its score while throwing away correct words: Italian fell from 22% to 2% correct, Latin from 20% to 0%.
- **The order score is gameable once optimised against:**
  - on Latin, the search found a key with no correct words that scores 4 times the true key (0.35 against 0.09);
  - on the Dstream nonsense text it reached 0.38, higher than any true key on any test text (0.09-0.22).
- **Reading:** the neutral word fixes the gaps but neither failure. No Voynich run was made.
- **Lesson:** a score must also be tested against keys optimised on nonsense text before any search is trusted.

## Band-constrained search and identifiability (12-12, night)

The neutral-word dictionary search is now a standing line. **Registered beforehand:** each band of 5 frequency ranks keeps its own word set, so the search cannot shift the word-frequency profile.

- **Stage A, given each band's true words:**
    - the share correct on held-out text rose on 3 of 4 texts (French 30% to 47%, Middle English 32% to 42%, Latin 29% to 35%) and fell on Italian (30% to 13%);
    - it cleared the +15-point bar only on French, so **it fails as registered**;
    - on the 48 scored blocks the search's key beat the truth everywhere; on held-out text the truth won on all 4. That is overfitting.
- **Stage B, words chosen from a reference corpus: no correct word gained on any text. Fails.**
- **Identifiability check.** The true key is scored against all 200 single swaps of two words within a band:

    | text | swaps not worse on held text, normal order | at Voynich-like order |
    |---|---|---|
    | Italian | 5% | 20.5% |
    | French | 0.5% | 11.5% |
    | Middle English | 2.5% | 17% |
    | Latin | **27.5%** | **41%** |

    - **Reading:** for Italian, French and Middle English, at Voynich-like order the true key still beats 80-89% of wrong swaps, but the margin is 3-4 times thinner, so a search needs much more text per decision.
    - Latin, the shortest text, is weak even in normal order.
    - The registered rule for "word order makes the key unidentifiable" is met on 0 of 4 texts; the rule for "clearly identifiable" is met on none at Voynich-like order either. The result is in between.
- **Next, registered:** the same search scored on all the text, accepting a move only if it helps both halves. It is waiting for GPU time. No Voynich run.

## Fitness screen and band search v2 (12-13)

- **Band search v2** (all text, every move must help both halves) **failed both stages.**
    - Stage A gains on held text: Italian +6, French +23, Middle English +14, Latin +8.
    - On nonsense text the same search gains +5.5 points toward a frequency-ordered pseudo-key, so the Italian and Latin gains do not exceed a frequency effect.
    - Stage B (realistic words) gained no real word; Middle English's one hit was chance.
- **Screen of candidate scores on held-out text.** The true key was compared with 6 wrong keys, most of them found by earlier searches:

    | score | true key beats all wrong keys |
    |---|---|
    | plain likelihood | 0 of 4 (frequency-matched keys win by 0.7-2.3) |
    | **word-order score** | **4 of 4, every margin's interval above 0** |
    | likelihood minus each word's neutral-context likelihood | 3 of 4, intervals cross 0 |
    | likelihood minus reference-corpus frequency | 3 of 4, intervals cross 0 |

- **Correction:** the word-order score is not gameable on fresh text.
    - The 12-12 Latin key that scored 4 times the truth did so only on the 24 blocks it was tuned on; on held-out text the truth beats it.
    - A key tuned on meaningless text scores at chance on held-out nonsense (-0.02, interval -0.05 to 0.01).
- **Narrowed:** "not gameable" holds for the keys tested: tuned on 24 blocks, or searched with the true word lists. No free-vocabulary key optimised on all the text was tried.
- **The frequency-corrected score's pass is an artefact:** its margin comes from the frequency term (the true words are rare in the reference corpus), and the panel had no rare-word adversary.
- **Search driven by the word-order score (oracle word lists, from about 30% correct): failed.** Italian fell from 30% to 26%, French from 30% to 21%. The run stopped once the gate could not be met. The score checks a key but does not guide a search from a poor one.

## Leaf changes since 2026-12-06

| Leaf | 12-06 | Now | Why |
|---|---|---|---|
| **B6** whole-word code read at sight | Disfavoured | **Disfavoured (screen widened); recovery is method-limited** | The six key-invariant statistics put 0 of 324 Wikipedia languages inside the Voynich profile (12-11), on top of about 150 earlier texts. Separately, no tool can recover such a key from frequency guesses (above), so the direct test, a recovered key with checkable readings, cannot be run. |

## Withdrawn or narrowed along the way

- "The value side works" (12-11): it had no slope from a poor start.
- "The objective's maximum is the truth" and "overfitting is gone" (12-11): they held on Italian and French only.
- "Same words throughout, so the gain is the mapping and not the topic" (12-12): reassigning words between bands changes which word gets which token count.
- "A valid verifier whose optimum is the truth" (12-12): an optimised wrong key ties the truth on Latin; searched against directly, it scores 4x the truth on Latin and higher than any truth on nonsense text. **Itself narrowed on 12-13:** those scores were on the blocks the search was tuned on; on held-out text the truth wins on all 4 texts.
- The 4/4 blind-reader recognition result (12-10): narrowed, then tested blind on single passages (above). Readers do not raise false alarms, but they miss most true decodes at Voynich-like word order.
- "Co-occurrence is anti-informative" (12-12): a smoothing artifact.

## What could move this line

- **A start that is already a quarter to half right.** For example, readings anchored on plant or star labels, if any were secure. v3 can then check a proposed partial reading against nonsense and frequency-built wrong keys, but not against keys optimised for the same score.
- **A score built on pairs of words from a better-matched reference text.** The 12-10 result shows search works when the reference model matches the text. We have no matched text for the Voynich.
- **A search that grows a key from gaps, keeping a word only when its context edge holds up.** This is the untested link between the known-words edge and a search (see above). It would need its own plant gate.
- **None is a decision taken.** Casey reopened the line on 12-12 as a standing one (sections above).

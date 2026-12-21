# Hypothesis review (2026-11-29)

Casey: "a thorough review of every hypothesis tested and the degree of evidence found for or against each hypothesis, and some understanding of where elasticities may lie in terms of further application of effort."

Review only; no new experiments. Each leaf cites inventory rows [i] (reports/tried_inventory.json, the Findings tab list). All 306 rows are assigned.

## Summary

- What is settled: the text is not a European language written letter by letter (A1), not a one-to-one letter substitution of any language in or near our 51 Latin-script Bible languages (B1), not a key-varying cipher (B2), and not under full per-page keys (B9). Each is excluded by direct measurement or by a test that recovered planted positives. Other known languages, written plainly or substituted, are disfavoured on glyph statistics that depend on how glyphs are grouped (A1b, B1b). The astronomical drawings do not record a real sky (E3).
- What is established about the text: two systems tied to scribal hands (F1); lines that are real units whose starts are marked more strongly (on the START measure) than any text tested except one with a repeated label word (F2); weak, adjacency-specific word dependence without syntax-like classes (F3); and a glyph-level anomaly that comes from how words are built and is short-range (F4). These are the constraints any answer has to meet.
- What is open: the two most-proposed families, a verbose, homophonic or slot-table cipher of a language (B4, B5) and a meaningless generating procedure (D4). Each has been refuted only as parametrised or tested without power. The evidence does not discriminate between them. The best structural description (slot-built word forms reproduce the glyph statistics, a post-hoc finding from one slot table [47]) fits both, and no statistic we have separates a slot code from a slot generator. No generator passes held out, and every one misses the line-start structure. No solver could recover a planted cipher of the hard kind, so the Voynich has never been tested against one.
- Content links (labels to plants, pages to topics) are not refuted but cannot be tested with our data: label-vs-drawing power does not rise with better detection, and there are too few same-plant pairs or too little text per page for the registered power (E1, E4).
- So the question is one of method: can we build tools that could recognise the answer if it were there? More measurement of the same kind will not move it.

## Grades

- **Supported**: The registered effect was found with valid controls, and replicated (other transcription, other hand or other split).
- **Excluded**: A planted or known positive was recovered by the same test and the Voynich fails with a clear margin; or a direct measurement puts it far outside every case of the hypothesis.
- **Disfavoured**: The Voynich fails, but the margin is modest, the controls are optimistic (in-domain), or the verdict rests on a single instrument.
- **Refuted as parametrised**: The specific implementations tried fail; the wider family is not covered, so this is not evidence against the idea.
- **Not found, underpowered**: Tests ran, but power was below the registered level: absence of a signal says little.
- **No valid test**: Every attempt was void (design or control failure), so there is no verdict either way.
- **Not tested**: No test has been run.

## Hypotheses

### A. The text is a natural language, written down without a cipher

Spelling may be unusual, but each glyph or glyph group stands for sounds or letters of a real language.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| A1 | Plain spelling of a European language (one glyph or glyph group = one letter) | Excluded | 2 | Settled | none |
| A1b | Plain spelling of another known language (small-inventory, non-European) | Disfavoured | 2 | Effort-limited | low |
| A2 | Syllabic or monosyllabic writing (one word = one or more syllables), tonal languages without tones | Disfavoured | 2 | Effort-limited | low |
| A3 | Natural language with heavy, inconsistent ('by-ear') spelling and fillers | Disfavoured | 1 | Information-limited | low |
| A4 | Verse or other line-structured text (lines are verse lines) | Disfavoured | 3 | Effort-limited | low |
| A5 | A language outside our corpora (e.g. Kipchak/Cuman, Georgian, Circassian, Ossetian, an extinct language) | Not tested | 0 | Information-limited | low |
| A6 | Glyphs behave like the sounds of a language (vowels, consonants, tones) | Not found, underpowered | 2 | Information-limited | low |

**A1. Plain spelling of a European language (one glyph or glyph group = one letter)**: Excluded

- Instruments applied to the Voynich: Second-order glyph entropy h2: 2.11-2.15 in EVA, 2.62 under the largest merged inventory T3, against 2.90-3.56 for European texts (lowest Middle English 2.896, Old Spanish 2.96); it does not depend on the letter names, so it covers any one-to-one relabelling; Word-identity profile (six statistics): no text of about 150 reaches 5/6.
- For: Word-level statistics are language-like: Zipf slope -1.05 to -1.08, information per word 10.5-11.8 bits (Italian 10.8-12.4) [32], [159].
- Against: Even merging EVA's multi-letter glyphs (T3, 47 symbols) leaves h2 about 0.27 bits below the lowest European text (Middle English 2.896) and about 0.7 below Latin [4], [117]. Reproduced from our own OCR [65] and by GPT [117]. No European text reaches the word-identity profile [128], [133].
- Power: A measurement of the text, not a search, so no planted control is needed. h2 is quoted as a range (T0 2.15 to T3 2.62; own OCR 2.17 to 2.64) because the true units are unknown [118]; every point in that range is below every European text. The margin at T3 (about 0.27 bits) is sensitive to orthography: GPT reports Middle English at 2.621 under its own most aggressive merge, though whether that merge is comparable is unclear [117].
- Caveat: Letter-by-letter writing only. A script whose units are syllables written with several glyphs is A2.
- Limit: Settled. Next: None needed. Cost: - Payoff: -
- Rows: 1, 4, 30, 39, 65, 75, 76, 117, 118, 128, 132, 133, 282

**A1b. Plain spelling of another known language (small-inventory, non-European)**: Disfavoured

- Instruments applied to the Voynich: h2 in the 100-language Bible survey; One-edit vocabulary density and hapax share.
- For: Under merged glyph inventories (T1-T3) up to eight small-inventory languages are no longer outside on h2 [79]. The steep Zipf slope with many once-only words is not unique: the Voynich ranks 4th of 255, behind Potawatomi, Ojibwa and Sanskrit Wikipedia [282].
- Against: With the EVA split 98 of 100 Bible languages are outside on h2 (lowest Maori 2.49, Vietnamese 2.59, Ashaninka 2.60, against 2.17) [79]. Under merging (T3, about 2.62-2.64) h2 no longer separates these small-inventory languages; they are separated by density (0.24-0.63 against 0.98), except Vietnamese, whose density is 0.99 and which is separated only by hapax (0.17 against 0.70) [79]. Classical Nahuatl is outside on the same grounds as European languages [69].
- Power: Measurements. h2 excludes these languages only under the EVA split; under merging the case rests on density and hapax, which also depend on how glyphs are grouped. Within words, toneless Vietnamese (2.057) is below the Voynich (2.095), and GPT's merge lifts the Voynich to 2.534, above Maori [117].
- Caveat: Depends on the glyph inventory (F5). Covers languages in our corpora only (about 100 Bible languages plus about 150 other texts); see A5 for languages outside them.
- Limit: Effort-limited. Next: Resolve the glyph inventory (F5), then recheck the small-inventory languages under the resolved units. Cost: Low once F5 is done. Payoff: Low to medium.
- Rows: 69, 79, 117, 128, 132, 133, 282

**A2. Syllabic or monosyllabic writing (one word = one or more syllables), tonal languages without tones**: Disfavoured

- Instruments applied to the Voynich: Syllable-stream statistics (pinyin, Vietnamese, CV languages); Word-identity profile on tone-stripped and syllabified texts.
- For: Pinyin written per syllable reaches h2 2.27 and density 1.00, the only natural writing that reaches the glyph-level anomaly [80]; CV languages (Maori, Swahili) are the only ones that reach the Voynich's adjacent-repeat rate [152]. Letter-adjacency methods find a vowel-like set (o, a, e, y) with language-like alternation [33].
- Against: Every such text that reaches h2 loses vocabulary: pinyin has 337 syllable types and hapax 0.09 against 4,059 / 0.70 [80]; joining syllables restores vocabulary but loses h2 (2.72). Syllable vocabularies are 1,347-3,727 types against 7,379 [124]. Tone-stripped tonal languages 1/6 at best [161].
- Power: Controls valid on the profile tests (ZL 5/6, VMS rewrapped 6/6, Latin 0/6 in [161]). Same six-statistic instrument as A1 and B6, so this is not independent of them.
- Caveat: Syllable codes were also run in all 23 grid languages, mostly polysyllabic European ones: S1 maps each syllable to a random 1-2-symbol code, S2 codes onset, nucleus and coda separately; best S2 7/20, S1 5/20, 0 passes [47]. Voynich words as plaintext syllables [124] and cores as syllables [151] fail too. The remaining gap is a syllabary whose glyph groups are built from a slot table.
- Limit: Effort-limited. Next: Only the slot-table syllabary remains, and it is the B5 slot-code question in another form. Cost: Low. Payoff: Low on its own.
- Rows: 33, 47, 80, 124, 151, 152, 161

**A3. Natural language with heavy, inconsistent ('by-ear') spelling and fillers**: Disfavoured

- Instruments applied to the Voynich: Eight-statistic port-language ranking with a misspelling transform, power-calibrated in v3.
- For: A heavily misspelled, filler-padded natural language reaches 6/8 held out regardless of language, and 29 of 240 rows match if the Zipf slope is dropped [264], [276]. Real word order is needed for that: shuffled twins score lower [265].
- Against: Zero matches of 240 against re-wrapped single-dialect Currier B, with power 0.81 [276]. In the earlier versions independent per-token misspelling flattened the Zipf slope and missed the local repetition [267], [269], but v3's check 2 found no single statistic is the obstacle at low misspelling rates [276]; persistence does not help [269].
- Power: v3 passed its power gate (0.812 overall), but own-half recovery is only 0.75-0.79 at misspelling rates 0.05-0.2, below the 0.8 gate, and that is where the nearest fits sit. The exclusion holds at about 2.5 sigma with about 1 sigma of margin, and the 'firm slope obstacle' framing was withdrawn: a modest negative. v3 already uses a single-dialect reference, so the A/B-mixing inflation of S11u [273] does not weaken it.
- Caveat: These statistics cannot identify the language even when a text matches [264]. So a positive result here would not be a reading.
- Limit: Information-limited. Next: None worth doing: even a match could not name the language. Cost: - Payoff: Small: would only sharpen a modest negative.
- Rows: 263, 264, 265, 267, 268, 269, 273, 274, 275, 276

**A4. Verse or other line-structured text (lines are verse lines)**: Disfavoured

- Instruments applied to the Voynich: Line-position information (LP_P, LP_S, EDGE); Word-pair predictability XW; Rhyme and metre checks.
- For: The best natural analogue we have. Verse with real line breaks reproduces the line-structure picture (Dalimil, Occitan) [121]; free-order Latin verse reaches the Voynich's low word-pair predictability at all sizes, which removed a count against language [186], [187]; the line-end character budget is verse-like [244]; line-start information is in the verse range [212].
- Against: The Voynich is not rhymed (ZL +0.14 points against +20 to +36 for rhymed verse) [142] and not metrical (trimming edge words removes 91% of its line-position information against -30% to +10% for hexameter) [188], [194]. On the line-edge split (START, END) line starts are marked more strongly than any verse (0.139 against at most 0.087) and line ends more weakly than any (0.023 against at least 0.091) [215]. Non-European texts were run on the same split (six Sanskrit texts, Tang verse, Cantonese, recipes and receipts): only Caraka matches START (0.137), and only through one repeated label word (0.016 without it) [215]. Hexameter matches the word-pair level but by a different mechanism [191].
- Power: Positive controls are the verse texts themselves; tests had valid controls. About a dozen European verse texts plus the non-European set on the edge split. On census row L1 (start glyph) the Voynich's 0.106 is inside the verse range 0.024-0.123 [293], so the 'stronger than any text' claim holds for START, not every start measure.
- Caveat: 'Verse-like' was the description adopted for the transformer results [10]. It describes the line structure, not the content.
- Limit: Effort-limited. Next: Only gaps remain (for example Persian verse) on the line-edge split [215]. Cost: Low. Payoff: Low: the main non-European traditions are done.
- Rows: 10, 121, 142, 186, 187, 188, 191, 194, 212, 213, 215, 244, 293

**A5. A language outside our corpora (e.g. Kipchak/Cuman, Georgian, Circassian, Ossetian, an extinct language)**: Not tested

- For: The port scenario fits the dates, and these languages are untested [262].
- Against: Every language tested written letter by letter is outside on glyph statistics: European languages are excluded (A1), and the 100+ others, Nahuatl included, are disfavoured on h2, density or hapax (A1b) [69]. An untested language would have to differ from all of them on those statistics, so it helps mainly together with an unusual writing system (A2) or a cipher (B).
- Power: -
- Caveat: Corpora for most of these are small or modern.
- Limit: Information-limited. Next: Low value on its own. Add the languages to A2 or B tests if those reopen. Cost: Low to medium (finding corpora). Payoff: Low.
- Rows: 69, 262

**A6. Glyphs behave like the sounds of a language (vowels, consonants, tones)**: Not found, underpowered

- Instruments applied to the Voynich: Vowel/consonant split by adjacency; Phonotactic survey and glyph-to-sound-class search.
- For: With EVA units merged, two methods agree on o, a, e, ee, eee, y and qo as vowel-like, with alternation in the language range [33].
- Against: The glyph-to-sound-class search gives degenerate, unstable class assignments, and the predicted o, a, e, y vowel set failed [249].
- Power: None of the registered tests had power: only 3 of 12 phonotactic features survive spelling, and both generators are also inside the natural range [246]; the tone test's calibration failed [250]; the sound-class search failed gate R [249].
- Caveat: Compatible with a CV-alternating script, not proof of one [33].
- Limit: Information-limited. Next: Low: spelling hides most phonotactics, so this cannot discriminate. Cost: - Payoff: Low.
- Rows: 33, 246, 248, 249, 250

### B. The text is a natural language under a cipher or code

A systematic transformation of a plaintext in some language.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| B1 | One-to-one letter substitution of a language in or near the 51 Latin-script Bible languages | Excluded | 2 | Settled | none |
| B1b | One-to-one letter substitution of any other language | Disfavoured | 1 | Effort-limited | low |
| B2 | Key-varying ciphers (Vigenère, rotor, periodic keys) | Excluded | 2 | Settled | none |
| B3 | Homophonic cipher (several glyphs or words per plaintext letter) | Disfavoured | 1 | Information-limited | low |
| B4 | Verbose cipher with nulls and homophones (each plaintext letter becomes a group of glyphs) | Refuted as parametrised | 1 | Method-limited | high |
| B5 | Nomenclator, codebook or slot-table code (words built from tables of syllables or codes) | Not found, underpowered | 3 | Method-limited | high |
| B6 | Whole-word code read at sight (one Voynich word = one plaintext word) | Disfavoured | 1 | Effort-limited | low |
| B7 | Abbreviation, truncation or other many-to-one word code | Refuted as parametrised | 1 | Effort-limited | low |
| B8 | Spaces placed by the cipher (re-cut or continuous plaintext) | Refuted as parametrised | 1 | Method-limited | low |
| B9 | Full per-page or affix-keyed position keys | Excluded | 2 | Settled | none |
| B10 | Enciphered number tables (astronomical or calendrical data) | Disfavoured | 2 | Effort-limited | low |
| B11 | Words or lines written backwards | Disfavoured | 1 | Effort-limited | low |
| B12 | Steganography (message in a few features, the rest filler) | Refuted as parametrised | 1 | Information-limited | low |
| B13 | Within-word letter sorting (anagram) or vowel removal (abjad-style) | Refuted as parametrised | 1 | Settled | none |
| B14 | Transposition cipher (letters or words reordered across positions) | Not tested | 0 | Effort-limited | low |

**B1. One-to-one letter substitution of a language in or near the 51 Latin-script Bible languages**: Excluded

- Instruments applied to the Voynich: h2 and density are invariant under relabelling (A1); Pretrained LLM under a learned mapping, 1.7B and 8B models.
- For: None.
- Against: The LLM test recovered 100% of letters for planted Latin, Finnish and Dante (Latin and Finnish also with their own language's table removed, via French and Estonian) and gave them gains of 0.96-2.00 bits/char; the Voynich gained 0.118 (1.7B) and 0.070 (8B), at the level of the two meaningless generators (Timm 0.059-0.106, dice 0.081-0.155), below the bar of 0.26-0.32 [303], [304]. As a compressor the model helps all three languages and hurts the Voynich and both generators [305].
- Power: Planted positives recovered at 100%, including the Latin and Finnish runs with their own language removed. Two independent instruments (glyph statistics, LLM); the 8B run scored the 1.7B-learned mappings, so it is a second reading of one search, not a second search. Two earlier transfer tests with Pythia-410M were void (control gates failed) and are not used [277], [278].
- Caveat: Both segmentations tried (EVA characters and glyph units). Other languages are B1b.
- Limit: Settled. Next: None. Cost: - Payoff: -
- Rows: 4, 277, 278, 303, 304, 305

**B1b. One-to-one letter substitution of any other language**: Disfavoured

- Instruments applied to the Voynich: h2 and density are invariant under relabelling (A1, A1b).
- For: Under merged glyph inventories a few small-inventory languages come within range on h2 [79].
- Against: The same glyph statistics as A1 and A1b: a substitution keeps h2, density and hapax, so every language outside the Voynich's range stays outside under any key.
- Power: No planted control. This rests on the glyph-inventory-dependent statistics alone; the earlier ledger graded it 'depends on segmentation'.
- Caveat: Languages without a Latin-script corpus were not in the LLM search.
- Limit: Effort-limited. Next: Covered by F5 (glyph inventory) and A1b. Cost: - Payoff: Low.
- Rows: 4, 79

**B2. Key-varying ciphers (Vigenère, rotor, periodic keys)**: Excluded

- Instruments applied to the Voynich: Entropy direction; Periodicity study with power.
- For: A within-line period-2 letter excess exists, but Gemini's generator also produces it and it comes from a/r matches between neighbouring words [220].
- Against: Key-varying ciphers raise h2 (Vigenère 4.21, rotor 4.54) where the Voynich is far below plain text [84]. No Vigenère letter key at periods 3-40 (also slipping and line-restart Vigenère), no cyclic word codebook at periods 2-35 (and 2-22 with slips), and no Rugg-like cyclic table at 20% up to P = 200 for Currier B and the whole text (P at most 50 for A and single hands), each at power at least 0.9 [219]. The word-level negatives stand; only positive word-period claims would have been void, because Italian prose produced false periods.
- Power: Registered power at least 0.9.
- Caveat: Void for low power: partial Vigenère and partial codebook at Currier A size, some slipping and line-restart codebook periods, and low-rate tables [219]. The entropy-direction result [84] is post hoc on one Latin text.
- Limit: Settled. Next: None. Cost: - Payoff: -
- Rows: 84, 219, 220, 291

**B3. Homophonic cipher (several glyphs or words per plaintext letter)**: Disfavoured

- Instruments applied to the Voynich: Homophonic solver on word-feature streams with per-language planted controls.
- For: None found.
- Against: With planted controls solved in every language under best-of-3, the Voynich has 0 of 33 leads (z -1.4 to +2.8, objectives -5.9 to -7.9 against solved -2.5 to -3.5): excluded for 11 languages [179]. Line-position homophonic keys give no lead [172]. Random word-homophone keys are refuted as parametrised [185].
- Power: Planted solves in all 11 languages, but six of them on optimistic in-domain controls [179]. Two streams (S5, S6) were underpowered under the registered rule [160]. The whole-word homophonic stream is information-limited: the found key beats the true key (W400 -5.56 against -6.23) [177].
- Caveat: Only frequency-balanced homophones; letter-level homophones mixed with nulls and verbose groups belong to B4.
- Limit: Information-limited. Next: Fold into the B4 solver rather than a separate line. Cost: - Payoff: Low on its own.
- Rows: 160, 172, 177, 179, 185

**B4. Verbose cipher with nulls and homophones (each plaintext letter becomes a group of glyphs)**: Refuted as parametrised

- Instruments applied to the Voynich: Forward transform grid (26 encodings x 23 languages).
- For: Verbose encoding alone reaches the Voynich's h2 [46]; the classic explanation for low glyph entropy with language-like word statistics.
- Against: No cell of the forward grid passes (0 of 598, best 9/20): verbose encoding reaches h2 but gives long, irregular words and low density [46]. Variant spelling plus nulls reaches S10 only by the wrong mechanism (94-98% filler-filler repeats) [144]. 'Middle = one plaintext letter, affixes = nulls' fails [98].
- Power: The decipherment solver passed stages 1-3 on planted Latin (L 0.53-0.58 against gibberish at most 0.05) but failed stage 4, verbose + homophones + nulls + noise (L 0.29 against the 0.40 gate); per the registration the Voynich was never run [85]. So no tool we have can recover a planted cipher of the kind most often proposed for the manuscript.
- Caveat: The forward grid tested fixed recipes, not the space of verbose ciphers.
- Limit: Method-limited. Next: Build a segmentation-aware solver (a hidden semi-Markov model or EM over glyph groups, with nulls and homophones) that passes stage 4 on planted Latin and Italian, then run it once on held-out Voynich pages. Cost: High (1-3 weeks of agent time, GPU). Payoff: High: the only route that could turn into a reading; a powered negative would close the most-proposed cipher family.
- Rows: 46, 85, 98, 134, 144

**B5. Nomenclator, codebook or slot-table code (words built from tables of syllables or codes)**: Not found, underpowered

- Instruments applied to the Voynich: Transform grid part 2 (nomenclators, syllable codes); Genetic slot-cipher searches v1-v3; Top-100 word alignment.
- For: Post hoc, the only grid cells that met h2, h2/h1, density and hapax together were systematic nomenclators, all built on one slot-table seed; shuffling their words changes nothing, which suggests the glyph-level anomaly is a property of slot-built word forms rather than of the language underneath [47], [81]. The NOTES call this an overstatement: across 50 seeds the quartet is met only 2-4% of the time, the N3 hits did not replicate, hapax at M = all is simply the plaintext's, and the result mostly restates the earlier slot-grammar findings, which slot generators also satisfy [47].
- Against: No grid cell passes (0 of 621, 0 of 1,636) [47], [81]. Top-100 word alignment to Latin: the Voynich beats shuffles and German but not Italian, gain +0.12 against +0.18 for an in-domain herbal [164].
- Power: Weak. The genetic slot-cipher search was underpowered and partly an artefact in v2 (6 of 51 runs never left the penalty plateau; the decode rule excluded whole-word encoding) [115] and void in v3 (feasibility gate failed; the language comparison was never run) [116]; v1 was not a test of a word-level slot cipher at all [114]. The top-100 alignment has low power out of domain [164].
- Caveat: The census and scorecard cannot distinguish a slot code of a language from a slot generator with no message: both produce slot-built word forms [47].
- Limit: Method-limited. Next: Same solver as B4, extended to slot tables: recover a planted slot-table code of Latin and Italian, then run it once on the Voynich. Period nomenclators (15th-century Italian chancery keys) would give realistic planted cases. Cost: High (shares most of B4's cost). Payoff: High: slot-built word forms are the best structural description we have, though post hoc and shared with slot generators.
- Rows: 47, 81, 114, 115, 116, 135, 163, 164

**B6. Whole-word code read at sight (one Voynich word = one plaintext word)**: Disfavoured

- Instruments applied to the Voynich: Word-identity profile (six statistics) on about 150 texts.
- For: None found.
- Against: 0 of 29 texts consistent, best 3/6; every text misses adjacent repeats S10 (Voynich 0.009 against at most 0.002) and the same-line repeat ratio S12 [122]. Consolidated over about 150 texts: 0 passes at 5/6 [145]. Robust to dialect, generators and line length [137].
- Power: Controls valid. One instrument: the same six statistics carry A1's word-level leg, A2 and this; S11/S12 were once biased by a length filter, and the corrected rerun confirmed the negative [133].
- Caveat: Open readings: an untested genre, a key above the word, or no plaintext [145]. Free-order verse reaches the word-pair level [186], so the word-level case against language is weaker than it looked in November.
- Limit: Effort-limited. Next: Little. The instrument is saturated; a new genre would have to be very unusual. Cost: - Payoff: Low.
- Rows: 48, 122, 128, 133, 137, 138, 145, 147

**B7. Abbreviation, truncation or other many-to-one word code**: Refuted as parametrised

- Instruments applied to the Voynich: Word-identity profile.
- For: Merging creates the adjacent repeats the Voynich has [123].
- Against: Merging kills hapax (truncation to 4 letters: about 0.62 to 0.33, against the Voynich's 0.69); best 2/6 [123]; truncation gives S10 only with hapax 0.09-0.12 [187].
- Power: Fixed recipes. Grid 1 family F6 (first k letters plus the last letter, the medieval contraction pattern) ran in 23 languages, also composed with F1; best 4/20 [46]. Consonant skeleton and first-2-plus-last were tested at sight [123].
- Caveat: Only notae and Tironian sign sets from a period table are untried.
- Limit: Effort-limited. Next: A period sign set (notae, Tironian notes) from a published table on Latin herbal text. Cost: Low to medium. Payoff: Low: the contraction pattern itself already failed.
- Rows: 46, 123, 187

**B8. Spaces placed by the cipher (re-cut or continuous plaintext)**: Refuted as parametrised

- Instruments applied to the Voynich: Word-identity profile, held-out rule search.
- For: Re-cutting reaches hapax and S10 individually [125].
- Against: S9 is never inside (0.15-0.69 against 0.084) [125], [126]; the Vedic follow-up replicates nothing [136]. Long words are not two fused words [100].
- Power: The topic test cannot see a re-cut stream (detection 0.2-0.3) [211], so that route never tested it.
- Caveat: Rules searched were simple.
- Limit: Method-limited. Next: Part of the B4/B5 solver if it treats spaces as cipher symbols. Cost: - Payoff: -
- Rows: 100, 125, 126, 136, 211

**B9. Full per-page or affix-keyed position keys**: Excluded

- Instruments applied to the Voynich: Persistence of page head words; Affix-as-key tests.
- For: Partial renewal of 10-25% of word types per page stays inside the range [260].
- Against: A full per-page letter key would give persistence of page head words at most 0.02, a full word key 0.00; the Voynich has 0.57 [260]. Beginnings and endings do not key a permutation of the core (R 3.36, plain Latin 3.83, shifted Latin 8.36) [94].
- Power: Graded Excluded under the 'direct measurement far outside' clause, for full per-page keys only (0.57 against at most 0.02); one exploratory, unregistered measurement [260]. The per-page glyph-rule test was void because generators show the signature [261].
- Caveat: Partial key renewal is not excluded.
- Limit: Settled. Next: None. Cost: - Payoff: -
- Rows: 94, 172, 260, 261

**B10. Enciphered number tables (astronomical or calendrical data)**: Disfavoured

- Instruments applied to the Voynich: Word-identity profile on number streams; Zodiac label reuse.
- For: Fused degree+minute numbers match hapax (0.72/0.73) [127].
- Against: Separate numbers 0/6, fused 1/6; S9 0.67-0.84 and repeats 3-10x too frequent [127]. Zodiac labels are not whole-word numbers 1-30 (260 distinct forms among 295 labels) [92] and carry no counter [93]. No glyph class behaves like digits [258].
- Power: Counter test power 1.00 [93].
- Caveat: Numbers built from varying parts are not excluded [92]; no systematic search for numeric sequences [258].
- Limit: Effort-limited. Next: Low priority. Cost: - Payoff: Low.
- Rows: 92, 93, 127, 258

**B11. Words or lines written backwards**: Disfavoured

- Instruments applied to the Voynich: Junction direction test.
- For: None.
- Against: Post hoc, forward junction information 0.185 against reversed 0.002, below all 40 natural texts (each at least 0.016) [245].
- Power: Calibration failed (28 of 40 naturals had forward > reverse; 36 needed), so this is a post-hoc reading.
- Caveat: Whole lines right to left not tested.
- Limit: Effort-limited. Next: Low priority. Cost: - Payoff: Low.
- Rows: 245

**B12. Steganography (message in a few features, the rest filler)**: Refuted as parametrised

- Instruments applied to the Voynich: Homophonic solver on word-feature streams S1-S3.
- For: None found.
- Against: Homophonic letter ciphers carried by the gallows+bench, core or prefix-suffix feature streams give no lead with planted controls solved [160], [179].
- Power: S1-S3 valid; S5 and S6 underpowered [160].
- Caveat: Only three feature choices tested; the space of possible carriers is large.
- Limit: Information-limited. Next: Hard to test without a hypothesis about which feature carries the message. Cost: - Payoff: Low.
- Rows: 160, 179

**B13. Within-word letter sorting (anagram) or vowel removal (abjad-style)**: Refuted as parametrised

- Instruments applied to the Voynich: Forward transform grid.
- For: None.
- Against: Both transforms were in the forward grid; both collapse vocabulary, and no cell passes [46].
- Power: Fixed recipes.
- Caveat: -
- Limit: Settled. Next: None. Cost: - Payoff: -
- Rows: 46

**B14. Transposition cipher (letters or words reordered across positions)**: Not tested

- For: -
- Against: A transposition keeps the plaintext's letter frequencies but scrambles letter order, which raises h2 towards the order-free value; the Voynich's h2 is far below plain text, which argues against it, but no test was run. Within words, the order of reversible two-glyph middles is fixed by the word beginning (Check B in [98]), which counts against within-word transposition.
- Power: Explicitly untested in the notes.
- Caveat: Transposition within words is B13.
- Limit: Effort-limited. Next: A one-line check: h2 of transposed Latin against the Voynich. Cost: Very low. Payoff: Low: closes a gap in the tree.
- Rows: 98

### C. The text is a constructed or philosophical language

Words built from a designed system of categories, not from a natural language.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| C1 | Philosophical or constructed language (category marked in the word) | Disfavoured | 2 | Information-limited | low |

**C1. Philosophical or constructed language (category marked in the word)**: Disfavoured

- Instruments applied to the Voynich: Start/end mutual information; Label-group affix test.
- For: Words are built from a small part inventory (about 640 morphs, 1.6 per word) and use only 24% of slot combinations, rule-like [99], [95].
- Against: No end of the word marks a category (start/end MI A 0.93/0.75, B 1.22/1.17) [34]; label groups share no category affix beyond chance, with controls showing a marker on half the words would have been found [36]. The morph inventory is reproduced by trigram gibberish, so it does not discriminate [99].
- Power: Label-marker test powered [36]; the word-start test has no planted control.
- Caveat: Only the Wilkins-style 'category at one end' design was tested; the space of possible constructed languages is large and mostly untestable without a key. Weak evidence, not a strong exclusion.
- Limit: Information-limited. Next: Hard to test without a hypothesis about the design. Cost: - Payoff: Low.
- Rows: 34, 36, 95, 99

### D. The text is meaningless

Produced by a procedure (mechanical, copying, random choice) with no message to recover.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| D1 | Table-and-grille (Rugg) | Refuted as parametrised | 3 | Effort-limited | medium |
| D2 | Self-citation, copy-and-modify (Timm & Schinner) | Disfavoured | 5 | Effort-limited | medium |
| D3 | Other published generators (Gemini's copy-and-mutate, workshop-crib, 519/572-parameter fits) | Refuted as parametrised | 2 | Effort-limited | medium |
| D4 | Some meaningless generating procedure (the family as a whole) | Not found, underpowered | 4 | Effort-limited | high |
| D5 | Glossolalia or fluent improvisation by a writer | Not tested | 0 | Needs outside input | low (outside) |

**D1. Table-and-grille (Rugg)**: Refuted as parametrised

- Instruments applied to the Voynich: Generator shootout; Periodicity study; Pattern census.
- For: An unfitted grille reproduces the neighbour word-length covariance that was briefly the census's first flag [290] and shares the sign of other census rows [291], [292].
- Against: G3 table-and-grille scores 3/12 in the shootout [15]. No Rugg-like cyclic table at 20% up to period 200 (power at least 0.9) [219]. Grilles go the wrong way on adjacent-page similarity [294].
- Power: Few parametrisations; no grille has been fitted to the text.
- Caveat: Rugg's method is a family; a fitted grille with line-start rules has not been built.
- Limit: Effort-limited. Next: Fold into D4 (a generator that passes held out). Cost: - Payoff: -
- Rows: 15, 219, 285, 290, 291, 292

**D2. Self-citation, copy-and-modify (Timm & Schinner)**: Disfavoured

- Instruments applied to the Voynich: Six-statistic profile; Twelve-measure scorecard Q5; Page-start signature; End-to-onset coupling; LLM grouping.
- For: The pretrained LLM sees no language in the Voynich and groups it with Timm's output [303], [305]. The page-local same-position excess replicates on three transcriptions and sits between languages and Timm-page [283]. Copy-and-transform can make the echo [31].
- Against: The published generator (our port, byte-identical for the page chooser at seed 19; the position chooser is unverified against the Java [196]) scores 4/12 (page chooser) and 3/12 (position) at 35k tokens and misses hapax, line-position information and edge concentration [197], also with matched transcription noise [198]. It lacks the end-to-onset coupling entirely (at most 0.032 against at least 0.167) [242]. The page-start copy signature is absent (R2 0.91 against about 1.94 expected) [71].
- Power: Scorecard gate passed. Page-wide copying is not falsified, only non-default position copying [280]; several directional-copy tests were void [70], [281].
- Caveat: Disfavoured in its published form; the copying family stays open.
- Limit: Effort-limited. Next: See D4. Cost: - Payoff: -
- Rows: 31, 70, 71, 105, 173, 196, 197, 198, 242, 280, 281, 283, 303, 305

**D3. Other published generators (Gemini's copy-and-mutate, workshop-crib, 519/572-parameter fits)**: Refuted as parametrised

- Instruments applied to the Voynich: Scorecard Q5; Six-statistic profile.
- For: Gemini's generator reproduces the information-ledger profile (lexicon adds almost nothing beyond glyph context), which natural texts do not [224].
- Against: Top three settings score 6/12, 5/12 and 6/12 held out [195]; the 519-parameter generator 1/6 [129]; the 572-parameter crib generator misses 13 of Gemini's own 28 measures by more than 4 SD [175]. All miss line-position information and edge concentration.
- Power: Valid gate; stopping rule reached for the family as parametrised [195].
- Caveat: Many audits found Gemini's thresholds set after seeing controls [280].
- Limit: Effort-limited. Next: See D4. Cost: - Payoff: -
- Rows: 129, 175, 178, 195, 224, 280

**D4. Some meaningless generating procedure (the family as a whole)**: Not found, underpowered

- Instruments applied to the Voynich: Generator shootout; Scorecard; Census; Human-randomness classes.
- For: The Voynich is dice-like or generator-like on several measures: no avoidance of immediate repeats [289]; lexicon adds 0.03 bits/word beyond glyph context against 1.9-3.4 in natural texts [224]; the LLM transfer is at generator level [303]. Fitted description generators come close: G12 and G13 reach 10/12 held out [109], [110].
- Against: No generator passes held out. The near-passes are lookup tables (G13 stores about 28,600 numbers for 24,371 tokens) or borrow page vocabulary from the Voynich itself (a shuffled-VMS null gets 3/6) [110], [138]. Every generator misses the line-start rows (first-glyph 0.106 and first-word length +0.43, larger than any generator) [293] and line-position information [195], [197]. Affix choices fit no human-randomness class [158].
- Power: Each generator is a single parametrisation. 'No generator passes' is evidence against these generators, not against the family.
- Caveat: This is the mirror image of B5: a slot generator and a slot code are hard to tell apart with any statistic we have [47].
- Limit: Effort-limited. Next: Build one compact generator, under about 2,000 numbers, with explicit line-start and paragraph rules, fitted on half the folios and scored once on the other half against the full scorecard and census. Cost: Medium (about a week, CPU). Payoff: Medium-high: a passing compact generator would make 'meaningless' a sufficient explanation (not a proof); a failure with line rules built in would point at the line structure as the hardest thing to fake.
- Rows: 6, 15, 16, 21, 106, 107, 108, 109, 110, 111, 112, 130, 131, 138, 157, 158, 255, 270, 271, 272, 289, 290, 291, 292, 293, 294

**D5. Glossolalia or fluent improvisation by a writer**: Not tested

- For: Consistent with everything measured so far: weak syntax, page-local vocabulary, strong habits, no meaning anchors.
- Against: Affix choices fit no class of human-randomness behaviour, with mild attraction at lags 1 and 2 [158]; but no improvised text was among the classes.
- Power: No written glossolalia or automatic-writing corpus has been compared.
- Caveat: Probably undecidable from the text alone.
- Limit: Needs outside input. Next: Find a written glossolalia or automatic-writing corpus (outside input) and score it on the scorecard and census. Cost: Needs a corpus; then low. Payoff: Medium: it is the main meaningless alternative to a procedure.
- Rows: 157, 158

### E. Text and pictures are linked

Labels name what they sit next to, page text tracks its picture, the astronomy is real astronomy.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| E1 | Herbal page text or labels name the plant drawn | Not found, underpowered | 3 | Information-limited | medium (outside) |
| E2 | Zodiac and astronomical labels name signs, months, stars or degrees | Disfavoured | 3 | Information-limited | low |
| E3 | The astronomical drawings record a real sky | Excluded | 2 | Settled | none |
| E4 | Pages carry topics (content words cluster by subject, as Montemurro & Zanette argued) | Not found, underpowered | 2 | Information-limited | low |
| E5 | Mixed: labels meaningful and body text filler (or the reverse) | Not tested | 0 | Information-limited | low |

**E1. Herbal page text or labels name the plant drawn**: Not found, underpowered

- Instruments applied to the Voynich: Image-feature plant similarity vs text similarity; Pharma jar labels vs herbal pages; Labels vs adjacent objects.
- For: Plant features capture plant shape under blind rating (DINOv2 p = 0.0006) [66], so the image side works. Labels recur slightly in their own page's text (0.090 against 0.077, p = 0.046), driven by the balneological section [251].
- Against: No test found a link: text vs plant r = 0.099 (p = 0.027, herbal only p = 0.18) [67]; first word vs plant p = 0.22 [68]; pharma labels vs herbal pages 1 hit in 9 (p = 0.41) [203]; labels vs objects r = 0.031, p = 0.12 [57]. Generator labels are more page-local than the Voynich's [252]. GPT's xili label lead does not survive its own null [279].
- Power: The binding constraint. Power at the registered level is 2-3 of 20 [67], [68]; at most about 20 pharma items are usable even with perfect label detection [77]; the gate test showed power does not rise with more detection [82]. The herbal has about 110 far same-plant pairs, too few [68].
- Caveat: 'Ordinary plant naming is not ruled out' [67]. This is absence of power, not evidence against.
- Limit: Information-limited. Next: Only outside input raises the count: a botanist's blind plant identifications (to make same-species pairs across folios) would multiply the usable pairs. For labels against drawings, power does not rise with better detection [82]; for text against plants, too few same-plant pairs exist (about 110 far pairs) [68]. Cost: Needs an expert; small compute. Payoff: High if it works: a confirmed name-plant link would be the first anchor of meaning. Low probability of enough items.
- Rows: 40, 41, 57, 66, 67, 68, 77, 82, 97, 176, 203, 251, 252, 279, 295

**E2. Zodiac and astronomical labels name signs, months, stars or degrees**: Disfavoured

- Instruments applied to the Voynich: Sign-confined words; Variant-spelling name search; Ring-label reading.
- For: The two halves of split signs share near-identical words (p = 0.0028), but it is confounded by physical adjacency [86]. 45% of zodiac word types occur nowhere else [90].
- Against: No sign name written five or more times exists, at power 1.00 (0.93 with every copy respelled) [83]; zodiac-only words are ordinary one-edit variants (79% against 82% random) [90]; ring labels are built from the same stems and suffixes as the text and the f67r rings share no label [63].
- Power: Powered for names written at least 5 times; names written 1-3 times not excluded [78], [83].
- Caveat: -
- Limit: Information-limited. Next: Little left with the text alone. Cost: - Payoff: Low.
- Rows: 63, 78, 83, 86, 88, 90, 92, 93

**E3. The astronomical drawings record a real sky**: Excluded

- Instruments applied to the Voynich: Star spacing against 15,000 real-sky windows; Pleiades geometry.
- For: None.
- Against: f68r stars are more evenly spaced than every one of 15,000 real-sky windows (f68r1 R 1.84 against window maxima 1.66-1.69; f68r2 R 1.69 against 1.40-1.44) [87]; the seven-star cluster does not match the Pleiades geometrically [89].
- Power: Direct comparison with the full real-sky distribution.
- Caveat: A symbolic Pleiades is not ruled out [89].
- Limit: Settled. Next: None. Cost: - Payoff: -
- Rows: 87, 89

**E4. Pages carry topics (content words cluster by subject, as Montemurro & Zanette argued)**: Not found, underpowered

- Instruments applied to the Voynich: Co-locality sign tests; Block-stratified topic tests.
- For: Post hoc, from a test that was void (its negative control passed), rare Currier-B words predict their section like languages (+0.262), but excluding pages within 3 removes the signal in every corpus [104]; the whole-text SemCo value is within the natural range [266].
- Against: Pooled page-level topic test: lift +0.0047 (p 0.41) against a planted Macer 5th percentile of +0.021 [169]; frequent unrelated forms anti-correlate on pages (z -9 A, -7 B), unlike any language, which reads as copying or spelling families rather than topics [103]. The B ending shift holds on herbal pages too, so it is a convention, not content [59].
- Power: Mostly void or underpowered: planted English simples detected only 0.2, Dioscorides 0.9 [169]; v1 tests failed their controls [101], [102], [139], [168]; Gemini's within-hand nulls detect only 20-35 of 40 natural texts [266].
- Caveat: We rejected a direct Montemurro-Zanette replication because both hypotheses predict section clustering.
- Limit: Information-limited. Next: Low. The text is too short at page scale for the topic tests we can build. Cost: - Payoff: Low.
- Rows: 59, 101, 102, 103, 104, 139, 140, 165, 168, 169, 259, 266

**E5. Mixed: labels meaningful and body text filler (or the reverse)**: Not tested

- For: Labels are statistically distinct from running text (15.96 bits/word against 11.28 for paragraphs [225]) and less page-local than generator text [252].
- Against: Labels are built from the same stems and suffixes as the text [63].
- Power: No test designed for this.
- Caveat: -
- Limit: Information-limited. Next: Would need a meaning anchor for the labels first (E1). Cost: - Payoff: -
- Rows: 251, 252

### F. Structure of the manuscript and its text

Not answers to 'what is it', but facts any answer must explain, and properties of the data we test on.

| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |
|---|---|---|---|---|---|
| F1 | Two systems (Currier A and B), tied to scribal hands | Supported | 4 | Settled | none |
| F2 | Lines are real units with strongly marked starts | Supported | 4 | Effort-limited | medium |
| F3 | Word order carries weak, adjacency-specific dependence (no syntax-like classes) | Supported | 4 | Information-limited | low |
| F4 | The glyph-level anomaly comes from how words are built, and is short-range | Supported | 4 | Effort-limited | medium |
| F5 | The transcription is good enough to support these results | Supported | 2 | Effort-limited | medium |
| F6 | Page order, leaves and copying slips (codicology) | Disfavoured | 3 | Needs outside input | low |

**F1. Two systems (Currier A and B), tied to scribal hands**: Supported

- Instruments applied to the Voynich: Unsupervised page types; Davis's hands; Ending shift; Census block rows.
- For: Unsupervised page types agree with Currier on 94.6% of pages, from our own OCR [65]; the split recovers hand 1 against hands 2, 3 and 5 almost perfectly [148]; B's -edy ending shift is a convention present on herbal pages too [59]; census block rows confirm it (z 5.6-5.7) [288]. A dialect label is worth 0.04-0.11 bits/char to a transformer [234].
- Against: No word-for-word rewrite between A and B: only a type-level ending shift across shared stems [55]; context alignment had no verdict [54].
- Power: Replicated across transcriptions and methods.
- Caveat: Whether A and B are two languages, two spelling conventions or two generator settings is open.
- Limit: Settled. Next: Stratify every new test by dialect (already standard). Cost: - Payoff: -
- Rows: 1, 51, 54, 55, 59, 65, 148, 156, 234, 288

**F2. Lines are real units with strongly marked starts**: Supported

- Instruments applied to the Voynich: Line-position information LP; Width-wrapped prose controls; Line-start glyph and ch/sh substitution; Right-edge fit.
- For: Line edges are marked more strongly than in any wrapped prose (LP_P 0.077-0.082 against at most 0.031) [180], and width wrapping explains at most a seventh of it [199]. The first glyph of a line carries 50-56% of the position information; y and t are enriched 3-6x and ch/sh depleted to 0.2x at line starts, in all three hands with enough lines [200], [201]. Lines are fitted to the width more tightly than greedy wrapping allows [218]. Most of the beyond-line gain is layout (67%) [237]. Writing runs top to bottom, left to right [72].
- Against: Line starts and ends are not coupled beyond page vocabulary [120]; whether the line-initial y/d+X is the same word as X is inconclusive [202]; the convention accounts for only about 10% of the line-position gap left by generators [206].
- Power: Controls valid; replicated on own OCR and across hands.
- Caveat: The mechanism (a scribal convention, a code marker, metre) is open. This is the property every generator misses, so it is the sharpest constraint on D.
- Limit: Effort-limited. Next: Use as the main target for D4. Cost: - Payoff: -
- Rows: 5, 11, 12, 17, 19, 24, 72, 119, 120, 141, 180, 181, 182, 199, 200, 201, 202, 204, 206, 214, 215, 216, 217, 218, 236, 237, 286, 293

**F3. Word order carries weak, adjacency-specific dependence (no syntax-like classes)**: Supported

- Instruments applied to the Voynich: Shuffle damage; Adjacency vs locality; Word-class induction; End-to-onset coupling.
- For: Word order matters (shuffle damage D_C +0.406, about 40% of Italian verse) [14], and the dependence is adjacency-specific on 93% of pages [53], [60], with fixed formula pairs in the dense B sections [61]. The previous word mostly predicts the next word's first glyph (62% of the gain) [239].
- Against: It is weak: top-50 word MI 0.085, the weakest of all texts [7]; induced word classes are spelling classes, not syntax (25% of Latin's class MI) [162]; word-pair predictability is 2.3-3.7x below every natural prose text [184], though free-order verse reaches it [186]. End-to-onset coupling is in the natural range (Tagalog 0.261, Voynich B 0.265), so not distinctive [242].
- Power: Mixed: several tests void or inconclusive; the positive adjacency findings replicate.
- Caveat: Consistent with a language with free order or a generator with junction rules; does not discriminate between them [242], [292].
- Limit: Information-limited. Next: Little further value from word-order statistics. Cost: - Payoff: Low.
- Rows: 7, 8, 9, 12, 13, 14, 20, 25, 26, 27, 28, 29, 48, 49, 50, 52, 53, 60, 61, 149, 153, 162, 183, 184, 189, 190, 191, 192, 193, 209, 210, 221, 228, 235, 239, 242, 243, 253, 254, 257, 284

**F4. The glyph-level anomaly comes from how words are built, and is short-range**: Supported

- Instruments applied to the Voynich: Word-network connectivity; Combinatorics and forbidden pairs; Compression ladder and coders; Information ledger.
- For: Strong glyph habits, not forbidden combinations: about 4.4 successors cover 90% of cases against 7.9-13.0 in languages [73]; 99% of word types sit in one one-edit network against 19-51% in languages [96]; within-word context beyond 4 glyphs is worth about 0.01 bits/word [231]. General-purpose and neural compressors put the Voynich at a natural-language amount per word (10.7 bits) with the low entropy being short-range [296], [300]; the lexicon adds 0.03 bits/word beyond glyph context [224].
- Against: About 1 bit/word of predictable structure (about 4,000 bits on the test pages) that a transformer finds is not captured by any named structure, much of it cross-word context in long words [227], [229]; several named-rule attempts were void for method [238].
- Power: Measurements; compressor results lossless and verified.
- Caveat: Compression does not separate language from generator [296].
- Limit: Effort-limited. Next: Internal attribution (attention and feature attribution inside the model) beyond the context ablations already done [27], [228], [229]. The tiered rerun puts about 2,080 bits in long-word cross-word context and about 730 in layout [229], and about 0.18 bits/word of onset information from the previous word's last character is available but lost by linear mixing [240]. Cost: Low to medium (GPU, a few days). Payoff: Medium: names the last unexplained structure; could feed D4 or B5.
- Rows: 9, 10, 18, 22, 23, 24, 32, 35, 73, 74, 91, 95, 96, 99, 113, 143, 146, 150, 151, 159, 170, 171, 207, 222, 224, 225, 226, 227, 229, 230, 231, 232, 233, 238, 240, 241, 247, 256, 296, 297, 298, 299, 300, 301, 302

**F5. The transcription is good enough to support these results**: Supported

- Instruments applied to the Voynich: Own recogniser against ZL and Takahashi; Glyph encoder on disputed letters.
- For: Our recogniser reaches CER 4.8% (human ceiling 1.8%) and reproduces every statistic of the ZL text [3], [38], [65]; a/o, o/y and r/s are distinct glyphs [44]; k and t very probably are [64]. Scorecard measures do not move beyond tolerance under ZL's uncertain spaces [208].
- Against: p/f and ch/sh are undecided [44], [64]; our transcription inherits EVA's glyph classes, so it is not fully independent [38]; spacing is highly uncertain for short forms (43-76% comma-bounded) [207].
- Power: Reading noise floor about 0.26-0.29 bits/word between transcribers [223].
- Caveat: The glyph inventory question (EVA's split vs larger units) runs through A1, A2, B4 and F4.
- Limit: Effort-limited. Next: An ink-learned inventory failed once (connected components broke into specks or merged glyphs [42]; HOG features void [43]) and needs a new segmentation method; p/f and ch/sh still need deciding (k/t is resolved [64]). Cost: Medium (GPU, about a week). Payoff: Medium: tightens every glyph statistic (h2 range T0-T3) and the units any solver uses.
- Rows: 0, 2, 3, 38, 42, 43, 44, 45, 62, 64, 65, 208, 223, 283

**F6. Page order, leaves and copying slips (codicology)**: Disfavoured

- Instruments applied to the Voynich: Binding-order locality; Dittography; Leaf sides.
- For: Similarity is raised out to about 5 leaves [56]; a weak conjugate-bifolio sheet effect (p = 0.0095) [205].
- Against: Facing pages are no more alike than pages 3-5 leaves apart [56]; Gemini's quire order does not replicate [174]; the leaf is not a text unit beyond A/B, section and quire [287]. Dittography rate below about 0.5 per 1,000 words (power 1.0) [154], unusual for a long copied text.
- Power: Mostly powered; misplaced-leaf scan underpowered [58].
- Caveat: The low copying-slip rate is a striking fact: either a careful copy, an original composition, or text produced without reference to an exemplar.
- Limit: Needs outside input. Next: Physical codicology (quire structure, ink, pigments) is outside our data. Cost: - Payoff: -
- Rows: 56, 58, 154, 155, 174, 205, 262, 287

## Where more effort pays (ranked menu; nothing started)

**1. A decipherment solver that can actually recover a verbose, homophonic or slot-table cipher** (Method-limited; leaves B4, B5, B8, B3)

- Cost: High: 1-3 weeks of agent time, GPU for EM or annealing over segmentations. Most of the cost is building and validating the solver, not running it.
- What would move the verdict: A solver that recovers planted Latin and Italian at stage 4 and then finds nothing on the Voynich would close the most-proposed cipher families with power for the first time. One that finds a lead on held-out pages would be the first real decipherment step.
- Track record: Poor so far: the stage-4 solver failed its gate [85] and three genetic slot-cipher searches were void, underpowered or not a test [114]-[116]. That is why the family is still open.
- Why this rank: The only line where more effort can change the top-level answer, and where the best structural description points (slot-built word forms, post hoc [47]). High value, high risk; the planted gate makes failure cheap to detect.

**2. A compact generator with line-start and paragraph rules, fitted on half and scored once on the other half** (Effort-limited; leaves D4, D1, D2, F2)

- Cost: Medium: about a week, CPU only.
- What would move the verdict: Harder than it looks, since most line-start information is in the general first-glyph distribution [206]. If it passes the 12-measure scorecard and census held out under about 2,000 parameters, 'meaningless' becomes a sufficient explanation (not a proof). If it cannot, even with line rules written in, the line structure becomes the strongest evidence for an underlying system.
- Track record: Mixed: many near-misses (G12/G13 at 10/12 [109], [110]) that turned out to be lookup tables or borrowed vocabulary [138]. Generators with a line-start rule added still fall far short: the y/d-prefix rule raised Gemini's LP_P only from 0.042-0.047 to 0.050-0.053 against 0.089, still 6/12 [206], and the census DMark chain with a fitted line-first marginal scores L1 0.041-0.046 against 0.106 [293]. None was fitted to the full line-initial glyph distribution, which is where [206] says most of the line-start information sits.
- Why this rank: Cheap compared with rank 1, with clear targets (line-start glyphs, LP_P, edge concentration, hapax) and a clean pass/fail.

**3. What the transformer knows that no named structure captures (about 1 bit/word)** (Effort-limited; leaves F4)

- Cost: Low to medium: a few GPU days of internal attribution (attention, feature attribution) on held-out pages; only this part is new.
- What would move the verdict: Indirect: names the last unexplained structure, which then becomes a target for rank 1 or rank 2.
- Track record: Mixed: four registered negatives for named rules (Kneser-Ney spelling [232], class smoothing [233], ONSET [240], onset tilt [241]) and two void (XW3, LINE [238]); END's negative stands. Context ablations already localise the gap [27], [228], [229].
- Why this rank: Cheap, and it improves both of the bigger bets.

**4. Glyph inventory and the remaining disputed letters from the ink (p/f, ch/sh, spaces)** (Effort-limited; leaves F5, A1, A2, B4)

- Cost: Medium: about a week of GPU and agent time.
- What would move the verdict: Indirect: fixes the units every statistic and solver uses; narrows h2 from a range (2.15-2.62) to a value.
- Track record: Partly successful: a/o, o/y, r/s and k/t resolved [44], [64]; p/f and ch/sh lost to ink extraction; the connected-component alphabet was void [42].
- Why this rank: It sits under everything else, and rank 1 needs the right units.

**5. The remaining gaps in period mechanisms: a period abbreviation sign set, a slot-table syllabary, transposition** (Effort-limited; leaves B7, A2, B14)

- Cost: Low: a few days each, CPU, mostly existing corpora.
- What would move the verdict: Little: the contraction pattern and syllable codes already failed [46], [47]; these close gaps in the tree rather than move a verdict.
- Track record: Good: the grid tests are cheap and valid.
- Why this rank: Fills obvious holes cheaply, but word-level statistics cannot name a language even when they match [264], so a pass would not be a reading.

**6. Outside input on the pictures: blind plant identifications by a botanist, or a period-herbal crib list** (Needs outside input; leaves E1)

- Cost: Needs Casey to find a person or a source; small compute.
- What would move the verdict: High if enough same-species pairs exist: a name-plant link would be the first anchor of meaning.
- Track record: Our own pipeline cannot reach power: label-vs-drawing power does not rise with better detection [82], and text-vs-plant tests have too few same-plant pairs [67], [68].
- Why this rank: The only route to a meaning anchor, but it depends on people we do not have.

**Low elasticity (saturated):**

- More natural-language statistic comparisons: About 255 texts and 100+ languages done; A1 is settled and the word-level instruments are saturated [145], [264].
- Bigger language models on one-to-one substitution: The 8B model confirmed the 1.7B negative [304]; the hypothesis is excluded.
- Topic and section-clustering tests: The text is too short at page scale; planted detection 0.2-0.9 [169].
- Zodiac and star labels: Powered tests done; what remains (names written 1-3 times) is information-limited [83].
- Word-order statistics: Consistent with both free-order language and junction-rule generators; does not discriminate [242], [292].
- Compression: Does not separate language from generator [296]; the LLM result is the last useful one [305].

## Method lessons

- Of 188 pre-registered tests, 31 were void and 31 inconclusive (33%), against 80 negative, 22 partial and 15 positive. The void-or-inconclusive rate is highest for labels (47%, nearly all inconclusive), generators (41%, all void) and ciphers (37%), the same areas where the open hypotheses sit.
- 68 entries record a later correction, withdrawal or retraction in their outcome. Most corrections weakened a claim.
- Many negatives reuse one instrument: the six-statistic word-identity profile, the 12-measure scorecard, or h2 with density. Counting tests overstates the evidence; this review counts instruments that were actually applied to the Voynich, not tests run.
- 'Negative' in the inventory means the registered effect was not found. It is not the same as excluded: several negatives are refuted only as parametrised (the generator shootout [15]) or rest on optimistic controls (homophonic [179]). The grades here supersede the inventory status where they differ.

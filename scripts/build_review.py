"""Hypothesis review (Casey, 2026-11-29: "a thorough review of every hypothesis tested and the degree of evidence found for or
against each hypothesis, and some understanding of where elasticities may lie in terms of further application of effort").
Review only: no new experiments. Source of rows: reports/tried_inventory.json (index numbers [i] below). Every inventory row is
assigned to at least one leaf or to an explicit non-hypothesis bucket; the script asserts this.
Writes reports/hypothesis_review.json and reports/hypothesis_review.md. python -I."""
import json, pathlib, collections, re
R = pathlib.Path(__file__).resolve().parents[1]
INV = json.load(open(R / "reports/tried_inventory.json"))

GRADES = [
    ("supported", "Supported", "The registered effect was found with valid controls, and replicated (other transcription, other hand or other split)."),
    ("excluded", "Excluded", "A planted or known positive was recovered by the same test and the Voynich fails with a clear margin; or a direct measurement puts it far outside every case of the hypothesis."),
    ("disfavoured", "Disfavoured", "The Voynich fails, but the margin is modest, the controls are optimistic (in-domain), or the verdict rests on a single instrument."),
    ("param", "Refuted as parametrised", "The specific implementations tried fail; the wider family is not covered, so this is not evidence against the idea."),
    ("underpowered", "Not found, underpowered", "Tests ran, but power was below the registered level: absence of a signal says little."),
    ("novalid", "No valid test", "Every attempt was void (design or control failure), so there is no verdict either way."),
    ("untested", "Not tested", "No test has been run."),
]
GL = {k: l for k, l, _ in GRADES}

# limit: what stops more effort from settling it. effort = a powered test is buildable; method = the planted positive is not yet
# recoverable by any tool we have; information = the text or the anchors do not hold enough bits, more compute cannot help;
# outside = needs input we cannot produce (experts, imaging, archives, Casey's choice); settled = no further effort warranted.
LIMITS = {"effort": "Effort-limited", "method": "Method-limited", "information": "Information-limited", "outside": "Needs outside input", "settled": "Settled"}

GROUPS = [
    ("A", "The text is a natural language, written down without a cipher", "Spelling may be unusual, but each glyph or glyph group stands for sounds or letters of a real language."),
    ("B", "The text is a natural language under a cipher or code", "A systematic transformation of a plaintext in some language."),
    ("C", "The text is a constructed or philosophical language", "Words built from a designed system of categories, not from a natural language."),
    ("D", "The text is meaningless", "Produced by a procedure (mechanical, copying, random choice) with no message to recover."),
    ("E", "Text and pictures are linked", "Labels name what they sit next to, page text tracks its picture, the astronomy is real astronomy."),
    ("F", "Structure of the manuscript and its text", "Not answers to 'what is it', but facts any answer must explain, and properties of the data we test on."),
]

L = []
def leaf(**k): L.append(k)

# ------------------------------------------------------------------ A: natural language, no cipher
leaf(id="A1", group="A", name="Plain spelling of a European language (one glyph or glyph group = one letter)", grade="excluded",
     entries=[1, 4, 30, 39, 117, 118, 65, 128, 133, 132, 75, 76, 282],
     lines=["Second-order glyph entropy h2: 2.11-2.15 in EVA, 2.62 under the largest merged inventory T3, against 2.90-3.56 for European texts (lowest Middle English 2.896, Old Spanish 2.96); it does not depend on the letter names, so it covers any one-to-one relabelling",
            "Word-identity profile (six statistics): no text of about 150 reaches 5/6"],
     for_="Word-level statistics are language-like: Zipf slope -1.05 to -1.08, information per word 10.5-11.8 bits (Italian 10.8-12.4) [32], [159].",
     against="Even merging EVA's multi-letter glyphs (T3, 47 symbols) leaves h2 about 0.27 bits below the lowest European text (Middle English 2.896) and about 0.7 below Latin [4], [117]. Reproduced from our own OCR [65] and by GPT [117]. No European text reaches the word-identity profile [128], [133].",
     power="A measurement of the text, not a search, so no planted control is needed. h2 is quoted as a range (T0 2.15 to T3 2.62; own OCR 2.17 to 2.64) because the true units are unknown [118]; every point in that range is below every European text. The margin at T3 (about 0.27 bits) is sensitive to orthography: GPT reports Middle English at 2.621 under its own most aggressive merge, though whether that merge is comparable is unclear [117].",
     caveat="Letter-by-letter writing only. A script whose units are syllables written with several glyphs is A2.",
     limit="settled", next="None needed.", cost="-", payoff="-", elasticity="none")

leaf(id="A1b", group="A", name="Plain spelling of another known language (small-inventory, non-European)", grade="disfavoured",
     entries=[79, 69, 128, 133, 132, 282, 117],
     lines=["h2 in the 100-language Bible survey", "One-edit vocabulary density and hapax share"],
     for_="Under merged glyph inventories (T1-T3) up to eight small-inventory languages are no longer outside on h2 [79]. The steep Zipf slope with many once-only words is not unique: the Voynich ranks 4th of 255, behind Potawatomi, Ojibwa and Sanskrit Wikipedia [282].",
     against="With the EVA split 98 of 100 Bible languages are outside on h2 (lowest Maori 2.49, Vietnamese 2.59, Ashaninka 2.60, against 2.17) [79]. Under merging (T3, about 2.62-2.64) h2 no longer separates these small-inventory languages; they are separated by density (0.24-0.63 against 0.98), except Vietnamese, whose density is 0.99 and which is separated only by hapax (0.17 against 0.70) [79]. Classical Nahuatl is outside on the same grounds as European languages [69].",
     power="Measurements. h2 excludes these languages only under the EVA split; under merging the case rests on density and hapax, which also depend on how glyphs are grouped. Within words, toneless Vietnamese (2.057) is below the Voynich (2.095), and GPT's merge lifts the Voynich to 2.534, above Maori [117].",
     caveat="Depends on the glyph inventory (F5). Covers languages in our corpora only (about 100 Bible languages plus about 150 other texts); see A5 for languages outside them.",
     limit="effort", next="Resolve the glyph inventory (F5), then recheck the small-inventory languages under the resolved units.", cost="Low once F5 is done.", payoff="Low to medium.", elasticity="low")

leaf(id="A2", group="A", name="Syllabic or monosyllabic writing (one word = one or more syllables), tonal languages without tones", grade="disfavoured",
     entries=[80, 124, 152, 161, 33, 151, 47],
     lines=["Syllable-stream statistics (pinyin, Vietnamese, CV languages)", "Word-identity profile on tone-stripped and syllabified texts"],
     for_="Pinyin written per syllable reaches h2 2.27 and density 1.00, the only natural writing that reaches the glyph-level anomaly [80]; CV languages (Maori, Swahili) are the only ones that reach the Voynich's adjacent-repeat rate [152]. Letter-adjacency methods find a vowel-like set (o, a, e, y) with language-like alternation [33].",
     against="Every such text that reaches h2 loses vocabulary: pinyin has 337 syllable types and hapax 0.09 against 4,059 / 0.70 [80]; joining syllables restores vocabulary but loses h2 (2.72). Syllable vocabularies are 1,347-3,727 types against 7,379 [124]. Tone-stripped tonal languages 1/6 at best [161].",
     power="Controls valid on the profile tests (ZL 5/6, VMS rewrapped 6/6, Latin 0/6 in [161]). Same six-statistic instrument as A1 and B6, so this is not independent of them.",
     caveat="Syllable codes were also run in all 23 grid languages, mostly polysyllabic European ones: S1 maps each syllable to a random 1-2-symbol code, S2 codes onset, nucleus and coda separately; best S2 7/20, S1 5/20, 0 passes [47]. Voynich words as plaintext syllables [124] and cores as syllables [151] fail too. The remaining gap is a syllabary whose glyph groups are built from a slot table.",
     limit="effort", next="Only the slot-table syllabary remains, and it is the B5 slot-code question in another form.", cost="Low.", payoff="Low on its own.", elasticity="low")

leaf(id="A3", group="A", name="Natural language with heavy, inconsistent ('by-ear') spelling and fillers", grade="disfavoured",
     entries=[263, 264, 265, 267, 268, 269, 274, 275, 276, 273],
     lines=["Eight-statistic port-language ranking with a misspelling transform, power-calibrated in v3"],
     for_="A heavily misspelled, filler-padded natural language reaches 6/8 held out regardless of language, and 29 of 240 rows match if the Zipf slope is dropped [264], [276]. Real word order is needed for that: shuffled twins score lower [265].",
     against="Zero matches of 240 against re-wrapped single-dialect Currier B, with power 0.81 [276]. In the earlier versions independent per-token misspelling flattened the Zipf slope and missed the local repetition [267], [269], but v3's check 2 found no single statistic is the obstacle at low misspelling rates [276]; persistence does not help [269].",
     power="v3 passed its power gate (0.812 overall), but own-half recovery is only 0.75-0.79 at misspelling rates 0.05-0.2, below the 0.8 gate, and that is where the nearest fits sit. The exclusion holds at about 2.5 sigma with about 1 sigma of margin, and the 'firm slope obstacle' framing was withdrawn: a modest negative. v3 already uses a single-dialect reference, so the A/B-mixing inflation of S11u [273] does not weaken it.",
     caveat="These statistics cannot identify the language even when a text matches [264]. So a positive result here would not be a reading.",
     limit="information", next="None worth doing: even a match could not name the language.", cost="-", payoff="Small: would only sharpen a modest negative.", elasticity="low")

leaf(id="A4", group="A", name="Verse or other line-structured text (lines are verse lines)", grade="disfavoured",
     entries=[121, 186, 187, 188, 191, 194, 212, 213, 215, 142, 244, 10, 293],
     lines=["Line-position information (LP_P, LP_S, EDGE)", "Word-pair predictability XW", "Rhyme and metre checks"],
     for_="The best natural analogue we have. Verse with real line breaks reproduces the line-structure picture (Dalimil, Occitan) [121]; free-order Latin verse reaches the Voynich's low word-pair predictability at all sizes, which removed a count against language [186], [187]; the line-end character budget is verse-like [244]; line-start information is in the verse range [212].",
     against="The Voynich is not rhymed (ZL +0.14 points against +20 to +36 for rhymed verse) [142] and not metrical (trimming edge words removes 91% of its line-position information against -30% to +10% for hexameter) [188], [194]. On the line-edge split (START, END) line starts are marked more strongly than any verse (0.139 against at most 0.087) and line ends more weakly than any (0.023 against at least 0.091) [215]. Non-European texts were run on the same split (six Sanskrit texts, Tang verse, Cantonese, recipes and receipts): only Caraka matches START (0.137), and only through one repeated label word (0.016 without it) [215]. Hexameter matches the word-pair level but by a different mechanism [191].",
     power="Positive controls are the verse texts themselves; tests had valid controls. About a dozen European verse texts plus the non-European set on the edge split. On census row L1 (start glyph) the Voynich's 0.106 is inside the verse range 0.024-0.123 [293], so the 'stronger than any text' claim holds for START, not every start measure.",
     caveat="'Verse-like' was the description adopted for the transformer results [10]. It describes the line structure, not the content.",
     limit="effort", next="Only gaps remain (for example Persian verse) on the line-edge split [215].", cost="Low.", payoff="Low: the main non-European traditions are done.", elasticity="low")

leaf(id="A5", group="A", name="A language outside our corpora (e.g. Kipchak/Cuman, Georgian, Circassian, Ossetian, an extinct language)", grade="untested",
     entries=[262, 69],
     lines=[],
     for_="The port scenario fits the dates, and these languages are untested [262].",
     against="Every language tested written letter by letter is outside on glyph statistics: European languages are excluded (A1), and the 100+ others, Nahuatl included, are disfavoured on h2, density or hapax (A1b) [69]. An untested language would have to differ from all of them on those statistics, so it helps mainly together with an unusual writing system (A2) or a cipher (B).",
     power="-",
     caveat="Corpora for most of these are small or modern.",
     limit="information", next="Low value on its own. Add the languages to A2 or B tests if those reopen.", cost="Low to medium (finding corpora).", payoff="Low.", elasticity="low")

leaf(id="A6", group="A", name="Glyphs behave like the sounds of a language (vowels, consonants, tones)", grade="underpowered",
     entries=[33, 246, 248, 249, 250],
     lines=["Vowel/consonant split by adjacency", "Phonotactic survey and glyph-to-sound-class search"],
     for_="With EVA units merged, two methods agree on o, a, e, ee, eee, y and qo as vowel-like, with alternation in the language range [33].",
     against="The glyph-to-sound-class search gives degenerate, unstable class assignments, and the predicted o, a, e, y vowel set failed [249].",
     power="None of the registered tests had power: only 3 of 12 phonotactic features survive spelling, and both generators are also inside the natural range [246]; the tone test's calibration failed [250]; the sound-class search failed gate R [249].",
     caveat="Compatible with a CV-alternating script, not proof of one [33].",
     limit="information", next="Low: spelling hides most phonotactics, so this cannot discriminate.", cost="-", payoff="Low.", elasticity="low")

# ------------------------------------------------------------------ B: cipher of a natural language
leaf(id="B1", group="B", name="One-to-one letter substitution of a language in or near the 51 Latin-script Bible languages", grade="excluded",
     entries=[4, 303, 304, 305, 277, 278],
     lines=["h2 and density are invariant under relabelling (A1)", "Pretrained LLM under a learned mapping, 1.7B and 8B models"],
     for_="None.",
     against="The LLM test recovered 100% of letters for planted Latin, Finnish and Dante (Latin and Finnish also with their own language's table removed, via French and Estonian) and gave them gains of 0.96-2.00 bits/char; the Voynich gained 0.118 (1.7B) and 0.070 (8B), at the level of the two meaningless generators (Timm 0.059-0.106, dice 0.081-0.155), below the bar of 0.26-0.32 [303], [304]. As a compressor the model helps all three languages and hurts the Voynich and both generators [305].",
     power="Planted positives recovered at 100%, including the Latin and Finnish runs with their own language removed. Two independent instruments (glyph statistics, LLM); the 8B run scored the 1.7B-learned mappings, so it is a second reading of one search, not a second search. Two earlier transfer tests with Pythia-410M were void (control gates failed) and are not used [277], [278].",
     caveat="Both segmentations tried (EVA characters and glyph units). Other languages are B1b.",
     limit="settled", next="None.", cost="-", payoff="-", elasticity="none")

leaf(id="B1b", group="B", name="One-to-one letter substitution of any other language", grade="disfavoured",
     entries=[4, 79],
     lines=["h2 and density are invariant under relabelling (A1, A1b)"],
     for_="Under merged glyph inventories a few small-inventory languages come within range on h2 [79].",
     against="The same glyph statistics as A1 and A1b: a substitution keeps h2, density and hapax, so every language outside the Voynich's range stays outside under any key.",
     power="No planted control. This rests on the glyph-inventory-dependent statistics alone; the earlier ledger graded it 'depends on segmentation'.",
     caveat="Languages without a Latin-script corpus were not in the LLM search.",
     limit="effort", next="Covered by F5 (glyph inventory) and A1b.", cost="-", payoff="Low.", elasticity="low")

leaf(id="B2", group="B", name="Key-varying ciphers (Vigenère, rotor, periodic keys)", grade="excluded",
     entries=[84, 219, 220, 291],
     lines=["Entropy direction", "Periodicity study with power"],
     for_="A within-line period-2 letter excess exists, but Gemini's generator also produces it and it comes from a/r matches between neighbouring words [220].",
     against="Key-varying ciphers raise h2 (Vigenère 4.21, rotor 4.54) where the Voynich is far below plain text [84]. No Vigenère letter key at periods 3-40 (also slipping and line-restart Vigenère), no cyclic word codebook at periods 2-35 (and 2-22 with slips), and no Rugg-like cyclic table at 20% up to P = 200 for Currier B and the whole text (P at most 50 for A and single hands), each at power at least 0.9 [219]. The word-level negatives stand; only positive word-period claims would have been void, because Italian prose produced false periods.",
     power="Registered power at least 0.9.", caveat="Void for low power: partial Vigenère and partial codebook at Currier A size, some slipping and line-restart codebook periods, and low-rate tables [219]. The entropy-direction result [84] is post hoc on one Latin text.", limit="settled", next="None.", cost="-", payoff="-", elasticity="none")

leaf(id="B3", group="B", name="Homophonic cipher (several glyphs or words per plaintext letter)", grade="disfavoured",
     entries=[160, 172, 177, 179, 185],
     lines=["Homophonic solver on word-feature streams with per-language planted controls"],
     for_="None found.",
     against="With planted controls solved in every language under best-of-3, the Voynich has 0 of 33 leads (z -1.4 to +2.8, objectives -5.9 to -7.9 against solved -2.5 to -3.5): excluded for 11 languages [179]. Line-position homophonic keys give no lead [172]. Random word-homophone keys are refuted as parametrised [185].",
     power="Planted solves in all 11 languages, but six of them on optimistic in-domain controls [179]. Two streams (S5, S6) were underpowered under the registered rule [160]. The whole-word homophonic stream is information-limited: the found key beats the true key (W400 -5.56 against -6.23) [177].",
     caveat="Only frequency-balanced homophones; letter-level homophones mixed with nulls and verbose groups belong to B4.",
     limit="information", next="Fold into the B4 solver rather than a separate line.", cost="-", payoff="Low on its own.", elasticity="low")

leaf(id="B4", group="B", name="Verbose cipher with nulls and homophones (each plaintext letter becomes a group of glyphs)", grade="param",
     entries=[46, 85, 134, 144, 98],
     lines=["Forward transform grid (26 encodings x 23 languages)"],
     for_="Verbose encoding alone reaches the Voynich's h2 [46]; the classic explanation for low glyph entropy with language-like word statistics.",
     against="No cell of the forward grid passes (0 of 598, best 9/20): verbose encoding reaches h2 but gives long, irregular words and low density [46]. Variant spelling plus nulls reaches S10 only by the wrong mechanism (94-98% filler-filler repeats) [144]. 'Middle = one plaintext letter, affixes = nulls' fails [98].",
     power="The decipherment solver passed stages 1-3 on planted Latin (L 0.53-0.58 against gibberish at most 0.05) but failed stage 4, verbose + homophones + nulls + noise (L 0.29 against the 0.40 gate); per the registration the Voynich was never run [85]. So no tool we have can recover a planted cipher of the kind most often proposed for the manuscript.",
     caveat="The forward grid tested fixed recipes, not the space of verbose ciphers.",
     limit="method", next="Build a segmentation-aware solver (a hidden semi-Markov model or EM over glyph groups, with nulls and homophones) that passes stage 4 on planted Latin and Italian, then run it once on held-out Voynich pages.", cost="High (1-3 weeks of agent time, GPU).", payoff="High: the only route that could turn into a reading; a powered negative would close the most-proposed cipher family.", elasticity="high")

leaf(id="B5", group="B", name="Nomenclator, codebook or slot-table code (words built from tables of syllables or codes)", grade="underpowered",
     entries=[47, 81, 114, 115, 116, 135, 163, 164],
     lines=["Transform grid part 2 (nomenclators, syllable codes)", "Genetic slot-cipher searches v1-v3", "Top-100 word alignment"],
     for_="Post hoc, the only grid cells that met h2, h2/h1, density and hapax together were systematic nomenclators, all built on one slot-table seed; shuffling their words changes nothing, which suggests the glyph-level anomaly is a property of slot-built word forms rather than of the language underneath [47], [81]. The NOTES call this an overstatement: across 50 seeds the quartet is met only 2-4% of the time, the N3 hits did not replicate, hapax at M = all is simply the plaintext's, and the result mostly restates the earlier slot-grammar findings, which slot generators also satisfy [47].",
     against="No grid cell passes (0 of 621, 0 of 1,636) [47], [81]. Top-100 word alignment to Latin: the Voynich beats shuffles and German but not Italian, gain +0.12 against +0.18 for an in-domain herbal [164].",
     power="Weak. The genetic slot-cipher search was underpowered and partly an artefact in v2 (6 of 51 runs never left the penalty plateau; the decode rule excluded whole-word encoding) [115] and void in v3 (feasibility gate failed; the language comparison was never run) [116]; v1 was not a test of a word-level slot cipher at all [114]. The top-100 alignment has low power out of domain [164].",
     caveat="The census and scorecard cannot distinguish a slot code of a language from a slot generator with no message: both produce slot-built word forms [47].",
     limit="method", next="Same solver as B4, extended to slot tables: recover a planted slot-table code of Latin and Italian, then run it once on the Voynich. Period nomenclators (15th-century Italian chancery keys) would give realistic planted cases.", cost="High (shares most of B4's cost).", payoff="High: slot-built word forms are the best structural description we have, though post hoc and shared with slot generators.", elasticity="high")

leaf(id="B6", group="B", name="Whole-word code read at sight (one Voynich word = one plaintext word)", grade="disfavoured",
     entries=[122, 145, 128, 133, 137, 138, 48, 147],
     lines=["Word-identity profile (six statistics) on about 150 texts"],
     for_="None found.",
     against="0 of 29 texts consistent, best 3/6; every text misses adjacent repeats S10 (Voynich 0.009 against at most 0.002) and the same-line repeat ratio S12 [122]. Consolidated over about 150 texts: 0 passes at 5/6 [145]. Robust to dialect, generators and line length [137].",
     power="Controls valid. One instrument: the same six statistics carry A1's word-level leg, A2 and this; S11/S12 were once biased by a length filter, and the corrected rerun confirmed the negative [133].",
     caveat="Open readings: an untested genre, a key above the word, or no plaintext [145]. Free-order verse reaches the word-pair level [186], so the word-level case against language is weaker than it looked in November.",
     limit="effort", next="Little. The instrument is saturated; a new genre would have to be very unusual.", cost="-", payoff="Low.", elasticity="low")

leaf(id="B7", group="B", name="Abbreviation, truncation or other many-to-one word code", grade="param",
     entries=[123, 187, 46],
     lines=["Word-identity profile"],
     for_="Merging creates the adjacent repeats the Voynich has [123].",
     against="Merging kills hapax (truncation to 4 letters: about 0.62 to 0.33, against the Voynich's 0.69); best 2/6 [123]; truncation gives S10 only with hapax 0.09-0.12 [187].",
     power="Fixed recipes. Grid 1 family F6 (first k letters plus the last letter, the medieval contraction pattern) ran in 23 languages, also composed with F1; best 4/20 [46]. Consonant skeleton and first-2-plus-last were tested at sight [123].", caveat="Only notae and Tironian sign sets from a period table are untried.",
     limit="effort", next="A period sign set (notae, Tironian notes) from a published table on Latin herbal text.", cost="Low to medium.", payoff="Low: the contraction pattern itself already failed.", elasticity="low")

leaf(id="B8", group="B", name="Spaces placed by the cipher (re-cut or continuous plaintext)", grade="param",
     entries=[125, 126, 136, 211, 100],
     lines=["Word-identity profile, held-out rule search"],
     for_="Re-cutting reaches hapax and S10 individually [125].",
     against="S9 is never inside (0.15-0.69 against 0.084) [125], [126]; the Vedic follow-up replicates nothing [136]. Long words are not two fused words [100].",
     power="The topic test cannot see a re-cut stream (detection 0.2-0.3) [211], so that route never tested it.", caveat="Rules searched were simple.",
     limit="method", next="Part of the B4/B5 solver if it treats spaces as cipher symbols.", cost="-", payoff="-", elasticity="low")

leaf(id="B9", group="B", name="Full per-page or affix-keyed position keys", grade="excluded",
     entries=[260, 261, 94, 172],
     lines=["Persistence of page head words", "Affix-as-key tests"],
     for_="Partial renewal of 10-25% of word types per page stays inside the range [260].",
     against="A full per-page letter key would give persistence of page head words at most 0.02, a full word key 0.00; the Voynich has 0.57 [260]. Beginnings and endings do not key a permutation of the core (R 3.36, plain Latin 3.83, shifted Latin 8.36) [94].",
     power="Graded Excluded under the 'direct measurement far outside' clause, for full per-page keys only (0.57 against at most 0.02); one exploratory, unregistered measurement [260]. The per-page glyph-rule test was void because generators show the signature [261].",
     caveat="Partial key renewal is not excluded.", limit="settled", next="None.", cost="-", payoff="-", elasticity="none")

leaf(id="B10", group="B", name="Enciphered number tables (astronomical or calendrical data)", grade="disfavoured",
     entries=[127, 92, 93, 258],
     lines=["Word-identity profile on number streams", "Zodiac label reuse"],
     for_="Fused degree+minute numbers match hapax (0.72/0.73) [127].",
     against="Separate numbers 0/6, fused 1/6; S9 0.67-0.84 and repeats 3-10x too frequent [127]. Zodiac labels are not whole-word numbers 1-30 (260 distinct forms among 295 labels) [92] and carry no counter [93]. No glyph class behaves like digits [258].",
     power="Counter test power 1.00 [93].", caveat="Numbers built from varying parts are not excluded [92]; no systematic search for numeric sequences [258].",
     limit="effort", next="Low priority.", cost="-", payoff="Low.", elasticity="low")

leaf(id="B11", group="B", name="Words or lines written backwards", grade="disfavoured",
     entries=[245],
     lines=["Junction direction test"],
     for_="None.",
     against="Post hoc, forward junction information 0.185 against reversed 0.002, below all 40 natural texts (each at least 0.016) [245].",
     power="Calibration failed (28 of 40 naturals had forward > reverse; 36 needed), so this is a post-hoc reading.", caveat="Whole lines right to left not tested.",
     limit="effort", next="Low priority.", cost="-", payoff="Low.", elasticity="low")

leaf(id="B12", group="B", name="Steganography (message in a few features, the rest filler)", grade="param",
     entries=[160, 179],
     lines=["Homophonic solver on word-feature streams S1-S3"],
     for_="None found.",
     against="Homophonic letter ciphers carried by the gallows+bench, core or prefix-suffix feature streams give no lead with planted controls solved [160], [179].",
     power="S1-S3 valid; S5 and S6 underpowered [160].",
     caveat="Only three feature choices tested; the space of possible carriers is large.",
     limit="information", next="Hard to test without a hypothesis about which feature carries the message.", cost="-", payoff="Low.", elasticity="low")

leaf(id="B13", group="B", name="Within-word letter sorting (anagram) or vowel removal (abjad-style)", grade="param",
     entries=[46],
     lines=["Forward transform grid"],
     for_="None.",
     against="Both transforms were in the forward grid; both collapse vocabulary, and no cell passes [46].",
     power="Fixed recipes.", caveat="-",
     limit="settled", next="None.", cost="-", payoff="-", elasticity="none")

leaf(id="B14", group="B", name="Transposition cipher (letters or words reordered across positions)", grade="untested",
     entries=[98],
     lines=[],
     for_="-",
     against="A transposition keeps the plaintext's letter frequencies but scrambles letter order, which raises h2 towards the order-free value; the Voynich's h2 is far below plain text, which argues against it, but no test was run. Within words, the order of reversible two-glyph middles is fixed by the word beginning (Check B in [98]), which counts against within-word transposition.",
     power="Explicitly untested in the notes.", caveat="Transposition within words is B13.",
     limit="effort", next="A one-line check: h2 of transposed Latin against the Voynich.", cost="Very low.", payoff="Low: closes a gap in the tree.", elasticity="low")

# ------------------------------------------------------------------ C: constructed language
leaf(id="C1", group="C", name="Philosophical or constructed language (category marked in the word)", grade="disfavoured",
     entries=[34, 36, 99, 95],
     lines=["Start/end mutual information", "Label-group affix test"],
     for_="Words are built from a small part inventory (about 640 morphs, 1.6 per word) and use only 24% of slot combinations, rule-like [99], [95].",
     against="No end of the word marks a category (start/end MI A 0.93/0.75, B 1.22/1.17) [34]; label groups share no category affix beyond chance, with controls showing a marker on half the words would have been found [36]. The morph inventory is reproduced by trigram gibberish, so it does not discriminate [99].",
     power="Label-marker test powered [36]; the word-start test has no planted control.",
     caveat="Only the Wilkins-style 'category at one end' design was tested; the space of possible constructed languages is large and mostly untestable without a key. Weak evidence, not a strong exclusion.",
     limit="information", next="Hard to test without a hypothesis about the design.", cost="-", payoff="Low.", elasticity="low")

# ------------------------------------------------------------------ D: meaningless
leaf(id="D1", group="D", name="Table-and-grille (Rugg)", grade="param",
     entries=[15, 219, 290, 291, 292, 285],
     lines=["Generator shootout", "Periodicity study", "Pattern census"],
     for_="An unfitted grille reproduces the neighbour word-length covariance that was briefly the census's first flag [290] and shares the sign of other census rows [291], [292].",
     against="G3 table-and-grille scores 3/12 in the shootout [15]. No Rugg-like cyclic table at 20% up to period 200 (power at least 0.9) [219]. Grilles go the wrong way on adjacent-page similarity [294].",
     power="Few parametrisations; no grille has been fitted to the text.",
     caveat="Rugg's method is a family; a fitted grille with line-start rules has not been built.",
     limit="effort", next="Fold into D4 (a generator that passes held out).", cost="-", payoff="-", elasticity="medium")

leaf(id="D2", group="D", name="Self-citation, copy-and-modify (Timm & Schinner)", grade="disfavoured",
     entries=[173, 196, 197, 198, 280, 71, 283, 242, 105, 31, 70, 281, 303, 305],
     lines=["Six-statistic profile", "Twelve-measure scorecard Q5", "Page-start signature", "End-to-onset coupling", "LLM grouping"],
     for_="The pretrained LLM sees no language in the Voynich and groups it with Timm's output [303], [305]. The page-local same-position excess replicates on three transcriptions and sits between languages and Timm-page [283]. Copy-and-transform can make the echo [31].",
     against="The published generator (our port, byte-identical for the page chooser at seed 19; the position chooser is unverified against the Java [196]) scores 4/12 (page chooser) and 3/12 (position) at 35k tokens and misses hapax, line-position information and edge concentration [197], also with matched transcription noise [198]. It lacks the end-to-onset coupling entirely (at most 0.032 against at least 0.167) [242]. The page-start copy signature is absent (R2 0.91 against about 1.94 expected) [71].",
     power="Scorecard gate passed. Page-wide copying is not falsified, only non-default position copying [280]; several directional-copy tests were void [70], [281].",
     caveat="Disfavoured in its published form; the copying family stays open.",
     limit="effort", next="See D4.", cost="-", payoff="-", elasticity="medium")

leaf(id="D3", group="D", name="Other published generators (Gemini's copy-and-mutate, workshop-crib, 519/572-parameter fits)", grade="param",
     entries=[195, 129, 175, 178, 280, 224],
     lines=["Scorecard Q5", "Six-statistic profile"],
     for_="Gemini's generator reproduces the information-ledger profile (lexicon adds almost nothing beyond glyph context), which natural texts do not [224].",
     against="Top three settings score 6/12, 5/12 and 6/12 held out [195]; the 519-parameter generator 1/6 [129]; the 572-parameter crib generator misses 13 of Gemini's own 28 measures by more than 4 SD [175]. All miss line-position information and edge concentration.",
     power="Valid gate; stopping rule reached for the family as parametrised [195].", caveat="Many audits found Gemini's thresholds set after seeing controls [280].",
     limit="effort", next="See D4.", cost="-", payoff="-", elasticity="medium")

leaf(id="D4", group="D", name="Some meaningless generating procedure (the family as a whole)", grade="underpowered",
     entries=[15, 16, 21, 108, 109, 110, 111, 112, 130, 131, 138, 157, 158, 255, 270, 271, 272, 290, 291, 292, 293, 294, 289, 106, 107, 6],
     lines=["Generator shootout", "Scorecard", "Census", "Human-randomness classes"],
     for_="The Voynich is dice-like or generator-like on several measures: no avoidance of immediate repeats [289]; lexicon adds 0.03 bits/word beyond glyph context against 1.9-3.4 in natural texts [224]; the LLM transfer is at generator level [303]. Fitted description generators come close: G12 and G13 reach 10/12 held out [109], [110].",
     against="No generator passes held out. The near-passes are lookup tables (G13 stores about 28,600 numbers for 24,371 tokens) or borrow page vocabulary from the Voynich itself (a shuffled-VMS null gets 3/6) [110], [138]. Every generator misses the line-start rows (first-glyph 0.106 and first-word length +0.43, larger than any generator) [293] and line-position information [195], [197]. Affix choices fit no human-randomness class [158].",
     power="Each generator is a single parametrisation. 'No generator passes' is evidence against these generators, not against the family.",
     caveat="This is the mirror image of B5: a slot generator and a slot code are hard to tell apart with any statistic we have [47].",
     limit="effort", next="Build one compact generator, under about 2,000 numbers, with explicit line-start and paragraph rules, fitted on half the folios and scored once on the other half against the full scorecard and census.", cost="Medium (about a week, CPU).", payoff="Medium-high: a passing compact generator would make 'meaningless' a sufficient explanation (not a proof); a failure with line rules built in would point at the line structure as the hardest thing to fake.", elasticity="high")

leaf(id="D5", group="D", name="Glossolalia or fluent improvisation by a writer", grade="untested",
     entries=[157, 158],
     lines=[],
     for_="Consistent with everything measured so far: weak syntax, page-local vocabulary, strong habits, no meaning anchors.",
     against="Affix choices fit no class of human-randomness behaviour, with mild attraction at lags 1 and 2 [158]; but no improvised text was among the classes.",
     power="No written glossolalia or automatic-writing corpus has been compared.",
     caveat="Probably undecidable from the text alone.",
     limit="outside", next="Find a written glossolalia or automatic-writing corpus (outside input) and score it on the scorecard and census.", cost="Needs a corpus; then low.", payoff="Medium: it is the main meaningless alternative to a procedure.", elasticity="low (outside)")

# ------------------------------------------------------------------ E: text and pictures linked
leaf(id="E1", group="E", name="Herbal page text or labels name the plant drawn", grade="underpowered",
     entries=[40, 41, 66, 67, 68, 97, 77, 176, 203, 57, 82, 251, 252, 279, 295],
     lines=["Image-feature plant similarity vs text similarity", "Pharma jar labels vs herbal pages", "Labels vs adjacent objects"],
     for_="Plant features capture plant shape under blind rating (DINOv2 p = 0.0006) [66], so the image side works. Labels recur slightly in their own page's text (0.090 against 0.077, p = 0.046), driven by the balneological section [251].",
     against="No test found a link: text vs plant r = 0.099 (p = 0.027, herbal only p = 0.18) [67]; first word vs plant p = 0.22 [68]; pharma labels vs herbal pages 1 hit in 9 (p = 0.41) [203]; labels vs objects r = 0.031, p = 0.12 [57]. Generator labels are more page-local than the Voynich's [252]. GPT's xili label lead does not survive its own null [279].",
     power="The binding constraint. Power at the registered level is 2-3 of 20 [67], [68]; at most about 20 pharma items are usable even with perfect label detection [77]; the gate test showed power does not rise with more detection [82]. The herbal has about 110 far same-plant pairs, too few [68].",
     caveat="'Ordinary plant naming is not ruled out' [67]. This is absence of power, not evidence against.",
     limit="information", next="Only outside input raises the count: a botanist's blind plant identifications (to make same-species pairs across folios) would multiply the usable pairs. For labels against drawings, power does not rise with better detection [82]; for text against plants, too few same-plant pairs exist (about 110 far pairs) [68].", cost="Needs an expert; small compute.", payoff="High if it works: a confirmed name-plant link would be the first anchor of meaning. Low probability of enough items.", elasticity="medium (outside)")

leaf(id="E2", group="E", name="Zodiac and astronomical labels name signs, months, stars or degrees", grade="disfavoured",
     entries=[63, 78, 83, 86, 90, 92, 93, 88],
     lines=["Sign-confined words", "Variant-spelling name search", "Ring-label reading"],
     for_="The two halves of split signs share near-identical words (p = 0.0028), but it is confounded by physical adjacency [86]. 45% of zodiac word types occur nowhere else [90].",
     against="No sign name written five or more times exists, at power 1.00 (0.93 with every copy respelled) [83]; zodiac-only words are ordinary one-edit variants (79% against 82% random) [90]; ring labels are built from the same stems and suffixes as the text and the f67r rings share no label [63].",
     power="Powered for names written at least 5 times; names written 1-3 times not excluded [78], [83].", caveat="-",
     limit="information", next="Little left with the text alone.", cost="-", payoff="Low.", elasticity="low")

leaf(id="E3", group="E", name="The astronomical drawings record a real sky", grade="excluded",
     entries=[87, 89],
     lines=["Star spacing against 15,000 real-sky windows", "Pleiades geometry"],
     for_="None.",
     against="f68r stars are more evenly spaced than every one of 15,000 real-sky windows (f68r1 R 1.84 against window maxima 1.66-1.69; f68r2 R 1.69 against 1.40-1.44) [87]; the seven-star cluster does not match the Pleiades geometrically [89].",
     power="Direct comparison with the full real-sky distribution.", caveat="A symbolic Pleiades is not ruled out [89].",
     limit="settled", next="None.", cost="-", payoff="-", elasticity="none")

leaf(id="E4", group="E", name="Pages carry topics (content words cluster by subject, as Montemurro & Zanette argued)", grade="underpowered",
     entries=[101, 102, 103, 104, 139, 140, 165, 168, 169, 266, 59, 259],
     lines=["Co-locality sign tests", "Block-stratified topic tests"],
     for_="Post hoc, from a test that was void (its negative control passed), rare Currier-B words predict their section like languages (+0.262), but excluding pages within 3 removes the signal in every corpus [104]; the whole-text SemCo value is within the natural range [266].",
     against="Pooled page-level topic test: lift +0.0047 (p 0.41) against a planted Macer 5th percentile of +0.021 [169]; frequent unrelated forms anti-correlate on pages (z -9 A, -7 B), unlike any language, which reads as copying or spelling families rather than topics [103]. The B ending shift holds on herbal pages too, so it is a convention, not content [59].",
     power="Mostly void or underpowered: planted English simples detected only 0.2, Dioscorides 0.9 [169]; v1 tests failed their controls [101], [102], [139], [168]; Gemini's within-hand nulls detect only 20-35 of 40 natural texts [266].",
     caveat="We rejected a direct Montemurro-Zanette replication because both hypotheses predict section clustering.",
     limit="information", next="Low. The text is too short at page scale for the topic tests we can build.", cost="-", payoff="Low.", elasticity="low")

leaf(id="E5", group="E", name="Mixed: labels meaningful and body text filler (or the reverse)", grade="untested",
     entries=[251, 252],
     lines=[],
     for_="Labels are statistically distinct from running text (15.96 bits/word against 11.28 for paragraphs [225]) and less page-local than generator text [252].",
     against="Labels are built from the same stems and suffixes as the text [63].",
     power="No test designed for this.",
     caveat="-",
     limit="information", next="Would need a meaning anchor for the labels first (E1).", cost="-", payoff="-", elasticity="low")

# ------------------------------------------------------------------ F: structure (facts and data)
leaf(id="F1", group="F", name="Two systems (Currier A and B), tied to scribal hands", grade="supported",
     entries=[1, 51, 54, 55, 59, 65, 148, 156, 288, 234, 54],
     lines=["Unsupervised page types", "Davis's hands", "Ending shift", "Census block rows"],
     for_="Unsupervised page types agree with Currier on 94.6% of pages, from our own OCR [65]; the split recovers hand 1 against hands 2, 3 and 5 almost perfectly [148]; B's -edy ending shift is a convention present on herbal pages too [59]; census block rows confirm it (z 5.6-5.7) [288]. A dialect label is worth 0.04-0.11 bits/char to a transformer [234].",
     against="No word-for-word rewrite between A and B: only a type-level ending shift across shared stems [55]; context alignment had no verdict [54].",
     power="Replicated across transcriptions and methods.", caveat="Whether A and B are two languages, two spelling conventions or two generator settings is open.",
     limit="settled", next="Stratify every new test by dialect (already standard).", cost="-", payoff="-", elasticity="none")

leaf(id="F2", group="F", name="Lines are real units with strongly marked starts", grade="supported",
     entries=[5, 11, 19, 72, 119, 120, 141, 180, 181, 182, 199, 200, 201, 202, 204, 206, 214, 215, 216, 217, 218, 236, 237, 293, 286, 24, 12, 17],
     lines=["Line-position information LP", "Width-wrapped prose controls", "Line-start glyph and ch/sh substitution", "Right-edge fit"],
     for_="Line edges are marked more strongly than in any wrapped prose (LP_P 0.077-0.082 against at most 0.031) [180], and width wrapping explains at most a seventh of it [199]. The first glyph of a line carries 50-56% of the position information; y and t are enriched 3-6x and ch/sh depleted to 0.2x at line starts, in all three hands with enough lines [200], [201]. Lines are fitted to the width more tightly than greedy wrapping allows [218]. Most of the beyond-line gain is layout (67%) [237]. Writing runs top to bottom, left to right [72].",
     against="Line starts and ends are not coupled beyond page vocabulary [120]; whether the line-initial y/d+X is the same word as X is inconclusive [202]; the convention accounts for only about 10% of the line-position gap left by generators [206].",
     power="Controls valid; replicated on own OCR and across hands.",
     caveat="The mechanism (a scribal convention, a code marker, metre) is open. This is the property every generator misses, so it is the sharpest constraint on D.",
     limit="effort", next="Use as the main target for D4.", cost="-", payoff="-", elasticity="medium")

leaf(id="F3", group="F", name="Word order carries weak, adjacency-specific dependence (no syntax-like classes)", grade="supported",
     entries=[7, 13, 14, 20, 25, 26, 27, 28, 29, 48, 49, 50, 52, 53, 60, 61, 149, 153, 162, 183, 184, 189, 190, 191, 192, 193, 209, 210, 228, 235, 239, 242, 243, 253, 254, 257, 284, 8, 9, 221, 12],
     lines=["Shuffle damage", "Adjacency vs locality", "Word-class induction", "End-to-onset coupling"],
     for_="Word order matters (shuffle damage D_C +0.406, about 40% of Italian verse) [14], and the dependence is adjacency-specific on 93% of pages [53], [60], with fixed formula pairs in the dense B sections [61]. The previous word mostly predicts the next word's first glyph (62% of the gain) [239].",
     against="It is weak: top-50 word MI 0.085, the weakest of all texts [7]; induced word classes are spelling classes, not syntax (25% of Latin's class MI) [162]; word-pair predictability is 2.3-3.7x below every natural prose text [184], though free-order verse reaches it [186]. End-to-onset coupling is in the natural range (Tagalog 0.261, Voynich B 0.265), so not distinctive [242].",
     power="Mixed: several tests void or inconclusive; the positive adjacency findings replicate.",
     caveat="Consistent with a language with free order or a generator with junction rules; does not discriminate between them [242], [292].",
     limit="information", next="Little further value from word-order statistics.", cost="-", payoff="Low.", elasticity="low")

leaf(id="F4", group="F", name="The glyph-level anomaly comes from how words are built, and is short-range", grade="supported",
     entries=[18, 22, 23, 32, 35, 73, 74, 91, 95, 96, 99, 113, 150, 151, 207, 230, 231, 232, 233, 240, 241, 247, 296, 297, 298, 299, 300, 301, 302, 159, 170, 171, 222, 224, 225, 226, 227, 229, 238, 256, 9, 10, 24, 143, 146],
     lines=["Word-network connectivity", "Combinatorics and forbidden pairs", "Compression ladder and coders", "Information ledger"],
     for_="Strong glyph habits, not forbidden combinations: about 4.4 successors cover 90% of cases against 7.9-13.0 in languages [73]; 99% of word types sit in one one-edit network against 19-51% in languages [96]; within-word context beyond 4 glyphs is worth about 0.01 bits/word [231]. General-purpose and neural compressors put the Voynich at a natural-language amount per word (10.7 bits) with the low entropy being short-range [296], [300]; the lexicon adds 0.03 bits/word beyond glyph context [224].",
     against="About 1 bit/word of predictable structure (about 4,000 bits on the test pages) that a transformer finds is not captured by any named structure, much of it cross-word context in long words [227], [229]; several named-rule attempts were void for method [238].",
     power="Measurements; compressor results lossless and verified.",
     caveat="Compression does not separate language from generator [296].",
     limit="effort", next="Internal attribution (attention and feature attribution inside the model) beyond the context ablations already done [27], [228], [229]. The tiered rerun puts about 2,080 bits in long-word cross-word context and about 730 in layout [229], and about 0.18 bits/word of onset information from the previous word's last character is available but lost by linear mixing [240].", cost="Low to medium (GPU, a few days).", payoff="Medium: names the last unexplained structure; could feed D4 or B5.", elasticity="medium")

leaf(id="F5", group="F", name="The transcription is good enough to support these results", grade="supported",
     entries=[0, 2, 3, 38, 42, 43, 44, 45, 62, 64, 65, 208, 223, 283],
     lines=["Own recogniser against ZL and Takahashi", "Glyph encoder on disputed letters"],
     for_="Our recogniser reaches CER 4.8% (human ceiling 1.8%) and reproduces every statistic of the ZL text [3], [38], [65]; a/o, o/y and r/s are distinct glyphs [44]; k and t very probably are [64]. Scorecard measures do not move beyond tolerance under ZL's uncertain spaces [208].",
     against="p/f and ch/sh are undecided [44], [64]; our transcription inherits EVA's glyph classes, so it is not fully independent [38]; spacing is highly uncertain for short forms (43-76% comma-bounded) [207].",
     power="Reading noise floor about 0.26-0.29 bits/word between transcribers [223].",
     caveat="The glyph inventory question (EVA's split vs larger units) runs through A1, A2, B4 and F4.",
     limit="effort", next="An ink-learned inventory failed once (connected components broke into specks or merged glyphs [42]; HOG features void [43]) and needs a new segmentation method; p/f and ch/sh still need deciding (k/t is resolved [64]).", cost="Medium (GPU, about a week).", payoff="Medium: tightens every glyph statistic (h2 range T0-T3) and the units any solver uses.", elasticity="medium")

leaf(id="F6", group="F", name="Page order, leaves and copying slips (codicology)", grade="disfavoured",
     entries=[56, 58, 154, 155, 205, 174, 287, 262],
     lines=["Binding-order locality", "Dittography", "Leaf sides"],
     for_="Similarity is raised out to about 5 leaves [56]; a weak conjugate-bifolio sheet effect (p = 0.0095) [205].",
     against="Facing pages are no more alike than pages 3-5 leaves apart [56]; Gemini's quire order does not replicate [174]; the leaf is not a text unit beyond A/B, section and quire [287]. Dittography rate below about 0.5 per 1,000 words (power 1.0) [154], unusual for a long copied text.",
     power="Mostly powered; misplaced-leaf scan underpowered [58].", caveat="The low copying-slip rate is a striking fact: either a careful copy, an original composition, or text produced without reference to an exemplar.",
     limit="outside", next="Physical codicology (quire structure, ink, pigments) is outside our data.", cost="-", payoff="-", elasticity="low")

# ------------------------------------------------------------------ non-hypothesis rows (tools, audits not tied to a leaf)
TOOLS = {37: "corpus collection", 285: "census framework", 256: "entropy tab", 196: "Timm port", 23: "hand automaton", 105: "G2x control generator", 0: "data gathering"}
AUDIT_ONLY = {117, 129, 142, 165, 166, 167, 174, 175, 205, 221, 266, 279, 280, 302}

def check():
    seen = collections.defaultdict(list)
    for l in L:
        assert l["grade"] in GL, l["id"]; assert l["limit"] in LIMITS, l["id"]
        for e in l["entries"]: assert 0 <= e < len(INV), (l["id"], e); seen[e].append(l["id"])
    missing = [i for i in range(len(INV)) if i not in seen and i not in TOOLS and i not in AUDIT_ONLY]
    return seen, missing

seen, missing = check()
for i in missing: print("UNASSIGNED", i, INV[i]["theme"], "|", INV[i]["title"])

# ------------------------------------------------------------------ elasticity: ranked menu (Casey chooses; nothing here is started)
MENU = [
    dict(rank=1, name="A decipherment solver that can actually recover a verbose, homophonic or slot-table cipher", leaves=["B4", "B5", "B8", "B3"], limit="method",
         cost="High: 1-3 weeks of agent time, GPU for EM or annealing over segmentations. Most of the cost is building and validating the solver, not running it.",
         moves="A solver that recovers planted Latin and Italian at stage 4 and then finds nothing on the Voynich would close the most-proposed cipher families with power for the first time. One that finds a lead on held-out pages would be the first real decipherment step.",
         track="Poor so far: the stage-4 solver failed its gate [85] and three genetic slot-cipher searches were void, underpowered or not a test [114]-[116]. That is why the family is still open.",
         why="The only line where more effort can change the top-level answer, and where the best structural description points (slot-built word forms, post hoc [47]). High value, high risk; the planted gate makes failure cheap to detect."),
    dict(rank=2, name="A compact generator with line-start and paragraph rules, fitted on half and scored once on the other half", leaves=["D4", "D1", "D2", "F2"], limit="effort",
         cost="Medium: about a week, CPU only.",
         moves="Harder than it looks, since most line-start information is in the general first-glyph distribution [206]. If it passes the 12-measure scorecard and census held out under about 2,000 parameters, 'meaningless' becomes a sufficient explanation (not a proof). If it cannot, even with line rules written in, the line structure becomes the strongest evidence for an underlying system.",
         track="Mixed: many near-misses (G12/G13 at 10/12 [109], [110]) that turned out to be lookup tables or borrowed vocabulary [138]. Generators with a line-start rule added still fall far short: the y/d-prefix rule raised Gemini's LP_P only from 0.042-0.047 to 0.050-0.053 against 0.089, still 6/12 [206], and the census DMark chain with a fitted line-first marginal scores L1 0.041-0.046 against 0.106 [293]. None was fitted to the full line-initial glyph distribution, which is where [206] says most of the line-start information sits.",
         why="Cheap compared with rank 1, with clear targets (line-start glyphs, LP_P, edge concentration, hapax) and a clean pass/fail."),
    dict(rank=3, name="What the transformer knows that no named structure captures (about 1 bit/word)", leaves=["F4"], limit="effort",
         cost="Low to medium: a few GPU days of internal attribution (attention, feature attribution) on held-out pages; only this part is new.",
         moves="Indirect: names the last unexplained structure, which then becomes a target for rank 1 or rank 2.",
         track="Mixed: four registered negatives for named rules (Kneser-Ney spelling [232], class smoothing [233], ONSET [240], onset tilt [241]) and two void (XW3, LINE [238]); END's negative stands. Context ablations already localise the gap [27], [228], [229].",
         why="Cheap, and it improves both of the bigger bets."),
    dict(rank=4, name="Glyph inventory and the remaining disputed letters from the ink (p/f, ch/sh, spaces)", leaves=["F5", "A1", "A2", "B4"], limit="effort",
         cost="Medium: about a week of GPU and agent time.",
         moves="Indirect: fixes the units every statistic and solver uses; narrows h2 from a range (2.15-2.62) to a value.",
         track="Partly successful: a/o, o/y, r/s and k/t resolved [44], [64]; p/f and ch/sh lost to ink extraction; the connected-component alphabet was void [42].",
         why="It sits under everything else, and rank 1 needs the right units."),
    dict(rank=5, name="The remaining gaps in period mechanisms: a period abbreviation sign set, a slot-table syllabary, transposition", leaves=["B7", "A2", "B14"], limit="effort",
         cost="Low: a few days each, CPU, mostly existing corpora.",
         moves="Little: the contraction pattern and syllable codes already failed [46], [47]; these close gaps in the tree rather than move a verdict.",
         track="Good: the grid tests are cheap and valid.",
         why="Fills obvious holes cheaply, but word-level statistics cannot name a language even when they match [264], so a pass would not be a reading."),
    dict(rank=6, name="Outside input on the pictures: blind plant identifications by a botanist, or a period-herbal crib list", leaves=["E1"], limit="outside",
         cost="Needs Casey to find a person or a source; small compute.",
         moves="High if enough same-species pairs exist: a name-plant link would be the first anchor of meaning.",
         track="Our own pipeline cannot reach power: label-vs-drawing power does not rise with better detection [82], and text-vs-plant tests have too few same-plant pairs [67], [68].",
         why="The only route to a meaning anchor, but it depends on people we do not have."),
]
SATURATED = [
    ("More natural-language statistic comparisons", "About 255 texts and 100+ languages done; A1 is settled and the word-level instruments are saturated [145], [264]."),
    ("Bigger language models on one-to-one substitution", "The 8B model confirmed the 1.7B negative [304]; the hypothesis is excluded."),
    ("Topic and section-clustering tests", "The text is too short at page scale; planted detection 0.2-0.9 [169]."),
    ("Zodiac and star labels", "Powered tests done; what remains (names written 1-3 times) is information-limited [83]."),
    ("Word-order statistics", "Consistent with both free-order language and junction-rule generators; does not discriminate [242], [292]."),
    ("Compression", "Does not separate language from generator [296]; the LLM result is the last useful one [305]."),
]
NCORR = sum(bool(re.search(r'(?<!null-)\bcorrect(ed|ion)\b|withdr|retract', x['outcome'], re.I)) for x in INV)
SUMMARY = [
    "What is settled: the text is not a European language written letter by letter (A1), not a one-to-one letter substitution of any language in or near our 51 Latin-script Bible languages (B1), not a key-varying cipher (B2), and not under full per-page keys (B9). Each is excluded by direct measurement or by a test that recovered planted positives. Other known languages, written plainly or substituted, are disfavoured on glyph statistics that depend on how glyphs are grouped (A1b, B1b). The astronomical drawings do not record a real sky (E3).",
    "What is established about the text: two systems tied to scribal hands (F1); lines that are real units whose starts are marked more strongly (on the START measure) than any text tested except one with a repeated label word (F2); weak, adjacency-specific word dependence without syntax-like classes (F3); and a glyph-level anomaly that comes from how words are built and is short-range (F4). These are the constraints any answer has to meet.",
    "What is open: the two most-proposed families, a verbose, homophonic or slot-table cipher of a language (B4, B5) and a meaningless generating procedure (D4). Each has been refuted only as parametrised or tested without power. The evidence does not discriminate between them. The best structural description (slot-built word forms reproduce the glyph statistics, a post-hoc finding from one slot table [47]) fits both, and no statistic we have separates a slot code from a slot generator. No generator passes held out, and every one misses the line-start structure. No solver could recover a planted cipher of the hard kind, so the Voynich has never been tested against one.",
    "Content links (labels to plants, pages to topics) are not refuted but cannot be tested with our data: label-vs-drawing power does not rise with better detection, and there are too few same-plant pairs or too little text per page for the registered power (E1, E4).",
    "So the question is one of method: can we build tools that could recognise the answer if it were there? More measurement of the same kind will not move it.",
]
LESSONS = [
    "Of 188 pre-registered tests, 31 were void and 31 inconclusive (33%), against 80 negative, 22 partial and 15 positive. The void-or-inconclusive rate is highest for labels (47%, nearly all inconclusive), generators (41%, all void) and ciphers (37%), the same areas where the open hypotheses sit.",
    f"{NCORR} entries record a later correction, withdrawal or retraction in their outcome. Most corrections weakened a claim.",
    "Many negatives reuse one instrument: the six-statistic word-identity profile, the 12-measure scorecard, or h2 with density. Counting tests overstates the evidence; this review counts instruments that were actually applied to the Voynich, not tests run.",
    "'Negative' in the inventory means the registered effect was not found. It is not the same as excluded: several negatives are refuted only as parametrised (the generator shootout [15]) or rest on optimistic controls (homophonic [179]). The grades here supersede the inventory status where they differ.",
]

def md():
    o = ["# Hypothesis review (2026-11-29)", "",
         "Casey: \"a thorough review of every hypothesis tested and the degree of evidence found for or against each hypothesis, and some understanding of where elasticities may lie in terms of further application of effort.\"",
         "", "Review only; no new experiments. Each leaf cites inventory rows [i] (reports/tried_inventory.json, the Findings tab list). All 306 rows are assigned.", "", "## Summary", ""]
    o += [f"- {s}" for s in SUMMARY] + ["", "## Grades", ""] + [f"- **{l}**: {d}" for _, l, d in GRADES] + ["", "## Hypotheses", ""]
    for g, gt, gd in GROUPS:
        o += [f"### {g}. {gt}", "", gd, "", "| Leaf | Hypothesis | Grade | Instruments applied | Limit | Elasticity |", "|---|---|---|---|---|---|"]
        for l in [x for x in L if x["group"] == g]:
            o.append(f"| {l['id']} | {l['name']} | {GL[l['grade']]} | {len(l['lines'])} | {LIMITS[l['limit']]} | {l['elasticity']} |")
        o.append("")
        for l in [x for x in L if x["group"] == g]:
            o += [f"**{l['id']}. {l['name']}**: {GL[l['grade']]}", ""]
            if l["lines"]: o.append("- Instruments applied to the Voynich: " + "; ".join(l["lines"]) + ".")
            o += [f"- For: {l['for_']}", f"- Against: {l['against']}", f"- Power: {l['power']}", f"- Caveat: {l['caveat']}",
                  f"- Limit: {LIMITS[l['limit']]}. Next: {l['next']} Cost: {l['cost']} Payoff: {l['payoff']}", f"- Rows: {', '.join(str(e) for e in sorted(set(l['entries'])))}", ""]
    o += ["## Where more effort pays (ranked menu; nothing started)", ""]
    for m in MENU:
        o += [f"**{m['rank']}. {m['name']}** ({LIMITS[m['limit']]}; leaves {', '.join(m['leaves'])})", "",
              f"- Cost: {m['cost']}", f"- What would move the verdict: {m['moves']}", f"- Track record: {m['track']}", f"- Why this rank: {m['why']}", ""]
    o += ["**Low elasticity (saturated):**", ""] + [f"- {a}: {b}" for a, b in SATURATED] + ["", "## Method lessons", ""] + [f"- {s}" for s in LESSONS] + [""]
    return "\n".join(o)

OUT = dict(date="2026-11-29", grades=[dict(key=k, label=l, desc=d) for k, l, d in GRADES], limits=LIMITS, groups=[dict(id=g, title=t, desc=d) for g, t, d in GROUPS],
           leaves=L, menu=MENU, saturated=SATURATED, summary=SUMMARY, lessons=LESSONS, row_leaves={str(k): v for k, v in sorted(seen.items())})
if not missing:
    json.dump(OUT, open(R / "reports/hypothesis_review.json", "w"), indent=1, ensure_ascii=False)
    open(R / "reports/hypothesis_review.md", "w").write(md())
    T = {i: dict(t=x["title"], s=x["status"]) for i, x in enumerate(INV)}
    json.dump(dict(OUT, rows=T), open(R / "site/data/review.json", "w"), ensure_ascii=False)
    print(len(L), "leaves;", collections.Counter(GL[l["grade"]] for l in L))

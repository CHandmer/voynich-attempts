# Latin in heavy scribal abbreviation vs the VMS (scripts/abbrev_test.py)

Casey's question: could the VMS be Latin written in heavy medieval abbreviation, with word-final glyph groups standing for Latin endings and prefixes or gallows standing for abbreviation signs?

## Prior work (summarised before registering)

The idea has been tested before, in other forms. None of the earlier tests used Cappelli-style sigla as new symbols, ending-class collapse, or the corrected interior yardstick2 rows. So this test is new.

- **Transform grid F6 (2026-11-18, NOTES "forward-transform grid").** Abbreviation as first k letters plus the last letter (k = 2, 3), across 23 languages.
  - Best F6 cell: 4 of 20 statistics; no family passed.
  - Abbreviation reaches the VMS edit density only by collapsing the vocabulary: hapax 0.23-0.58 against the VMS's 0.70, and h2 stays at 2.36 or above.
- **Abbreviating sight keys (2026-11-22, `scripts/abbrev_key.py`).** Six maps (truncation to 3, 4 or 5 letters; consonant skeleton; first two letters plus the last; first letter plus length), 11 texts including Latin herbal prose.
  - Best: 2 of 6 word-identity statistics, against the registered 5 of 6.
  - Merging creates repeats but kills the hapax rate faster: trunc4 takes it from 0.62 to 0.33.
  - For the verse texts, top-50 word MI stayed at 0.12-0.35 under every map, against the VMS's 0.084.
- **Function-word collapse (2026-11-22, `scripts/function_collapse.py`).** VOID: the controls failed.
- **Vowel-dropping abbreviation, then letter encipherment (`cc.cipher` short/native plants; w9_cipher_plants 2026-12-03 and yardstick2 2026-12-06).**
  - These plants reach low W9, but only by collapsing coverage to 0.02 or below.
  - All 24 letter-cipher plants MISS the yardstick2 profile.

## Registration (2026-12-06, committed before any VMS comparison is computed)

At registration only the example lines (`--examples`, no statistics) had been produced. The schemes are frozen in `scripts/abbrev_test.py` at the registration commit.

### Plaintexts

All are public-domain Latin prose, normalised the same way: lower case, diacritics stripped, j to i, v to u, Greek-script tokens dropped, roman numerals kept as words.

| Key | Text | Tokens |
|---|---|---|
| `celsus5` | Celsus, *De medicina* V (drugs and compound remedies) | 17,428 |
| `apicius` | Apicius, *De re coquinaria* I-X (recipes) | 12,075 |
| `herbprose` | Prose half of `lat_med_herbal`, from line 2818 (Hildegard *Physica* excerpts plus Isidore *Etymologiae* XVII); the verse half (Macer, *Hortulus*) is excluded | 15,896 |
| `bible` | Latin Bible from the census cache, in its census wrap | Reference only, not a medical source; used for the reproduction gate |

**Lines.** Each medical text is wrapped once, on the plaintext, into VMS-shaped lines and pages: `cc.layout(words, 7)`, which draws line and page lengths from the own-OCR VMS, as in w9_cipher_plants. Every scheme then maps the words in place. So the line breaks and the set of pairs are identical across strengths, and only token identity changes.

### Abbreviation schemes

Every abbreviation sign is one private-use Unicode codepoint, so it counts as one glyph. Each text is scored in one-character-per-glyph mode. Each scheme is one word in, one word out, and never produces an empty word.

1. **plain.** The identity.
2. **light (Cappelli sigla).**
   - **Whole-word sigla** (29 words), each one sign: et, est, per, pro, prae/pre, quod, quia, qui, quae, autem, enim, non, sunt, esse, cum, uel, sed, ergo, sicut, item, etiam, tamen, nunc, tunc, uero, omnis, omnia, aliter.
   - **Prefix signs:** con-/com- become one sign; also per-, pro-, and prae-/pre-.
   - **Ending signs:** -que, -tur, -bus, -rum and -us, each one sign. A vowel plus final m becomes a macron vowel (the nasal bar), as one sign.
3. **heavy.** Applies these rules in order:
   - **Contraction** of 56 nomina sacra and common medical or herbal stems (deus, domin-, sanct-, omn-, grati-, aqu-, herb-, radic-, foli-, semin-, ole-, uin-, acet-, pulu-, medic-, morb-, dolor, calid-, frigid-, sicc-, humid-, natur-, ill-, ist-, and others). The stem is reduced to its first letter plus following consonants (at most 3 letters), then a contraction mark, then the ending sign.
   - **Whole-word sigla**, as in light.
   - **Suspension of words of 6 or more letters:** prefix sign, the first 3 letters, then a sign for the Latin ending. The ending comes from a 43-ending inventory, longest match first; if none matches, a generic suspension sign is used.
   - **Shorter words** follow the light rules.
4. **heavy-class.** As heavy, but each ending sign is replaced by its ending-CLASS sign (below).
5. **extreme.** Every word is reduced to its initial consonant cluster, plus one ending sign.
   - "qu" counts as a consonant cluster.
   - A vowel-initial word keeps the vowel plus the following consonant cluster.
   - The stem is capped at 3 letters.
   - The ending sign comes from the same 43-ending inventory; if none matches, a "no ending" sign is used.
6. **extreme-class.** As extreme, with ending-class signs.

**Ending classes.** Seven signs, mimicking the VMS's small suffix set; -us, -um and -is collapse into one.

| Class | Endings |
|---|---|
| K1 (s/m nominal) | us um is es as os am em im ius ium ias ios ies ns x |
| K2 | orum arum rum |
| K3 | ibus abus ebus bus |
| K4 (vowel) | ae a e i o u |
| K5 (verbal) | at et it unt ant ent int nt |
| K6 (r) | ntur tur ur er or |
| K7 | que |

### Measurements

Each text gets the following measurements.

**yardstick2 interior rows.** These use the yardstick2 code itself (`yardstick2.interior`, `summ`, the census line null, and the `pp` null for W5pp), with 20 null draws and seed 1.
- Positive rows: W3, W4 and W5pp.
- Null rows: W1, W2, W9 and W9b.
- W6, W7 and W8 depend on the EVA prefix/core/suffix split (core_syllable). They are meaningless for the abbreviated alphabets, so they are scored only on the VMS and Takahashi.
- For the abbreviated texts, the "first glyph" in W3 and W9 is the first letter or sign, and "rest of word" is everything after it.

**Coverage.** The share of adjacent interior pairs whose previous word is among the text's top-30 types AND whose rest-of-word (in glyph units) is among the top-60 rests. These are exactly the buckets W9 conditions on.
- It is computed on the interior text, the same pairs as W9.
- The full-line value is also reported.

**Descriptive statistics:**
- word-length distribution (mean, SD, histogram 1 to 12+, in glyphs: EVA units for the VMS, signs and letters for the abbreviated texts);
- type/token ratio over the first 10,000 tokens, in text order (the VMS in ZL page order);
- h2 = H(bigram) − H(unigram) over the first 10,000 tokens, with a space unit between words. It is given in glyph units, and also in raw characters (EVA characters for the VMS).

**VMS references:**
- ZL is the target.
- Takahashi is given for comparison.
- A matched-size VMS: about 15k tokens from a seeded random page order, descriptive only.

### Floor and pass lines

The floor s comes from `reports/yardstick2.json`: s = max(VMS page-bootstrap SE, |ZL − Takahashi|).

| Row | s | Pass line |
|---|---|---|
| W9 | 0.00807 | ±0.016 around the VMS (VMS 0.0106, so W9 ≤ 0.027) |
| W3 | 0.01987 | ±0.040 around 0.189 |
| W4 | 0.00695 | ±0.014 around 0.072 |
| W5pp | 0.00059 | |

**Coverage band.** VMS interior coverage, as computed by this script, ± 0.035 (the band used in earlier work). For reference, NOTES gives the ZL full-line coverage as 0.165 and the interior coverage as 0.186.

### Gates (checked before interpretation)

1. **Reproduction.** The script must reproduce yardstick2_raw.json to within 0.001 for:
   - VMS ZL interior W9 (0.01059) and W3 (0.18851);
   - the Latin Bible, plain scheme, interior W9 (0.09491).

   If this fails, only the plumbing is fixed, never a scheme.
2. **Negative control.** Within-line-shuffled VMS (interior words permuted, as in yardstick2) must give |z| < 2 on W9.
3. **Positive control.** For each medical source:
   - plain and light Latin must give W9 z > 3;
   - their within-line-shuffled versions must give |z| < 2.

   In plain words, the pipeline must still see Latin word order after light abbreviation. For heavy and extreme, a W9 collapse is a result, not a control failure.

### Cells and decision rule

There are 15 test cells: 3 medical sources × 5 abbreviation schemes, one layout seed (7). The Bible cells are reported but are not part of the decision.

For each cell:
- **W9in:** |W9 − W9_VMS| ≤ 2s.
- **COVin:** interior coverage within ± 0.035 of the VMS.
- **W3in and W4in:** within 2s of the VMS.

| Cell outcome | Condition |
|---|---|
| REACHED | W9in, COVin, W3in and W4in |
| PARTIAL | W9in and COVin, but W3 or W4 missed |
| MISS | otherwise |

**Verdict on the hypothesis** (plain one-word-per-word Latin abbreviation):
- **Reached** if one scheme gives REACHED in at least 2 of the 3 sources. REACHED in a single source is a lead only.
- **Disfavoured** if no cell has W9in and COVin together. In that case no strength gets W9 to the VMS without destroying coverage.
- **Not supported** if some cell is PARTIAL but none is REACHED (or REACHED in one source only). W9 and coverage would then be reachable, but the junction and length covariance would not.

### Prediction (stated in advance)

Abbreviation that keeps word identity (light, heavy) keeps Latin's word order, so W9 stays near plain Latin (about 0.1) and well above 0.027.
- Extreme and class collapse may lower W9, because many words merge, but they should also shift coverage and W4.
- W4 is negative in Latin (−0.10 for the Bible), because short function words alternate with long content words. Sigla make function words shorter still, so W4 is expected to stay negative, against the VMS's +0.072.
- Expected verdict: disfavoured or not supported.

### Compute

- CPU only, one process, `nice -n 10`, all BLAS/OMP threads set to 1, `.venv/bin/python -I`.
- Outputs:
  - `reports/abbrev_raw.json` (all rows);
  - `reports/abbrev.json` (graded);
  - `reports/abbrev_examples.json` (example lines).
- No corpus text is committed beyond 5 public-domain example lines per source.

## RESULT (2026-12-06): **DISFAVOURED** by the registered rule

No abbreviation strength brings Latin's interior W9 to the VMS while keeping VMS-like coverage. Of the 15 test cells, 0 have both; 2 have W9 in band and 2 have coverage in band, never the same cell.

Junction (W3) and length covariance (W4) never come in together either: W4 is in band in no cell. Full numbers are in `reports/abbrev.json` (graded) and `reports/abbrev_raw.json`.

### Gates

| Gate | Result |
|---|---|
| Reproduction | Pass. VMS ZL W9 0.01059 and W3 0.18851 are exact. Latin Bible W9 0.09556 against 0.09491; the 0.0007 gap comes from my j/v normalisation. |
| Negative control | Pass. Within-line-shuffled VMS: W9 0.0010, z = +0.2. |
| Positive control | **4 of 6 checks pass; 2 fail.** See below. |

**Registration gap.** The registration says gates are checked before interpretation, but it does not say what a failed gate does. So the verdict is given under both readings:
- **All 15 test cells:** 0 have W9 and coverage both in band.
- **Apicius only** (the one source whose gates all pass): 0 of 5. This leaves only one source, below the brief's minimum of two Latin sources.

The positive control guards against a falsely low W9. The verdict rests on the absence of a low W9 at VMS coverage, so the failure cannot have produced it. The shuffle seed was not re-rolled.

**The light-scheme gate was mis-specified.** It assumed W9 survives a one-to-one respelling, and the exploratory check below shows it does not. This is recorded here; the registration is not amended.

The two positive-control failures:
- **`celsus5` plain:** its shuffle gives z = +2.3, just over the |z| < 2 bar (shuffle W9 0.019).
- **`herbprose` light:** z = +2.35, under the z > 3 bar. The exploratory check below shows this is a relabelling artifact of W9, not lost word order.

Neither failing check touches the verdict:
- The verdict needs a cell with W9 and coverage in band together, and no cell has that.
- `herbprose` light has W9 in band but coverage 0.100, against a band of 0.151 to 0.221.
- Restricted to the source whose gates all pass (`apicius`), the verdict is the same: 0 of 5 cells.

### Main table (interior pairs)

Pass lines:
- W9 within ±0.016 of the VMS (2s; null row);
- coverage within 0.151–0.221;
- W3 within ±0.040;
- W4 within ±0.014.

| Text | Scheme | W9 (z) | Shuffled W9 | Coverage | W3 | W4 | W5pp | TTR@10k | Word length mean / SD | h2 (glyph) | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **VMS ZL** | | **0.0106** | 0.0010 | **0.186** | **0.189** | **0.072** | **0.0038** | 0.290 | 4.46 / 1.64 | 2.33 | target |
| Takahashi | | 0.0025 | | 0.180 | 0.169 | 0.068 | 0.0032 | 0.297 | 4.53 / 1.58 | 2.33 | |
| VMS, 15k tokens | | -0.0002 | | 0.203 | 0.184 | 0.064 | 0.0039 | 0.283 | 4.40 / 1.63 | 2.20 | |
| Celsus V | plain | 0.117 (+9.4) | 0.019 | 0.111 | 0.089 | +0.008 | 0.0046 | 0.293 | 5.55 / 2.77 | 3.33 | ref |
| | light | 0.104 (+8.1) | 0.008 | 0.117 | 0.172 | -0.003 | 0.0046 | 0.293 | 4.79 / 2.85 | 3.44 | MISS |
| | heavy | 0.103 (+8.2) | 0.005 | 0.120 | 0.205 | -0.003 | 0.0046 | 0.266 | 3.34 / 1.35 | 3.61 | MISS |
| | heavy-class | 0.096 (+10.8) | 0.004 | 0.133 | 0.162 | -0.003 | 0.0049 | 0.201 | 3.34 / 1.35 | 3.39 | MISS |
| | extreme | 0.117 (+12.8) | 0.007 | 0.277 | 0.073 | +0.002 | 0.0051 | 0.116 | 2.52 / 0.71 | 2.73 | MISS |
| | extreme-class | 0.104 (+11.0) | 0.008 | 0.481 | 0.044 | +0.002 | 0.0052 | 0.052 | 2.52 / 0.71 | 2.27 | MISS |
| Apicius | plain | 0.215 (+15.5) | 0.013 | 0.198 | 0.084 | -0.067 | -0.0013 | 0.212 | 5.70 / 2.45 | 3.20 | ref |
| | light | 0.188 (+13.2) | 0.020 | 0.203 | 0.166 | -0.090 | -0.0013 | 0.212 | 5.16 / 2.52 | 3.28 | MISS |
| | heavy | 0.195 (+11.8) | 0.020 | 0.209 | 0.223 | -0.079 | -0.0011 | 0.196 | 3.58 / 1.20 | 3.36 | MISS |
| | heavy-class | 0.203 (+13.3) | 0.020 | 0.256 | 0.155 | -0.079 | 0.0000 | 0.141 | 3.58 / 1.20 | 3.11 | MISS |
| | extreme | 0.229 (+14.8) | 0.007 | 0.406 | 0.103 | +0.013 | -0.0005 | 0.089 | 2.44 / 0.64 | 2.54 | MISS |
| | extreme-class | 0.192 (+10.7) | 0.004 | 0.660 | 0.029 | +0.013 | -0.0008 | 0.039 | 2.44 / 0.64 | 2.04 | MISS |
| Herbal prose | plain | 0.053 (+5.0) | -0.012 | 0.091 | 0.031 | -0.013 | -0.0008 | 0.339 | 5.48 / 2.54 | 3.27 | ref |
| | light | **0.019** (+2.4) | -0.006 | 0.100 | 0.117 | -0.011 | -0.0008 | 0.339 | 4.73 / 2.71 | 3.41 | MISS (W9 in, coverage out) |
| | heavy | 0.027 (+3.2) | -0.015 | 0.105 | 0.138 | -0.029 | -0.0008 | 0.309 | 3.37 / 1.37 | 3.61 | MISS |
| | heavy-class | **0.025** (+2.8) | -0.013 | 0.121 | 0.118 | -0.029 | -0.0003 | 0.224 | 3.37 / 1.37 | 3.36 | MISS (W9 in, coverage out) |
| | extreme | 0.102 (+8.1) | -0.008 | 0.269 | 0.040 | +0.009 | -0.0004 | 0.132 | 2.56 / 0.70 | 2.70 | MISS |
| | extreme-class | 0.106 (+10.3) | -0.008 | 0.485 | 0.020 | +0.009 | -0.0001 | 0.056 | 2.56 / 0.70 | 2.21 | MISS |
| Bible (reference) | plain | 0.096 (+12.9) | 0.005 | 0.114 | 0.034 | -0.103 | 0.0015 | 0.277 | 5.25 / 2.66 | 3.26 | ref |
| | light | 0.070 | 0.001 | 0.123 | 0.146 | -0.111 | 0.0015 | 0.277 | 4.54 / 2.86 | 3.39 | ref |
| | heavy-class | 0.089 | 0.001 | 0.162 | 0.143 | -0.098 | 0.0015 | 0.183 | 3.25 / 1.39 | 3.32 | ref |
| | extreme-class | 0.162 | 0.002 | 0.563 | 0.030 | -0.012 | 0.0022 | 0.046 | 2.52 / 0.69 | 2.18 | ref |

### What the numbers say

- **Word order survives abbreviation.** In Celsus and Apicius, every strength keeps W9 at 0.096–0.23, which is 9 to 20 times the VMS's value. The shuffle takes it to 0.004–0.020, so the pipeline sees Latin under every scheme.
  - Collapsing words (extreme, the class variants) does **not** lower W9. Merged forms still sit in Latin order, and they now fall in the top-30 more often.
  - Coverage instead rises to 0.27–0.66, against the VMS's 0.186.
- **Two routes, both blocked.**
  - Strong collapse moves coverage away from the VMS: extreme is 0.27–0.41 and extreme-class 0.48–0.66.
  - Mild schemes keep coverage near Latin's own level, 0.09–0.21, but also keep W9 high.
  - The only W9 hits are both in the herbal prose, whose coverage is 0.100–0.121, far below the band.
- **The junction is reachable; length covariance is not.**
  - **Sigla raise W3** from 0.03–0.09 to 0.12–0.22. This is an observation only; what drives it is untested. Light barely merges words yet lifts W3 to 0.12–0.17, so W3, like W9, is sensitive to respelling, and the band hits below are not support for the hypothesis. In Celsus and Apicius, the light, heavy and heavy-class cells (0.155–0.223) fall within the W3 band (0.149–0.229).
  - **W4 is never reached.** It is -0.09 to +0.013 in every cell, against the VMS's +0.072 ± 0.014.
  - **Prediction check:** extreme abbreviation equalises word lengths (SD 0.64–0.71 against the VMS's 1.64), so the length covariance has nothing to work with.
- **The shapes are wrong too.**
  - Heavy schemes give words of mean length 3.3–3.6 glyphs with SD 1.2–1.4. Extreme gives 2.4–2.6 with SD 0.7. The VMS is 4.46 ± 1.64.
  - h2 is 3.1–3.6 for light and heavy schemes, against the VMS's 2.33. Only extreme-class reaches 2.0–2.3, and it does so at TTR 0.04–0.06, against the VMS's 0.29.
  - **No scheme matches the VMS's vocabulary richness and its low h2 together.** This is the same trade-off the 2026-11-18 transform grid found.

### Exploratory (post hoc, not registered): is W9's drop in herbal light lost word order? No.

W9 conditions on the next word's first glyph. A siglum turns a whole function word into one glyph, so that word's identity moves into the part W9 conditions away.

To test this, I measured W9w = I(previous word, top 30; next word, top 60) on interior pairs, under the line null (`--explore`, `reports/abbrev_explore.json`). W9w does not change under any one-to-one respelling.
- **Light is one-to-one on these texts.** In principle con-/com- and prae-/pre- merge, but TTR and W9w are unchanged. Its W9w equals plain exactly:
  - Celsus 0.151;
  - Apicius 0.358;
  - herbal prose 0.109.
- So the herbal-light W9 hit (0.019) is a relabelling artifact of W9, not lost word order.
- Across all schemes, W9w is 0.098–0.395, against the VMS's 0.056 (Takahashi 0.049; s ≈ 0.008).
- Even the closest cell (herbal extreme-class, 0.098) is about 5s from the VMS.

**Caveat for future use:** W9 is not invariant to how word identity is split between the first glyph and the rest. It understates word order in alphabets that write function words as single signs.

### Verdict

By the registered rule, **plain one-word-per-word Latin abbreviation is DISFAVOURED.**

This covers:
- Cappelli-style sigla;
- suspension and contraction;
- reduction to initial cluster plus ending sign;
- the same with ending classes.

None of them gives the VMS's weak word order at VMS-like coverage, and none gives its positive length covariance.

**Not tested:**
- abbreviation combined with a word-order scrambling or cipher step;
- languages other than Latin;
- schemes that split or merge words, rather than mapping one word to one word.

### Caveats

- One layout seed only.
- Within each source, the shuffle controls share one permutation, so they are not independent checks.
- The word-length histograms (1 to 12+) are in `reports/abbrev_raw.json`.
- The schemes are unchanged since the registration commit. Afterwards, only the grade and explore modes and the main guard were added.
- The sources are 12–17k tokens, against the VMS's 37k. W9 for the VMS at 15k tokens is -0.0002, so the size does not explain the Latin values of 0.1–0.2.
- The herbal prose mixes Hildegard and Isidore.
- The schemes are my own reconstruction from Cappelli's categories, not a transcription of one scribe's system.

### Example lines

From Celsus V (lines of 6 or more words, in the VMS-shaped layout); `<...>` marks one abbreviation sign. More are in `reports/abbrev_examples.json`.

**plain**
    omnes medicinae partes ita innexae sunt ut ex toto separari non possint sed
    ab eo nomen trahant a quo plurimum petunt ergo ut
    aliquando medicamentum adhibet ita illa quae praecipue medicamentis pugnat adhibere
    rationem uictus debet quae multum admodum in omnibus malis corporis proficit
    sed quum omnia medicamenta proprias facultates habeant ac
**light**
    omnes medicinae partes ita innexae <w:sunt> ut ex toto separari <w:non> possint <w:sed>
    ab eo nomen trahant a quo plurim<m:u> petunt <w:ergo> ut
    aliquando medicament<m:u> adhibet ita illa <w:quae> <p:prae>cipue medicamentis pugnat adhibere
    ration<m:e> uict<e:us> debet <w:quae> mult<m:u> admod<m:u> in omni<e:bus> malis corporis <p:pro>ficit
    <w:sed> qu<m:u> <w:omnia> medicamenta <p:pro>prias facultates habeant ac
**heavy**
    omn<x:contr><e:es> mdc<x:contr><e:ae> par<e:es> ita inn<e:ae> <w:sunt> ut ex toto sep<e:i> <w:non> pos<e:int> <w:sed>
    ab eo nomen tra<e:ant> a quo plu<e:um> pet<e:unt> <w:ergo> ut
    alq<x:contr><e:o> mdc<x:contr><e:um> adh<e:et> ita ill<x:contr><e:a> <w:quae> <p:prae>cip<e:e> mdc<x:contr><e:is> pug<e:at> adh<e:e>
    rat<e:em> uic<e:us> debet <w:quae> mul<e:um> adm<e:um> in omn<x:contr><e:ibus> malis crp<x:contr><e:is> <p:pro>fic<e:it>
    <w:sed> qu<m:u> omn<x:contr><e:a> mdc<x:contr><e:a> <p:pro>pri<e:as> fac<e:es> hab<e:ant> ac
**heavy-class**
    omn<x:contr><c:K1_sm> mdc<x:contr><c:K4_vow> par<c:K1_sm> ita inn<c:K4_vow> <w:sunt> ut ex toto sep<c:K4_vow> <w:non> pos<c:K5_verb> <w:sed>
    ab eo nomen tra<c:K5_verb> a quo plu<c:K1_sm> pet<c:K5_verb> <w:ergo> ut
    alq<x:contr><c:K4_vow> mdc<x:contr><c:K1_sm> adh<c:K5_verb> ita ill<x:contr><c:K4_vow> <w:quae> <p:prae>cip<c:K4_vow> mdc<x:contr><c:K1_sm> pug<c:K5_verb> adh<c:K4_vow>
    rat<c:K1_sm> uic<c:K1_sm> debet <w:quae> mul<c:K1_sm> adm<c:K1_sm> in omn<x:contr><c:K3_bus> malis crp<x:contr><c:K1_sm> <p:pro>fic<c:K5_verb>
    <w:sed> qu<m:u> omn<x:contr><c:K4_vow> mdc<x:contr><c:K4_vow> <p:pro>pri<c:K1_sm> fac<c:K1_sm> hab<c:K5_verb> ac
**extreme**
    omn<e:es> m<e:ae> p<e:es> it<e:a> inn<e:ae> s<e:unt> ut<e:none> ex<e:none> t<e:o> s<e:i> n<e:none> p<e:int> s<e:none>
    ab<e:none> e<e:o> n<e:none> tr<e:ant> a<e:none> qu<e:o> pl<e:um> p<e:unt> erg<e:o> ut<e:none>
    al<e:o> m<e:um> adh<e:et> it<e:a> ill<e:a> qu<e:ae> pr<e:e> m<e:is> p<e:at> adh<e:e>
    r<e:em> u<e:us> d<e:et> qu<e:ae> m<e:um> adm<e:um> in<e:none> omn<e:ibus> m<e:is> c<e:is> pr<e:it>
    s<e:none> qu<e:um> omn<e:a> m<e:a> pr<e:ias> f<e:es> h<e:ant> ac<e:none>
**extreme-class**
    omn<c:K1_sm> m<c:K4_vow> p<c:K1_sm> it<c:K4_vow> inn<c:K4_vow> s<c:K5_verb> ut<e:none> ex<e:none> t<c:K4_vow> s<c:K4_vow> n<e:none> p<c:K5_verb> s<e:none>
    ab<e:none> e<c:K4_vow> n<e:none> tr<c:K5_verb> a<e:none> qu<c:K4_vow> pl<c:K1_sm> p<c:K5_verb> erg<c:K4_vow> ut<e:none>
    al<c:K4_vow> m<c:K1_sm> adh<c:K5_verb> it<c:K4_vow> ill<c:K4_vow> qu<c:K4_vow> pr<c:K4_vow> m<c:K1_sm> p<c:K5_verb> adh<c:K4_vow>
    r<c:K1_sm> u<c:K1_sm> d<c:K5_verb> qu<c:K4_vow> m<c:K1_sm> adm<c:K1_sm> in<e:none> omn<c:K3_bus> m<c:K1_sm> c<c:K1_sm> pr<c:K5_verb>
    s<e:none> qu<c:K1_sm> omn<c:K4_vow> m<c:K4_vow> pr<c:K1_sm> f<c:K1_sm> h<c:K5_verb> ac<e:none>
**VMS ZL**
    dain oiin chol odaiin chodain chdy okain cthy kod
    daiin shckhey ckeo r char shey kol chol chol kor chal
    sho chol shodan kshy kchy d or chodaiin sho koeam
    ycho tchey chekain sheo pshol dydyd cthy daictoy
    yto shol she kodshey cphealy dar ain dain ckhyds

# Small rules: can a scribe-sized habit reproduce the neighbour profile?

Casey (2026-12-06): "We're overthinking this. It can't be that complicated." Can a set of about 10 rules a 15th-century scribe could keep in their head produce text that matches the VMS's corrected neighbour-word profile (yardstick2 rows) on held-out leaves?

Script: `scripts/smallrules.py` (`fit` freezes the rules, `run` scores, `grade` applies the rule below). Frozen rules: `reports/smallrules_rules.json`.

## Registration (2026-12-06, committed before any generator output was scored)

**One design, one run. No v2.** If this misses, the result is reported as it stands; no rule is adjusted after scoring.

### Split: by physical leaf
- Leaf key = the folio's numeric part: f57r and f57v are leaf 57, and foldout panels such as f67r1 belong to leaf 67.
- **Stated deviation.** The Rosettes foldout (f85r1, f85r2, fRos, f86v3-6) is one physical sheet, so all of it is keyed to leaf 85. fRos has no number of its own.
- Fit half = `crc32(str(leaf)) % 2 == 0`; held half = 1.
  - Fit: 50 leaves, 105 pages, 17,109 words.
  - Held: 48 leaves, 102 pages, 17,754 words.
  - Takahashi held: 17,514 words.
- **Note on the hash.** crc32 is affine over GF(2), so this split is not truly random. On leaf numbers it gives stripes of 2-6 consecutive leaves in the same half (bit pattern over leaves 1-116: `11100001111110000110000111100111100001100001111001111000011000011110011110000110000111100111100001100001111001111000`). It is balanced by ID length (1/2/3 digits) and by leaf parity. The task specifies this formula, and the fit-half counts used to write the rules below were taken under it, so it is kept. Contiguous stripes resemble quire blocks, which makes held leaves somewhat *less* similar to fit leaves than a random split would. If anything, that works against the generator.
- No leaf has pages in both halves.

### Rules (frozen; produced by `smallrules.py fit` from fit-half counts only)
How every number was chosen (fixed in code before any scoring):
- **Lists.** The 6 commonest prefixes, 40 commonest cores and 14 commonest suffixes in the fit half, split with `core_syllable.dec`. That is **60 listed items**.
- **Weights.** 4-bit half-octave levels: level = 15 + round(2·log2(f/f_max)), clipped to 1..15, so weight = 2^((level-15)/2).
- **Probabilities.** Each is quantised to a 4-bit logit grid (logit = -6 + 0.7k, k = 0..15; p from 0.0025 to 0.989), and the generator uses the quantised values.
- **Junction (rule 3).**
  - For each of the 4 commonest word-final glyphs, the favoured prefixes are the listed prefixes whose lift after that glyph is at least 1.4.
  - p = (S - M)/(1 - M), where S is the observed share of the favoured set after that glyph and M is its overall share.
- **Core opening (rule 5).** A prefix's usual core-opening glyphs are those with a share of at least 20% after that prefix. p = their combined share.
- **Suffix fit (rule 7).** Stated only for core-ending glyphs that end at least 5% of fit-half words. The usual suffixes are the listed suffixes with a share of at least 15%. p = their combined share.
- **Repeats (rules 8 and 9).**
  - Rate net of chance: p = (r - c)/(1 - c).
  - r = the fit-half rate of (8) a word equal to the previous word, or (9) a word equal to an earlier, non-adjacent word on the line.
  - c = the same rate after shuffling words across lines within each page (mean of 5 shuffles).
  - Rule 8 may copy the immediately preceding word. Rule 9 never does.
- **Words per line** follow the held page's line lengths, as in Dstream and Dshape. This is layout, not a rule.

The rules in plain English (numbers as frozen):

1. Build each word as prefix + core + suffix; write as many words as the line holds.
2. Pick a prefix from these 6, weighted: o 1.00, (none) 1.00, ch 1.00, qo 1.00, d 0.50, sh 0.50.
3. **Junction.** Look at how the previous word ended. With probability p, take the prefix from the favoured set instead:
   - after -y, favour qo (p = 0.142);
   - after -n, favour ch/sh (p = 0.250);
   - after -l, favour ch/sh (p = 0.142);
   - after -r, favour sh (p = 0.039).
4. Pick a core from these 40, weighted: k 1.00, e .71, t .50, o .50, a .35, ai .35, l .25, y .18, r .18, d .12, ch .12, tch .12, kch .12, cth .12, ckh .12, s .09, ke .09, pch .06, sh .06, lk .06, ed .04, ek .04, eo .04, lch .03, ok .03, ee .03, eckh .03, ot .03, te .03, od .03, kee .03, al .03, ar .03, keo .03, ksh .02, cph .02, et .02, p .02, ol .02, aii .02.
5. After the prefix, the core usually opens with that prefix's glyphs (with probability p; otherwise it opens with some other glyph):
   - o- → k/t/l (0.731);
   - no prefix → a (0.250);
   - ch- → e/o (0.731);
   - qo- → k/t (0.846);
   - d- → a (0.731);
   - sh- → e/o (0.846).
6. Pick a suffix from these 14, weighted: y 1.00, (none) 1.00, dy .50, in .50, edy .50, ol .35, aiin .35, ey .35, r .35, l .25, ar .25, eey .25, ain .25, or .25.
7. The suffix usually suits the core's last glyph (with probability p; otherwise another listed suffix):
   - -ch → y/edy (0.401);
   - -a → in/r/l (0.846);
   - -e → y/dy/ol (0.574);
   - -l → y/(none) (0.731);
   - -t → y (0.142);
   - -i → in/r (0.957);
   - -o → dy/r/l (0.731);
   - -d → (none)/aiin (0.401).
8. Sometimes write the previous word again (p = 0.0025).
9. Otherwise, sometimes repeat an earlier word of the same line, but not the previous one (p = 0.0100).

**9 rules (budget 12).**
- **Listed items.** There are 60 in the prefix, core and suffix lists. The favoured and usual sets in rules 3, 5 and 7 name a further 35 items, all drawn from those lists or from glyphs.
- **Probabilities.** There are 20, plus 60 list weights.
- **Coverage of fit-half tokens by the lists:** prefix 89%, core 79%, suffix 87%.

### Description length (bits)
- **Brief's formula:** 60 items × log2(fit-half slot inventory: prefix 10, core 1,394, suffix 22 types), plus 4 bits per rule probability = **580 bits**.
- **Full count:** that formula, plus 4 bits per list weight, plus the rule 3/5/7 table entries (each favoured item at log2 of its list or glyph inventory, each key at log2 of the glyph inventory) = **1,015 bits**.
- For comparison: Dstream 36,469 and Dshape 88,464 bits. The rules are 35-90 times smaller.

### Scoring (yardstick2 rules, unchanged, on the held half)
- **VMS and Takahashi held values.** "VMS held" and "Tak held" are **recomputed on this leaf split**; the folio-split values in dstream_raw.json are not reused. Floor s = max(VMS held SE, |ZL - Takahashi| held).
- **Rows.**
  - Positive: interior W3, W4, W6, W8, W5pp.
  - Null: W1, W2, W7, W9, W9b.
- **Per-seed grade** (as in dshape_grade.py):
  - **MATCH:** every positive row within 2s, and no null row above VMS + 2s.
  - **PARTIAL:** at least half the positive rows within 2s.
  - **MISS:** otherwise.
- **Five seeds (1-5).**
  - **Verdict MATCH:** at least 3 of 5 seeds MATCH.
  - **PARTIAL:** not MATCH, but at least 3 of 5 seeds are MATCH or PARTIAL.
  - **MISS:** otherwise.
- **Ablations, 5 seeds each.** The same rules without the repeat rules (8 and 9), and without the junction rule (3).
- **Built-in rows.**
  - W3 is partly built in by rule 3 (and by rules 5 and 7 through word-final glyphs), and W5pp by rules 8 and 9.
  - **The informative rows are W4, W6, W8 and the null rows.** For each seed I also report an "informative grade" on W4/W6/W8 plus null overshoots only.
- **No length-persistence rule was included.** Rules such as "copy the previous prefix" or "keep word length similar" would build W4/W6/W8 in directly. Any length agreement here must come from the junction → prefix → core → suffix chain.
- **Also reported, not part of the verdict.** The generator's word-length mean and variance, prefix/suffix length variance and type count, next to VMS held. W4/W6/W8 are in units of each text's own variance, and a 40-core list shrinks the variance.

### Interpretation, stated now
- **MATCH:** a habit of about 9-12 rules (about 1 kbit) suffices to produce the corrected neighbour profile on unseen leaves. That is strong support for a meaningless habit-driven procedure.
- **PARTIAL:** name which rows the simple habit cannot reach. If the misses are W4/W6/W8, the length agreement needs more structure than this rule set carries.
- **MISS:** simple habits of this size do not suffice. The profile needs more than a person could keep in their head (rows named).
- Odds are not moved by this report; the lead decides that.

### Compute and housekeeping
- **Compute.** CPU, one serial process, `nice -n 10`, thread variables set to 1.
- **The guarded file.** A legacy import chain (census → byear_curB2 → … → glyph_inventory_entropy) rewrites `data/out_glyph_entropy.json` at import. My two exploratory runs before the guard did rewrite it. Its sha256 was identical across my later runs (0d74796f…), but I have no pre-run digest. `smallrules.py` now redirects that write to /dev/null, and the file's mtime was unchanged by the guarded `fit` run.

## Results (2026-12-06, after scoring; nothing above was changed)

**Registered verdict: MISS. 0 of 5 seeds MATCH, 0 PARTIAL, 5 MISS.** Both ablations are also 5/5 MISS. The 9-rule, roughly 1-kbit scribe habit does not come close to the corrected neighbour profile on held leaves.

### Held half (leaf split): VMS, Takahashi, floor s, and the generator

| Row | VMS held | Tak held | s | Small (5 seeds) | No repeat | No junction |
|---|---|---|---|---|---|---|
| W3 junction (partly built in) | 0.190 | 0.171 | 0.019 | **0.025 to 0.034 (miss 5/5)** | 0.028-0.036 | about 0 |
| **W4 length** | 0.069 | 0.073 | 0.010 | **-0.008 to 0.011 (miss 5/5)** | 0.005-0.025 | -0.004 to 0.002 |
| **W6 prefix length** | 0.066 | 0.057 | 0.009 | **-0.002 to 0.014 (miss 5/5)** | -0.002 to 0.014 | -0.009 to 0.003 |
| **W8 suffix length** | 0.033 | 0.034 | 0.009 | **-0.010 to 0.007 (miss 5/5)** | -0.004 to 0.017 (1 hit) | -0.005 to 0.013 |
| W5pp line reuse (built in) | 0.0032 | 0.0026 | 0.0007 | 0.0011-0.0021 (1 hit) | about 0 | 0.0015-0.0024 (3 hits) |
| W1 null | -0.0014 | -0.0006 | 0.0009 | 0.0001-0.0006 (marginal overshoot on 3 seeds, by under 0.0003) | 1 overshoot | 0 |
| W2, W9, W9b nulls | | | | pass | pass | pass |
| W7 null | -0.007 | 0.006 | 0.013 | pass | pass | 1 overshoot |

Per-seed values are in `reports/smallrules.json`; the raw scores are in `reports/smallrules_raw.json`.

**Informative rows (not built in): W4, W6 and W8 miss on every seed.** They sit at about zero, roughly 3 to 7 s below the VMS. The null rows mostly pass. The only failures are a marginal W1 overshoot (unattributed: it also occurs once with repeats off) and one W7 overshoot in the no-junction ablation.

### Word-shape check (reported, not in the verdict)
- **VMS held:** mean word length 4.47 glyphs, variance 2.73, 4,607 types.
- **Generator:** mean 3.93, variance about 1.6.
- The 40-core list shortens words and narrows their spread, as expected from 79% core coverage.
- W4, W6 and W8 are normalised by each text's own variance, so the narrower spread does not by itself explain a covariance near zero.

### Ablations
- **Without the repeat rules:** W5pp goes to about 0. W4 rises slightly (0.005-0.025), still far short. Everything else is unchanged.
- **Without the junction rule:** W3 goes to 0. W4, W6 and W8 stay at about 0. In the full rule set, the junction rule is what drives the small W3 that exists (0.03). It carries no length agreement.

### Sample lines (seed 1, held page f2v, first 5 lines; real f2v beside)

| Generated | Real (ZL) |
|---|---|
| ot qoein qoteey okedy chetr qotedy qokchey chlin | kooiin cheo pchor otaiin odain chor dair shty |
| daiin cheo sheckhar aaiin okl oain qokedy shey chody | kcho kchy sho shol qotcho loeees qoty chor daiin |
| dain oaar dair qokeey qokeor shey qokedy tr | otchy chor lshy chol chody chodain chcthy daiin |
| otol dain qoky chcth | sho cholo cheor chodaiin |
| chol qockhey qokchdy qockhey chair ly ain chein shol | kchor shy daiiin chckom s shey dor chol daiin |

Many generated words are common VMS types (qokedy, shey, chody, daiin), but some are not (aaiin, oaar, chetr, tr, okl). Word-length variance is 1.6, against the VMS's 2.73.

### Reading, by the registered interpretation (MISS)
- **Habits of this size do not suffice.**
  - A scribe following 9 plain rules (prefix, core and suffix lists, a junction preference, prefix-to-core and core-to-suffix habits, an occasional repeat) produces well-formed words.
  - The text has essentially **no** neighbour agreement in length (W4), prefix length (W6) or suffix length (W8). The VMS has 0.07, 0.07 and 0.03.
- **Even the junction falls far short.** It is partly built in (W3 0.03 vs 0.19). The rule as registered only nudges the prefix choice, with p of 0.04-0.25. The VMS junction is much stronger: the next word's first glyph is far more predictable from the previous last glyph than a "favour qo after -y" habit with p = 0.14 captures.
- **Rows the profile needs that this habit cannot reach:** W3 (full strength), W4, W6, W8.
- **Why the length rows are near zero.** The only cross-word link in this rule set (rule 3, plus the repeats) reaches just W3 0.03 of 0.19. With so weak a link, W4, W6 and W8 near zero follow almost automatically.
  - So this is a MISS for this design, and only weak evidence about other small habits.
  - For context, earlier and much larger fitted generators did better:
    - Dstream (36 kbit) got W3 but not W4, W6 or W8;
    - Dshape (88 kbit) got close on W4, W6 and W8, typically short on W4.
- **What this does not show.**
  - It does not rule out a *different* small habit, for example an explicit "keep the same style as the last word" rule. Such a rule was deliberately excluded because it builds W4, W6 and W8 in.
  - It tests one design. Per the registration there is no v2.
- **Odds.** This report does not move them; the lead decides.

### Housekeeping disclosure
- **The `fit` run left the file alone; the `run` call did not.** The guarded `fit` run left `data/out_glyph_entropy.json` untouched (mtime identical before and after), as the registration said. But the `run` call rewrote it (mtime 22:51:36), because the original guard was uninstalled after the imports. A legacy write is triggered later, on the Takahashi-load/scoring path, which `fit` does not use.
- **The content did not change.** sha256 0d74796f… before and after, the same as the earlier runs.
- **The guard is now verified.** The script keeps it installed for the whole process and logs to stderr when it fires. A check run (Takahashi load plus `score()` on 3 held pages) printed the guard message, and the file's mtime stayed at 22:51:36.
- This is housekeeping only. No rule or number changed.

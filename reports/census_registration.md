# Pattern census: registered procedure (2026-11-26)

Casey's brief (relayed): even if dice or another random process went into the text, no process is perfectly random, so it leaves signatures. Rather than test one hypothesis at a time, list every pattern the text shows at every level, each measured against a size-matched null that keeps the obvious structure, and say whether natural languages, the Timm generator and a dice-style generator show it too. This file is registered once. New rows don't need a new registration, but they follow every rule below.

## Texts

- **VMS**: ZL3b-n (Landini-Zandbergen) through `byear_curB2.ZL`.
  - Prose is the P loci; labels are the L loci; R and C loci are circular text.
  - Page metadata comes from the IVTFF header: section `I`, Currier language `L`, hand `H`, quire `Q`. The folio side (r/v) comes from the folio id.
  - A paragraph starts at `is_para_start`.
- **Naturals (10)**: English, Latin, Italian, German, Spanish, Finnish, Turkish, Hungarian, Maori, Shona (the Bible roster `port_languages`, as in `vert_copy_audit`).
  - Text is cut to the VMS prose token count, wrapped at 51 characters and paginated at 29 lines per page.
  - Paragraphs are runs of consecutive verses of at least the VMS mean paragraph length in words. Each paragraph starts on a new line.
- **Timm (5)**: the Python port of the Timm & Schinner generator with its shipped configuration (`sourceChooser=page`), seeds 301-305, at the VMS token count, paginated at 29 lines. It has no paragraphs.
- **Dice.** Each VMS prose and label token is replaced by prefix + core + suffix, drawn from the pooled VMS marginals of `core_syllable.dec`. Tokens go into the exact VMS layout: same pages, line lengths in words, paragraph starts, labels and page metadata. Seeds 301-305 for each variant.
  - **D0 ideal**: independent draws. Above word level it has no structure by construction, so it is reported as a second null and is **not** used for the flag.
  - **Imperfect dice** (used for the flag), because real dice use is not ideal:
    - **D-avoid**: the human-random weights of `human_random_v2.synth`. The previous value is 0.8x as likely; the value two back, if not equal to the previous one, is 1.1x as likely.
    - **D-persev**: the previous value is 1.25x as likely.
    - **D-drift**: each table weight is multiplied by exp(a Gaussian random walk) with step 0.1 per page, independently for each component value. The table slowly changes, as a worn or re-copied table would.
- **Verse (real line breaks)**: the 9 `verse_lines` sources (Dante, Faust, Chaucer, Wolfram, Old French, Occitan, Maerlant, Dalimil, Kalevala), cut to the VMS token count and kept in their own lines, 29 lines per page. Greedy wrapping makes its own line-start and line-end effects. So the Bible naturals are **n/a** for every row whose statistic depends on where a line breaks (line start, line end, line length, cross-line). For those rows Verse is the natural-language class. The limitation: verse lines are metrical, not prose.
- **Metadata for comparison texts.** VMS-only metadata (section, Currier language, hand, quire) is copied from the VMS page sequence, stretched proportionally: page i of N gets the label of VMS page floor(i·N_vms/N). Folio side is page parity.
  - So a row like "pages of the same quire share vocabulary" asks the comparison texts the same question about the same contiguous blocks.
- **Labels and drawing-layout rows** have no natural or Timm analogue; their comparison cells are n/a. Only Dice can be scored on them, because it inherits the layout.

## Tokens and drawing layout

- **Tokens**: VMS tokens are the words as the ZL parser gives them. It already resolves alternate readings to the first one, and no prose token contains `?` or `*`; I counted 0 of 34,863. The same rule applies to the Takahashi check.
- **Drawing layout**: data from ZL locus types (L labels, R radial, C circular text) and prose line lengths on illustrated pages. Rows that need image geometry, such as the distance from a drawing, wait until a geometry source is named in a row (our OCR line boxes are the likely one).

## A row

Each row is a function in `scripts/census.py` with an id, a level, a statistic S, and a null transformation T that keeps the stated obvious structure (written in the row). Most rows use one of the standard nulls below.

| Null | What it permutes | What it keeps |
|---|---|---|
| **within-line** | word order within each line | line lengths and line vocabulary |
| **within-page** | words across the lines of a page | line lengths in words and the page vocabulary |
| **within-section** | tokens across pages of the same section and Currier language | page sizes |
| **label permutation** | the metadata label in question, among pages of the same section and Currier language (unless the row says otherwise) | everything else |
| **shifted boundary** | for contiguous-block labels (quire, hand, section, language), the same block sizes in page order, offset by half the median block length | adjacency and drift |

- Any label that comes in contiguous blocks would show an effect under label permutation on a text whose vocabulary drifts. So for those rows the effect is measured against the **shifted-boundary** null: only excess over a fake boundary at the same scale counts as a block effect.
- **Effect** E = S(text) − mean over K=20 draws of S(T(text)).
- **Uncertainty**: page bootstrap, B=200, giving a 95% percentile CI and SE.
  - Where S and T are page-local, S is a ratio of per-page sums, so pages are resampled from the per-page observed and null terms.
  - Otherwise each bootstrap replicate is recomputed with K=5 null draws.
  - z = E/SE.
- **Null self-test** (before any VMS number is shown): one draw of T(text) is scored as if it were the text, against fresh null draws. If |z| ≥ 3 on any text, the row is marked BROKEN and its VMS cell stays hidden.

## Reading a row

- **VMS shows it**: |z| ≥ 3. A threshold this strict keeps false positives down across many rows (fewer than 0.3 expected per 100 null rows).
- **A comparison class shares it**: at least half its texts (5/10 naturals, 3/5 Timm, 3/5 Dice) show an effect of the same sign with |z| ≥ 2. The table also gives each class's range of E, and whether the VMS E lies below, inside or above it.
- **Candidate "not explained by randomness or copying"**: VMS shows it; neither Timm nor any imperfect-dice variant shares it; and the VMS E lies outside the Timm range and every imperfect-dice range. The candidate claims no more than that. It does not say "language".
- **Flag**: a candidate becomes a flag on the dashboard only if it also holds (same sign, |z| ≥ 3) on the Takahashi transcription (VT0e-n). Rows are chosen knowing the VMS, not blind, so flags are descriptive, not confirmatory.

## Discipline

- A row's code is committed before it is first run on any text. Its run log records the commit.
- A row is never edited or deleted after its VMS value has been seen. A changed row gets a new id; the old row stays, marked superseded, with the reason.
- Every row is reported, whatever its outcome.
- Earlier results that already answer a row are entered with their own null and source (NOTES date, output file), marked "earlier". Their comparison cells are filled only where that earlier test ran them.
- Output goes to `data/out_census.json` and the dashboard table (one table: pattern, level, effect ± SE, null, VMS shows, naturals / Timm / Dice share, flag, source).
- Compute: CPU only, at most 2 workers, single-threaded BLAS, `nice`.

## Deviations and amendments (dated; each applies only from its date on)

- **2026-11-26, before any run:**
  - Rows are computed as per-page terms. The page bootstrap resamples those terms, including for cross-page rows, instead of recomputing with K=5.
  - Faust (29.5k tokens) and Dalimil (26.8k) are shorter than the VMS (34.9k), because their sources run out.
- **2026-11-26, after batch 1:**
  - **Bootstrap.** For the block rows (quire, hand, language), the per-page terms reuse many other pages, and the term bootstrap understated the SE: null z RMS 1.2-2.5 on self-tests and ideal dice. Pair rows Pg2, F1 and F2 were fine (0.6-1.0). New block rows (B-*3) use the registered recompute bootstrap; a page is never paired with its own duplicate.
  - **Self-test for pair rows.** It shuffles pages within section+language. For B-hand and B-lang that kept the grouping under test, so it was not a null, and on the VMS it effectively showed the block effect. Later block rows shuffle within section only. B-hand* and B-lang* are therefore not blind.
  - **Candidate rule where Timm is n/a.** A candidate needs Timm to be testable. Where no generator can represent the structure (paragraph rows: Timm makes no paragraphs, and dice are blind to paragraph starts by construction), the row is reported as "shown; no generator could test it", not as a flag.
  - **New reading rule.** "Not shown; present in class X" when at least half of class X's texts show |z| >= 2 with one common sign.
  - **Seeding.** Seeds come from `zlib.crc32` of row id and text. Batch-1 runs used Python `hash()`, which varies per process, so they are not bit-reproducible; they are statistically equivalent.
  - **The strict "any text at |z| >= 3" self-test rule is kept.** At 45 texts it breaks about 12% of sound rows by chance (W4 is probably one). A retest rule is for Casey to decide, not me.
- **2026-11-26, batch 2 (written before any batch-2 run or retest):**
  - **Retest rule, applied the same way to every row and text.**
    - For each (row, text) whose self-test gave |z| >= 3, I run 3 more self-test draws with fresh seeds (crc32 of row|text|retest k).
    - The row is BROKEN if, for any such text, at least 2 of the 3 retests also give |z| >= 3.
    - A sound null fails one draw at |z| >= 3 about 0.3% of the time, so it then breaks with probability about 3e-5 per failing text. A wrong null keeps failing.
    - The rule covers every row broken so far (W4, B-quire, B-hand, B-hand2, B-lang, B-lang2) and every later row.
    - It cannot rescue B-hand or B-lang (invalid self-test design) or the understated-SE block rows, which stay superseded whatever their retests show.
  - **New comparison class D2tab** (dice with two tables). It is like D0, but word parts are drawn from the marginals of the page's own Currier language (A or B; pooled for pages with neither). Seeds 301-305.
    - It counts as an imperfect-dice variant for the candidate rule from now on. It answers "would two-table dice explain the A/B rows?"
  - **Drawing-layout data.** Our own OCR line fragments joined to ZL lines (`site/data/boxes.json`, from `scripts/build_boxes.py`).
    - A line is *interrupted* if it has at least two fragments with a horizontal gap of at least 100 px between them.
    - A line is *narrow* if its span is under 60% of the page's median line span.
    - These rows run on the VMS and dice texts only, since dice share the VMS layout line for line.
- **2026-11-26, after batch 2 (advisor review; written before the reruns it describes):**
  - **Glyph units.** `glyphs()` split every ASCII word into EVA units (ch, sh, cth…), which also merged letters in the Bible and verse texts ("che" became 2 glyphs).
    - From now on, EVA units apply only to the VMS, Takahashi, Timm and dice texts; Bible and verse texts are split into letters.
    - All natural-text cells are recomputed (observed values and self-tests). The old cells are kept under `cells_v1` / `self_v1`, and NOTES lists which verdicts moved.
    - VMS, Timm and dice cells are unaffected.
  - **Retest idempotence.** A (row, text) pair that already has 3 retests is not retested again.
  - **Takahashi paragraph rows are not comparable.** VT0e marks 278 paragraph starts against ZL's 750 (lines 4,118 vs 4,130), so the Takahashi check is void for P1-P3.
  - **Power of the shifted-boundary null.** The shift is half the median block. For sec, hand and lang the median block is 2 pages, so the shift is 1 page; quire's is 7.
    - A planted positive class **Dsec** (dice with one table per section, seeds 301-305) is added as a power check, not a comparison for the candidate rule.
    - A "not shown" on a block row reads "power untested" until its planted positive is detected. Drawing-layout rows D1/D2 also read "power untested": no planted positive exists for them.
  - **Cosine rows have no size ratio.** Dice texts have many more word types (11k vs 7k), so their page cosines sit on a smaller scale. For cosine rows (Pg2, B-*, F*, S1) a comparison class shares only the sign; the "× the largest generator effect" ratio is not shown.
- **2026-11-26, batch 3 (written before the new classes were run):** two comparison classes, seeds 301-305, each in the exact VMS layout. Both count for the candidate rule from now on.
  - **DMark (dice with a Markov chain on the affix pair).**
    - Each word's (prefix, suffix) pair (from `core_syllable.dec`) is drawn conditionally on the previous word's pair in the same line.
    - The transition counts come from VMS adjacent prose pairs, mixed 0.9 : 0.1 with the pair marginal. Line-first words use the marginal of line-first pairs.
    - The core is drawn independently from the core marginal.
    - It reproduces the VMS affix sequence by construction. It asks whether W4 (and any other row) is just that sequence.
  - **Grille (table and grille over a random table).**
    - The table has 3 columns × 240 rows. Each cell is drawn independently from that column's VMS marginal (prefix, core, suffix).
    - A pointer advances 1-3 rows per word. Each column reads at the pointer plus an independent offset of 0-3. Empty words are redrawn.
    - It is a Rugg-style table walk with no structure planted in the table.
    - The shootout's G3 is not used: its table holds VMS words in running order, so it would inherit any VMS neighbour statistic.
- **2026-11-26, batch 4 (written before any batch-4 code ran):**
  - **Fitted vs unfitted generators.**
    - Fitted classes: DMark, and the new DEdge. They use transition statistics estimated from VMS neighbours.
    - From now on a **candidate** needs that no *unfitted* generator class shares the pattern and the VMS lies outside every unfitted range.
    - Fitted classes are reported as *locating* the effect: "reproduced by a chain fitted to X". They do not count toward or against the flag.
    - Unfitted classes: Timm, Davoid, Dpersev, Ddrift, D2tab, Grille, GrilleS, GrilleL.
  - **DEdge (fitted): dice with a Markov chain on word-edge glyphs.**
    - Each word is drawn as in D0 (independent prefix, core, suffix), redrawn until its first glyph equals a target (at most 200 tries, then accepted as is).
    - Within a line, the target first glyph is drawn from P(first glyph | previous word's last glyph), estimated on VMS adjacent prose pairs and mixed 0.9 : 0.1 with the first-glyph marginal.
    - Line-first words use the first-glyph marginal of all words, so no line-start rule is fitted.
  - **Grille sweep (unfitted):** GrilleS has 60 table rows and offsets 0-1; GrilleL has 960 rows and offsets 0-7. Otherwise as Grille.
  - **Planted positives (power checks only; they never enter the candidate rule):**
    - **Dquire:** dice with one table per quire, built like Dsec. It is the power check for B-quire3.
    - **Ddraw:** D0, except that in lines marked interrupted or narrow (the D1/D2 definitions) each word is, with probability 0.3, the shorter of two independent draws. It is the power check for D1 and D2.
    - A block or drawing row's "not shown" reads "power: planted X detected in k/5". The row has power only if k >= 3 at z >= 3.
  - **New rows W6, W7, W8:** lag-1 covariance within lines of prefix, core and suffix length (glyphs; 0 for an empty part), in units of that part's length variance, against a within-line shuffle. This moves the W4 mechanism comparison from post hoc into the table.
- **2026-11-26, after batch 4 (advisor review):**
  - **W6-W8 are n/a for the Bible and verse texts.** `core_syllable.dec` uses VMS-specific prefix and suffix lists. On natural texts, "prefix length" only records whether a word starts with o, d, s, l, ch and so on. No natural comparison is made for these rows.
  - **"Detected" for a planted positive** means |z| >= 3 in the planted direction.

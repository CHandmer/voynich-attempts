# Pre-registration: do Voynich labels carry category markers?

Written 2026-11-17 BEFORE any test statistic was computed. Only a census of locus
types, label counts and running-text pool sizes was looked at (needed to define
groups). Any deviation from this plan will be reported as a deviation.

## Hypothesis
Wilkins/Dalgarno-style philosophical language: a name's form encodes its class,
so labels naming things of the same category share a part (prefix, suffix or
internal segment) more than ordinary running-text words of the same section and
length do.

## Data
- `data/raw/ZL3b-n.txt` (ZL v3b, IVTFF, EVA), parsed with `vms.ivtff.parse`.
- Label = any word on a locus whose type starts with `L`. Each word is a unit
  (multi-word labels contribute each word).
- Keep only certain words (no `?` or `*`) of length >= 2 EVA characters
  (single characters are excluded: f49v, f66r and f75v carry columns of single
  letters that are a key/alphabet-like sequence, not names).
- Glyph unit = one EVA character (ch, sh = 2 characters). Stated limitation.

## Label groups (fixed now)
| group | loci | section (I) | null pool (running text = loci P*, C*, R*) |
|---|---|---|---|
| PH_plant | Lf | P | P-section running text (Currier A) |
| PH_jar | Lc | P | same |
| ZOD | Lz | Z | Z-section circular text (Cc) |
| AST | Ls, L0, La on A-section pages | A | A-section running text |
| COS | L0, La on C-section pages | C | C-section running text |
| BIO_nymph | Ln | B | B-section running text |
| BIO_tube | Lt | B | same |
| HERB | L0, Lp, Lx on H pages | H | H-section running text |
| TXT | L0, Lx on T pages | T | T-section running text |

A group enters the main (decision) test only if it has >= 20 qualifying label
tokens. Smaller groups (expected: HERB, TXT) are reported descriptively only.
(Currier language: P labels and P text are both A; B labels and B text both B;
Z, A, C pages are mostly unassigned, so the pool is section-matched only.)

## Pairwise similarity measures (for words a, b)
1. `pre2`: 1 if a[:2] == b[:2] else 0
2. `suf2`: 1 if a[-2:] == b[-2:] else 0
3. `sub3`: 1 if a and b share any 3-character substring else 0 (0 if either is shorter than 3)
4. `ned`: 1 - Levenshtein(a, b) / max(len a, len b)

Group statistic S = mean over all unordered token pairs i<j in the group
(identical tokens count, as they would for a category name repeated).

## Test 1: within-group vs matched running-text null (primary)
For each group, 10,000 null draws. Each draw replaces every label token of
length k by a token sampled (with replacement, frequency-weighted, i.e. tokens)
from the group's pool with the same length bucket (2,3,...,8, >=9). S computed
on the draw. Report z = (S_obs - mean_null)/sd_null, ratio S_obs/mean_null and
empirical one-sided p = (1 + #{S_null >= S_obs}) / (1 + 10000).
Secondary (reported, not in decision): same test with unique word types
(group's distinct label words vs length-matched distinct pool types).

## Test 2: between-group specificity
Over all label tokens of main groups, D = mean within-group pair similarity
minus mean between-group pair similarity (pairs pooled).
- 2a raw permutation: shuffle group labels among tokens, 10,000 perms.
- 2b dialect-controlled: D is also computed on the matched null draws of Test 1
  (each group replaced by its length-matched pool sample; 10,000 draws). This
  removes section/dialect differences that running text also has. p = fraction
  of null D >= observed D.
Test 2 counts as significant for a measure only if BOTH 2a and 2b give
p < 0.01. (Raw 2a alone could be driven by section dialect, not category.)

## Secondary test 3 (reported, not in decision): finer categories
Within PH_plant, ZOD and COS: are labels on the same page (same plant group /
same zodiac sign / same rosette) more similar than labels on different pages of
the same group? Permute page assignments within the group, 10,000 perms.

## Decision rule
Bonferroni: m = (number of main groups) x 4 measures; alpha = 0.01/m for Test 1.
- SUPPORTED: Test 1 significant (p < 0.01/m) for >= 2 groups (any measure), AND
  Test 2 significant (2a and 2b both p < 0.01) for at least one measure.
- NOT SUPPORTED: no group exceeds the null at p < 0.05 uncorrected on any measure.
- MIXED: anything else. In particular, a Test-1 excess without Test-2
  specificity will be read as "labels are a distinct word style", which is not
  evidence of category marking.

## Positive / negative controls (run with the same code)
- Positive: fake label group drawn from P-section running text (n = 40 and
  n = 150), with a fixed marker added to a random fraction f in {0.25, 0.5}
  of words: prefix marker "ar" + word, and separately suffix marker word + "al".
  The modified words are tested exactly as labels (null length-matched to the
  modified lengths, 2,000 null draws per replicate, 50 replicates per setting).
  Report detection rate at the Bonferroni threshold. Expect detection on pre2
  (prefix) / suf2 (suffix) at f = 0.5.
- Negative: unmodified random P-section and B-section running-text words as
  fake labels (n = 40, 100 replicates each): false-positive rate at p < 0.05
  should be ~5%.
- Between-group controls: two fake groups (from P and B pools, n = 60 each)
  unmodified -> 2b should not fire (2a may, by dialect); with a distinct marker
  per group (f = 0.5) -> 2b should fire. 20 replicates each, 2,000 draws.

## Descriptives
Counts per group; 15 most frequent label words per group; fraction of label
tokens whose word also occurs in running text anywhere, and in the top-100
running-text words.

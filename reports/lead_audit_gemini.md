## Lead's audit of these claims (2026-11-23; Gemini's credits ran out at 8db84e7, so it has not seen this)

- **"Form-unrelated topic null inside every homogeneous block"** (phase 19b): **right conclusion, underpowered evidence.**
  - At the Voynich block sizes (11–64 folios), Gemini's own controls are detected only 20–70% of the time. Its natural-language controls used about 190 folios each.
  - The lead's pooled, block-stratified version (`scripts/topic_pooled.py`, pre-registered) gives the Voynich +0.005 (p 0.41) and reaches the same conclusion with real power: a Voynich-shaped cipher of Dioscorides is detected 90% of the time.
  - Power is low (20%) for an English-simples-like plaintext. See the Hypotheses tab, Q3.
- **Inline drawing gap (`<->`) natural experiment** (phase 17): **replicated in direction** with the lead's own parse (732 gaps).
  - A gap acts as a weakened line break: -m/-g endings 0.026 against 0.010 mid-line (line end 0.168); p/f/y starts 0.146 against 0.042 (line start 0.243); qo- falls to 0.033.
  - It does not discriminate meaningful from meaningless text.
- **"519-parameter generator matches 24 metrics"** (phase 7B): on the lead's six word-identity statistics it scores 1/6 (earlier audit). The final 572-parameter generator has **not yet** been rechecked.
- **Quire re-sequencing** (phase 14.1), audited 2026-11-23 (`scripts/audit_gemini_order.py`):
  - **The validation is circular.** With folios randomly reassigned to quires, the same optimise-then-validate pipeline reaches p ≤ 0.001 in 91% of 200 runs. Vowel-stripped trigrams confirm whatever order the full trigrams pick.
  - **The order does not replicate.** Optimised separately on even and odd folios, the two orders agree at τ 0.60, below the 95th percentile of shuffled labels (0.64).
  - **What survives:** the quires lie on a real gradient (path cost 0.72× random, below every shuffle), with O, Q, S at one end. That is a seriation of the known drift, not a writing chronology.
  - **Not audited:** the bifolio-sheet and ink/pigment conjugacy claims (phases 12, 13.3, 15).

- **Final 572-parameter WorkshopCribGenerator** (phase 21), audited 2026-11-23 (`scripts/audit_gemini_gen572.py`) on the lead's six word-identity statistics:
  - **6/6 fitted on the whole text; 5/6 fitted on even folios** (top-50 word MI 0.057, just under the 0.062 band). The earlier 519-parameter model scored 1/6. This is the best result of any generator or language on these statistics.
  - Caveat: the hand-set constants (copy 0.44, mutate 0.72, lag-1 avoidance 0.40, window 24) were set on the whole text. Phase 21 was committed after the lead's audit of the 519-parameter model, but whether the constants were tuned to these statistics is unknown. The half-fit refits only the tables, so it is close to a fit, not a prediction.
  - Gemini's own 28-measure battery for this generator shows 13 misses at more than 4 simulation SDs (3 seeds, a narrow yardstick) (delta_local 2.6× too high, line-position lifts about half, mean word length, hapax). So it fits the word-identity profile but not locality or line position.
  - **Held-out sweep (2026-11-23, `scripts/p3_ruler.py v2`):** on a nine-measure ruler against ZL (the six plus LP_P, LP_S, delta_local; tolerances from random half-splits), with tables fitted on even folios: default 4/9. With 24 settings of copy/mutate/lag-1 avoidance chosen on even folios, the best scores 5/9 on odd folios. Line-position information is about half the VMS's in every setting, and copy_prob 0 vs 0.44 leaves it unchanged. The earlier 6/6 used the lead's own-OCR reference (S11u 2.88); against ZL (2.46) the generator's S11u of 3.1–3.3 is outside.

- **SemCo form-disjoint topic co-occurrence** (phase 23, 660c0c7), audited 2026-11-25 (`scripts/audit_gemini_p23.py`, pre-registered). Gemini's 40 natural controls were scored at about 135 pages / 35k words, but the VMS slices are much smaller: Herbal A is 7.6k words, Currier A 114 pages, Hand 2 10.5k words. So each of the 40 naturals was re-paginated to each slice's exact page lengths and Gemini's estimator was run unmodified. The VMS values reproduce within seed noise (Currier A +0.013, Hand 3 −0.509).
  - **Size-matched detection rate:**

    | Slice | Naturals detected (of 40) |
    |---|---|
    | Currier A | 32 |
    | Herbal A | 35 |
    | Currier B | 34 |
    | Hand 2 | 25 |
    | Hand 3 | 20 |

    Every slice is below Gemini's own Gate 3 standard of 36. By the registered rule, **every within-slice null is uninformative**.
  - **The headline contrast does not hold at matched size.** The medieval Latin herbal (+8.158 at full size) scores −0.017 at Hand 2's page lengths. At Herbal A's size, Middle Dutch, Persian and Arabic all score about 0, like the VMS.
  - **Descriptively,** VMS Currier A and Herbal A rank 2nd and 4th from the bottom of 41, below the median of about +1.4. That is suggestive, not established.
  - **Whole-text claim:** +0.554 is inside the natural range (at full size, Middle Dutch scores +0.396 and Old Yiddish +0.355). "Exceeds both generators" is a generator shortfall, not evidence for language.
  - **The single-hand stratification was post-hoc, and its code is not in the commit.**

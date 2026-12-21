# Audit of GPT's xili lead (collab/gpt, reports/gpt_findings.md, 2026-11-25)

Requested by Casey via the conductor. Registered before scoring.

## The claim being audited

- **The family:** four herbal labels, *orar* (f101v.6), *oram* (f88r.13), *oraram* (f101v.12) and *oror* (f102v2.3), segmented as PA, PM, PAM and PP with P=or, A=ar, M=am.
- **The fit:** among 1,481 strict headwords (Alphita + Synonyma headwords + 40 plate names), exactly one assignment fits the first three: *xili*, *xia*, *xilia* (P=xi, A=li, M=a).
- **The fourth label:** *oror* then must be *xixi*, which is absent. A post-hoc word-final *a* gives *xixia* ("unguenta"), restored from OCR witnesses.
- **The alias:** a later label-only extension proposed *okam/okor* as aliases of *oram/oror*.

## Registration (before scoring; `scripts/audit_gpt_xili.py`)

1. **Look-elsewhere, from GPT's own report (descriptive):**
   - The *or-* family was selected post hoc. *Orar* was nominated from a 281-label split test; 14 other prefixes failed cross-reading.
   - The chain contains 9 registrations from the *orar* blade test to the *okam/chokam* test.
   - Inside it:
     - 3 lexicons (1,481 strict headwords; plate words; 28,125 "any token");
     - a joined and a spaced (PA M) variant;
     - 6 trial endings for the fourth word;
     - 2,581 two-sign label keys for the alias search;
     - 9 local OCR files searched for the restored *xixia*.
   - I will tabulate these and report them as the search multiplicity.
2. **Is the fit label-dependent?**
   - Count all PA/PM/PAM triples (distinct nonempty components) in the 1,481 terms, with my own reconstruction of the list and my own code.
   - If there is exactly one, then *any* label family with that shape is forced onto xi/li/a. The "unique fit" then carries no information about these labels, only about the glossary.
   - Also count the label families of that shape in the ZL label pool (837 label types), with and without a PP member.
3. **Null, random term pools:**
   - 2,000 pools of 1,481 word types drawn from the two glossaries' own vocabulary (Alphita + Synonyma all words), length-matched to the strict list.
   - Statistics: P(≥1 triple); P(≥1 triple whose PP exists exactly); P(≥1 triple whose PP + {"", a, e, i, o, u} exists anywhere in the glossary text, mirroring the post-hoc *xixia* step).
4. **Null, random key assignments:** 2,000 letter-shuffled versions of the 1,481 terms (each term's letters permuted, so sizes and lengths are kept), with the same three statistics.
5. **Pictures:** for each picture test in the chain, record whether calls were frozen before labels were joined, whether the observer knew the hypothesis, and the outcome. A picture match counts only if it was a forecast scored before label joining, with a specific target.
6. **Post-hoc steps:** list every one: the family selection, the segmentation, the PA M variant, the terminal *a*, the OCR restoration of *xixia*, and the *ok/or* alias.
7. **Survival rule:** the lead survives only if all three hold.
   - (a) The observed coincidence, including the vowel freedom, has null p ≤ 0.01 in both nulls, *after* multiplying by the label-family multiplicity.
   - (b) At least one fresh, non-discovery prediction is attested in independent text.
   - (c) At least one picture forecast passes with a specific target.
   - Otherwise the verdict is "nothing survives". GPT's own fresh predictions (*lia*, *lixi*, *lixia*, the pair demands) already failed, and the audit re-checks only that those reports are internally consistent.

## Result (`data/out_audit_gpt_xili.json`; revised after review): nothing survives

1. **The requested null, random keys over the same 1,481 terms and the same label pool: a 100% hit rate.**
   - My reconstruction of the list (Alphita 923 + Synonyma 555 headwords + 40 plate names = 1,481, matching GPT) contains **exactly one** PA/PM/PAM triple of distinct components, (xi, li, a).
   - So *every* label family of that shape, with any key, is forced onto xili/xia/xilia. The "unique fit" is a property of the glossary, not a reading of these labels.
   - GPT reports the count ("exactly one distinct-root triple is possible") but does not draw this implication.
2. **Label-pool multiplicity.**
   - My pool is all ZL label word types (837). It differs from GPT's, which required reader agreement and a single locus.
   - It holds 253 PA/PM/PAM families. 22 also have a PP label, on only **4 distinct roots**: d (12, all relying on the label *dd*), or (5), ol (4), ar (1).
   - Restricting to single-locus ZL labels leaves 1 family with PP (root ol). The *or* family drops out because *oror* has two ZL label loci.
3. **Null, random glossary pools** (2,000 pools of 1,481 types from the two glossaries' 25,499-word vocabulary, length-matched):
   - A triple exists in **29%** (23% requiring a P of at least 2 letters, like *xi*).
   - A triple with an exact PP: 0% (0.05% with the ≥2-letter P).
   - **A triple with PP + optional vowel anywhere in the glossary text, which is the claimed coincidence after the post-hoc *a*: 7.0%, or 2.75% with the ≥2-letter P.**
   - A sample of the null hits shows that many are OCR fragments, English editorial words and split forms (e.g. *s/taphis/agria*, *pa/xpo/y*). Real headwords are sparser, so this pool may overstate chance; I have not quantified that.
   - Multiplying by the 4 distinct label roots gives about 0.11–0.28, which fails the registered ≤ .01 gate.
4. **Null, letter-shuffled lexicons:** a triple in 1.05% and PP + vowel in 0.15%; ×4 roots gives 0.006, ×22 families 0.033.
   - My judgement, made *after* seeing it, is that this null is too strict: it destroys the stem-plus-ending morphology (*xili/xilia*) that real glossaries have.
   - Taken at face value it would pass gate (a) at ×4. The verdict does not rest on (a): (b) and (c) fail regardless.
5. **Look-elsewhere.**
   - GPT's report has 1,040 registrations. At least 18 (a keyword lower bound) search keys or names against the Alphita/Synonyma headwords. Among the scripts are jar, animal, zodiac, star, direction and margin key searches.
   - The *xili* chain itself was opened by the 281-label split test that nominated *orar*. It then ran 9 registrations; 3 lexicons; joined and spaced (PA M) variants; 6 trial endings; 9 OCR files for the fourth word; and 2,581 two-sign label keys for the alias.
   - (The "14 other prefixes" were or- candidates that failed reader agreement, not alternative families.)
6. **Fresh predictions:** all failed, as GPT reported.
   - *lia* and *lixi* are unattested as words; *lixia* is absent in all 9 OCRs.
   - The demanded pairs are absent from every reference range.
   - The label-only extension gave only recycled names, and GC gave 0 of 218.
7. **Pictures:** none passes.
   - Calls were frozen before labels were joined, but by an observer who knew the hypothesis (GPT says so).
   - *orar* single-blade: failed. *oram*: 0/4 specific, with location by morphology and spacing only. *orary* red: failed (0/14).
   - The *okam/okor* alias failed both picture forecasts, with 0 or/ok exchanges in 6 reader pairs.
   - Cassia, groundsel and ointment are not identifiable from the drawings.
8. **Post-hoc steps:**
   - the *or-* family selection;
   - the PA/PM/PAM segmentation;
   - the spaced PA M variant;
   - the word-final *a* (from an apparatus line noticed during a source audit);
   - restoring *xixia* from other OCR witnesses after the original OCR dropped it;
   - the *ok = or* alias.
9. **Consistency:** every GPT count I recomputed agrees with mine (1,481 terms, one distinct-root triple). GPT's reporting of its own failures is accurate.

**Verdict: nothing survives.**
- (b) no fresh attested prediction, and (c) no picture forecast passed: these fail outright.
- (a) fails on the glossary-pool null and is borderline on the stricter letter-shuffle null.
- The xili/xia/xilia match is forced by the glossary for any label family of that shape. The fourth term needed a post-hoc ending that a random glossary-sized vocabulary supplies a few percent of the time.

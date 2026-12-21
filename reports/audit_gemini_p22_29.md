# Audit: Gemini campaign, Phases 22–29v4 (registered 2026-11-26, before any scoring)

Request (Casey via conductor): audit Gemini's campaign synthesis (collab/gemini, reports/gemini_findings.md, Phases 22v3–29v4) before anyone cites it.
Count the versions and threshold changes per phase, check that each final version's gates were set before its own data, and rerun the Timm-copying claim with our own code if it holds up so far.
No Gemini code is executed. Only its git history, report text, scripts (read as text) and saved logs/JSON are read.

## Part A: version ledger (from git history and report text)
For each phase 22–29, record:
- the number of versions;
- for each version-to-version change, which gate failed and by how much, and what changed (threshold, null, controls, estimator);
- whether the new threshold was placed inside a gap read off the previous version's control data.

## Part B: were each final version's gates set before its own data? Checks per final version (22v3, 25v2, 26v3, 27v2, 28v2, 29v4)
1. **Order:** the pre-registration commit is strictly earlier than the result commit. The script file at the result commit is identical to the one at the pre-registration commit, or every difference is listed.
2. **Overlap:** the fraction of gate items (natural corpora, generator runs, planted runs) that were already scored in an earlier version, i.e. that the threshold was fitted on.
   - Do the **fresh items alone** satisfy the gates?
   - A gate counts as an out-of-sample validation only on its fresh items.
3. **Voynich leakage:** whether any earlier, failed version computed, logged or saved a Voynich number (a code path that scores VMS outside the gate, or VMS values in its log/JSON).
   - Leakage would mean the final threshold was chosen with VMS visible.
4. **Classification of each final verdict:**
   - **clean:** order OK, no leakage, fresh items pass;
   - **in-sample only:** order OK, no leakage, but the gates pass only with re-used items;
   - **compromised:** leakage or order failure.

## Part C: the Timm-copying claim (Phase 28v2), with our code
Gemini's claim is a "decisive, 100%-powered falsification of Timm & Schinner's flagship `position` 2D vertical eye-jump self-citation model".

**Pre-check, from text only:**
- Which source chooser does Timm & Schinner's shipped configuration use (conf.properties, as distributed)?
- What does Gemini's LinePerm null subtract?
- If the shipped configuration is `page` (copying from a random earlier line on the page, at the same horizontal position with probability 28%), then a statistic built on line t−1 minus a within-page line-permutation null is, by construction, largely blind to that mechanism. In that case the claim, applied to Timm & Schinner's published generator, does not hold.

**Rerun (own code, scripts/vert_copy_audit.py, CPU, 1–2 workers):**

*Units:*
- For VMS (ZL3b-n.txt), a page is a folio's P-lines in order.
- For our Timm Python port, a page is each block of 29 lines.
- For naturals, a page is a block of 29 wrapped lines at about the VMS line length.
- All texts are cut to the VMS paragraph token count, and only interior words are used (not first or last in their line).

*Statistics:*
- **V1 (Gemini's quantity):**
  - For each interior word w on line t, take the word on line t−1 whose character midpoint is nearest (within 6 chars). Compute the triad T = J(w, above) − ½[J(w, above−2) + J(w, above+2)], where J is the Jaccard similarity of glyph-bigram sets.
  - V1 = mean T minus the mean over 40 within-page line permutations.
- **V2 (page-wide same-position copying, the shipped mechanism):**
  - The same triad, taken over all pairs (earlier line s, later line t) on the same page.
  - Minus the same triad with line s drawn from a *different* page of the same text (40 draws). This keeps any static column preference and removes only page-local copying.
  - The null's sd gives z.

*Texts:*
- VMS ZL full;
- Timm port shipped conf (`page`) seeds 101–105;
- Timm port `position` seeds 101–105 (all fresh seeds);
- 10 wrapped naturals (English, Latin, Italian, German, Spanish, Finnish, Turkish, Hungarian, Maori, Shona).

*Gates (before VMS is read):*
- **GV1:** V1 of all 5 Timm-position runs is above the maximum V1 of the naturals. This replicates Gemini's separation.
- **GV2 (power for V2):** ≥ 4/5 Timm-page runs have V2 z ≥ 3 *and* V2 above the maximum V2 of the naturals.
- **GV0:** ≤ 1/10 naturals have V2 z ≥ 3.

*Verdict for the shipped (page) mechanism, only if GV2 and GV0 pass:*
- **"Timm-page-like"** if VMS V2 ≥ the minimum over the Timm-page runs;
- **"natural-like"** if VMS V2 ≤ the maximum over the naturals and z < 3;
- otherwise **"intermediate"**.
- Gemini's claim, extended to the published generator, stands only under "natural-like".
- V1 for VMS is reported against Timm-position, as a replication of Gemini's narrower claim.

**Prediction:**
- GV1 passes; GV2 passes; GV0 passes.
- VMS V1 is far below Timm-position (replicating Gemini).
- VMS V2: uncertain. Gemini's own LinePerm null for VMS (+0.0043) suggests a page-level column similarity that V2 may pick up.

**Overall rule:** the synthesis may be cited for a phase only if that phase is classified "clean" in Part B; for Phase 28, also only within the scope Part C supports.

---
# RESULTS (2026-11-26)

## Part A: version ledger
| Phase | Versions | What failed → what changed | Final threshold source |
|---|---|---|---|
| 22 LexDir | 3 | v1: Gate 2 (Timm 8/10 detected) → v2: estimator fixed (nested M0), shuffled null added, unseen seeds. v2: Gate 2 missed by +0.0046 on one Timm run → v3: **threshold 0.100 = midpoint of v2's gap** (gen max 0.0746, nat min 0.1336) | read off v2 controls |
| 23 SemCo | 1 | passed first time; later "audit correction" folded into the 22v3 commit | pre-set |
| 24 ClassDir | 1 | failed (25/52 naturals) → abandoned; **not in the synthesis table** | — |
| 25 BilinDir | 2 | v1: threshold 0.010 failed the naturals gates → v2: **threshold cut 6× to 0.0016 = midpoint** of v1 gen max 0.0009 / nat min 0.00239 | read off v1 controls |
| 26 LineUnit | 3 | v1: Gate 2 failed by +0.00064 (3/18 Gemini) → v2: **threshold 0.0060 → 0.0100 two-sided**, set in v1's gap. v2: Gate 1A missed by 0.0005 at ρ = 0.15 → v3: **Gate 1A moved to ρ = 0.25** (power gate relaxed) | read off v1 controls; power gate relaxed after failure |
| 27 TriggerSpace | 2 | v1: Gate 0 failed (+0.0227 > 0.015) → v2: **Gate 0 null redefined** (within-page shuffle) and **detection threshold raised from 0.080 to 0.200 = midpoint** of v1's gap | read off v1 controls; null changed after failure |
| 28 Vert2D | 2 | v1: Gate 2 failed (7/26 Timm-page > 0.010) → v2: **threshold 0.0150 = midpoint** of v1's gap; Timm-position promoted to a gate | read off v1 controls |
| 29 BilinAdj-FD | 4 | v1: four gates failed → v2: estimator changed (γ, TOP_V). v2: missed Gates 3/4 by 1–2 corpora and flat H = 25/40 ciphers undetected → v3: **threshold 0.0040 → 0.0022 = midpoint**, and **the cipher power set replaced** (H = 25/40 → H = 10/15/Zipf-25). v3: Gate 1A missed by 0.0004 → v4: **flat H = 15 requirement 3/3 → 2/3** | read off v2 controls; power gates relaxed twice after failures |

In total, 18 versions over 8 phases. Each of the 6 phases in the synthesis passed only on a later version. Every final threshold is the midpoint of a gap read off an earlier version's controls: the immediately previous version in 4 phases (22, 25, 27, 28), and two versions back in 26 (set after v1) and 29 (set after v2). In 3 phases (26, 27, 29) a power gate or null was also changed or relaxed after a failure. Each version was re-run within minutes of the previous failure (e.g. 28v2 pre-registered 33 s after the 28 result commit).

## Part B: gates before data
1. **Order:** for all 6 finals the pre-registration commit precedes the result commit, the script is byte-identical between the two, and every output file's mtime is after the pre-registration commit. ✔ (Commit and mtime order cannot rule out earlier unsaved runs, but nothing suggests any.)
2. **Voynich leakage:** none found. Every failed version's results JSON has `vms: null`, and its log says VMS was held back. The `VMS_Full` / `VMS_CurrierA` / `VMS_CurrierB` keys in those files are *naturals cut to Voynich layouts*, not Voynich scores. ✔
3. **Overlap:** each final threshold was fitted on, and is then re-tested on, mostly the same items:
   - 22v3: 28/43 generators and 40/52 naturals re-used;
   - 25v2: 43/58 and 52/62;
   - 26: 58/73 generators (the 0.0100 threshold was validated on 11 fresh items in v2 and 4 in v3);
   - 27v2: 73/77 generators, and the 62 power streams re-used;
   - 28v2: 81/85 generators, 62/62 naturals;
   - 29v4: 93/101 generators, 62/62 naturals.

   I verified the six final JSON files and logs directly, not only the report text. Every final's VMS values match the report, and the fresh items pass in every final.
   But there are few of them. In 27v2, 28v2 and 29v4 the "new=10/10" naturals are the corpora introduced in 25v2, already scored in those phases' earlier versions, so the fresh items there are 4 generator runs each. Gemini's "0/85" and "0/101" are mostly in-sample.
   Also: "CLEAN NEGATIVE" means below the natural-language range, not zero. VMS is significantly non-zero in 22v3 (Z 6.9), 25v2 (Z 3.8) and 27v2 (Z 7.9, above every generator).
4. **Classification:**
   - **22v3, 25v2, 27v2, 28v2:** clean on order and leakage. The out-of-sample validation is the fresh items only (22v3 and 25v2 have fresh naturals as well; 27v2 and 28v2 have 4 generators each).
   - **26v3 and 29v4:** clean on order and leakage, but the power gate that defines what the negative excludes was relaxed after a failed run. Their stated power is in-sample.
   - **Synthesis claims beyond this:** "every major … mechanism … resolved" over-reaches. Gemini itself classes Currier A as UNINFORMATIVE in 29v4, the flat H = 25/40 ciphers were dropped as undetectable, and Phase 24 failed and is omitted.

## Part C: the Timm-copying claim, with our code (`scripts/vert_copy_audit.py` → data/out_vert_copy_audit.json)
**Pre-check:** Timm & Schinner's shipped conf.properties sets `method.sourceChooser=page` (same-position copying with probability 28%, from a random line among the last ~27 generated). The `position` chooser Gemini calls "flagship" is a non-default option.
- Gemini's own Timm-page runs give +0.0007 to +0.0119, and its VMS value of +0.0029 lies **inside** that range.
- By its own numbers, then, Phase 28v2 does not falsify the published generator. It falsifies only `position`-mode copying from line t−1.

**Rerun (gates passed: GV0 0/10 naturals at z ≥ 3; GV1 5/5 Timm-position V1 above the natural max; GV2 5/5 Timm-page):**

| text | V1 (t−1, line-permutation null) | V2 (page-wide same position, cross-page null) |
|---|---|---|
| 10 naturals | −0.0046 to +0.0077 | −0.0005 to +0.0011 (all z < 3) |
| Timm port, `page` (shipped), seeds 101–105 | +0.0055 to +0.0099 | +0.0019 to +0.0045 (z 3.8–11.4) |
| Timm port, `position`, seeds 101–105 | +0.0230 to +0.0256 | +0.0057 to +0.0075 |
| **VMS (ZL)** | **+0.0022** | **+0.0021 (z 4.0)** |

- **V1 replicates Gemini's narrow claim:** the Voynich has no t−1 vertical copying of the `position` kind (10× below), and is also below every Timm-page run.
- **V2, registered verdict: "Timm-page-like".** VMS V2 is above the minimum Timm-page run (+0.0019), but only just.
- **POST-HOC sensitivity** (`scripts/vert_copy_posthoc.py`), with partner pages drawn from the same section and Currier language:
  - VMS V2 is +0.0017 (z 4.7): below all Timm-page runs and above all naturals, i.e. "intermediate".
  - Within Currier A it is +0.0052 (z 3.9).
  - Within Currier B it is +0.0012 (z 2.4).
  - A and B pages differ in size from the controls, so these are not on the controls' scale.
- **Bottom line:** Gemini's "falsification of Timm & Schinner's vertical-copying mechanism" does not survive for the published configuration.
  - The Voynich shows page-local same-position word similarity above all 10 naturals, about the size of the weakest Timm-page runs.
  - That is *consistent with* page-wide copying. It is not evidence for it, because untested alternatives (page-specific layout or topic effects at fixed positions) are not excluded.
  - The naturals here are wrapped continuous text, not topical pages.

- **POST-HOC 2, layout-matched null (advisor; `scripts/vert_copy_posthoc2.py`).** Partner lines come from another page of the same hand, with the same word count and character length within ±3; 95% intervals by page bootstrap.
  - VMS: **+0.0019 [+0.0005, +0.0035]**; Currier A +0.0048 [+0.0011, +0.0089]; Currier B +0.0015 [−0.0002, +0.0029].
  - Timm-page: +0.0030 to +0.0043 (every lower bound ≥ +0.0015).
  - Naturals: −0.0016 to +0.0004 (all intervals include 0 except Hungarian, which is negative).
  - So the excess is not a line-length artefact. The Voynich sits between the naturals and the Timm-page runs, and its interval overlaps both the low Timm-page runs and the upper ends of some naturals' intervals.
  - The registered "Timm-page-like" rested on a 0.0002 margin and is withdrawn in favour of **intermediate, not evidence for page-wide copying**.

## Citation rule applied (per phase)
| Phase | Cite? | Scope |
|---|---|---|
| 22v3 LexDir | yes, with caveats | VMS below the natural range. Out-of-sample on 15 generators and 12 naturals. VMS is non-zero (Z 6.9) and inside the Timm band, so "no natural-level lexical arrow", not "no arrow". |
| 25v2 BilinDir | yes, with caveats | Below the natural range. Out-of-sample on 15 generators and 10 naturals. VMS Z 3.8 non-zero. |
| 26v3 LineUnit | yes, narrow | The null holds on order and leakage, but the power gate was relaxed (ρ 0.15 → 0.25) after a failure, so the power is in-sample. Excludes ≥ 25% line-echo planting, not 15%. |
| 27v2 TriggerSpace | yes, narrow | Excludes trigger-spaced/continuous streams (a huge gap: 0.025 vs ≥ 0.39). VMS is above every generator, which Gemini reports. Only 4 fresh generator runs. |
| 28v2 Vert2D | **only for t−1 `position`-mode copying** | Does **not** falsify Timm & Schinner's published (`page`) mechanism. Our rerun: intermediate. |
| 29v4 BilinAdj-FD | no, as a cipher exclusion | Power gates were relaxed twice after failures, and flat H = 25/40 was dropped. Cite only as "no adjacency association in Currier B at the natural level; verbose H = 10 and Zipf-25 letter ciphers would have been detected (in-sample)". |
| Synthesis | no | "Every major … mechanism … resolved" over-reaches (Currier A uninformative in 29v4; H ≥ 25 flat ciphers undetectable; Phase 24 omitted). |

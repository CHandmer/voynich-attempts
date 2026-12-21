# Cryptanalytic Consultation Reply — 2026-12-03

*Perspective: Bletchley Park traffic analyst & cryptanalyst. Bottom line first.*

## 1. Current Assessment: Message or Dummy Traffic?

**Plainly: 70% dummy/procedural traffic, 25% non-prose notation or heavily padded cipher, <5% conventional wartime prose cipher.** If Allied shipping depended on this intercept, I would assign a small team to the two surviving cipher escape hatches and tell the Admiralty not to hold a single convoy waiting for prose plaintext.

Why dummy leads:
- **Zero productive word-order syntax.** On unseen word pairs (`Phase 25v2`), `62/62` size-matched natural languages (`>= +0.00177`, median `+0.01690`) and `12/12` word-level homophonic ciphers (up to `H = 8`) are detected; Voynich scores `+0.00035` (`ZL`) and `+0.00007` (`VT`), with powered informative nulls in Currier A (`+0.00019`) and B (`+0.00017`). That matches `W9 = 0.034` bits/pair (Timm `0.038–0.047`; prose `7–9×` higher).
- **98.5% of neural cross-word gain is non-syntactic.** Online causal Transformer attribution (`Phase 32v3`) splits `+1.331` bpw (`ZL`) into `43.1%` folio bag (`+0.574`), `29.7%` 5-role layout (`+0.395`), `17.2%` cross-space first-glyph edge (`+0.229`), `5.5%` near-copy (`+0.073`), and `3.1%` cross-line echo (`+0.041`). Form-disjoint, non-edge within-line gain is `+0.020` (`ZL`) / `+0.051` (`VT`), against `+0.268..+0.536` in natural languages.
- **Constant-key sub-word ciphers are dead.** Continuous-stream *Naibbe* bigram tables (`K = 1, 2, 4`), *Trithemius Ave Maria* (`H = 20`), and CV/CVC syllabic slot tables all trigger `Lag2_OOF` (`+0.072..+0.826`) and/or unseen-pair Correspondence Analysis (`CA_above_edge_unseen = +0.045..+0.253`, singular value `s1 = 0.507..0.764` vs `D0` noise `0.396`). All four Voynich slices (`ZL`, `VT`, `CurA`, `CurB`) hit **exact `0.00000`** (`s1 = 0.375..0.390`), and every constant-key sub-word cipher fails folio clustering (`FJS <= 0.023` vs VMS `0.061`, `Phase 33Av2`).
- **Physical scribal habits drive the loudest anomalies.** Line-end `-m` is a right-margin allograph of `-iin/-r/-l` (`BODY_FULL 21.9%` in CurB dropping to `6.0%` on open-space `PARA_SHORT`, folio-matched `MH_z = -5.01`; `BODY_FULL` squeezed `-0.54` chars shorter while `PARA_SHORT` is `+0.96` chars longer in `-y`, `Phase 34v3`). A `1,411`-parameter generator already passes `11/14` held-out metrics including all four line/paragraph rules.

**If there is a message**, only two classes survive: **(a) a sticky, heavily padded verbose-homophonic cipher (`B4`) with unreliable spaces or heavy nulls**, or **(b) a non-prose shorthand/tabular index** (stereotyped herbal/recipe entries, or meaningful labels amid filler, `E5`).

---

## 2. Three Highest-Value Attacks Next (Ranked)

1. **Rank 1 — Calibrated Verbose/Null/Homophone Solver Using Currier A/B Dual-Key Depth and Stripped Margin Calligraphy.**
   - *Cribs/depth:* Normalize scribal margin noise first (map right-margin `-m` to `-iin/-r/-l`; strip `pos 0` gallows prefixes). Treat Currier A and B shared stems as two encipherment settings over one language, allowing **null affixes and flexible word boundaries**.
   - *Held-out criterion:* Pass blind planted controls (`>= 70%` word accuracy, `0%` FP on `Timm`/`Gen_v1`/shuffles); score ODD folios requiring **both** held-out LM gain above null ceiling **and** decoded word-order `WO_z >= 4.0`.
   - *Honest break odds:* **10–15%** (our only direct path to a text-only reading).

2. **Rank 2 — Blind Crib & Depth Attack on Labels (`E1/E5`: Pharma Jars ↔ Herbal Roots, Zodiac Rings).**
   - *Cribs/depth:* Labels carry `15.96` vs `11.28` bpw and may be meaningful even if body text is filler (`E5`). Pair matching plants/roots across Pharma jars (`f88r–f102v`) and Herbal folios, plus Zodiac month/star rings, using blind visual groupings.
   - *Held-out criterion:* Fit mapping on half the matched pairs/signs; score the held-out half against `1,000` within-hand, within-quire permutations (`p < 0.001`, recall `>= 50%`).
   - *Honest break odds:* **8–12%** (small pair counts, but one verified anchor opens everything).

3. **Rank 3 — Dissect the Remaining `0.19` bpw Inside-Word Lead, `W6` (`z = 13`), and `pos 1` Bench Surge (`+11.2%`, `z = +9.7`).**
   - *Depth:* Three sharp signals beat every unfitted generator: the `0.19` bpw prefix continuation after frequent words, prefix-length agreement without repetition (`W6`), and our `Phase 34v3` `pos 1` `ch-/sh-` surge (`93%` survives `Suf2(w_0)` conditioning in A and B). Test whether one stateful table-pointer rule drives all three, or whether the `0.19` bpw lead holds hidden lexical states.
   - *Held-out criterion:* Split the `0.19` bpw lead into **form-disjoint unseen pairs** vs **local/copy context** on ODD folios, and test whether adding margin-squeeze + `pos 1` + sticky-pointer rules to a `< 2,000`-param generator cuts `> 50%` of the gap and passes `14/14`.
   - *Honest break odds (verdict shift):* **50–60%**.

---

## 3. Wrong or Wasteful Assumptions

- **Treating EVA spaces and line edges as pristine ciphertext.** `Phase 34v3` proves dynamic right-margin squeezing (`-m`) and `pos 0` decoration; fitting raw edges chases ink geometry.
- **Testing only against continuous Bible prose.** A compressed herbal/recipe catalogue lacks prose syntax, and assuming labels equal body text (`E5`) risks ignoring our best cribs.
- **Proposing constant-key ciphers without explaining `BilinDir = 0` and `CA_unseen = 0`.** Any scheme violating both powered zeros is dead on arrival.
- **More censuses or compression races.** Saturated; neither separates cipher from procedure.

---

## 4. Single Measurement That Most Changes My Odds

**Blind cross-folio visual-to-lexical grounding:** have a botanist blind to the text group same-species herbal pages and matching Pharma-jar-to-Herbal roots, then test whether matched non-adjacent folios share rare opening/label words far above same-hand, same-quire non-matches (`p < 0.001` held out). Purely text-internal metrics can be mimicked by stateful procedures or masked by padding; a blind image-to-word link is impossible for dummy traffic. A hit flips me from `70% dummy` to `> 90% message` and gives us our first crib; a powered null pushes me past `85% dummy`.

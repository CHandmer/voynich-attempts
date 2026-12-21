"""Compact ontology of every encryption / representation scheme considered, with its CURRENT verdict.
Merges the 2026-11-29 hypothesis review (site/data/review.json) with the leaf changes recorded since
(reports/review_update_2026-12-04.md, reports/review_update_2026-12-06.md, NOTES 2026-12-06..08).
-> site/data/schemes.json (shown at the top of the Hypotheses tab)."""
import json, pathlib, datetime
R = pathlib.Path(__file__).resolve().parents[1]
V = json.load(open(R / "site/data/review.json"))
G = {l["id"]: l for l in V["leaves"]}
LABEL = {g["key"]: g["label"] for g in V["grades"]}

# (id, short name, how it was tested, current grade key, what changed since 11-29 or None)
FAM = [
 ("1. Written directly: the glyphs spell a language", "A glyph or glyph group stands for a letter, sound or syllable of a real or made-up language.", [
  ("A1", "Plain alphabet, European language", "glyph entropy (h2) and word profile vs about 150 texts", None),
  ("A1b", "Plain alphabet, other known language", "h2 across a 100-language Bible survey; word doubling vs 103 Bibles", (None, "2026-12-09: no doubling grammar (plural or intensive) behind most adjacent repeats; adjacency index 1.2 vs 4-10 in Indonesian and plants. A device confined to a few words (chol, qokeedy ...) is not excluded.")),
  ("A2", "Syllabic / one word = syllables (e.g. tonal language)", "syllable-stream statistics, pinyin, Vietnamese, CV languages", None),
  ("A3", "Natural language, by-ear spelling plus fillers", "8-statistic port-language ranking with a misspelling transform", None),
  ("A4", "Verse; lines are verse lines", "line-position and word-pair statistics vs verse", None),
  ("A5", "A language outside our corpora (Cuman, Georgian, Circassian ...)", "none", None),
  ("A6", "Glyphs behave like sounds (vowel/consonant)", "adjacency vowel split, phonotactic search", None),
  ("C1", "Constructed or philosophical language (category marked in the word)", "start/end mutual information, label-group affixes", None)]),
 ("2. Letter-level cipher: a plaintext letter becomes one or more glyphs", "The cipher changes the spelling but keeps word identity, roughly.", [
  ("B1", "Simple substitution, Latin-script language", "relabelling-invariant statistics; LLM decoder on planted ciphers", None),
  ("B1b", "Simple substitution, any other language", "relabelling-invariant statistics", None),
  ("B2", "Key-varying (Vigenere, periodic, rotor)", "entropy direction, periodicity with power", None),
  ("B3", "Homophonic (several glyphs per letter)", "homophonic solver with planted controls in each language", None),
  ("B4", "Verbose cipher with nulls and homophones", "26x23 forward grid; frozen solver on the VMS by Currier language and hand (Gemini, Phase 35/36); 24 cipher plants on the census", ("disfavoured", "2026-12-04: the frozen solver found nothing in any of the 4 units; plants miss the junction and length rows. Covered: plain verbose, and verbose + homophones + 5% nulls in 3 languages.")),
  ("B8", "Spaces placed by the cipher (re-cut plaintext)", "word profile, held-out rule search", None),
  ("B9", "Per-page or affix-keyed keys", "persistence of page head words; affix-as-key tests", None),
  ("B11", "Written backwards", "junction direction test", None),
  ("B12", "Steganography (message in a few features, rest filler)", "homophonic solver on feature streams", None),
  ("B13", "Anagrammed words or vowels removed", "forward transform grid", None),
  ("B14", "Transposition (letters or words reordered)", "none (argued against from h2 only)", None)]),
 ("3. Word-level code: a word or word part stands for a plaintext word or concept", "Codebooks, nomenclators, abbreviation systems, number codes.", [
  ("B5", "Nomenclator / codebook / slot table, with heavy filler", "transform grid part 2; genetic slot-cipher searches; 36 padded codebooks on the census; heavy-filler solver (GPT); MCMC word-dictionary solver", ("underpowered", "2026-12-06/10: plain codebooks miss the junction, length and line-reuse rows by 5-9 floors; the heavy-filler solver FAILED its plant gate (0/24 keys); the MCMC dictionary solver recovers a plain word key only with a same-book language model and FAILED its gate (0/12), so no tool can open this family.")),
  ("B6", "Whole-word code read at sight", "word profile on about 150 texts; MCMC word-dictionary solver (gate failed, not run on the VMS)", None),
  ("B7", "Abbreviation or truncation (many-to-one)", "word profile; Latin scribal-abbreviation test (15 cells)", ("disfavoured", "2026-12-06: Latin abbreviation 0/15 cells; length agreement (W4) never reached.")),
  ("B10", "Numbers or number tables (astronomical, calendrical, counts)", "word profile on number streams; zodiac labels; f57v/f66r sign lists: counting-order and Greek-numeral tests", ("disfavoured", "2026-12-07/09: f57v ring 3 is a 17-sign sequence; ring 1 and the f66r column reuse it with no counting order (p = 0.77) and no Greek-style tens-units order (p = 0.41). The special signs occur nowhere else. Single-letter words are not numerals (5 and 10 never stand alone, p = 5e-5). Ring 3 is not the first 17 letters of any of 129 alphabets, in numeral or traditional order (best Armenian, p = 0.15)."))]),
 ("4. No message: a procedure made the text", "Text produced by a method, with no plaintext behind it.", [
  ("D1", "Table and grille (Rugg)", "generator shootout, periodicity, census", None),
  ("D2", "Self-citation, copy and modify (Timm & Schinner)", "six-statistic profile, scorecard, census", ("disfavoured", "2026-12-06 (worse): overshoots word order and near-copies; lacks the junction and length coupling.")),
  ("D3", "Other published generators", "scorecard, word profile", None),
  ("D4", "Some meaningless procedure (the family)", "6 joint generators; Dstream, Dshape (fitted); a 9-rule small-rules model; census yardstick", ("underpowered", "2026-12-06/07: every generator built misses the joint neighbour profile (Dstream 0/5, Dshape 0/5, small rules 0/5); registered generator cap reached. Not shown impossible.")),
  ("D5", "Glossolalia or fluent improvisation", "none", None)]),
 ("5. Mixed, or tied to the pictures", "Part meaningful, part filler; or words that name what is drawn.", [
  ("E5", "Labels meaningful, body text filler (or the reverse)", "none directly", None),
  ("E1", "Herbal text or labels name the plant drawn", "image similarity vs text similarity; pharma-to-herbal rare-word sharing (ZL replication)", ("disfavoured", "2026-12-04: no exact shared names on 30 pharma-herbal pairs (p = 0.82); open for variant spellings.")),
  ("E2", "Zodiac labels name signs, months, stars, degrees", "sign-confined words, variant-name search", None),
  ("E3", "The star drawings record a real sky", "star spacing vs 15,000 sky windows", None),
  ("E4", "Pages carry topics", "co-locality and block-stratified topic tests", None)]),
]
FACTS = [
 ("F1", "Two systems (Currier A and B), tied to scribal hands", "supported"),
 ("F2", "Lines are real units with marked starts", "supported"),
 ("F3", "No detectable word-identity order; neighbouring words are coupled at the glyph and shape level (junction, length, affix length, line reuse)", "supported"),
 ("F4", "The glyph-level anomaly comes from how words are built, short-range", "supported"),
 ("F5", "The transcription is good enough for these results", "supported"),
 ("F6", "Page order and copying slips", "disfavoured"),
]
rows = []
for fam, desc, leaves in FAM:
    L = []
    for lid, name, how, upd in leaves:
        g0 = G[lid]["grade"]; g = (upd[0] or g0) if upd else g0
        L.append(dict(id=lid, name=name, how=how, grade=g, label=LABEL[g], was=None if not upd or g == g0 else LABEL[g0], change=upd[1] if upd else None))
    rows.append(dict(family=fam, desc=desc, leaves=L))
tally = {}
for f in rows:
    for l in f["leaves"]: tally[l["label"]] = tally.get(l["label"], 0) + 1
out = dict(updated=str(datetime.date.today()), title="Scheme map: every way the text could encode something, and where each stands",
           intro=["One line per scheme. 'How tested' names the instruments; the full evidence is in the hypothesis review below (2026-11-29) and the dated updates. Where a verdict changed after 11-29, the change is shown.",
                  "Odds (lead's judgement, 2026-12-08): about 37% that there is a message, 63% meaningless procedure. If it is a message, the least-excluded classes are word-level codes with heavy filler (family 3: no tool we have can open them) and mixed systems (family 5: barely tested). Untested languages written letter by letter (A5) remain formally open, but the glyph statistics argue against any letter-by-letter spelling."],
           grades=V["grades"], families=rows, facts=FACTS, tally=tally)
json.dump(out, open(R / "site/data/schemes.json", "w"), indent=1)
print("ok", sum(len(f["leaves"]) for f in rows), "schemes", tally)

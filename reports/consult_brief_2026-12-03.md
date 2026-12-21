# Consultation brief, 2026-12-03: the Voynich as a wartime intercept

Casey's framing: *treat this as a WW2 cipher we must break to save Allied shipping.* No academic caution about "maybe it's meaningless". Assume there is a message, and that a sound attack exists. What would Bletchley do next with what we know? Equally, say plainly if the traffic is dummy.

## The traffic
- Beinecke MS 408. About 38,000 word tokens and 8,000 types in EVA transliteration (Takahashi IT2a; Landini-Zandbergen ZL3b). Vellum carbon-dated 1404-1438.
- Illustrated sections: herbal, astronomical/zodiac, "balneological" nymphs, pharmaceutical jars, star/recipe pages.
- Two "dialects" (Currier A/B), correlated with scribal hands and sections.
- Our OCR of the scans is much worse than the published transliterations. Work on ZL/Takahashi.

## What is measured (held-out, falsifiable; details in NOTES.md of each repo)
1. **Low entropy, rigid words.** Character h2 is about 2.15 bits (European languages 3.0-3.4). Words follow a slot grammar (prefix-core-suffix).
2. **Predictability scoreboard** (bits/word on held-out test pages, 3,775 words):
   - A named, interpretable model (23 rule groups: within-word n-grams, previous-word junctions, page/line "glyph climate", near-copies of the previous word, word-pair table, line position, dialect) scores **10.55**.
   - One transformer scores 10.53, so the named model is at parity with it.
   - A 4-transformer ensemble scores 10.35; the ensemble mixed with the named model scores 10.25. So 78% of the learnable structure is "named".
   - **Located remainder:** the named model already matches the ensemble on how each word STARTS. The whole 0.19 bits/word lead sits inside words: how a common prefix continues, mostly after a frequent previous word.
     - Count tables, whole-word lexicons, order-5/6 spelling models, word classes and pair-specific crosses all fail to capture it.
     - Averaging the named model doesn't help, since its refits barely vary.
3. **Local "glyph climate":** glyph frequencies drift page to page and line to line.
   - Timm & Schinner's self-citation generator reproduces this, and so does a sticky homophonic cipher. Natural texts and unstandardised orthographies don't.
   - Crossed calibration (cipher vs copying procedure) failed its validity gates, so **cipher vs procedure is undecided**.
4. **Pattern census** (about 77 rows, each against size-matched nulls and natural/generator controls):
   - **No row is Voynich-specific under the registered rule.** Every pattern is reproduced by at least one generator, apart from paragraph-level rows no generator models.
   - **W6:** neighbouring words agree in prefix *length* (z 13) without repeating the prefix (repeat ratio 1.05). This is above every unfitted generator.
     - A fitted "prefix-length habit with avoidance" gets most of W6 and the repeat ratio, but has no mechanism for the suffix-length agreement (W8, z 5.5) or the last-glyph/first-glyph junction (W3, z 23) that the same neighbours show.
   - **W9:** the previous word predicts the next word's body at 0.034 bits/pair. Bible prose is 7-9x higher at matched coverage. Timm's generator is 0.038-0.047.
     - **Word order carries far less information than in any prose language, about as little as a self-copying generator.**
   - Line effects: the first word of a line is longer, and line-start glyphs are special (shared by real verse).
5. **Labels and plants:**
   - Hromada's 2021 name keys transfer to held-out labels only at the rate of ordinary Voynich words.
   - The 2026 "Built with Claude Code" Latin glossary has no Latin word order (p = 0.34; the power check would catch a glossary even 25% right).
   - Hauer & Kondrak's "Hebrew" language ID reduces to word length under a Currier-style transcription; EVA gives Arabic.
6. **Our current odds** (subjective): natural language under some encoding about 20%; meaningless/procedural generation about 35%; "a secret third thing" about 45% (e.g. a verbose/positional cipher, a constructed or notational system, a glossolalia-like habit).

## What has NOT been tried, or was tried weakly (as far as I know)
- A crib-based attack, as Bletchley would: plant names on herbal pages, star names on astronomical pages, zodiac month labels (the month names in a later hand are already readable). One weak test only.
- A verbose cipher hypothesis (each plaintext letter = 1-3 Voynich glyphs, word = a syllable or a letter group), tested by search with held-out pages.
- Exploiting the A/B dialect split as two "keys" over the same underlying language.
- Using page-level repetition, such as the same plant on two pages or the same star/label lists, as depth (the WW2 sense).

## Questions for you
1. As a cryptanalyst with this dossier, what is your **current assessment**: message or dummy traffic? If a message, what class of system?
2. What are the **three highest-value attacks** to run next, ranked? For each give the cribs or depth it exploits, the falsifiable success criterion on held-out pages, and an honest estimated chance of a break.
3. Which **assumptions in our programme are wrong or wasteful**? Where are we fooling ourselves?
4. What **single measurement** would most change your odds between "message" and "dummy"?

Be concrete and blunt. Cite numbers. About 600-900 words.

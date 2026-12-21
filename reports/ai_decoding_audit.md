# Audit of AI-mediated Voynich decoding claims

Compiled 2026-12-02 by a research subagent working from public web sources only. No code from any claimant was run. PDFs were saved under `~/nvme-8tb-3/VoynichManuscript/ai_audit_dl/<claim>/` and read as text with `pdftotext`. Most came via WebFetch; two (Reddy & Knight from aclanthology.org, Turenne from arxiv.org) were fetched with `curl`, using the User-Agent "ScienceAudit/0.1".

**Scope.** This covers claims where AI, ML or an LLM did real work: neural or statistical NLP, evolutionary search, topic models and embeddings, or an LLM that produced, checked or endorsed a reading. Claims made without AI (Cheshire, Gibbs, Bax, Hannig, Matarrese, Greshko's Naibbe) are out of scope, except where an AI-mediated test scored them.

**Verdict scale (Part A only).**
- **testable (fixed mapping published):** a frozen artifact maps transliteration to plaintext with no per-word choice.
- **partially testable:** the procedure is published but the key is not, the mapping has context-dependent options, or only a language-family or "is it language" claim is made.
- **not testable:** the claim rests on per-word choices or free LLM translation, or no artifact exists.

**Status labels.** "Refuted" means a held-out or controlled test failed it. "Unrefuted but untestable" and "testable, not yet tested" mean what they say.

**Source quality.** Several web pages that summarise "AI Voynich claims" look machine-generated and contain fabrications. One example is a nonexistent "Timm & Schinner arXiv 2401.00039"; another is a wrong ACL ID for a "2019 Kondrak paper". Nothing below rests on those two sources. A few details do come from secondary fact-check pages of mixed quality (neuralgrimoire.com, voynichswarm.com): A12's dates, B5, and the dead Zenodo record. Those items, and anything else not verified at a primary source, are flagged.

---

## Summary table

### Part A: claims of a reading, a language, or a language-like property

| # | Claim (who, when) | AI method | Claimed language or reading | Fixed key? Held-out test? | Verdict | Status |
|---|---|---|---|---|---|---|
| A1 | Hauer & Kondrak, TACL 2016 (press coverage 2018) | Statistical language ID over 380 UDHR languages, then a character-LM substitution solver (Viterbi/ILP) and an anagram decoder | Hebrew, as a substitution with letters within each word in alphabetical order (alphagrams) | Procedure published, key not. No held-out test | partially testable | Criticised. Schwartz 2026 found its fixed-rule anagram test uninformative for Hebrew and Arabic and rejected four European languages |
| A2 | Reddy & Knight, LaTeCH 2011 | Two-state HMM trained with EM; character and word statistics | The script may be an abjad (no vowels written) | No reading. Claim is about structure | partially testable | Hypothesis. Schwartz 2026 tested consonantal readings: none survive |
| A3 | Hromada, arXiv 2107.05381 (2021) | Evolutionary (genetic) search for a substitution | Zodiac labels, read reversed, are feminine names, Hebrew (best fit) or Slavic | **Full chromosome printed.** Optimised on its own target; no held-out test | **testable (fixed mapping published)** | Testable, not yet tested. The author says any long name list can be fitted |
| A4 | Zelinka, Lara, Windsor & Lozi, *Applied Soft Computing* 138 (2023) | Deep learning and soft computing for glyph-shape similarity against other scripts | The glyphs look most like Khojki (Indian scripts); not a reading | No reading | partially testable | Criticised: figures use words that are not in the manuscript (a transliteration conversion error) |
| A5 | Sterneck, Polish & Bowern, arXiv 2107.02858 (2021) | Topic models (LDA, LSA, NMF) | Topics track illustration section and scribe, so the text is "meaningful" | No reading. Code public | partially testable | Unrefuted, but a scribe or self-citation confound is not excluded |
| A6 | Perone blog (2016); WordLift/Volpini blog | word2vec and fastText embeddings, t-SNE | Clusters; speculation that the script is syllabic or logographic | No reading | not testable (as a decoding claim) | One reader could not reproduce Perone's results |
| A7 | quimqu, Voynich Ninja forum (2 Jul 2025) | Small nanoGPT models trained on Voynich and control texts | Voynich is "likely not a natural-language encoding" | No reading. Procedure described | partially testable | Unreviewed. A tokenisation confound is plausible |
| A8 | Ardıç, turkicresearch.com PDF (28 Apr 2025) | ChatGPT asked to compare and rank published theories | ChatGPT "finds" his Old Turkic reading strongest | The AI is used as a judge. The reading itself is per-word | not testable | The AI step has no evidential value. The Old Turkic theory was previously rejected (Wikipedia) |
| A9 | Turenne, arXiv 2609.20835 (2026) | ChatGPT 5.x for frequency-rank letter conversion (39 prompts); ChatGPT and other models to identify plants | Converting to 13 languages gives no comprehensible text; consonantal (Hebrew/Arabic-like) profile; the text is a "pastiche" (generative grammar) | No reading. Plant-ID table in a supplement | partially testable | Mostly a negative result. LLM-supplied letter frequencies are unreliable |
| A10 | scott-schechter/voynich-decoded, GitHub (Mar 2026) | "Built with Claude Code" | Bilingual Latin-Occitan (+Hebrew) pharmaceutical manual; 87.8% of tokens "decoded" | **Frozen 3,648-entry EVA→gloss table + deterministic `decode.js`.** Glossary built on the whole corpus | **testable (fixed mapping published)** | Testable, not yet tested. Coverage is not accuracy |
| A11 | denoflore/ZFD (Zuger), GitHub (Feb–Nov 2026) | Character map co-authored by "Claude Opus 4.5"; "adversarial AI validation" by Gemini; commits by Codex | Croatian Glagolitic pharmaceutical shorthand | Rule map has multi-valued and optional expansions. A "frozen lexicon" blind test is reported but the file was not located | partially testable | Self-reports that no page meets its own translation gate |
| A12 | Infinity Explorers viral story (31 Mar 2026) | Unnamed "custom-trained LLM" | A designed language with a base-12 pattern; about 30% decoded; an apocalyptic "warning" | Nothing published | not testable | Unsourced. No team, paper or code |

### Part B: AI-mediated tests that claim no reading (for comparison)

| # | Who, when | Role of AI | Result |
|---|---|---|---|
| B1 | M. D. Schwartz, "How the Voynich Manuscript was written", preprint dated 1 Oct 2026 (bootloops.ai) | Funded by Anthropic. The PDF says "Some content remains AI-generated" | 130 hypotheses scored held-out on half of each scribe's pages; none survive. Hauer-Kondrak fixed-rule anagram: uninformative for Hebrew and Arabic |
| B2 | Savirinc/voynich-ai-cryptolinguist, https://github.com/Savirinc/voynich-ai-cryptolinguist (status 1 Nov 2026) | Claude as research assistant; an LLM hypothesis agent and a neural decipherer, both negative | Pre-registered, sha256-locked rules; 15 leaves held out; "No decipherment claimed yet" |
| B3 | https://voynichswarm.com/ (25 Nov 2026) | Agent swarm (Claude Code and others) | 0 of 34 hidden pages read |
| B4 | Workwrite-Niidome/voynich-manuscript-analysis, https://github.com/Workwrite-Niidome/voynich-manuscript-analysis (2026) | Multi-agent Claude Opus 4.6 | Structural claims only; "No claim of decipherment is made" |
| B5 | "Mollick / Claude agents: 211 techniques" (Sep 2026) | Claude agents | Reported negative. **Not verified at primary source** (the X post returned a paywall) |

---

## Part A: one section per claim

### A1. Hauer & Kondrak (2016), "Decoding Anagrammed Texts Written in an Unknown Language and Script"
- **Where:** *TACL* 4:75–86, https://aclanthology.org/Q16-1006/ . Press in Jan–Feb 2018 (Smithsonian, Atlas Obscura, Times of Israel, Artnet) framed it as "AI".
- **Method:**
  - Three ciphertext language-ID methods over 380 UDHR languages:
    - character frequency, which ranked Mazatec first;
    - "decomposition pattern", which ranked Hebrew first (Bhattacharyya distance 0.020; Malay in Arabic script second at 0.048);
    - trial decipherment, which put Hebrew and Esperanto near the top but was "sensitive to parameter changes".
  - Then a substitution solver (Viterbi decoding with character language models; integer programming for the key) plus an anagram decoder, under language models of 5 languages.
- **Data:** 43 pages of Currier-B text from Reddy & Knight, 17,597 words, in the 35-symbol Currier alphabet. Decipherment was run on the first 10 VMS-B pages and on the first 72 herbal words.
- **Reading:** Line 1 of f1r gave a Hebrew string that a native speaker judged "not quite a coherent sentence". After "a couple of spelling corrections", Google Translate gave "She made recommendations to the priest, man of the house and me and people." Isolated herbal words were also offered: 'farmer', 'light', 'air', 'fire'.
- **Checkable:**
  - The procedure is fully described. Software is pointed to on the author's page; we did not confirm it is still available.
  - The **letter key is not printed.** Only the alphagram order of the Currier alphabet (`4BZOVPEFSXQYWC28ARUTIJ3*GHK69MDLN5`) and the line-1 output are given.
  - The "80%" in-vocabulary statistic is not a held-out accuracy, and the key was not frozen and scored on other pages.
- **Rebuttals:**
  - The authors themselves: results are either "tantalizing clues" or "artifacts of the combinatorial power of anagramming and language models".
  - Zandbergen (voynich.nu/misc/misc_01.html):
    - the results hold strictly for the Currier transcription and the B language only, yet the showcase line is from a Currier-A folio;
    - 35 symbols are mapped to 22 Hebrew letters with no account of the surplus;
    - the anomalously low bigram entropy is left unexplained;
    - the trial-decipherment ranking depends on parameters.
  - Schmeh, Pelling and Hermes (Klausis Krypto Kolumne, 5 Feb 2018, https://scienceblogs.de/klausis-krypto-kolumne/2018/02/05/voynich-manuscript-errrm-no-not-really-sorry-but/): the substitution-plus-anagram assumption is "probably wrong", and anagram decoding has enough generative capacity to make sense out of almost any input.
  - Schwartz (2026, B1) scored fixed-rule anagramming held-out:
    - Latin, Italian, German and English are rejected by 2.2–5.0 bits per word;
    - "A Hebrew reading fails only the language ranking", and Arabic passes, but so does an Arabic reading of disguised German and English texts, so the test is **uninformative for Semitic languages**;
    - a simple Hebrew substitution falls 2.8 bits per word short.
- **Verdict: partially testable.** The pipeline is reproducible in principle, but no frozen key exists to apply to held-out pages, and the published reading was hand-corrected before translation. Status: criticised, not refuted for Hebrew; the best existing held-out test lacks power for Hebrew.

### A2. Reddy & Knight (2011), "What We Know About The Voynich Manuscript"
- **Where:** LaTeCH 2011, pp. 78–86, https://aclanthology.org/W11-1511/
- **Method:** Unsupervised two-state bigram HMM trained with EM, plus entropy, Zipf, word-length and predictability statistics.
- **Claim:** The HMM does not split vowels from consonants. One state generates the last character of every word and the other state the rest ("the word grammar is a∗b"). A two-state HMM learns a similar split on Arabic without diacritics and on English with vowels removed, and devowelled scripts share the VMS's binomial word-length distribution. "The VMS script may be an abjad." Word statistics look language-like overall.
- **Checkable:** The procedure is fully reproducible. There is no reading.
- **Critique and tests:** Schwartz 2026 cites it as the motivation for consonantal readings and finds none survives held-out testing in 18 languages (Hebrew is nearest, 2.1 bits per word short).
- **Verdict: partially testable.** It makes a structural prediction (an abjad-like HMM split) that can be checked, but proposes no mapping.

### A3. Hromada (2021), "Can Evolutionary Computation Help us to Crib the Voynich Manuscript?"
- **Where:** arXiv 2107.05381 (cs.CL), not peer-reviewed.
- **Method:** A genetic algorithm searches for a monoalphabetic substitution over the 19 EVA letters present.
  - The fitted set (the "Calendar") is **all 264 distinct label types** (290 tokens, Takahashi transliteration) on the Zodiac folios f70v2–f73v; the list is at wizzion.com/thesis/simulation0/calendar.uniq.
  - The crib is a list of feminine names. Fitness is the total length of labels that land exactly on a crib entry. Tokens are optionally reversed first.
  - The key applies per raw EVA character, with c, h, i and n mapped separately, not as ch or ii glyph units.
- **Claim:** Reversed reading fits best. With the Hebrew women's-name crib (283 names), 14 labels read as Hebrew names; some, such as "galina" ('torch'), are linked to plant drawings.
- **The published Hebrew mapping** (p. 15, a table image transcribed by us):
  - **Rule:** reverse each EVA token, then map
    `a→י  c→ה  d→ד  e→י  f→נ  g→ע  h→נ  i→ר  k→נ  l→ל  m→ב  n→ב  o→ה  p→צ  q→מ  r→ד  s→ת  t→ל  y→ג`
  - Letters with no published value: b, j, u, v, x, z.
  - **Hand check:** this reproduces all 14 published examples. okam→בינה, otaly→גלילה, okaly→גלינה, oky→גנה, ched→דינה, otald→דלילה, orara→ידידה, salal→לילית, opalg→עליצה and otainy→גברילה all come out as stated.
  - One inconsistency: the prose says otaly = "Galina", but the mapping gives גלילה (Galila), and okaly gives Galina.
- **Slavic mappings** (Table 1, applied to reversed tokens). Fitness-240 run 5, for EVA `a c d e f g h i k l m n o p q r s t y`: `i k t n a k f l k l m e a j g r i n a`. A second fitness-240 run: `i s t n s k n l k l m e a j I r i n a`.
- **Held-out:** none. The key was optimised on every Zodiac label. The 14 names are its hits within that fitted set, and the other roughly 250 Zodiac labels are in-sample misses. Footnote 10 says cribs "as absurd as list of modern american names or enochian" also gain fitness.
- **Rebuttals:** none found in print beyond the author's own caveats ("Everything else is ... just a speculation").
- **Verdict: testable (fixed mapping published).** The Hebrew key is a complete deterministic function on 19 EVA letters. It can be frozen and applied to labels outside the Zodiac, which it never saw, and scored against control cribs. Status: testable, not yet tested.

### A4. Zelinka et al. (2023), "Softcomputing in identification of the origin of Voynich manuscript by comparison with ancient dialects"
- **Where:** *Applied Soft Computing* 138, https://doi.org/10.1016/j.asoc.2023.110217 . A 2019 precursor exists. *Paper not read in full*: the method and claim below come from abstract fragments, Wikipedia and the forum thread.
- **Method:** Deep learning and classical similarity measures that compare Voynich glyph shapes with alphabets of other scripts, mainly Indian ones.
- **Claim:** Closest resemblance is to Khojki. The authors frame this as a research direction, not a reading.
- **Rebuttals** (Voynich Ninja thread 3972, https://www.voynich.ninja/archive/index.php/thread-3972.html):
  - Zandbergen (8 Oct 2023): the words in the figures "do not exist in the MS". An FSG transliteration was read as Currier and then converted to EVA, so for example `cthor` became `nshor`. He reports raising this with the authors after the 2019 paper.
  - Others: glyph-shape similarity says little about language; the GitHub link was broken.
- **Verdict: partially testable.** Only a visual-similarity claim is made, and it rests on a reported transliteration error. No mapping exists.

### A5. Sterneck, Polish & Bowern (2021), "Topic Modeling in the Voynich Manuscript"
- **Where:** https://arxiv.org/abs/2107.02858 . Code at https://github.com/rachelsterneck/voynich-topic-modeling . *Paper not read in full*: summary from the abstract and search results.
- **Method:** LDA, LSA and NMF on chunked "documents".
- **Claim:** Topics align with illustration sections and Currier hands, which is taken as support for meaningful text. The authors note this assumes a word keeps a consistent meaning throughout the manuscript.
- **Critique:** No dedicated rebuttal was found. The obvious alternative is that topics track scribe and self-citation vocabulary drift (Timm and Schinner; Timm 2026 attributes the vocabulary-illustration link to writing order). Schwartz 2026 finds only "a faint dependence of word choice on subject".
- **Verdict: partially testable.** The test is whether section prediction survives controls for scribe and for a meaningless generator. There is no reading.

### A6. Embedding analyses (Perone 2016; WordLift/Volpini)
- **Where:** blog.christianperone.com/?p=2974 (word2vec, t-SNE and DBSCAN on EVA); wordlift.io/blog/en/unraveling-the-mystery-of-the-voynich-manuscript/ (embeddings compared with 15th-century Italian).
- **Claims:** Two clusters; star-name words checked for clustering; speculation that the script is syllabic or logographic.
- *Posts not read directly*: summary from search results.
- **Critique:** Blog comments reportedly flag t-SNE artefacts, and one reader could not reproduce the results. A Voynich Ninja post (printthread tid=138) reportedly says that one of these blog posts omits its methodology; which post was not confirmed.
- **Verdict: not testable as a decoding claim.** These are exploratory visualisations with no mapping.

### A7. quimqu, nanoGPT experiment (Voynich Ninja thread 4785, 2 Jul 2025)
- **Where:** https://www.voynich.ninja/archive/index.php/thread-4785.html . The post is stamped "02-07-2025"; the forum prints dates DD-MM-YYYY, as thread 3972's "25-03-2023" shows.
- **Method:** About 1.1M-parameter nanoGPT models trained on about 11k words each of Voynich (EVA, CUVA) and of controls (Latin, English, Esperanto). The poster counts the fraction of generated word bigrams and trigrams found in training.
- **Claim:** Voynich models reproduce almost no n-grams, so the text is likely not a natural-language encoding.
- **Critique:** Replies are behind a login. A plausible confound is word segmentation and the high type-token ratio with variant spellings, which makes exact n-gram reuse rare regardless of meaning. A generator control (self-citation text) was not run.
- **Verdict: partially testable.** The procedure is clear and cheap to replicate with a meaningless-generator control. It is unreviewed.

### A8. Ardıç, "The Code Is Deciphered. The Answer Is Evident! How Does AI Assess the Findings..." (28 Apr 2025)
- **Where:** turkicresearch.com/files/articles/2071.pdf
- **AI role:** The author asked ChatGPT to compare his Old Turkic papers with Cheshire, Bax and others, and reproduces two ChatGPT-written "articles" ranking his work strongest. He describes steering which articles were compared.
- **Checkable:** The AI contributes no mapping or reading, only an endorsement produced by prompting. The underlying ATA alphabet reading (2018–2023) is per-word phonetic matching and was not audited here.
- **Rebuttal:** Wikipedia records rejection by *Digital Philology* (2019) and Koen Gheuens' comparison of the method to goropism. LLM "assessments" are prompt-dependent and carry no evidential weight.
- **Verdict: not testable.** The AI step is an LLM opinion, not a test.

### A9. Turenne (2026), "A Generative Grammar Underlying the Voynich Manuscript, the Pastiche Hypothesis: Evidence from Large Language Models"
- **Where:** arXiv 2609.20835. Uses the author's own glyph transliteration (A1, A2, ...).
- **AI role:**
  - ChatGPT (version 5.0 per §6.2) is asked for the 12 most frequent letters of 13 medieval languages, then to convert a folio-87 passage by rank and spot words (39 prompts).
  - ChatGPT, Gallica WISE and Google tools suggest plant identities, mapped to Pseudo-Apuleius (131 plants).
- **Claim:** The rank conversion gives incomprehensible text in every language (Assumption 8). Tokens behave like consonantal scripts. Overall the text is a structured imitation (pastiche) generated by a grammar.
- **Checkable:** The rank-substitution result is a negative claim, and a weak one: a frequency-rank substitution is known to fail even on real ciphers, and LLM-supplied letter frequencies are not a reliable corpus statistic. The plant-ID table (supplement) is checkable against botany.
- **Verdict: partially testable.** No reading. The plant list could be scored against independent botanical identifications.

### A10. scott-schechter / voynich-decoded (GitHub; initial public release 24 Mar 2026, latest seen `71f2f3c`, 26 Mar 2026)
- **Where:** https://github.com/scott-schechter/voynich-decoded (accessed 2026-12-02).
- **AI role:** The README states "Built with Claude Code (Anthropic)".
- **Claim:** A bilingual Latin-Occitan pharmaceutical manual with a Hebrew/Kabbalistic register. "87.8% of 37,886 tokens decoded" against a "2.1% random baseline". Also an 18-form NOCERE paradigm.
- **Mapping:**
  - `publication/01-cipher-system.md` describes a positional, multi-valued glyph cipher with vowel stripping and nulls; for example, final `aiin`=UM, and the gallows cth/ckh/cph/cfh are always null.
  - The executable artifact, `decode.js` (read as text, not run), is a **deterministic whole-token lookup**. It loads `GLOSS` from `tools/glossary-export.js` (3,648 entries) and reads `tools/eva-data/eva_takahashi.txt`.
  - `GLOSS` is a flat object mapping each EVA token to exactly one gloss string, with no alternatives. Examples: `daiin`→OLEUM, `chedy`→DEUS, `chol`→DAT, `kooiin`→BORAGO. It strips markup, looks the token up, retries once with the four gallows removed, and otherwise outputs `[word]`.
- **Held-out:** The glossary was built on the same corpus. `publication/11-criticisms-and-responses.md` reports odd/even-folio "held-out coverage" of 80.7% and 79.2%, but coverage measures whether a token has a gloss, not whether the gloss is right. With heavy vocabulary overlap between halves, coverage stays high for any lexicon.
- **Controls:** Token-substituted text gives 2.1% and random EVA strings 7.7%. The prose and the table disagree on which is which. Neither control is a Voynich-like meaningless generator.
- **Rebuttals:** No external review was found. The work is unreviewed, and the author concedes the output is word-by-word glosses, not fluent text.
- **Verdict: testable (fixed mapping published).** The frozen EVA→gloss table and a deterministic lookup exist at a known commit. Status: testable, not yet tested.

### A11. denoflore / ZFD, "Zuger Functional Decipherment" (GitHub; earliest commit on the first history page 8 Feb 2026, though a search snippet says work began Oct 2025; latest `44730e6`, 29 Nov 2026)
- **Where:** https://github.com/denoflore/ZFD (accessed 2026-12-02).
- **AI role:**
  - `mapping/FINAL_CHARACTER_MAP_v1.md` names its original author as "Claudette (Claude Opus 4.5) with Chris Zuger".
  - The repo contains an "adversarial AI validation" document (Gemini). We saw this only in a search snippet, not at the file.
  - At least the latest commit is attributed to "codex".
- **Claim:** A Croatian Glagolitic-derived pharmaceutical shorthand, with Slavic grammar and Latin technical vocabulary. A search snippet reports that its FAQ answers "yes" to "solved", while the README says no page meets the project's own confirmed-translation gate.
- **Mapping:** Operator + stem + suffix, for example q→/ko/ (relative), ch→/h/ or /x/, sh→/š/ ('with'), y→ Yer or -i. Cluster expansions are two-way (k→st/sk; tr/tv; pr/fr; pl/sp). The map itself calls choosing among these "model fitting, not testing". A "frozen lexicon" with blind-decode controls (5/5 folios) is reported, and the README says no comparison survives Holm correction; we did not locate the lexicon file.
- **Rebuttals:** None external. The Voynich Ninja forum has a zero-tolerance policy on chatbot-influenced theories, so community review is unlikely.
- **Verdict: partially testable.** The rule map is not single-valued. Testable if the frozen lexicon and `zfd_decoder` output for a pinned commit are taken as the mapping.

### A12. Infinity Explorers, "AI Finally Decodes the Voynich Manuscript" (31 Mar 2026 per neuralgrimoire.com; recirculated through Oct 2026)
- **Where:** https://www.infinityexplorers.com/voynich-manuscript-decoded-ai-message-2026/ . Fact-check: https://www.neuralgrimoire.com/did-ai-decode-the-voynich-manuscript/
- **Claim:** An unnamed "private AI research institute" trained a custom LLM for 14 months on undeciphered scripts. It found a designed language with a base-12 pattern, decoded about 30%, and produced a catastrophe-cycle "warning".
- **Checkable:** No team, paper, code, original text or alignment. The only critic quoted is inside the story itself, and we could not verify that person.
- **Rebuttals:** Secondary fact-check pages (neuralgrimoire.com, voynichswarm.com) found no underlying paper.
- **Verdict: not testable.** Nothing exists to test. Treat as fiction until an artifact appears.

---

## Appendix: excluded or unverified items
- **AI use not documented, so excluded from Part A:**
  - Lackadaisical-Security/Voynich-Script-Decoded (2025–26; Prakrit/Siddha + Latin overlay; ">99% accuracy"; lexicon JSONs at repo root). The README mentions AI only in its licence.
  - RN-Top/Voynich (2026; pharmaceutical Latin; `CHARACTER_MAPPING_FINAL.json`; README: "No reading has passed a blind test"; no canonical decoder designated; pre-registrations deleted 13 Oct 2026).
  - Plet, Zenodo 10.5281/zenodo.14213006 (Nov 2024; "Semitic").
  - Morgan, "Lotus Sequence", Zenodo 14613709 (Jan 2025).
  - These are probably testable or not on the same grounds as A10 and A11 if AI use is ever confirmed.
- **Zenodo 10.5281/zenodo.23576789** ("Voynich Manuscript Decoded", cited as 22 Oct 2026): returned HTTP 410 Gone, unverifiable.
- **Mollick / "Claude tried 211 techniques"** (Sep 2026): reported by neuralgrimoire.com and voynichswarm.com; primary post not accessible.
- **mysteriousrealms.com** "AI found medieval Hebrew in a multi-layered cipher": a blog with no source.
- **Low-reliability aggregators** (myfringearchive.com and similar): contain fabricated citations; not used.
- **Non-AI computational tests** cited for context only: Zhang & Sheng, arXiv 2610.34499 (2026), whose solver tests on enciphered controls find nothing readable.

---

## What our held-out pipeline can test

Rule for all of these: freeze the artifact at a named commit or page; apply it unchanged to pages it was not built on; and score it against a matched meaningless control (a self-citation/Timm-Schinner text, and the artifact applied to shuffled or regenerated Voynich-like text), not by token coverage.

1. **Hromada Hebrew key (A3): the cleanest test.**
   - Reverse each EVA token, map it character by character with the 19-letter key above, and compute the exact-match rate against the 283-name Hebrew feminine crib.
   - **Held-out set:** labels the key never saw, meaning labels outside the Zodiac (f70v2–f73v). Examples are the nymph labels in the balneological section, the star and cosmological labels (e.g. f67–f69) and the pharmacy labels. Tokens with letters the key does not cover (b, j, u, v, x, z) are dropped.
   - **Controls:**
     - (a) random 19-letter keys on the same held-out labels;
     - (b) in-sample: re-run the same GA on control label sets (shuffled or generated Voynich-like labels) to measure how many name hits fitting alone buys. His footnote 10 predicts it buys many.
   - Labels near female figures are where the "names" hypothesis predicts hits, and other labels are a negative control.
   - Also run the two Slavic fitness-240 keys against his Slavic crib (link in the paper's footnote 9).
2. **Schechter glossary (A10).**
   - Parse `tools/glossary-export.js` at commit `71f2f3c` **as text** (regex the key→value pairs; do not `node`/`require` it) into an EVA→gloss table, and apply the same two-step lookup as `decode.js`.
   - The glossary saw every page, so the fair tests are:
     - (a) Latin/Occitan LM log-likelihood of the gloss sequences on our test pages, against the same glossary applied to a self-citation control and to within-line-shuffled Voynich;
     - (b) whether the glosses predict our held-out next-word or next-line statistics better than the EVA tokens alone.
3. **Hauer & Kondrak (A1).** There is no key to freeze. Re-derive one with their procedure on our training pages only, freeze it, and score on held-out pages. Schwartz has largely done this and found the test lacks power for Hebrew. Worth repeating only with a Hebrew-specific calibration (a genuinely enciphered Hebrew herbal or medical control).
4. **ZFD (A11).** Testable only after pinning commit `44730e6`, locating its frozen lexicon, and treating `zfd_decoder` output as the mapping. Multi-valued cluster expansions must be fixed (for example, always take the first alternative) before scoring.
5. **Structural or ML claims (A2, A5, A7)** are checks of statistics, not readings:
   - Reddy-Knight abjad-like HMM split on our transcription against generator controls;
   - topic-to-section prediction with scribe held constant;
   - nanoGPT n-gram reuse with a self-citation control.

Not testable at all: A6, A8, A12, and the LLM steps of A9.

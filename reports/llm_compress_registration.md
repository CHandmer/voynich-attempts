# Registration: pretrained-LLM compression under a learned glyph mapping (2026-11-27)

Casey (relayed by the conductor): "Compress the Voynich with a pretrained multilingual LLM under a learned glyph mapping. Register it first."
Written before any model was downloaded and before any stream went through a model.

## Question
Does a pretrained multilingual language model predict the Voynich text better under a glyph-to-letter mapping learned on the
dev pages than under random mappings? A clear gain would point to kinship with a language the model knows, written by simple
substitution. A one-to-one character mapping tests only that hypothesis: not a cipher with nulls or homophones, not an
abbreviation system, and not a language the model has not seen.

## Models
- **Primary.** Qwen/Qwen3-1.7B-Base.
  - Revision ea980cb0a6c2; 1,720,574,976 parameters; 3.44 GB bf16 safetensors; Apache-2.0; ungated; no remote code.
  - Run locally on the RTX 5090 in float32, TF32 off, deterministic algorithms, at most 50% SM.
- **Secondary.** Qwen/Qwen3-8B-Base.
  - Revision 49e3418fbbbc; 8.19 B parameters; 16.4 GB; Apache-2.0; ungated.
  - Used for the test only (ideal code lengths, section "Test"), on all six streams, after the primary is done. bf16.
  - The 16.4 GB download is stated here and in the status to Casey before fetching.
- **Download hygiene.** Downloads come from huggingface.co with no token (none is stored on this host) and telemetry off. Weights live
  under data/hf/ in their own directory.

## Streams
The same six as the Compression tab: data/cscatter/texts/*.txt, same dev / held-back split (reports/cscatter_manifest.json).

## Label-blind pipeline, identical for every stream
1. **Scramble.**
   - Every stream's symbols except space and newline are relabelled by a seeded random substitution
     (seed = sha256("llm-scramble:" + name)), the Voynich included.
   - So no stream reaches the search with usable letter identities. Natural texts do not get their own spelling for free.
2. **Targets.**
   - The up-to-26 most frequent non-separator symbols (by dev-page frequency) map one-to-one onto lowercase a-z. That is the
     searched part.
   - Rarer symbols map, by frequency rank and not searched, to A-Z, then 0-9, then printable ASCII punctuation. Only the Voynich has
     rare symbols ('?' and the @-glyphs, 0.07% of characters).
   - Space and newline stay as themselves.
3. **Allowed tokens.** The model's probabilities are renormalised over the tokens whose text uses only the stream's mapped
   characters. The search objective and the coder use the same set.
4. **Search objective.** Total code length in bits of a fixed dev-page sample, divided by its characters (not mean loss per
   token).
   - The sample is three contiguous 2,000-character blocks from the dev pages, at 1/6, 1/2 and 5/6 of the dev text.
   - Scoring uses teacher forcing over the block.
5. **Search.**
   - Restarts from frequency-rank matches to the letter-frequency profiles of Latin, Italian, Finnish, English, German, Spanish and
     French (from our Bible corpora), plus random starts.
   - Hill-climbing moves: swap two letters, or move a symbol to an unused letter. A move is kept if it lowers the objective.
   - Starting budget: 8 restarts (7 language profiles + 1 random), 300 evaluations each, then 300 polishing evaluations on the best,
     so 2,700 evaluations per stream.
   - These may change only during tuning on the enciphered comparison texts (see Fence). The final values are written into this file
     in the freezing commit.

## Fence
- The search's settings (restarts, evaluations per restart, sample size) are tuned only on the enciphered comparison texts. They
  are frozen in a commit before the search runs once on the Voynich dev pages.
- Coding settings (context window, reset rule, coder width) are set on a 20 kB dice prefix (plumbing only).
- Held-back pages are scored only in the test and the finals.

## Test: the result that answers the question (ideal code lengths; no coder needed)
- **Mappings scored per stream:**
  - the learned mapping;
  - K = 10 seeded random mappings of the frequent symbols onto a-z;
  - for the Voynich only, the original EVA labelling, as a contamination control (EVA's letters are a-z already);
  - for the comparison texts, their real spelling (unenciphered) as a reference.
- **Metric.** Bits per character on the held-back pages, in one pass over the stream in file order, with the same context
  window as the coder.
- **Gain.** G = median(random) - learned. SD = the standard deviation over the 10 random mappings.
- **Positive controls (Latin, Finnish, Dante).** Each must reach G >= 0.3 bits/char, with at least 80% of letter tokens mapped back
  correctly. If any positive fails, the method is "uninformative", not negative.
- **Clear margin for the Voynich (both conditions):**
  - G_VMS > max(G_Timm, G_dice) + 3 * SD_VMS;
  - G_VMS >= 0.25 * min(G_Latin, G_Finnish, G_Dante).
- **Otherwise** the result is negative: no detectable kinship with a language the model knows, under one-to-one substitution.
- **Contamination flag.** Raised if the learned Voynich mapping agrees with EVA's own letters on 80% or more of tokens, or if the
  EVA labelling beats the random mappings by more than 3 SD. That would mean memorised EVA transcriptions, not language. The
  positive-control gains are upper bounds: the model has very likely seen these Bibles and Dante.

## Compression: the points on the Compression tab (every point lossless, verified by a separate-process decode and byte check)
- **One point per stream,** with its learned mapping, coded by arithmetic coding over the allowed tokens.
  - A shared step function is used identically by encoder and decoder: same KV-cache path, shapes and reset schedule.
  - The integer coder is new, with wider totals (the old coder's 16-bit totals cannot hold this vocabulary).
- **Total** = payload + header (mapping table, lengths) + xz -9e of the decode-only source (step function, coder, tokenizer
  glue).
- **LLM weights and tokenizer files are not counted,** like Python and PyTorch. They are stated plainly, with their size
  (3.44 GB = about 131,600 bits/char over 209 kB if counted). So the total is not a description length.
  - The points are excluded from the "including decompressor" axis mode, which would otherwise be off the scale, and the tab
    says so.
- **Headline comparisons** (not the kinship test, because the uncounted weights decide them): our best from-scratch coder (1.9365
  total, 1.828 payload) and Gemini's (1.795 payload).

## Order of work
1. Download the primary model.
2. Plumbing on a 20 kB dice prefix: tokenizer round trip; allowed-token count; encode and decode in separate processes; byte check.
3. Search tuning on the enciphered comparison texts; freeze.
4. Voynich search (once).
5. Test on all six streams.
6. Compression finals, six points, lossless.
7. Secondary model test.
8. Tab and NOTES.

Resources: one CPU job at a time, GPU at most 50% SM (checked with nvidia-smi pmon), wait above 85 C.

## Amendment 1 (2026-11-27, before any Voynich text went through a model)
**Why.** The registered search failed its first planted positive.
- On enciphered Latin it reached a dev objective of 3.076 bits/char but recovered only 8.6% of the letters (log:
  reports/llm_search_log.jsonl).
- A diagnostic on Latin dev text showed why. The LLM score separates the real spelling (1.55) from random mappings (3.29), but two
  wrong swaps already lose 82% of the gap (2.98). Decoys far from the truth score as well as near-truths (5 swaps: 3.11 at 70%
  letters right). Short snippets behave the same.
- So the LLM score can judge a mapping but cannot steer a local search towards one. It is kept for selection and for the test.

**New search** (replaces section 5's hill-climb; everything else in the pipeline, the test, the thresholds and the controls is
unchanged).
1. **N-gram stage.**
   - Every eligible Bible gets a character 4-gram table over a-z plus space, using the same normaliser as the streams. A Bible is
     eligible if bible_families does not drop it, it is not syllabic or kept-marks, and its normalised latter half has at least
     200k letters, 99% or more of them a-z.
   - Each table uses the latter half of that Bible's text from Matthew on. The Latin and Finnish streams use the first ~40k words,
     so the tables are disjoint from them.
   - The substitution is annealed on the dev pages' 4-gram log-likelihood, with one candidate per language (best of a
     frequency-rank start and a random start). This runs on the GPU in parallel.
2. **Selection.** The language candidate with the best registered LLM dev-sample objective is chosen.
3. **Polish.** Exhaustive single-swap passes under the LLM objective (at most 3).
4. **Same for every stream:** the same language set and the same candidate count.

**Scope narrows.** This tests simple substitution of a language in the table set (the eligible Latin-script Bibles), as read by
this model.

**Power runs** (reported; they decide how a negative is worded).
- Latin and Finnish are in the table set and in the same genre. So each is also solved with its own language removed ("minus"
  runs).
- Dante against the Italian Bible table (a different text and genre) is the honest in-language positive.

**Registered secondary: EVA glyph units.**
- EVA may over-split real glyphs, so a variant stream merges cth, ckh, cph, cfh, ch and sh into single symbols (greedy,
  longest first, within lines). This is reversible: verified to expand back byte-identically.
- It is applied identically to the three EVA-alphabet streams (Voynich, Timm, dice). The Voynich-units result is judged by the
  same margin, with Timm-units and dice-units as its negatives and the character-level positives.
- It is test-only; the Compression-tab points stay character-level.

**Fixes found in a dry run with no model.**
- The rare-symbol target list was 66 characters, but the Voynich has 69 rare symbols. 30 Latin-1 capitals were added.
- The EVA-label control mapped '?' and two 0x80+ glyphs (which sit in the top 26) to themselves. They now take the unused
  lowercase letters in alphabetical order.

The tuning settings for this search (annealing steps, temperatures) are set on the enciphered comparison texts only and frozen
in the commit that precedes the Voynich search.

**Tuning result and freeze (2026-11-27).** The n-gram stage alone, on the enciphered comparison texts (scratchpad ng_tune.py,
20,000 steps, 2 starts per language, 51 eligible languages):

| Stream | Best fit (nats/char) | Recovered |
|---|---|---|
| Latin | −1.59 (Latin) | 100% (also 100% under French, 99% under Italian) |
| Finnish | −1.53 (Finnish) | 100% |
| Dante | −2.23 (Italian) | 100% (also 100% under Latin, Portuguese, Spanish) |
| Timm | −3.83 (Tachelhit) | at most 14% |
| dice | −4.41 (Tachelhit) | 0% |

**Frozen settings:** steps 20,000; temperature 3.0 to 0.02 nats per 1,000 characters, geometric; starts: frequency rank plus one
random; polish at most 3 passes. No further tuning.

**Descriptive secondary** (reported, not the registered test).
- The best stage-1 fit per stream is reported. A Voynich best fit above −3.03 nats/char reads as "language-like under that
  table". −3.03 is the midpoint between the worst positive (−2.23) and the best negative (−3.83).

**Run order.**
- All comparison-text searches first: the five streams, Latin minus Latin, Finnish minus Finnish, Timm-units and dice-units.
- Then Voynich and Voynich-units (once each).
- Then the tests, then the compression finals.

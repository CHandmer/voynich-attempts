# Solver v2 design (menu rank 1), draft 2026-11-30

## What the diagnostics showed (`scripts/solver_diag.py`, `data/decipher/diag.json`)

| Test | Result |
|---|---|
| D1: the stage-4 recipe with BPE units, m=20 (verbose code groups + homophones + nulls + 7% noise) | Best found: 51% of words correct. Objective −5.28/token, against +4.54 for the clean plaintext |
| D2: the same cipher, true code groups given as units, no noise | **99.8% of words correct.** The objective ties the truth (4.542 against 4.538) |
| D2 with noise (true units, 7% noise) | 66.8% |
| D3: raw glyphs, BPE m=20, no noise | 89.7% |

**Correction:** at 7% noise, noise costs about 30 points and segmentation 10-15. Noise is the larger problem, so error-tolerant decoding is a core requirement.

**Reading.**
- The search (annealing plus polish) and the objective (LM log-probability minus self-unigram) both work once the units are right.
- Stage 4 failed mainly on noise (about 30 points), and secondarily on segmentation (about 10-15 points). BPE merges by frequency, which does not recover code groups exactly. A noise-tolerant channel and latent segmentation are both required.

## Model

The latent variable is the segmentation, conditioned on slot position. It is not fixed in advance.

**How a cipher word is produced.**
- A cipher word is a sequence of glyph units g1..gn, cut into chunks of 1 to K units (K = 3).
- Each chunk has a slot class:
  - initial: the first chunk of the word;
  - final: the last chunk;
  - medial: everything else;
  - whole: the word is a single chunk, which covers codewords.
- The key maps (chunk string, slot) to a plaintext unit:
  - a letter;
  - a letter n-gram (up to 3 letters) from the plaintext language's top-N n-grams, which covers syllable tables and nomenclators;
  - null;
  - for the whole slot, a whole word from the language's top-M words.
- A chunk string has a separate key entry in each slot. This is the feature that lets the model handle prefix, core and suffix glyph sets that overlap, which greedy stripping could not (NOTES 2026-11-25).
- Homophones come for free, because the key is many-to-one.

**Decoding a word under a key.** Decoding takes the most probable segmentation under a character LM. It is found by dynamic programming over (position, LM history) with a trigram LM inside the DP. The final score uses the 5-gram LM on the decoded text.

**Training: Bayesian EM, after Ravi and Knight.**
- P(plaintext unit | chunk, slot) is learned by forward-backward over the segmentation lattice.
- The plaintext prior is a bigram LM inside the lattice.
- A sparse Dirichlet prior (α < 1) keeps each chunk on few readings, which makes the channel nearly deterministic.
- Many random restarts. Then take the hard (argmax) key and polish it with the existing annealer on the induced units.
- On the GPU, all word types are batched.

**Noise.** The channel gets a small edit allowance: a chunk may decode as null (deletion), and one wildcard glyph is allowed per chunk.

## Claim rule (to be frozen with the solver; the same rule applies to the Voynich)

- The key is fitted on the first half of the text and applied to the held-out half.
- Statistic: the held-out per-token objective z-scored against the same solver run on two nulls built from the same text:
  - a glyph-trigram gibberish sample, as in `decipher.gibberish`;
  - a within-word glyph shuffle.
- Claim a solution only if z ≥ the threshold set on my own planted cases and nulls, with the false-positive rate on my nulls at or below 1 in 20. Otherwise NO SOLUTION.

## Development and validation, all on my own plants (GPT's bank stays unread)

- Families: verbose; homophonic with nulls; slot-table syllabic with overlapping glyph sets; codeword-list variants; mixtures; noise at 0% and 7%.
- Development languages: Latin (lat_med_herbal) and Italian.
- Validation set: other texts and seeds, and Middle High German and Catalan. It is used once, after freezing.
- Gate on the validation set, the same as the bank gate: solve at least half of the in-family cases, and claim a solution on at most 1 null.
- Compute budget: at most 2 GPU-hours per case at the 50% cap, recorded with the freeze hash.

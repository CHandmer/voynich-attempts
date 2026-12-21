# Compression scatter and neural compressor: registered procedure

Registered 2026-11-26, before any compression number on these streams was produced. Casey's request, relayed by the conductor:
(1) a lossless compressor scatter on the raw transcribed text with comparison texts; (2) a custom neural compressor whose model and
code count in the size, hand-tuned by Opus behind a fence. Changes after this point go in the dated list at the end, written before
the run they affect.

## Streams (scripts/cscatter_texts.py → data/cscatter/texts, manifest copied to reports/cscatter_manifest.json)

All streams are single-byte (latin-1); bits per character = compressed bits / input bytes.

- **VMS-eva (the headline Voynich stream).** ZL3b-n.txt (Landini-Zandbergen, IVTFF, v3b), prose loci (type P) only, in file order,
  one transcribed line per text line, words separated by one space. 209,156 bytes, 4,119 lines.
  Markup resolved, with counts:
  - inline comments `<!…>` removed (104);
  - markers `<%>` `<$>` `<->` `<~>` and hand markers removed;
  - `[a:b]` alternatives → the first reading (652);
  - ligature braces `{}` (380) and apostrophes (86) removed, contents kept;
  - uncertain spaces `,` → space (2,460); certain spaces `.` → space (27,705).
  - **Uncertain glyphs are kept:** `?` stays `?` (130), and each rare glyph `@nnn;` becomes its own byte 0x80+k (124 occurrences).
  - Labels, circle and radius text are not in this stream.
- **VMS-lit.** The transcription payload itself: every locus (prose, labels, circles, radii), with the locus tag `<f1r.1,@P0>` and
  `#` comment lines removed and all markup kept literally. 246,932 bytes. It has no comparison counterpart; it is shown as one
  extra Voynich point.
- **Comparison texts**, rendered exactly like VMS-eva (one space between words, newline between lines), each cut by characters at
  a line boundary to the VMS-eva length (all land within 25 bytes):
  - Latin Bible and Finnish Bible (the census Bible builder: prose wrapped at 51 characters);
  - Dante, *Commedia* (real verse lines);
  - the Timm port (seed 301);
  - ideal dice D0 (seed 301; independent draws from the Voynich word-part frequencies, in the Voynich layout).
  Built from twice the VMS layout so that every source exceeds the target length; none was left out.

## Part 1: general-purpose compressors (scripts/cscatter_run.py)

**Methods.** Every method runs on every stream:
- gzip -1/-6/-9; bzip2 -1/-9; xz -0/-6/-9e;
- zstd -1/-3/-9/-19, --ultra -22, -19 --long=27, --ultra -22 --long=27;
- brotli q1/q5/q11 (lgwin 24);
- PPMd var. H (pyppmd Ppmd7) orders 4/6/8/16 with 64 MB, and var. I (Ppmd8) orders 6/16;
- paq8px v217 (commit c84f576) at -8 and -8L, without the T flag, so no pretrained dictionaries;
- cmix (commit 194af9c, built with -Ofast -march=native) with no dictionary argument;
- the compression-ladder model made into a real coder: an adaptive escape-blended n-gram (orders 0-5) driving an integer
  arithmetic coder (scripts/cscatter_ac.py). The ladder's HMM and transformer were held-out cross-entropy estimates, not coders;
  part 2 replaces the transformer.
- Tool versions: gzip 1.12, bzip2 1.0.8, xz 5.4.5, zstd 1.5.5, brotli 1.2.1, pyppmd 1.3.1, Python 3.12.3.

**Lossless.** Every result is decompressed in a separate process and compared byte for byte; the sha256 of input and output is
stored. A failed round trip is a bug to fix, not a "99%" point. If a method truly cannot be made exact, it is plotted with a hollow
marker and labelled with its match rate.

**Plotted quantities:**
- **Bits per character:** compressed size in bits / input bytes, with container headers included.
- **Decompressor size**, bytes:
  - for native tools, the stripped binary plus the codec library it links (liblzma, libzstd, libbz2, libz), excluding the C/C++
    runtime; paq8px is a static binary and is reported at its measured size with that note;
  - for Python modules, the extension .so;
  - for our own coders, the xz -9 size of their source.
  - The interpreter, PyTorch and libc are excluded for all. brotli's .so contains its built-in (English/web) dictionary; the plot
    says so.
- **Decompression CPU time**, user + system, from rusage of the child process. Shown as an alternative axis.
- **A second view:** bits per character including the decompressor size.

**Display.** The Voynich position is read against the five comparison texts. There is no test statistic; this is a description.

## Part 2: neural compressor (scripts/cscatter_nn.py)

**Scheme S (primary; the one Casey described).**
- A character-level LSTM is trained on the text.
- What is shipped: the weights, quantised (int8 per-tensor with a float32 scale) and then xz-compressed; the arithmetic-coded
  payload; and the decoder source (xz -9).
- **Total = weights + payload + code + header** (the alphabet and length). This total, in bits per character, goes on the plot.
- Probabilities for coding come from the dequantised weights, run step by step on the CPU in float32 single-threaded, identically
  in the encoder and the decoder.

**Scheme O (secondary).**
- Online, as in nncp: the model starts from a seeded random initialisation and trains on each block after coding it. The decoder
  repeats the same computation, so no weights ship.
- Total = payload + code + header.
- It runs on the CPU, single-threaded, so it is deterministic.

**Baseline recipe v0** (frozen here; the tuning starts from it):
- S: embedding 16, one LSTM layer with hidden 128; trained with AdamW (lr 3e-3, weight decay 0), sequence length 128, batch 32,
  20 epochs, cosine decay.
- O: embedding 16, one LSTM layer with hidden 128, Adam lr 2e-3; after coding each 32-character block, one gradient step on the
  last 128 characters.

**Headline.** The total on the full text, for VMS-eva and the five comparison texts, with v0 and with the tuned recipe.

**Secondary held-back check** (caveat: I have read the whole manuscript, and the earlier ladder scored a transformer on its own
held-out split, so this check cannot be clean):
- Train on the dev pages only, freeze the model, and code the held-back pages.
- The figure is held-back bits per character, payload only.
- The held-back pages are 20% of each stream's pages, chosen by sha256("cscatter-hb:" + page key); the lists are in
  reports/cscatter_manifest.json, committed with this file. Voynich pages are keyed by folio; comparison pages by 29-line chunk.

**Fence on hand-tuning:**
1. **Objective.** Tuning uses VMS-eva dev pages only: the full total for scheme S or O when trained and coded on the dev pages.
   The tuning code loads only dev pages and asserts this. Held-back pages are scored once, by `--final` on a committed, frozen
   recipe; the commit hash is recorded.
2. **Budget and log.** At most 30 tuning runs. Each one is appended to reports/cscatter_tuning_log.jsonl (config, dev total,
   time), and nothing is ever deleted from it. The choice among N logged runs costs at most log2(N) bits; it is reported but not
   charged.
3. **Text-derived content counts.** Anything fitted to the manuscript is counted in bytes: weights, vocabularies, constants,
   tables. No imported Voynich table (affix lists, census transitions) may enter the code.
4. **Equal treatment.** No tuning on the comparison texts. v0 and the final recipe both run on every text, and the gain from
   tuning is reported per text. A gain larger on the VMS than on the naturals measures tuning bias, not a property of the text.
5. **Plumbing first.** Determinism and round trips are developed on the dice text, not the manuscript.

**Lossless, as part 1.** Each total is decoded in a separate process, byte-compared, and its hash stored.

**Compute.** Training on the GPU at 50% duty or less (SlowAdamW); coding on the CPU with at most 2 workers, nice'd, single-threaded
BLAS.

## Deviations and amendments (dated, written before the run they affect)
- **2026-11-26, during part 1 (before running the replacement):** PPMd var. H order 16 failed its round trip on the Dante stream
  (decoded 154,053 of 209,151 bytes, first wrong byte 107,014). A fresh-process test raised MemoryError inside the pyppmd 1.3.1 Ppmd7
  decoder at order 16, while order 12 round-trips. This is a decoder bug in the library, not a lossy method. The method is dropped
  for all texts (its six passing results are kept in out_part1.json, marked superseded, and not plotted). PPMd var. H order 12 is
  added for all texts. var. I order 16 passed on all seven texts and stays.
- **2026-11-26, part 2 after tuning run 6 (before using it):** the shipped decoder is a mechanically stripped copy of
  cscatter_nn.py and cscatter_ac.py (docstrings and comments removed, via ast.unparse), written to data/cscatter/ship/. Code size =
  xz -9e of the two stripped files. Every round-trip check now decodes with the stripped copy, so the counted code is the code that
  ran. Runs 1-6 in the tuning log were measured with the unstripped code size (6,864 bytes); they stay as logged.
- **2026-11-26, same stage, before use:** the stripped copy keeps only what decoding needs:
  - from cscatter_nn.py: imports, module constants, build, dequant, shapes_of, StepS, StepO, decompress, plus a one-line main;
  - from cscatter_ac.py: imports, constants, Dec, quantize, decode_stream.
  - Trainer, encoder and tuning driver are not shipped.
  - The round trip decodes with this copy, so a missing piece would fail the check.
- **2026-11-26, end of tuning (before the final runs):** 22 of the 30 allowed runs were used, all on VMS-eva dev pages and all
  lossless. The frozen recipes are the lowest dev total per scheme:
  - S = run 19 (2.2272 bits/char: hidden 32, embedding 8, 6-bit weights, 300 epochs, lr 5e-3);
  - O = run 22 (2.0525: hidden 512, lr 1.5e-3, block 32, window 128).
  - They are stored in reports/cscatter_recipes/. Choosing among 22 runs costs at most log2 22 = 4.5 bits, which is not charged.
  - Run 22 beats the cheaper hidden-384 run 14 by only 0.0035, but the rule is the minimum, so it stands.
  - Final runs, as registered: v0 and tuned, both schemes, on VMS-eva and the five comparison texts; full-text totals with
    separate-process decode, plus the held-back check.
- **2026-11-26, during the final runs:** the clean-tree check refused 17 finals because unrelated dashboard files were being edited
  and committed. The check now covers only what the fence protects:
  - the codec (scripts/cscatter_nn.py, scripts/cscatter_ac.py), the frozen recipes and the stream manifest;
  - it also refuses a run that is already done.
  - The check sits in the script's main block, which is not part of the shipped decoder, so neither the counted code nor the decoder
    changes.
  - The two finals that had started (S and O tuned on VMS-eva, at commit 76ac1ef) are unaffected; the refused runs are re-run.
- **2026-11-26, Casey (relayed): Voynich-specific optimisation, phase 2b (registered before any phase-2b run).**
  - **The ask.** A network tuned specifically on the Voynich is fine; it does not have to compress other languages. Push the
    Voynich model as far as it goes, with the model size still counted and every result still verified lossless. Each comparison
    text keeps its own model trained the same way, not one shared model; that was already the case.
  - **Codec.** Version 2 lives in scripts/cscatter_nn2.py, a separate file, so the phase-2 finals still running keep their frozen
    codec. Phase 2b may change anything: architecture; mixing the network with adaptive n-gram models; Voynich-specific inputs
    (position in the line or the word); and hybrids that ship pretrained weights and keep learning online.
  - **Counting.** As before: every byte the decoder needs (weights, constants, tables) is counted, and the decode-only copy of the
    source is counted and is what the round trip runs. No table fitted outside the coder (affix lists, census transitions) may
    enter.
  - **The fence stays.** The objective is the total on the VMS-eva dev pages; the held-back pages are scored only by the final run
    of a committed recipe. Budget: 40 more logged runs (reports/cscatter_tuning_log2.jsonl).
  - **Final.** The best phase-2b recipe runs on VMS-eva and on each comparison text, each text getting its own model trained by
    that same recipe. The comparison numbers therefore come from a recipe tuned on the Voynich, which favours the Voynich; the
    Voynich-only gain is reported as gain over v0, alongside the per-text v0 results.
- **2026-11-26, Casey (relayed): hand fine-tuning by Opus, phase 2c (registered before any edit).**
  - **Order.** Phase-2b tuning finishes, then the recipe is frozen and committed.
  - **What may be edited:** only the post-network stage.
    - Edits allowed: logit temperature and per-symbol logit biases, optionally per in-word position bucket; mixer initial weights,
      share rate, and n-gram order set or priors.
    - Edits do not touch the network's own online training (its loss uses the unedited logits), so the network's trajectory is
      unchanged. Its per-character logits and the n-gram probabilities can therefore be cached once and every edit evaluated
      exactly on the cache.
    - Every edit constant is stored in the archive header and counted in bytes.
  - **Split, as registered.** The cache is made in the registered held-back-check order: the model runs over the dev pages, then
    over the held-back pages.
    - Edits are designed on the dev part only, by looking at dev-page errors.
    - An edit is kept only if it lowers the held-back total: held-back bits plus the edit's header bytes.
    - Every tried edit (rationale, dev change, held-back change, kept or not) is appended to reports/cscatter_handedits.jsonl.
  - **Leak, stated.** Each kept-or-rejected decision reads the held-back pages. After phase 2c the held-back number is no longer
    clean; the pre-edit held-back number is the clean one, and the number of edits tried is reported.
  - **Final.** The frozen recipe plus the kept edits is run on the full text (file order), decoded in a separate process with the
    shipped decoder copy, and byte-compared. That total is the Voynich headline.
  - **Comparison texts.** Each gets its own model trained by the frozen phase-2b recipe, without hand edits. The hand-edit gain is
    reported separately, as Voynich-only.
- **2026-11-26, phase 2b bug fix (after run 6, before any further run):** with "feat" on, training fed each input symbol the
  position features of the following position, while coding used the right ones. Runs 4 and 6 in cscatter_tuning_log2.jsonl ran
  with that bug and stay as logged. Runs without "feat" are unaffected.
- **2026-11-26, end of phase-2b tuning (before the phase-2b finals):** 11 of the 40 allowed runs were used.
  - Runs 4 and 6 ran with the feature-alignment bug. Three crashed attempts after the fix produced no result and were not logged.
  - The frozen recipe is the lowest dev total: run 10, 2.0422 bits/char (hidden 512, lr 1.5e-3, mixed with adaptive n-grams of
    orders 2 and 4, mixture weights per in-word position). It is in reports/cscatter_recipes/O2_tuned.json.
  - The codec gained the phase-2c edit hooks (temperature, bias and initial mixer weights per bucket). They default to no-op, so
    the frozen recipe is unaffected.
  - Finals: VMS-eva and the five comparison texts, each with its own model trained by this recipe. Then the cache run for phase 2c.
- **2026-11-26, phase 2c result.**
  - **Edits tried.** 1 formal try against the held-back pages, plus 4 dev-only candidates (about 40 edit variants in all) that
    already lost on dev, so the held-back pages were never read for them. All are logged in reports/cscatter_handedits.jsonl.
  - **Edits kept: none.** The best edit, "no separator right after a separator", saved 107 bits on dev and 17.5 on the held-back
    pages, against 712 bits of header plus extra decoder code.
  - **Why.** The online network is already calibrated: every temperature edit makes it worse. The mixture absorbs most systematic
    error, and an edit's fixed byte cost exceeds what it can save on a 51k-character held-back set.
  - **Codec.** The sparse-bias codec change made for the try was reverted, so the shipped decoder is the one the finals ran.
  - **Headline.** The Voynich total stays the frozen phase-2b final, 1.9802 bits/char.
  - **Held-back score.** The pre-edit held-back figure (1.803) is the clean one. One edit decision read the held-back pages.
  - **Evaluator check.** With no edit, the evaluator reproduced the final run's held-back 1.8030 exactly. That run read the
    held-back pages but decided nothing.
- **2026-11-26, phase 2d (Casey: "keep pushing"), registered before any phase-2d Voynich number.**
  - **Goal.** Lower the Voynich total below the frozen phase-2b 1.9802 bits/char, everything counted as before.
  - **Fence (unchanged).** Tuning objective = VMS-eva dev pages only.
    - Exploration reads only a dev-only slice of the phase-2b cache: data/cscatter/cache_vms_O2_dev.npz, positions [0, ndev).
    - The held-back pages are scored only in `final`.
    - This is the second time a decision touches the held-back pages (after 2c). The phase-2b held-back 1.803 stays on the tab as
      the clean figure.
  - **Budget.**
    - Full dev runs (network trajectory changes: steps per block, block, lr, layers, hidden size) count against the remaining
      29 of 40 and go to reports/cscatter_tuning_log2.jsonl as before.
    - Cache replays (post-network changes: mixer type, extra adaptive models, SSE) are cheap. They are bulk-logged to
      reports/cscatter_explore2d.jsonl and do not count, as in phase 2c.
    - Any post-network change that is adopted must be ported into the codec, and a full dev run must reproduce its replay number
      before the freeze.
  - **Code-size rule.** The decoder counted is still xz -9e of the decode-only source the round trip runs.
    - Phase 2d may ship a codec whose decode-only copy contains only the path an O2 archive uses (no S/O-v1, dequantisation,
      feature, edit or cache paths).
    - The same shipped decoder is used for every text, so the rule applies equally to all six.
    - Any added model or mixer must pay for its own decoder bytes on dev: 100 B = 800 bits.
  - **Freeze and finals.**
    - New recipe file reports/cscatter_recipes/O3_tuned.json; new output data/cscatter/out_part2d.json.
    - All six texts rerun with the frozen recipe, at most two lanes, with the thermal guard.
    - The tab keeps the 2b points and adds 2d, reporting the change on dev and on the held-back pages side by side. If the dev gain
      does not carry over to the held-back pages, that is stated.
- **2026-11-26, phase-2d freeze, before the phase-2d finals.**
  - **Runs used:** 11 full dev runs (log2 runs 12-22), so 18 of the 40 remain.
  - **Frozen recipe:** r02 → reports/cscatter_recipes/O3_tuned.json. It is the phase-2b network with the product-of-experts
    mixer (mlr 0.004) and the O2-only decoder (2,632 B).
  - **Dev total:** 1.9934, against 2.0422 for phase 2b.
  - **Worse on dev, and not adopted:**
    - learning-rate decay (2.0005)
    - two steps per block (2.0300)
    - block 16 (2.0286)
    - block 64 (2.0148)
    - hidden 768 (1.9969)
    - learning rate 1e-3 (1.9987)
    - window 256 (2.0006)
    - embedding 32 (1.9948)
    - adaptive bias stage (1.9942: its +68 B of code cancels its archive gain)
  - **Fidelity:** the O3 codec with the old Bayes mixer reproduced phase-2b run 10 (archive 1.8720 vs 1.8727; the difference is
    the shorter header).
  - **Finals:** six texts, run one at a time, because Gemini holds the second CPU slot for its own attempt.
- **2026-11-27, phase 2e (continuing "keep pushing"), registered before any phase-2e Voynich number.**
  - **Idea, borrowed from Gemini's coder.** Phase 2e is therefore no longer independent of it, and the tab says so.
    - A second neural expert in the product-of-experts mixer: an exponential moving average (EMA) of the online network's weights.
    - Optionally, a second, smaller online network with a different seed or size.
    - Gemini's dev log suggests the gain comes from mixing several neural predictors, not from any single one.
  - **Fence and counting:** unchanged.
    - Dev pages only.
    - Total = archive + xz of the decode-only source.
    - Separate-process byte check.
    - Each addition must pay for its own decoder bytes on dev.
  - **Budget:** at most 8 of the remaining 18 full dev runs.
  - **Comparison:** against the frozen O3 dev total of 1.9934.
  - **If it helps:**
    - Freeze as reports/cscatter_recipes/O4_tuned.json.
    - Run all six texts.
    - Output: data/cscatter/out_part2e.json.
    - The 2d and Gemini points stay on the tab.
  - **If nothing beats 1.9934 on dev:** report the negative result and keep 2d as the headline.
- **2026-11-27, phase 2e result: negative; nothing adopted.**
  - **Runs.** 4 of 8 budgeted full dev runs (14 of 40 remain). None beats the frozen O3 dev total of 1.9934.
    - EMA expert, decay 0.97: 2.0001 (archive 1.8600).
    - EMA expert, decay 0.995: 1.9976 (archive 1.8576).
    - Second online LSTM, hidden 256: 2.0019.
    - Second online LSTM, hidden 128: 2.0035.
    - The second-LSTM archives rose by about the size of the extra recipe header: the payload is essentially unchanged.
  - **Replay.** A short-context MLP expert gives 0.0000 ± 0.0004 on the dev cache.
  - **What Gemini's own log says.** Its averaged-weight copies score the same as its live nets. Its dual-network step (run 22 → run 23, payload 1.854 → 1.823) adds a short-context convolutional transformer beside a long-window one. My LSTM already covers short range, so the equivalent addition gives nothing here.
  - **Gap.** At the single-net level the two coders are level (my LSTM + n-grams about 1.856 ideal on dev; Gemini's single net + statistical models 1.852-1.854). The remaining payload gap on the full text is 0.033 bits/char (47,780 B vs 46,919 B), and its source is not identified.
  - **Codec.** Restored to the 2d-finals version (df6419a; decoder 2,632 B). The 2d headline 1.9365 stands.

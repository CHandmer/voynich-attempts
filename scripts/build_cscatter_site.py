"""Compression tab data: data/cscatter/out_part1.json + out_part2.json + manifest -> site/data/cscatter.json. python -I."""
import json, pathlib, time
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data/cscatter"
P1 = json.load(open(D / "out_part1.json")); P2 = json.load(open(D / "out_part2.json")) if (D / "out_part2.json").exists() else []
P2B = json.load(open(D / "out_part2b.json")) if (D / "out_part2b.json").exists() else []
P2D = json.load(open(D / "out_part2d.json")) if (D / "out_part2d.json").exists() else []
GEM_DIR = D.parent / "collab/gemini/cscatter_out"
GEMF = {"VMS-eva": "VMS_eva", "Latin Bible": "Latin_Bible", "Finnish Bible": "Finnish_Bible", "Dante verse (it)": "Dante_verse_it", "Timm port (seed 301)": "Timm_port_seed_301", "dice-ideal D0 (seed 301)": "dice_ideal_D0_seed_301"}
GEM = {t: json.load(open(GEM_DIR / (f + ".json"))) for t, f in GEMF.items() if (GEM_DIR / (f + ".json")).exists()}
for t, g in GEM.items():   # lead's audit: decoded file byte-compared with our stream (not just Gemini's own sha)
    g["audit_identical"] = (GEM_DIR / (GEMF[t] + ".dec")).read_bytes() == (D / "texts" / (GEMF[t] + ".txt")).read_bytes()
HE = [json.loads(l) for l in open(R / "reports/cscatter_handedits.jsonl")] if (R / "reports/cscatter_handedits.jsonl").exists() else []
MAN = json.load(open(D / "manifest.json")); TUNE = [json.loads(l) for l in open(R / "reports/cscatter_tuning_log.jsonl")] if (R / "reports/cscatter_tuning_log.jsonl").exists() else []
SUPERSEDED = {"PPMd H o16": "pyppmd decoder bug on one text (registered deviation); replaced by PPMd H o12"}
TEXTS = ["VMS-eva", "VMS-lit", "Latin Bible", "Finnish Bible", "Dante verse (it)", "Timm port (seed 301)", "dice-ideal D0 (seed 301)"]
def fam(m):
    for k in ("gzip", "bzip2", "xz", "zstd", "brotli", "PPMd", "paq8px", "cmix", "ladder"):
        if m.startswith(k): return k
    return m
pts = []
for r in P1["rows"]:
    if r["method"] in SUPERSEDED: continue
    pts.append(dict(text=r["text"], method=r["method"], family=fam(r["method"]), bpc=round(r["bpc"], 4),
                    bpc_incl=round((r["comp_bytes"] + r["dec_size"]) * 8 / r["input_bytes"], 4), dec_size=r["dec_size"], cpu=r["dec_cpu_s"],
                    lossless=r["lossless"], match=r["match"], sha=r["sha_out"], note=r["note"]))
for r in P2:
    if r["scheme"] == "S" and r.get("label") == "v0": continue   # untuned shipped-weights baseline (4.4-4.9 bits/char): in the table, not on the scatter
    f = r["full"]; lab = f"neural {r['scheme']} ({'v0' if r.get('label') == 'v0' else 'tuned'})"
    pts.append(dict(text=r["text"], method=lab, family="neural " + r["scheme"], bpc=round(f["bpc_total"], 4), bpc_incl=round(f["bpc_total"], 4),
                    bpc_archive=round(f["bpc_archive"], 4), dec_size=f["code_bytes"] + f["weights_bytes"], cpu=f["dec_cpu_s"], lossless=f["lossless"], match=1.0 if f["lossless"] else None,
                    sha=f["sha_out"], weights=f["weights_bytes"], payload=f["payload_bytes"], code=f["code_bytes"], held_bpc=round(r["held"].get("ideal_bpc", float("nan")), 4),
                    commit=r.get("commit"), recipe=r["recipe"],
                    note=("total = shipped weights + payload + header + decoder code" if r["scheme"] == "S" else "online: no weights shipped; total = payload + header + decoder code")))
for r in P2B:
    f = r["full"]
    pts.append(dict(text=r["text"], method="neural O + n-gram (Voynich-tuned)", family="neural O2", bpc=round(f["bpc_total"], 4), bpc_incl=round(f["bpc_total"], 4),
                    bpc_archive=round(f["bpc_archive"], 4), dec_size=f["code_bytes"], cpu=f["dec_cpu_s"], lossless=f["lossless"], match=1.0 if f["lossless"] else None,
                    sha=f["sha_out"], weights=0, payload=f["payload_bytes"], code=f["code_bytes"], held_bpc=round(r["held"]["ideal_bpc"], 4), commit=r.get("commit"),
                    recipe=r["recipe"], note="phase 2b: online LSTM (512) mixed with adaptive n-grams (orders 2, 4), weights per in-word position; recipe tuned on Voynich dev pages; each text gets its own model trained this way; total = payload + header + decoder code"))
for r in P2D:
    f = r["full"]
    pts.append(dict(text=r["text"], method="neural O3 (phase 2d)", family="neural O3", bpc=round(f["bpc_total"], 4), bpc_incl=round(f["bpc_total"], 4),
                    bpc_archive=round(f["bpc_archive"], 4), dec_size=f["code_bytes"], cpu=f["dec_cpu_s"], lossless=f["lossless"], match=1.0 if f["lossless"] else None,
                    sha=f["sha_out"], weights=0, payload=f["payload_bytes"], code=f["code_bytes"], held_bpc=round(r["held"]["ideal_bpc"], 4), commit=r.get("commit"),
                    recipe=r["recipe"], note="phase 2d: the phase-2b online LSTM (512) + adaptive n-grams (orders 2, 4), mixed by a product of experts with weights per in-word position; O2-only decoder (2.6 kB); recipe tuned on Voynich dev pages; each text gets its own model trained this way; total = payload + header + decoder code"))
for t, g in GEM.items():
    pts.append(dict(text=t, method="Gemini: online transformers + HPYP (independent)", family="neural (Gemini)", bpc=round(g["total_bpc"], 4), bpc_incl=round(g["total_bpc"], 4),
                    bpc_archive=round(g["archive_bytes"] * 8 / g["n_bytes"], 4), dec_size=g["decoder_xz9e_bytes"], cpu=g.get("decode_s"), lossless=bool(g["lossless_exact"] and g["audit_identical"]),
                    match=1.0 if g["audit_identical"] else None, sha=g["sha256_decoded"][:16], weights=0, payload=g["payload_bytes"], code=g["decoder_xz9e_bytes"],
                    held_bpc=round(g["held_back_bpc"], 4), note="Gemini 4 Neon, independent attempt (collab/gemini branch, commit 254885e): two small online transformers + HPYP/Kneser-Ney n-grams + match and structure models, mixed online; nothing shipped; total = archive + xz -9e of its 10.9 kB decoder; tuned on Voynich dev pages (25 runs); decode time is wall-clock with GPU; held-back figure is from one pass in file order, not comparable with ours"))
texts = {k: dict(bytes=v["bytes"], lines=v["lines"], alphabet=v["alphabet"], note=v["note"]) for k, v in MAN["texts"].items()}
out = dict(updated=time.strftime("%F"), texts=TEXTS, text_info=texts, points=pts, rules=MAN["vms_eva_rules"], source=MAN["source"],
           size_note=P1.get("size_note", ""), superseded=SUPERSEDED, n_lossless=sum(p["lossless"] for p in pts), n_points=len(pts),
           tuning=[dict(i=i + 1, scheme=t["scheme"], recipe={k: v for k, v in t["recipe"].items()}, total=round(t["bpc_total"], 4), archive=round(t["bpc_archive"], 4),
                        code=t["code_bytes"], lossless=t["lossless"]) for i, t in enumerate(TUNE)])
BESTNN = "neural O3 (phase 2d)" if P2D else "neural O + n-gram (Voynich-tuned)"
def bp2(t): return next(p["bpc"] for p in pts if p["text"] == t and p["method"] == BESTNN)
def v0O(t): return next(r["full"]["bpc_total"] for r in P2 if r["text"] == t and r["scheme"] == "O" and r.get("label") == "v0")
GEMM = "Gemini: online transformers + HPYP (independent)"
def bp(t, m): return next((p["bpc"] for p in pts if p["text"] == t and p["method"] == m), None)
CMP = ["Latin Bible", "Finnish Bible", "Dante verse (it)", "Timm port (seed 301)", "dice-ideal D0 (seed 301)"]
gain2 = {t: v0O(t) - bp2(t) for t in ["VMS-eva", "Latin Bible", "Finnish Bible", "Dante verse (it)", "Timm port (seed 301)", "dice-ideal D0 (seed 301)"]} if P2B else {}
gain = {t: bp(t, "gzip -9") - bp(t, "paq8px -8L") for t in ["VMS-eva"] + CMP}
TXF = {"VMS-eva": "VMS_eva", "Latin Bible": "Latin_Bible", "Finnish Bible": "Finnish_Bible", "Dante verse (it)": "Dante_verse_it", "Timm port (seed 301)": "Timm_port_seed_301", "dice-ideal D0 (seed 301)": "dice_ideal_D0_seed_301"}
WN = {t: (lambda b: (len(b), len(b.split())))((D / "texts" / (f + ".txt")).read_bytes()) for t, f in TXF.items()}   # (characters, words) of each stream
def bw(t, bpc): return bpc * WN[t][0] / WN[t][1]                                                                       # bits per character -> bits per word
gainw = {t: bw(t, gain[t]) for t in gain}
out["summary"] = [
    f"<b>Where the Voynich sits.</b> With the strongest compressors (paq8px with LSTM, cmix) the Voynich stream takes {bp('VMS-eva', 'paq8px -8L'):.3f} and {bp('VMS-eva', 'cmix'):.3f} bits per character. "
    f"That is between the natural prose (Finnish Bible {bp('Finnish Bible', 'paq8px -8L'):.3f}, Latin Bible {bp('Latin Bible', 'paq8px -8L'):.3f}) and Dante's verse ({bp('Dante verse (it)', 'paq8px -8L'):.3f}), "
    f"above the Timm generator ({bp('Timm port (seed 301)', 'paq8px -8L'):.3f}) and well below ideal dice ({bp('dice-ideal D0 (seed 301)', 'paq8px -8L'):.3f}). Bits per character alone does not separate a language from a generator here: Timm's text compresses better than the Latin Bible.",
    f"<b>What changes with the compressor.</b> Weak, short-context compressors rank the Voynich 2nd of the six texts (only Timm compresses better) under gzip, xz -0, an order-4 PPMd and our order-3 n-gram. "
    f"The strong context-mixing compressors drop it to 4th, behind Finnish, Latin and Timm. Going from gzip -9 to paq8px -8L saves the Voynich {gain['VMS-eva']:.2f} bits per character, "
    f"against {gain['Latin Bible']:.2f} (Latin), {gain['Finnish Bible']:.2f} (Finnish), {gain['Dante verse (it)']:.2f} (Dante), {gain['Timm port (seed 301)']:.2f} (Timm) and {gain['dice-ideal D0 (seed 301)']:.2f} (dice). "
    f"Per character that is less than every text except the dice. Per word (table below) the Voynich does not stand out: it saves {gainw['VMS-eva']:.1f} bits per word, about the same as Dante ({gainw['Dante verse (it)']:.1f}), Timm ({gainw['Timm port (seed 301)']:.1f}) and the dice ({gainw['dice-ideal D0 (seed 301)']:.1f}). "
    f"The two Bibles ({gainw['Latin Bible']:.1f} and {gainw['Finnish Bible']:.1f}) are the outliers, mostly because of their formulaic repeated phrases. "
    f"PPMd shows the same: the Voynich is best at order 4 ({bp('VMS-eva', 'PPMd H o4'):.3f}) and gets worse as the order rises (order 16: {bp('VMS-eva', 'PPMd I o16'):.3f}), as do Timm and the dice, while both Bibles keep improving. "
    "So the Voynich's low entropy is short-range: it is very predictable from the last few glyphs and gains little from longer context. This agrees with the Entropy tab (a word list adds almost nothing once glyph rules are known).",
    "<b>Counting the decompressor.</b> paq8px's 1.750 leaves out its 2 MB program, which holds its hand-built models. Counting our archive plus our own decoder source (PyTorch, which supplies the LSTM and its training, is not counted), the Voynich-tuned neural coder gives the Voynich "
    + (f"<b>{bp2('VMS-eva'):.3f} bits per character</b>, verified lossless. With each comparison text given its own model trained the same way, the order is "
       + ", ".join(f"{t.split(' (')[0]} {v:.3f}" for t, v in sorted(((p['text'], p['bpc']) for p in pts if p['method'] == BESTNN), key=lambda x: x[1]))
       + (f". Under Gemini's independent coder, counted the same way, the Voynich comes 3rd instead (Timm {GEM['Timm port (seed 301)']['total_bpc']:.3f}, Finnish {GEM['Finnish Bible']['total_bpc']:.3f}, Voynich {GEM['VMS-eva']['total_bpc']:.3f})" if len(GEM) == 6 else "")
       + f". The tuning did not favour the Voynich: going from the untuned online baseline (v0) to this recipe gained the Voynich {gain2['VMS-eva']:.2f} bits per character, against {gain2['Latin Bible']:.2f} (Latin), {gain2['Finnish Bible']:.2f} (Finnish), {gain2['Dante verse (it)']:.2f} (Dante), {gain2['Timm port (seed 301)']:.2f} (Timm) and {gain2['dice-ideal D0 (seed 301)']:.2f} (dice). "
       + f"So the Voynich's lead over the two Bibles shrinks as the coder gets better (about {min(v0O(t) for t in CMP[:2]) - v0O('VMS-eva'):.2f}-{max(v0O(t) for t in CMP[:2]) - v0O('VMS-eva'):.2f} bits per character under v0, {min(bp2(t) for t in CMP[:2]) - bp2('VMS-eva'):.2f}-{max(bp2(t) for t in CMP[:2]) - bp2('VMS-eva'):.2f} now), and under paq8px the two Bibles beat it. A learner that starts from nothing picks up the Voynich's short-range rules fast; the natural texts need more data or a stronger model for their word-level structure. It is the same short-range finding as above, not evidence that the Voynich is simpler in any deeper sense." if P2B else ""),
    "<b>Limits.</b> One text per class and one seed per generator, so there are no error bars; this is a description, not a test. paq8px and cmix contain hand-built models (for words, text and records) designed on European text; they may favour the naturals. The Voynich result depends on the transcription's choices (spaces, uncertain readings); VMS-lit, the raw transcription with markup, costs a little more."]
def esc(x): return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def nnb(t, m): return next((p["bpc"] for p in pts if p["text"] == t and p["method"] == m), None)
out["perword"] = ("<h3>The same results per word</h3><p class='fine' style='border:none;padding:0'>Bits per character depends on how the script is written down (EVA spells some single glyphs with two letters), so the table also gives the cost per word: the compressed size divided by the number of space- or line-separated words. Neural totals include their decoder code.</p>"
    "<div class='standing' style='overflow-x:auto'><table class='ent-t' style='min-width:640px'><thead><tr><th>text</th><th class='n'>characters per word</th><th class='n'>gzip -9</th><th class='n'>paq8px -8L</th><th class='n'>saving gzip to paq8px</th><th class='n'>our neural coder (2d)</th><th class='n'>Gemini's coder</th></tr></thead><tbody>"
    + "".join(f"<tr><td>{esc(t)}</td><td class='n'>{WN[t][0] / WN[t][1]:.2f}</td><td class='n'>{bw(t, bp(t, 'gzip -9')):.1f}</td><td class='n'><b>{bw(t, bp(t, 'paq8px -8L')):.1f}</b></td><td class='n'>{gainw[t]:.1f}</td>"
              f"<td class='n'>{(f'{bw(t, nnb(t, BESTNN)):.1f}') if nnb(t, BESTNN) else '…'}</td><td class='n'>{(f'{bw(t, nnb(t, GEMM)):.1f}') if nnb(t, GEMM) else '…'}</td></tr>" for t in TXF)
    + "</tbody></table></div><p>Per word, the Voynich (about 10.7 bits with paq8px) costs about as much as a word of Latin, Finnish or Dante's Italian (10.4-10.5). That is well below the dice-built text (14.0) and above the Timm generator at the settings used here (8.9). "
    "Its words carry a natural-language amount of surprise, and stronger modelling saves about as much per word as it does for Dante, Timm and the dice. At this text size, then, compression shows short-range structure and no long-range layer. But a non-repetitive natural text (Dante) shows little long-range gain either, so this test has little power to detect long-range structure.</p>")
# ---- part 2 section
NT = ["VMS-eva"] + CMP
def nn(t, sc, lab): return next((r for r in P2 if r["text"] == t and r["scheme"] == sc and r.get("label") == lab), None)
rows = ""
for sc, name in (("S", "S: trained, weights shipped"), ("O", "O: online, nothing shipped")):
    for t in NT:
        a, b = nn(t, sc, "v0"), nn(t, sc, "tuned")
        cell = lambda r, k: f"{r['full'][k]:.3f}" if r else "…"
        gainv = f"{a['full']['bpc_total'] - b['full']['bpc_total']:.3f}" if a and b else "…"
        rows += (f"<tr><td>{esc(name)}</td><td>{esc(t)}</td><td class='n'>{cell(a, 'bpc_total')}</td><td class='n'><b>{cell(b, 'bpc_total')}</b></td><td class='n'>{gainv}</td>"
                 f"<td class='n'>{(str(round(b['full']['weights_bytes'] / 1000, 1)) + ' kB') if b else '…'}</td><td class='n'>{(str(round(b['full']['payload_bytes'] * 8 / b['full']['n'], 3))) if b else '…'}</td>"
                 f"<td class='n'>{(str(round(b['held']['ideal_bpc'], 3))) if b else '…'}</td><td class='n'>{'✓' if b and b['full']['lossless'] and (not a or a['full']['lossless']) else ('✗' if b else '…')}</td></tr>")
tn = sum(1 for r in TUNE); best = {sc: min((t for t in TUNE if t["scheme"] == sc), key=lambda t: t["bpc_total"]) for sc in "SO"} if TUNE else {}
out["part2"] = (f"<h2>Part 2: a neural compressor whose size counts</h2>"
    "<p>A character-level LSTM drives the same integer arithmetic coder. Every byte that a decoder needs is counted: the archive (header with alphabet and settings, the coded text, and for scheme S the trained weights, quantised and xz-compressed) plus the decoder program itself (xz of a decode-only copy of the source; the decode round trip runs that copy, so the counted code is the code that ran). Python and PyTorch are not counted, as libc is not counted for the native tools. "
    "<b>Scheme S</b> trains the network on the text and ships its weights, as asked. <b>Scheme O</b> starts from a seeded random network and trains as it codes, so the decoder can repeat the training and no weights ship (the nncp approach).</p>"
    f"<p><b>The fence on hand-tuning.</b> Before any run, 20% of each text's pages were held back by a hash of the page key, and the lists were committed. All tuning ran on the Voynich dev pages only; the tuning code refuses any other text. {tn} of the 30 allowed runs were used and every one is logged (reports/cscatter_tuning_log.jsonl). The frozen recipe is the lowest dev total per scheme"
    + (f" (S: run {TUNE.index(best['S']) + 1}, O: run {TUNE.index(best['O']) + 1})" if best else "") + ". The comparison texts were never tuned on; the registered baseline v0 and the tuned recipe both run on every text, so the gain from tuning can be compared text by text. The held-back figure (model trained on dev pages only, scored on the held-back pages) is a secondary check: I have read the whole manuscript, so it cannot be fully clean.</p>"
    "<div class='standing'><table class='ent-t'><thead><tr><th>scheme</th><th>text</th><th class='n'>v0 total</th><th class='n'>tuned total</th><th class='n'>gain from tuning</th><th class='n'>weights shipped</th><th class='n'>payload bits/char</th><th class='n'>held-back bits/char</th><th class='n'>lossless</th></tr></thead><tbody>"
    + rows + "</tbody></table></div><p class='fine' style='border:none;padding:0'>Totals are bits per character on the full 209 kB text, including weights, header and decoder code (2.6 kB). … = still running.</p>")
b2 = {r["text"]: r for r in P2B}
out["part2"] += ("<h3>Phase 2b: a model optimised for the Voynich</h3><p>Casey asked for a network tuned specifically on the Voynich, as far as it goes, with its size still counted. "
    "Version 2 of the coder mixes the online LSTM with adaptive n-gram models (orders 2 and 4), with mixture weights that depend on the position inside the word. Tuning again used the Voynich dev pages only (11 of 40 allowed runs; reports/cscatter_tuning_log2.jsonl). "
    "Position-in-line and position-in-word inputs to the network did not help once a bug was fixed. Each comparison text then got its own model, trained from nothing by the same frozen recipe.</p>"
    "<div class='standing'><table class='ent-t'><thead><tr><th>text</th><th class='n'>v0 (untuned online)</th><th class='n'>phase-2 tuned O</th><th class='n'>phase 2b total</th><th class='n'>gain from v0</th><th class='n'>held-back bits/char</th><th class='n'>decoder code</th><th class='n'>lossless</th></tr></thead><tbody>"
    + "".join(f"<tr><td>{esc(t)}</td><td class='n'>{nn(t, 'O', 'v0')['full']['bpc_total']:.3f}</td><td class='n'>{nn(t, 'O', 'tuned')['full']['bpc_total']:.3f}</td><td class='n'><b>{b2[t]['full']['bpc_total']:.3f}</b></td><td class='n'>{nn(t, 'O', 'v0')['full']['bpc_total'] - b2[t]['full']['bpc_total']:+.3f}</td><td class='n'>{b2[t]['held']['ideal_bpc']:.3f}</td><td class='n'>{b2[t]['full']['code_bytes']:,} B</td><td class='n'>{'✓' if b2[t]['full']['lossless'] else '✗'}</td></tr>" for t in NT if t in b2 and nn(t, 'O', 'tuned'))
    + "</tbody></table></div>"
    f"<h3>Phase 2c: hand edits by Opus</h3><p>After the model was frozen, I looked at its errors on the dev pages and tried edits to the stage after the network (temperature, per-symbol biases, mixer settings), each stored in the archive header and counted. An edit was to be kept only if it lowered the total on the held-back pages. "
    f"{len(HE)} entries are in the edit log (reports/cscatter_handedits.jsonl); <b>none was kept</b>. The network is already calibrated (every temperature change made the dev pages worse), and the mixture absorbs most systematic error. "
    "The most principled edit, a rule that a word separator never follows a separator, which the network leaks about 190 characters' worth of probability on, saved 107 bits on the dev pages and 17.5 on the held-back pages, against 712 bits for its header bytes and the extra decoder code. So no hand edit entered any later model. The held-back figures above are from before any edit; one edit decision read those pages.</p>")
if P2D:
    d2 = {r["text"]: r for r in P2D}
    out["part2"] += ("<h3>Phase 2d: pushing further (Casey: keep pushing)</h3><p>Registered before any new Voynich number; same fence. "
        "Exploration replayed the frozen phase-2b model's cached outputs on the dev pages only, then confirmed each candidate with a full lossless dev run (11 more runs; 18 of the 40 remain). "
        "Two changes helped: a decoder that carries only the online path (2,632 B instead of 3,436 B), and mixing the network and n-grams as a product of experts trained online, which is how paq-style compressors mix, instead of the Bayes mixture. "
        "Nothing that changes how the network learns helped: learning-rate decay, more or fewer updates per character, a wider network, a longer training window and a larger embedding were all worse on dev. "
        "Extra models for word starts (the word so far, the previous word, the word's place in its line, orders 3 and 6) added nothing once mixed with this network; whatever they capture, the single LSTM already had. (Gemini's coder, below, models the Voynich somewhat better, so this is a limit of the recipe, not of the text.) "
        "An adaptive correction after the mixer saved about as many bits as its code cost, so it was dropped. Every run and replay is logged (reports/cscatter_tuning_log2.jsonl, reports/cscatter_explore2d.jsonl).</p>"
        "<div class='standing'><table class='ent-t'><thead><tr><th>text</th><th class='n'>phase 2b total</th><th class='n'>phase 2d total</th><th class='n'>change</th><th class='n'>held-back 2b</th><th class='n'>held-back 2d</th><th class='n'>lossless</th></tr></thead><tbody>"
        + "".join(f"<tr><td>{esc(t)}</td><td class='n'>{b2[t]['full']['bpc_total']:.3f}</td><td class='n'><b>{d2[t]['full']['bpc_total']:.3f}</b></td><td class='n'>{d2[t]['full']['bpc_total'] - b2[t]['full']['bpc_total']:+.3f}</td><td class='n'>{b2[t]['held']['ideal_bpc']:.3f}</td><td class='n'>{d2[t]['held']['ideal_bpc']:.3f}</td><td class='n'>{'✓' if d2[t]['full']['lossless'] else '✗'}</td></tr>" for t in NT if t in d2 and t in b2)
        + "</tbody></table></div><p class='fine' style='border:none;padding:0'>The held-back figures for phase 2d are a second look at those pages (the first was the phase-2c edit test).</p>")
if len(GEM) == 6:
    gv = GEM["VMS-eva"]
    out["part2"] += ("<h3>An independent attempt: Gemini</h3><p>Casey asked Gemini 4 Neon to take a crack at the same problem: same stream, same dev and held-back split, same counting (archive plus xz of the decoder source), separate-process lossless check. It worked without reading our compressor code and registered before its first Voynich number. "
        f"Its design is different: two small transformers trained online with replay of recent text, Kneser-Ney / Pitman-Yor n-grams, a match model and structure models, eight experts mixed online. On the Voynich it reaches <b>{gv['total_bpc']:.3f}</b> bits per character: a better model than ours (payload {gv['payload_bpc']:.3f} against our {d2['VMS-eva']['full']['payload_bytes'] * 8 / 209156:.3f}), but a larger decoder ({gv['decoder_xz9e_bytes']:,} B against 2,632 B). "
        "Its own dev log shows where its edge comes from. Averaged-weight copies of its networks scored the same as the live ones. Adding a short-context network beside its long-window transformer lowered its payload by 0.03. In our coder the equivalents (an averaged copy, a second LSTM, a short-context network: phase 2e, 4 dev runs plus replays) gained nothing, because the LSTM already covers short range. Where the remaining 0.03 comes from is not yet identified. I re-ran its decoder myself on its Voynich archive, alone in an empty directory, and the output was byte-identical to our stream. That confirms the decoder needs only the archive, and that its GPU decode repeats exactly. For the other five texts I compared its own decoded files byte for byte with our streams; all are identical. Its counted decoder size matches the committed file.</p>"
        "<div class='standing'><table class='ent-t'><thead><tr><th>text</th><th class='n'>ours (phase 2d)</th><th class='n'>Gemini total</th><th class='n'>Gemini payload</th><th class='n'>Gemini minus ours</th><th class='n'>lossless (output byte-compared)</th></tr></thead><tbody>"
        + "".join(f"<tr><td>{esc(t)}</td><td class='n'>{d2[t]['full']['bpc_total']:.3f}</td><td class='n'><b>{GEM[t]['total_bpc']:.3f}</b></td><td class='n'>{GEM[t]['payload_bpc']:.3f}</td><td class='n'>{GEM[t]['total_bpc'] - d2[t]['full']['bpc_total']:+.3f}</td><td class='n'>{'✓' if GEM[t]['audit_identical'] else '✗'}</td></tr>" for t in NT)
        + "</tbody></table></div>"
        f"<p>The stronger model helps the natural texts most again. Against ours it gains {d2['Finnish Bible']['full']['bpc_total'] - GEM['Finnish Bible']['total_bpc']:.2f} on Finnish and {d2['Latin Bible']['full']['bpc_total'] - GEM['Latin Bible']['total_bpc']:.2f} on Latin, but loses {GEM['VMS-eva']['total_bpc'] - d2['VMS-eva']['full']['bpc_total']:.2f} on the Voynich, mostly to its larger decoder. "
        "Under Gemini's coder the Finnish Bible beats the Voynich, as it does under paq8px: the Voynich comes out ahead only of coders that see short-range structure well and longer-range structure poorly.</p>")
# ---- part 3: pretrained LLM under a learned glyph mapping (reports/llm_compress_registration.md; results reports/llm_results.json, reports/llm_final.json)
LR = json.load(open(R / "reports/llm_results.json")) if (R / "reports/llm_results.json").exists() else None
LF = json.load(open(R / "reports/llm_final.json")) if (R / "reports/llm_final.json").exists() else {}
WEIGHTS_B = 3441185608
for t, g in LF.items():
    pts.append(dict(text=t, method="pretrained LLM Qwen3-1.7B + learned mapping", family="LLM (weights not counted)", bpc=round(g["total_bpc"], 4), bpc_incl=round((g["total_bytes"] + WEIGHTS_B) * 8 / g["n_bytes"], 1),
                    bpc_archive=round(g["archive_bytes"] * 8 / g["n_bytes"], 4), dec_size=WEIGHTS_B + g["code_bytes"], cpu=g["dec_s"], lossless=g["lossless"], match=1.0 if g["lossless"] else None,
                    sha=g["sha"], weights=WEIGHTS_B, payload=g["payload_bytes"], code=g["code_bytes"], no_incl=True,
                    note="Qwen3-1.7B-Base (pretrained, multilingual) predicting the text after a one-to-one glyph-to-letter mapping learned on dev pages; arithmetic-coded tokens; total = archive (mapping + payload) + xz -9e of the codec source; the 3.44 GB of weights and tokenizer NOT counted; decode time is wall-clock on the GPU, half-duty-cycled to share it"))
out["points"] = pts; out["n_lossless"] = sum(p["lossless"] for p in pts); out["n_points"] = len(pts)
if LR:
    T = LR["tests"]; key = lambda f, v="": f"{f}{'_' + v if v else ''}_Qwen3-1.7B-Base"
    rows = [("Latin Bible (enciphered)", key("Latin_Bible"), "planted positive"), ("Latin, its own table removed", key("Latin_Bible_minusLatin"), "power check"),
            ("Finnish Bible (enciphered)", key("Finnish_Bible"), "planted positive"), ("Finnish, its own table removed", key("Finnish_Bible_minusFinnish"), "power check"),
            ("Dante (enciphered)", key("Dante_verse_it"), "planted positive"), ("Timm generator", key("Timm_port_seed_301"), "negative"), ("dice-ideal", key("dice_ideal_D0_seed_301"), "negative"),
            ("Timm, glyph units", key("Timm_port_seed_301", "units"), "negative (units)"), ("dice, glyph units", key("dice_ideal_D0_seed_301", "units"), "negative (units)"),
            ("<b>Voynich (EVA)</b>", key("VMS_eva"), "<b>the test</b>"), ("<b>Voynich, glyph units</b>", key("VMS_eva", "units"), "<b>registered secondary</b>")]
    S = LR["searches"]; sel = lambda k: S.get(k, {})
    acc_s = lambda k: "" if sel(k).get("letter_accuracy") is None else f"{100 * sel(k)['letter_accuracy']:.0f}%"
    v, vu = T[key("VMS_eva")], T[key("VMS_eva", "units")]
    bar = max(T[key("Timm_port_seed_301")]["gain_held"], T[key("dice_ideal_D0_seed_301")]["gain_held"]) + 3 * v["sd_random_held"]
    baru = max(T[key("Timm_port_seed_301", "units")]["gain_held"], T[key("dice_ideal_D0_seed_301", "units")]["gain_held"]) + 3 * vu["sd_random_held"]
    floor = 0.25 * min(T[key(f)]["gain_held"] for f in ("Latin_Bible", "Finnish_Bible", "Dante_verse_it"))
    h = ("<h2>Part 3: a pretrained language model under a learned glyph mapping</h2>"
         "<p>Casey asked whether a large pretrained multilingual language model, given the right letter-for-glyph substitution, would predict the Voynich text the way it predicts a language it knows. "
         "Registered before any Voynich text went through the model (<code>reports/llm_compress_registration.md</code>): the model is Qwen3-1.7B-Base (1.7 billion parameters, 3.44 GB), run locally on the GPU. "
         "Every stream's letters were first scrambled by a random substitution, so the natural texts did not get their own spelling for free, and the mapping back to letters was learned on dev pages only. "
         "The planted positives are the scrambled Latin Bible, Finnish Bible and Dante: if the method could not recover them, a negative would mean nothing.</p>"
         "<p><b>One correction on the way, recorded before any Voynich run.</b> The first registered search (hill-climbing letter swaps scored by the model) failed its first positive: it recovered only 9% of Latin's letters. "
         "The model's score tells a right mapping from a wrong one, but two wrong letters already cost most of the difference, so it cannot guide a search from far away. "
         "The amended search first solves the substitution against the letter-sequence (4-gram) statistics of each of 51 Latin-script Bibles, then lets the model choose among those 51 candidates and polish the winner. "
         "That version recovers all three planted texts letter for letter, and still does when the text's own language is removed from the set (Latin comes back through French, Finnish through Estonian).</p>"
         "<h3>The registered test: how much the learned mapping beats random mappings, on held-back pages</h3>"
         "<div class='standing' style='overflow-x:auto'><table class='ent-t' style='min-width:640px'><thead><tr><th>stream</th><th>role</th><th class='n'>gain over random mappings (bits/char)</th><th class='n'>spread of random mappings (sd)</th><th class='n'>learned mapping (bits/char)</th><th>table the winner came from</th><th class='n'>letters recovered</th></tr></thead><tbody>"
         + "".join(f"<tr><td>{nm}</td><td>{role}</td><td class='n'>{T[k]['gain_held']:.3f}</td><td class='n'>{T[k]['sd_random_held']:.3f}</td><td class='n'>{T[k]['results']['learned']['held_bpc']:.3f}</td><td>{esc(sel(k).get('selected_language', ''))}</td>"
                   f"<td class='n'>{'' if 'negative' in role else acc_s(k)}</td></tr>" for nm, k, role in rows if k in T)
         + "</tbody></table></div>"
         f"<p><b>Result: negative.</b> The registered bar for the Voynich was a gain above the larger negative-control gain plus three random-mapping spreads ({bar:.3f}) and at least a quarter of the smallest planted gain ({floor:.3f}). "
         f"The Voynich gains {v['gain_held']:.3f}, between the Timm generator and ideal dice, which have no language behind them; written in glyph units it gains {vu['gain_held']:.3f} (bar {max(baru, floor):.3f}). The planted languages gain 0.96 to 1.48. "
         f"Under one-to-one substitution, this model finds no more of a language it knows in the Voynich than in the two meaningless generators. "
         f"No sign of memorised transcriptions: the learned mapping agrees with EVA's own letters on {100 * v['eva_agreement']:.0f}% of the text, and EVA's labelling beats random mappings by only {v['eva_gain_held']:.3f}.</p>"
         "<p><b>What this does and does not rule out.</b> It tests one hypothesis: the text is a language like one of 51 Latin-script Bible languages (or close to one, as the removal runs show), written with one symbol per letter. "
         "It says nothing about a cipher with nulls, homophones or a codebook, an abbreviation system, a language unlike all 51, or one written with a different unit of spelling than EVA's letters or its glyph units. "
         "The planted-positive gains are upper bounds: the model has very likely read these Bibles and Dante.</p>")
    k8 = lambda f, v="": f"{f}{'_' + v if v else ''}_Qwen3-8B-Base"
    if k8("VMS_eva") in T:
        r8 = [("Latin Bible", "Latin_Bible", ""), ("Finnish Bible", "Finnish_Bible", ""), ("Dante", "Dante_verse_it", ""), ("Timm generator", "Timm_port_seed_301", ""), ("dice-ideal", "dice_ideal_D0_seed_301", ""),
              ("Timm, glyph units", "Timm_port_seed_301", "units"), ("dice, glyph units", "dice_ideal_D0_seed_301", "units"), ("<b>Voynich (EVA)</b>", "VMS_eva", ""), ("<b>Voynich, glyph units</b>", "VMS_eva", "units")]
        v8, vu8 = T[k8("VMS_eva")], T[k8("VMS_eva", "units")]
        bar8 = max(T[k8("Timm_port_seed_301")]["gain_held"], T[k8("dice_ideal_D0_seed_301")]["gain_held"]) + 3 * v8["sd_random_held"]
        baru8 = max(T[k8("Timm_port_seed_301", "units")]["gain_held"], T[k8("dice_ideal_D0_seed_301", "units")]["gain_held"]) + 3 * vu8["sd_random_held"]
        floor8 = 0.25 * min(T[k8(f)]["gain_held"] for f in ("Latin_Bible", "Finnish_Bible", "Dante_verse_it"))
        h += ("<h3>Registered secondary: the same test with a model about five times larger</h3><p>Qwen3-8B-Base (8.2 billion parameters, 16.4 GB), same mappings (learned with the 1.7B model), same random mappings, same held-out pages.</p>"
              "<div class='standing' style='overflow-x:auto'><table class='ent-t' style='min-width:520px'><thead><tr><th>stream</th><th class='n'>gain, 1.7B model</th><th class='n'>gain, 8B model</th><th class='n'>sd, 8B</th></tr></thead><tbody>"
              + "".join(f"<tr><td>{nm}</td><td class='n'>{T[key(f, v)]['gain_held']:.3f}</td><td class='n'>{T[k8(f, v)]['gain_held']:.3f}</td><td class='n'>{T[k8(f, v)]['sd_random_held']:.3f}</td></tr>" for nm, f, v in r8 if k8(f, v) in T)
              + "</tbody></table></div>"
              f"<p><b>Same verdict.</b> The larger model raises every planted language's gain (to {min(T[k8(f)]['gain_held'] for f in ('Latin_Bible', 'Finnish_Bible', 'Dante_verse_it')):.2f}–{max(T[k8(f)]['gain_held'] for f in ('Latin_Bible', 'Finnish_Bible', 'Dante_verse_it')):.2f}) but not the Voynich's, which falls to {v8['gain_held']:.3f} ({vu8['gain_held']:.3f} in glyph units, against generator gains of 0.05–0.08), "
              f"at the generators' level and below the bar ({max(bar8, floor8):.3f}; glyph units {max(baru8, floor8):.3f}). More knowledge of human languages helps the real languages and not the Voynich.</p>")
    if len(LF) == 6:
        d2 = {r["text"]: r for r in P2D}
        h += ("<h3>As a compressor</h3><p>Each stream was then coded with its learned mapping: the model's next-token probabilities drive an arithmetic coder, and every point was decoded in a separate process and compared byte for byte. "
              f"The total counts the archive (mapping table plus payload) and xz -9e of the codec source ({LF['VMS-eva']['code_bytes']:,} bytes). <b>The model's 3.44 GB of weights and its tokenizer are not counted</b>, the way Python and PyTorch are not: counted, they would add about {WEIGHTS_B * 8 / LF['VMS-eva']['n_bytes']:,.0f} bits per character. "
              "So these totals are not description lengths, and the squares are left out of the scatter's &ldquo;incl. decompressor&rdquo; view.</p>"
              "<div class='standing' style='overflow-x:auto'><table class='ent-t' style='min-width:560px'><thead><tr><th>text</th><th class='n'>pretrained LLM (bits/char, weights not counted)</th><th class='n'>our from-scratch coder (phase 2d, all counted)</th><th class='n'>difference</th><th class='n'>lossless</th></tr></thead><tbody>"
              + "".join(f"<tr><td>{esc(t)}</td><td class='n'><b>{LF[t]['total_bpc']:.3f}</b></td><td class='n'>{d2[t]['full']['bpc_total']:.3f}</td><td class='n'>{LF[t]['total_bpc'] - d2[t]['full']['bpc_total']:+.3f}</td><td class='n'>{'✓' if LF[t]['lossless'] else '✗'}</td></tr>" for t in NT if t in LF and t in d2)
              + "</tbody></table></div>"
              f"<p>The pretrained model beats our from-scratch coder on all three languages ({LF['Finnish Bible']['total_bpc'] - d2['Finnish Bible']['full']['bpc_total']:+.2f} to {LF['Latin Bible']['total_bpc'] - d2['Latin Bible']['full']['bpc_total']:+.2f} bits per character), because it already knows them. "
              f"It loses on the Voynich ({LF['VMS-eva']['total_bpc'] - d2['VMS-eva']['full']['bpc_total']:+.2f}) and on both meaningless generators (Timm {LF['Timm port (seed 301)']['total_bpc'] - d2['Timm port (seed 301)']['full']['bpc_total']:+.2f}, dice {LF['dice-ideal D0 (seed 301)']['total_bpc'] - d2['dice-ideal D0 (seed 301)']['full']['bpc_total']:+.2f}): there, what it learned from human text costs bits, and it gains only what it picks up from the text as it goes. "
              "On this measure the Voynich groups with the generators, not the languages, which agrees with the mapping test above. It is the same caveat as before: a language the model does not know, or one hidden by more than a letter-for-letter substitution, would look the same.</p>")
    out["part3"] = h
json.dump(out, open(R / "site/data/cscatter.json", "w"), indent=1); print(len(pts), "points", out["n_lossless"], "lossless")

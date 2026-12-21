"""Solver v2: one end-to-end number per cell (advisor 2026-11-30/12-01), own plants only, truth known. Not a registered test.
python -I solver2_cells.py CELL [CELL...] -> data/decipher/s2cells.json (resume: done cells kept; per-word decodes saved).
Cell name grammar: FAMILY[_sSEED][_kK][_mMERGE][_nNOISE%][_LANG][_null-gib|_null-shuf|_null-wshuf|_null-gshuf][_bi (EM with 40 bigram + 20 trigram units, annealer seeded from the EM key)][_cf (composite-chunk filter at K>=3)][_uf (no j/i, v/u folding)]; e.g. stage4_s7, stage4_k3, stage4_ita, stage4_null-gib.
LANG picks plaintext corpus + LM corpus (never the same text): lat (lat_med_herbal / Vulgate), ita (ita_cucina / Dante),
frm-on-lat (Old French plaintext decoded with the Latin LM: wrong-language decoy). GPU, throttled to <=50% SM."""
import sys, json, time, random, pathlib, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import decipher as D, solver2 as S, plants as P
_score = D.score
def _thr(*a, **k):
    t = time.time(); r = _score(*a, **k); torch.cuda.synchronize(); time.sleep(2.0 * (time.time() - t)); return r
D.score = _thr
N, NT = 6000, 2000
FAM = {"stage3": (P.stage4, dict(seed=3, homophones=0, nulls=0.0)), "stage4": (P.stage4, dict(seed=4)), "slot": (P.slot, dict(seed=5)), "codeword": (P.codeword, dict(seed=6)),
       "transpo": (P.transpo, dict(seed=11)), "verbose3": (P.verbose3, dict(seed=13)), "mix": (P.mixture, dict(seed=31)), "mixab": (P.mixture, dict(seed=32, abbrev=0.5)), "mix0": (P.mixture, dict(seed=31, digraphs=0, null_words=0, homophones=0)), "mixdg": (P.mixture, dict(seed=31, null_words=0, homophones=0)), "mixnw": (P.mixture, dict(seed=31, digraphs=0, homophones=0)), "mixho": (P.mixture, dict(seed=31, digraphs=0, null_words=0)), "mixab31": (P.mixture, dict(seed=31, abbrev=0.5)), "poly": (P.poly, dict(seed=12)),
       "gen1": (P.generator, dict(which=1)), "gen2": (P.generator, dict(which=2)), "gen3": (P.generator, dict(which=3))}   # decoys: no reading, scored like nulls
G = R / "data/corpora/genre"
def genre(f): return D.M.norm_words(open(G / f, encoding="utf-8").read())
def vulgate_raw():
    import xml.etree.ElementTree as ET
    root = ET.parse(D.D / "corpora/bible/raw/Latin.xml").getroot(); return D.M.norm_words(" ".join((x.text or "") for x in root.iter("seg")))
cor = lambda name: (lambda: D.corpus(name))
# raw (unfolded) word lists; D.clean(..., fold) is applied per cell. fold=True merges j->i, v->u (all cells before 2026-12-02);
# the bank's grader does not fold, so cells with _uf keep j and v distinct (6-10% of words contain one; Old Czech 29%)
LANG = {"lat": (cor("lat_med_herbal"), vulgate_raw), "ita": (lambda: genre("ita_cucina.txt"), cor("Dante")),
        "frm-on-lat": (lambda: genre("frm_viandier.txt"), vulgate_raw),
        "ita-on-lat": (lambda: genre("ita_cucina.txt"), vulgate_raw), "ita-on-cat": (lambda: genre("ita_cucina.txt"), cor("(cat_med)")),
        "ita-on-oci": (lambda: genre("ita_cucina.txt"), cor("(oci_old)")),
        # the other closed-list languages as the TRUE language: plaintext = the last 10,000 words of the corpus, LM = the rest
        # (cat_coch and gmh_bgs stay untouched for validation)
        "gmh": (lambda: D.corpus("(gmh)")[-10000:], lambda: D.corpus("(gmh)")[:-10000]),
        "ces": (lambda: D.corpus("(ces_old)")[-10000:], lambda: D.corpus("(ces_old)")[:-10000]),
        "oci": (lambda: D.corpus("(oci_old)")[-10000:], lambda: D.corpus("(oci_old)")[:-10000]),
        "cat": (lambda: D.corpus("(cat_med)")[-10000:], lambda: D.corpus("(cat_med)")[:-10000])}
def parse(name):
    p = name.split("_"); fam = p[0]; fn, kw = FAM[fam]; kw = dict(kw); K = 3 if fam == "codeword" else 2; merge = fam != "slot"; lang = "lat"; null = None; bi = False; cf = False; uf = False
    for x in p[1:]:
        if x[0] == "s" and x[1:].isdigit(): kw["seed"] = int(x[1:])
        elif x[0] == "k" and x[1:].isdigit(): K = int(x[1:])
        elif x[0] == "m" and x[1:].isdigit(): merge = bool(int(x[1:]))
        elif x[0] == "n" and x[1:].isdigit(): kw["noise"] = int(x[1:]) / 100
        elif x.startswith("null-"): null = x[5:]
        elif x in LANG: lang = x
        elif x == "bi": bi = True
        elif x == "cf": cf = True
        elif x == "uf": uf = True
        else: raise SystemExit("bad cell part " + x)
    return fn, kw, K, merge, lang, null, bi, cf, uf
OUTF = D.OUT / "s2cells.json"
out = json.load(open(OUTF)) if OUTF.exists() else {}
cache = {}; LEX = D.lexicon()   # L statistic: folded lexicon, decodes folded before lookup
for name in sys.argv[1:]:
    if name in out: print(name, "done earlier, kept", flush=True); continue
    fn, kw, K, merge, lang, null, bi, cf, uf = parse(name)
    if (lang, uf) not in cache:
        pf, lf = LANG[lang]; lmw = D.clean(lf(), fold=not uf); lmb = S.Bigram(lmw)
        cache[(lang, uf)] = (D.clean(pf(), fold=not uf), D.LM(lmw), lmb, lmw, set(D.clean(D.corpus("Dante"))) if lang.startswith("ita") else LEX)
    plain, lm5, lmb, lmw, lex = cache[(lang, uf)]; units = S.Units(lmb, lmw, 40, 20) if bi else S.Units(lmb, lmw, 0, 0); prior = S.unit_prior(units, lmw)
    cw, truth, touched, groups = fn(plain, **kw)
    if fn in (P.transpo, P.poly): null = "decoy-" + fn.__name__
    if fn is P.generator: null = "generator-%d" % kw["which"]
    if null == "gib": cw = ["".join(w) for w in D.gibberish(cw, seed=1)]
    elif null == "wshuf":   # word-order shuffle of the whole cipher text (bank control: 'word-shuffle of a real case')
        rng = random.Random(1); cw = cw[:]; rng.shuffle(cw)
    elif null == "gshuf":   # glyph shuffle across the whole text, word lengths kept (bank control: 'glyph-shuffle')
        rng = random.Random(1); g = list("".join(cw)); rng.shuffle(g); it = iter(g); cw = ["".join(next(it) for _ in w) for w in cw]
    elif null == "shuf":
        rng = random.Random(1); cw = ["".join(rng.sample(w, len(w))) for w in cw]
    tr, te, tt, tch = cw[:N], cw[N:N + NT], truth[N:N + NT], touched[N:N + NT]
    t = time.time(); dec, obj, info = S.pipeline(tr, te, D, lm5, lmb, units, prior, K=K, restarts=16, sa_restarts=256, sa_steps=4000, dev="cuda", log=lambda m: print(m, flush=True), merge_slots=merge, em_init=bi, composite_filter=cf, em_batch=4)
    if any(t is None for t in tt) and not null:   # null words present: grade by the bank's Levenshtein word accuracy
        import bank_io
        lev = bank_io.grade_words(" ".join(dec), " ".join(t for t in tt if t is not None))
    else: lev = None
    ok = np.array([a == b for a, b in zip(dec, tt)]); tch = np.array(tch[:len(dec)])
    gstr = {g[1] if isinstance(g, tuple) else g for g in groups}
    r = dict(uf=uf, cf=cf, bi=bi, lang=lang, K=K, merge=merge, null=null, plant=dict(fn=fn.__name__, **kw),
             word_acc=None if null else (lev if lev is not None else float(ok.mean())), acc_untouched=float(ok[~tch].mean()) if not null and (~tch).any() else None,
             acc_touched=float(ok[tch].mean()) if not null and tch.any() else None,
             L=D.L_stat([w.replace('j', 'i').replace('v', 'u') for w in dec], lex), obj=obj, secs=time.time() - t, true_groups=len(gstr), kept_true=len(set(info["kept"]) & gstr),
             kept_spurious=sorted(set(info["kept"]) - gstr), missing=sorted(gstr - set(info["kept"])), sample=" ".join(dec[:25]),
             decodes=dec, **{k: v for k, v in info.items() if k != "kept"})
    out[name] = r; json.dump(out, open(OUTF, "w"), indent=1, default=float)
    torch.cuda.empty_cache()   # 2026-12-01: cached blocks grew across cells to 23 GB and OOMed beside another agent's 6 GB job
    print("CELL", name, json.dumps({k: r[k] for k in ("word_acc", "acc_untouched", "acc_touched", "L", "obj", "obj_heldout", "kept_true", "null_chunks", "units5", "secs")}, default=float), "|", r["sample"][:110], flush=True)

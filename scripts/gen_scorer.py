"""Menu item 2 (hypothesis review, rank 2): frozen held-out scorer for a compact generator. Registered in NOTES 2026-11-30
before any candidate generator exists. The scorecard code is frozen: Gemini's modules are copied into scripts/frozen_sc/ from
collab/gemini commit 2f328c6c, and that directory (not Gemini's worktree) is on sys.path.

Split: the folios of ZL3b-n.txt that have paragraph words, in file order, as in q5_scorecard.py: index 0,2,4.. = FIT half,
1,3,5.. = SCORE half (written to reports/briefs/gen_split.json). Both halves have been scored against before (Q5, 2026-11-23),
so the protection is procedural: the generator is refitted here from scratch on the FIT half only, and scored once.

Generator interface (a directory with generator.py):
  fit(pages) -> model            pages: list of dict(folio, section, lines=[[word..]..], pstart=[bool..]) from the FIT half
  n_params(model) -> int         every fitted number and every table entry counts (a word list of n entries counts n)
  generate(model, skeleton, seed) -> list of pages, each a list of lines of words
                                 skeleton: list of dict(folio, section, words_per_line=[int..], pstart=[bool..]) of the SCORE half
                                 (layout only, no words; the same convention as Q5, which used the held-out folios as templates)
Measures (14): the 12 of the Q5 scorecard (q5_scorecard.m12, tolerances from data/out_q5_scorecard.json) plus two line rules:
  L1raw  MI (bits) between a word's first glyph and its line position (initial/medial/final), lines of >= 3 words
  P1raw  MI (bits) between a line-first word's first glyph and whether the line starts a paragraph
  tolerance for L1raw and P1raw: max(2*|FIT - SCORE|, 0.15 * SCORE value).
PASS (registered): mean over seeds 42, 43, 44 inside tolerance on all 14 measures vs the real SCORE half, and n_params <= 2000.
Self-tests (must hold before any candidate is scored): real SCORE half 14/14 against itself trivially; real FIT half reported
(the gate: FIT within 2x tolerance of SCORE on all 14, as Q5); a unigram word-shuffle generator must fail.
Usage: python -I gen_scorer.py selftest | score DIR [label]   -> data/out_gen_scorer[_label].json"""
import sys, json, pathlib, math, random, collections, importlib.util
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "scripts/frozen_sc"), str(R / "scripts"), str(R)]
SEEDS = (42, 43, 44); CAP = 2000
GLY = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
def g0(w):
    for u in GLY:
        if w.startswith(u): return u
    return w[0]
def mi(pairs):
    n = len(pairs); a = collections.Counter(x for x, _ in pairs); b = collections.Counter(y for _, y in pairs); j = collections.Counter(pairs)
    return sum(c / n * math.log2(c * n / (a[x] * b[y])) for (x, y), c in j.items())
def line_rules(pages):
    L1 = mi([(g0(w), "I" if i == 0 else "E" if i == len(l) - 1 else "M") for p in pages for l in p["lines"] if len(l) >= 3 for i, w in enumerate(l) if w])
    P1 = mi([(g0(l[0]), s) for p in pages for l, s in zip(p["lines"], p["pstart"]) if l and l[0]])
    return dict(L1raw=L1, P1raw=P1)
def halves():
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    def pg(f):
        P = [l for l in f.loci if l.locus_type == "P" and l.words]
        return dict(folio=f.folio_id, section=f.section, lines=[list(l.words) for l in P], pstart=[bool(l.is_para_start) for l in P])
    return [pg(f) for f in ZL[0::2]], [pg(f) for f in ZL[1::2]]
def m12(pages):
    """Verbatim copy of q5_scorecard.m12 (importing q5_scorecard would put Gemini's live worktree first on sys.path)."""
    import p3_ruler as P3, line_locate as LL
    from heldout_pairs_v2 import excess
    from self_follow_v2 import analyse
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    pages = [p for p in pages if p[2]]; out = P3.stats(pages)
    out["XC"] = excess([ls for _, _, ls in pages])["XC"]; out["R1"] = analyse(("x", [l for _, _, ls in pages for l in ls]))["lag1"]["overall"]["ratio"]
    sm = fit_mdl_slots([w for _, _, ls in pages for l in ls for w in l], max_affix=3, n_iter=8, seed=0)
    a = evaluate_mdl_slot_channels(pages, sm, seed=0)["I_P_linepos"]; t = evaluate_mdl_slot_channels(LL.trim(pages), sm, seed=0)["I_P_linepos"]; out["EDGE"] = 1 - t / a if a else None
    return out
def measures(pages):
    out = m12([(p["folio"], p["section"], p["lines"]) for p in pages]); out.update(line_rules(pages)); return out
KEYS = None
def tolerances(fit, sc):
    t = json.load(open(R / "data/out_q5_scorecard.json"))["tol"]
    for k in ("L1raw", "P1raw"): t[k] = max(2 * abs(fit[k] - sc[k]), 0.15 * sc[k])
    return t
def inside(st, ref, tol): return [k for k in tol if st.get(k) is not None and abs(st[k] - ref[k]) <= tol[k]]   # None (undefined) counts as outside
def skeleton(pages): return [dict(folio=p["folio"], section=p["section"], words_per_line=[len(l) for l in p["lines"]], pstart=list(p["pstart"])) for p in pages]
def wrap(skel, lines_out):
    return [dict(folio=s["folio"], section=s["section"], lines=[list(l) for l in L], pstart=list(s["pstart"])[:len(L)] + [False] * max(0, len(L) - len(s["pstart"]))) for s, L in zip(skel, lines_out)]
def load(d):
    spec = importlib.util.spec_from_file_location("candidate_generator", pathlib.Path(d) / "generator.py"); m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(pathlib.Path(d))); spec.loader.exec_module(m); return m
def run_seed(a):
    d, seed = a; FIT, SC = halves(); G = load(d); random.seed(seed); np.random.seed(seed)
    model = G.fit([dict(p) for p in FIT]); n = int(G.n_params(model)); sk = skeleton(SC)
    out = measures(wrap(sk, G.generate(model, sk, seed))); frozen_check(); return seed, n, out
def frozen_check():
    bad = [m for m, x in list(sys.modules.items()) if "VoynichManuscript-gemini" in (getattr(x, "__file__", None) or "")]
    assert not bad, f"scorer not frozen: {bad}"
if __name__ == "__main__":
    mode = sys.argv[1]; FIT, SC = halves(); measures(FIT[:3]); frozen_check()
    json.dump(dict(fit=[p["folio"] for p in FIT], score=[p["folio"] for p in SC], rule="ZL folios with paragraph words, file order; even index = fit, odd = score"),
              open(R / "reports/briefs/gen_split.json", "w"), indent=1)
    if mode == "selftest":
        with ProcessPoolExecutor(2) as ex: mf, ms = ex.map(measures, [FIT, SC])
        tol = tolerances(mf, ms); gate = all(abs(mf[k] - ms[k]) <= 2 * tol[k] for k in tol)
        # unigram shuffle: words drawn from the FIT half's word frequencies into the SCORE skeleton
        W = [w for p in FIT for l in p["lines"] for w in l]; rng = random.Random(1); sk = skeleton(SC)
        shuf = wrap(sk, [[[rng.choice(W) for _ in range(n)] for n in s["words_per_line"]] for s in sk]); mu = measures(shuf)
        out = dict(fit=mf, score=ms, tol=tol, gate=gate, inside_fit=inside(mf, ms, tol), shuffle=mu, inside_shuffle=inside(mu, ms, tol))
        for k in tol: print(f"{k:13s} fit {mf[k]:8.4f} score {ms[k]:8.4f} tol {tol[k]:.4f} shuffle {mu[k]}")
        print("GATE", gate, "| FIT inside", len(out["inside_fit"]), "/ 14 | shuffle inside", len(out["inside_shuffle"]), "/ 14 (must not be 14)")
        json.dump(out, open(R / "data/out_gen_scorer_selftest.json", "w"), indent=1, default=float)
    elif mode == "score":
        src = pathlib.Path(sys.argv[2]); label = sys.argv[3] if len(sys.argv) > 3 else src.name
        import shutil   # score a pinned copy outside any collaborator worktree, so helper modules never load from it
        d = R / "data/gen_candidates" / label; shutil.rmtree(d, ignore_errors=True); shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")); d = str(d)
        st = json.load(open(R / "data/out_gen_scorer_selftest.json")); assert st["gate"] and len(st["inside_shuffle"]) < 14, "self-tests not passed"
        with ProcessPoolExecutor(int(__import__("os").environ.get("GEN_WORKERS", "2"))) as ex: res = list(ex.map(run_seed, [(d, s) for s in SEEDS]))
        ms, tol = st["score"], st["tol"]; m = {k: (None if any(r[2][k] is None for r in res) else float(np.mean([r[2][k] for r in res]))) for k in tol}; n = max(r[1] for r in res); ins = inside(m, ms, tol)
        passed = len(ins) == len(tol) and n <= CAP
        for k in tol: print(f"{k:13s} gen {m[k]} real {ms[k]:8.4f} tol {tol[k]:.4f} {'in' if k in ins else 'OUT'}")
        print(f"{label}: {len(ins)}/{len(tol)} inside, n_params {n} (cap {CAP}) ->", "PASS" if passed else "NO PASS")
        json.dump(dict(label=label, dir=str(d), per_seed=[dict(seed=s, n_params=k, stats=v) for s, k, v in res], mean=m, inside=ins, n_params=n, passed=passed),
                  open(R / f"data/out_gen_scorer_{label}.json", "w"), indent=1, default=float)

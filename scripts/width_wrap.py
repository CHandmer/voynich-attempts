"""Pre-registered (NOTES 2026-11-23): does wrapping prose by character width create line-position information? -> data/out_width_wrap.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
NAMES = ["med:lat_med_herbal", "med:dum", "bible:Latin", "bible:Italian", "genre:eng_simples", "med:ces_old"]
def setup():
    global W, PL, C
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    P = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]
    W = [sum(map(len, l)) + len(l) - 1 for p in P for l in p]; PL = [len(p) for p in P if p]
    C = load_comparison_corpora(min_tokens=20000)
def paginate(lines, rng):
    pages, i = [], 0
    while i < len(lines): n = rng.choice(PL); pages.append((f"p{len(pages)}", "x", lines[i:i + n])); i += n
    return pages
def by_width(words, rng):
    lines, cur, w, tgt = [], [], 0, rng.choice(W)
    for x in words:
        add = len(x) + (1 if cur else 0)
        if cur and w + add > tgt: lines.append(cur); cur, w, tgt = [], 0, rng.choice(W); add = len(x)
        cur.append(x); w += add
    if cur: lines.append(cur)
    return lines
def by_count(words, rng, LLn):
    out, i = [], 0
    while i < len(words): n = rng.choice(LLn); out.append(words[i:i + n]); i += n
    return out
def measure(pages):
    import line_locate as LL
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    sm = fit_mdl_slots([w for _, _, ls in pages for l in ls for w in l], max_affix=3, n_iter=8, seed=0)
    a = evaluate_mdl_slot_channels(pages, sm, seed=0); t = evaluate_mdl_slot_channels(LL.trim(pages), sm, seed=0)
    return dict(LP_P=a["I_P_linepos"], LP_S=a["I_S_linepos"], EDGE=(1 - t["I_P_linepos"] / a["I_P_linepos"]) if a["I_P_linepos"] else None,
                mean_len_first=float(np.mean([len(l[0]) for _, _, ls in pages for l in ls])), mean_len_last=float(np.mean([len(l[-1]) for _, _, ls in pages for l in ls])),
                mean_len_all=float(np.mean([len(w) for _, _, ls in pages for l in ls for w in l])))
def job(a):
    name, mode, seed = a
    if "C" not in globals(): setup()
    words = C[name][1][:35000]; rng = random.Random(seed)
    if mode == "width": lines = by_width(words, rng)
    else:
        from ivtff_parser import RAW_DIR, parse_ivtff
        LLn = [len(l) for _ in [0] for l in [ln for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words() for ln in [x.words for x in f.loci if x.locus_type == "P" and x.words]]]
        lines = by_count(words, rng, LLn)
    return name, mode, seed, measure(paginate(lines, rng))
if __name__ == "__main__":
    setup()
    jobs = [(n, m, s) for n in NAMES if n in C for m in ("width", "count") for s in (0, 1)]
    with ProcessPoolExecutor(8, initializer=setup) as ex: res = list(ex.map(job, jobs))
    out = {"rows": [dict(text=n, mode=m, seed=s, **r) for n, m, s, r in res]}
    for n, m, s, r in sorted(res): print(f"{n:22s} {m:6s} s{s}  LP_P {r['LP_P']:.4f} LP_S {r['LP_S']:.4f} EDGE {r["EDGE"] if r["EDGE"] is None else round(r["EDGE"],2)} | len first {r['mean_len_first']:.2f} last {r['mean_len_last']:.2f} all {r['mean_len_all']:.2f}")
    wmax = max(r["LP_P"] for _, m, _, r in res if m == "width"); out["width_max_LP_P"] = wmax
    out["prediction_row_stands"] = wmax < 0.031; out["reword"] = wmax >= 0.039
    print("width-wrapped max LP_P", round(wmax, 4), "row stands" if out["prediction_row_stands"] else ("REWORD" if out["reword"] else "intermediate"))
    json.dump(out, open(R / "data/out_width_wrap.json", "w"), indent=1)

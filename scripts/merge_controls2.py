"""Controls-only (NOTES 2026-11-22), no VMS numbers: context-gated merge. Merge rarer 1-edit neighbour u into t only if their neighbour-word
context vectors (left+right, top-300 context words, add-1) have cosine >= theta. Gate: on 3 planted texts recover >= 5/6 clean statistics
and on the clean texts change <= 1/6, for a single theta. -> data/out_merge_controls2.json"""
import sys, json, pathlib, collections, itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import merge_controls as MC
from vms.battery_inv import INVU
THETAS = (0.3, 0.5, 0.7, 0.85)
def ctx(lines, top):
    ti = {w: i for i, w in enumerate(top)}; V = collections.defaultdict(lambda: np.ones(2 * len(top)))
    for l in lines:
        for i, w in enumerate(l):
            if i > 0 and l[i - 1] in ti: V[w][ti[l[i - 1]]] += 1
            if i + 1 < len(l) and l[i + 1] in ti: V[w][len(top) + ti[l[i + 1]]] += 1
    return V
def merge_ctx(lines, theta):
    c = collections.Counter(w for l in lines for w in l); S = set(c); al = sorted(set("".join(S))); top = [w for w, _ in c.most_common(300)]
    V = ctx(lines, top); head = {}
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    for t, n in c.most_common():
        if t in head: continue
        head[t] = t
        for u in MC.neighbours1(t, S, al):
            if u not in head and c[u] < n and c[u] >= 1 and cos(V[t], V[u]) >= theta: head[u] = t
    return [[head[w] for w in l] for l in lines]
def job(a):
    name, lines, v, lam, theta = a; clean = MC.stats(lines); P = MC.plant(lines, v, lam, 0); mp = MC.stats(merge_ctx(P, theta)); mc = MC.stats(merge_ctx(lines, theta))
    rec = sum(abs(mp[k] - clean[k]) <= MC.TOL[k] for k in INVU); chg = sum(abs(mc[k] - clean[k]) > MC.TOL[k] for k in INVU)
    return dict(text=name, v=v, lam=lam, theta=theta, recovered=rec, clean_changed=chg, merged_planted=mp, merged_clean=mc, clean=clean)
if __name__ == "__main__":
    import multilang_stats as M, genre_wordorder as GW, ga_scheme as GS, verse_lines as VL
    C = M.corpora(40000); lat = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]); latl, i, j = [], 0, 0
    while i < len(lat): n = GW.LL[j % len(GW.LL)]; latl.append(lat[i:i + n]); i += n; j += 1
    texts = [("Latin herbal", MC.trunc(latl)), ("Dalimil", MC.trunc([GS.clean(l) for l in VL.lines_of(VL.SRC["Dalimil (ces_old)"], 40000)])), ("Chaucer", MC.trunc([GS.clean(l) for l in VL.lines_of(VL.SRC["Chaucer (enm)"], 40000)]))]
    texts = [(n, [l for l in ls if l]) for n, ls in texts]
    jobs = [(n, ls, v, lam, th) for n, ls in texts for v, lam in ((0.2, 1), (0.35, 2), (0.5, 3)) for th in THETAS]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    for th in THETAS:
        rs = [r for r in res if r["theta"] == th]
        print(f"theta {th}: recovered " + " ".join(f"{r['text'][:6]}@{r['v']}:{r['recovered']}" for r in rs) + " | clean changed " + " ".join(sorted({f"{r['text'][:6]}:{r['clean_changed']}" for r in rs})))
    gate = {th: all(r["recovered"] >= 5 and r["clean_changed"] <= 1 for r in res if r["theta"] == th) for th in THETAS}
    print("gate per theta:", gate); json.dump(dict(res=res, gate=gate), open(D / "out_merge_controls2.json", "w"), indent=1, default=float)

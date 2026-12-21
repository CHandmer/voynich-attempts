"""Controls-only run (NOTES 2026-11-22), no VMS numbers: plant reusable one-edit spelling variants into natural texts until 1-edit neighbour
share and hapax look VMS-like; test whether a fixed one-step merge rule recovers the clean word-identity statistics, and what it does to
clean texts. -> data/out_merge_controls.json"""
import sys, json, random, pathlib, collections, itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import key_invariant as KI, verse_lines as VL, multilang_stats as M, genre_wordorder as GW, ga_scheme as GS
REC = json.load(open(D / "out_invariant_recheck.json")); TOL = REC["tol"]
N = 34985
def neighbours1(w, S, alpha):
    out = set()
    for i in range(len(w)):
        x = w[:i] + w[i + 1:]
        if x in S: out.add(x)
        for a in alpha:
            y = w[:i] + a + w[i + 1:]
            if y != w and y in S: out.add(y)
    for i in range(len(w) + 1):
        for a in alpha:
            y = w[:i] + a + w[i:]
            if y in S: out.add(y)
    return out
def density(words):
    c = collections.Counter(words); T = [w for w, n in c.most_common() if n >= 2][:1500]; S = set(T); al = sorted(set("".join(T)))
    return float(np.mean([bool(neighbours1(w, S, al)) for w in T]))
def merge(lines):
    c = collections.Counter(w for l in lines for w in l); S = set(c); al = sorted(set("".join(S))); head = {}
    for t, n in c.most_common():
        if t in head: continue
        head[t] = t
        for u in neighbours1(t, S, al):
            if u not in head and c[u] < n: head[u] = t
    return [[head[w] for w in l] for l in lines]
def plant(lines, v, lam, seed):
    rng = random.Random(seed); c = collections.Counter(w for l in lines for w in l); al = sorted(set("".join(c))); var = {}
    def variants(w):
        if w not in var:
            k = max(1, int(round(lam * np.log1p(c[w])))); vs = []
            for _ in range(k):
                i = rng.randrange(len(w) + 1); op = rng.random()
                if op < 0.4 and i < len(w): x = w[:i] + rng.choice(al) + w[i + 1:]
                elif op < 0.7 and len(w) > 2 and i < len(w): x = w[:i] + w[i + 1:]
                else: x = w[:i] + rng.choice(al) + w[i:]
                vs.append(x)
            var[w] = vs
        return var[w]
    return [[(rng.choice(variants(w)) if rng.random() < v else w) for w in l] for l in lines]
def stats(lines): L = KI.paginate(lines); st = battery_inv(L); st["density"] = density([w for l in lines for w in l]); st["types"] = len({w for l in lines for w in l}); return st
def trunc(lines):
    out, n = [], 0
    for l in lines:
        out.append(l); n += len(l)
        if n >= N: break
    return out
def job(a):
    name, lines, v, lam = a; clean = stats(lines); P = plant(lines, v, lam, 0); pl = stats(P); mp = stats(merge(P)); mc = stats(merge(lines))
    rec = {k: abs(mp[k] - clean[k]) <= TOL[k] for k in INVU}
    return dict(text=name, v=v, lam=lam, clean=clean, planted=pl, merged_planted=mp, merged_clean=mc, recovered=sum(rec.values()), rec=rec)
if __name__ == "__main__":
    C = M.corpora(40000)
    lat = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]); latl, i, j = [], 0, 0
    while i < len(lat): n = GW.LL[j % len(GW.LL)]; latl.append(lat[i:i + n]); i += n; j += 1
    texts = [("Latin herbal (wrapped)", trunc(latl)), ("Dalimil (lines)", trunc([GS.clean(l) for l in VL.lines_of(VL.SRC["Dalimil (ces_old)"], 40000)])),
             ("Chaucer (lines)", trunc([GS.clean(l) for l in VL.lines_of(VL.SRC["Chaucer (enm)"], 40000)]))]
    texts = [(n, [l for l in ls if l]) for n, ls in texts]
    jobs = [(n, ls, v, lam) for n, ls in texts for v, lam in itertools.product((0.2, 0.35, 0.5), (1, 2, 3))]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    show = ["S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11u", "S12u", "density", "types"]
    print(f"{'text':24s} {'v':>4s} {'lam':>3s} {'stage':14s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in show))
    for r in res:
        for stg in ("clean", "planted", "merged_planted", "merged_clean"):
            if stg in ("clean", "merged_clean") and (r["v"], r["lam"]) != (0.2, 1): continue
            st = r[stg]; print(f"{r['text'][:24]:24s} {r['v']:4.2f} {r['lam']:3.0f} {stg:14s} " + " ".join(f"{st[k]:7.3f}" if k != "types" else f"{st[k]:7d}" for k in show) + (f"  recovered {r['recovered']}/6" if stg == "merged_planted" else ""))
    json.dump(res, open(D / "out_merge_controls.json", "w"), indent=1, default=float)

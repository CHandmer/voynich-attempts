"""Registered 2026-12-03 (NOTES): paragraph units v2, MH rate ratio on rare words (freq <= 30 in the text)."""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import para_units as P1
def rr(pages, near, maxf=30, seed=1):
    freq = collections.Counter(w for L in pages.values() for (_, _, ws) in L for w in ws)
    strata = collections.defaultdict(lambda: [0, 0, 0, 0])
    for pg, L in pages.items():
        ls = [(i, p, [w for w in ws[1:-1] if freq[w] <= maxf]) for i, (p, f, ws) in enumerate(L) if not f]
        for x in range(len(ls)):
            for y in range(x + 1, len(ls)):
                i, p, a = ls[x]; j, q, b = ls[y]; d = j - i
                if d > 5: break
                if not a or not b: continue
                v = sum(P1.ed1(u, w) for u in a for w in b) if near else sum(u == w for u in a for w in b)
                s = strata[(pg, d)]
                if p == q: s[0] += v; s[1] += len(a) * len(b)
                else: s[2] += v; s[3] += len(a) * len(b)
    keys = [k for k, s in strata.items() if s[1] and s[3]]; bypg = collections.defaultdict(list)
    for k in keys: bypg[k[0]].append(k)
    def est(ks):
        num = den = 0.0
        for k in ks: a, na, b, nb = strata[k]; N = na + nb; num += a * nb / N; den += b * na / N
        return num / den if den else float("nan")
    rng = random.Random(seed); pg = list(bypg); bs = sorted(est([k for p in rng.choices(pg, k=len(pg)) for k in bypg[p]]) for _ in range(1000))
    return dict(rr=est(keys), ci=[bs[25], bs[974]], pages=len(pg))
def run():
    import cc
    out = {}; rng = random.Random(0); ps = []
    for i in range(300):
        voc = [f"w{rng.randrange(3000)}" for _ in range(40)]; common = [f"c{j}" for j in range(30)]
        ps.append([rng.choice(voc) if rng.random() < 0.3 else rng.choice(common) for _ in range(60)])
    out["synthetic"] = dict(exact=rr(P1.layout(ps, 9, 14), 0)); print("synthetic", out["synthetic"], flush=True)
    V, meta = P1.vms(); wpl = int(np.median([len(ws) for L in V.values() for (_, f, ws) in L])); lpp = int(np.median([len(L) for L in V.values()]))
    for lab, sel in (("VMS all", lambda m: True), ("VMS A", lambda m: m.get("$L") == "A"), ("VMS B", lambda m: m.get("$L") == "B")):
        Q = {k: v for k, v in V.items() if sel(meta[k])}; out[lab] = {k: rr(Q, nr) for k, nr in (("exact", 0), ("near", 1))}; print(lab, out[lab], flush=True)
    srcs = {c: R / f"data/corpora/genre/{c}.txt" for c in P1.CTRL}; srcs["spa_old"] = R / "data/corpora/medieval/spa_old.txt"; srcs["lat_med_herbal"] = R / "data/corpora/medieval/lat_med_herbal.txt"
    for c, path in srcs.items():
        ps = P1.paras(path); out[f"plain:{c}"] = {k: rr(P1.layout(ps, wpl, lpp), nr) for k, nr in (("exact", 0), ("near", 1))}
        flat = [w for p in ps for w in p]
        for sh in ("short", "long"):
            enc, _ = cc.cipher(flat, sh, "native", random.Random(0)); it = iter(enc); eps = [[next(it) for _ in p] for p in ps]
            out[f"cipher-{sh}:{c}"] = {k: rr(P1.layout(eps, wpl, lpp), nr) for k, nr in (("exact", 0), ("near", 1))}
        print(c, "done", flush=True)
        json.dump(out, open(R / "reports/para_units2.json", "w"), indent=1)
if __name__ == "__main__": run()

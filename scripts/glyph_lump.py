"""Pre-registered (NOTES 2026-11-24): glyph-level lumping. For each glyph pair (x, y), do the word pairs a.x.b / a.y.b share neighbours
and pages beyond a frequency/length/slot baseline? Controls gate (planted letter variants in Latin herbal, Dalimil, Chaucer) first. -> data/out_glyph_lump.json"""
import sys, json, pathlib, random, collections, math, itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import verse_lines as VL, ga_scheme as GS, key_invariant as KI
from phonotactics import INV, toks
NW = 35000; TOP = 500
import os; V2 = os.environ.get("LUMP_V2") == "1"; MINN = 20 if V2 else 10; KEY = "lo" if V2 else "nb"

def cos(a, b):
    if not a or not b: return 0.0
    s = sum(v * b.get(k, 0) for k, v in a.items()); return s / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))

def analyse(pages, unit, seed=0, cov=None):
    """pages: list of (pid, [word lists]). Returns per glyph pair stats."""
    f = collections.Counter(w for _, ls in pages for l in ls for w in l)
    top = {w for w, _ in f.most_common(TOP)}; nb = collections.defaultdict(collections.Counter); pg = collections.defaultdict(collections.Counter)
    for pid, ls in pages:
        for l in ls:
            for i, w in enumerate(l):
                pg[w][pid] += 1
                if i: nb[w]["L" + (l[i - 1] if l[i - 1] in top else "~")] += 1
                if i + 1 < len(l): nb[w]["R" + (l[i + 1] if l[i + 1] in top else "~")] += 1
    U = {w: tuple(unit(w)) for w in f if f[w] >= 2}; groups = collections.defaultdict(list)
    for w, t in U.items():
        for i in range(len(t)): groups[(t[:i], t[i + 1:], i)].append((t[i], w))
    rows = []
    for (pre, suf, i), g in groups.items():
        for (x, u), (y, v) in itertools.combinations(sorted(g), 2):
            if x == y: continue
            slot = 0 if i == 0 else 2 if i == len(pre) + len(suf) else 1
            a, b = sorted((math.log(f[u]), math.log(f[v])))
            rows.append((tuple(sorted((x, y))), cos(nb[u], nb[v]), cos(pg[u], pg[v]), a, b, len(pre) + len(suf) + 1, slot) + ((cov[u] + cov[v], abs(cov[u] - cov[v])) if cov else ()))
    if not rows: return {}
    X = np.array([[1, r[3], r[4], r[5], r[6] == 0, r[6] == 2] + list(r[7:]) for r in rows], float); out = {}
    res = {}
    for j, name in ((1, "nb"), (2, "pg")):
        y = np.array([r[j] for r in rows]); w, *_ = np.linalg.lstsq(X, y, rcond=None); res[name] = y - X @ w
    by = collections.defaultdict(list)
    for k, r in enumerate(rows): by[r[0]].append(k)
    rng = np.random.default_rng(seed)
    for pair, ks in by.items():
        if len(ks) < MINN: continue
        ks = np.array(ks); o = dict(n=len(ks))
        for name in ("nb", "pg"):
            v = res[name][ks]; bs = v[rng.integers(0, len(v), (1000, len(v)))].mean(1)
            o[name] = float(v.mean()); o[name + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; o[name + "_bs"] = bs
        o["lo"] = o["nb_ci"][0]
        out["/".join(pair)] = o
    return out

def ctrl_pages(name):
    p = {"Latin herbal": D / "corpora/medieval/lat_med_herbal.txt", **VL.SRC}[name]
    lines, n = [], 0
    for l in (GS.clean(x) for x in VL.lines_of(p, 400000)):
        if len(l) >= 3: lines.append(l); n += len(l)
        if n >= NW: break
    return [(k, v) for k, v in KI.paginate(lines).items()]

def plant(pages, seed):
    rng = random.Random(seed); c = collections.Counter(ch for _, ls in pages for l in ls for w in l for ch in w); tot = sum(c.values())
    common = sorted(ch for ch, v in c.items() if v / tot >= 0.02); rng.shuffle(common); P = [(common[0], common[1]), (common[2], common[3])]
    def sw(w):
        for x, y in P:
            if x in w and rng.random() < 0.5: w = w.replace(x, y)
        return w
    return [(pid, [[sw(w) for w in l] for l in ls]) for pid, ls in pages], ["/".join(sorted(p)) for p in P]

def job(a):
    kind, name = a
    if kind == "clean": return a, analyse(ctrl_pages(name), list)
    if kind == "planted": pg, P = plant(ctrl_pages(name), 7); r = analyse(pg, list); r["_planted"] = P; return a, r
    import info_ledger as IL
    pg = [(p, [l[0] for l in ls]) for p, s, ls in IL.get("VMS") if name == "VMS" or s.startswith(name[-1] + "|")]
    U = sorted(INV["T2"], key=len, reverse=True); return a, analyse(pg, lambda w: toks(w, U))

def strip(r): return {k: ({kk: vv for kk, vv in v.items() if not kk.endswith("_bs")} if isinstance(v, dict) else v) for k, v in r.items()}
def rank(r, by=None):
    by = by or KEY
    return sorted((k for k in r if not k.startswith("_")), key=lambda k: -r[k][by])
def _rank_old(r, by="nb"): return sorted((k for k in r if not k.startswith("_")), key=lambda k: -r[k][by])

if __name__ == "__main__":
    C3 = ["Latin herbal", "Dalimil (ces_old)", "Chaucer (enm)"]
    jobs = [("clean", c) for c in C3 + ["Maerlant (dum)"]] + [("planted", c) for c in C3]
    with ProcessPoolExecutor(6) as ex: Rs = dict(ex.map(job, jobs))
    gate, planted_bs = {}, []
    for c in C3:
        r = Rs[("planted", c)]; rk = rank(r); ok = all(p in r and rk.index(p) < 3 for p in r["_planted"])
        gate[c] = dict(planted=r["_planted"], ranks=[rk.index(p) + 1 if p in r else None for p in r["_planted"]], top5=[(k, round(r[k]["nb"], 3)) for k in rk[:5]], ok=ok)
        planted_bs += [r[p]["nb_bs"] for p in r["_planted"] if p in r]
    thr = float(np.percentile(np.concatenate(planted_bs), 5)) if planted_bs else float("nan")
    clean_max = {c: max(((k, Rs[("clean", c)][k][KEY]) for k in rank(Rs[("clean", c)])[:1]), default=None) for c in C3}
    valid = sum(g["ok"] for g in gate.values()) >= 2 and all(v is None or v[1] < thr for v in clean_max.values())
    out = dict(gate=gate, threshold=thr, clean_top=clean_max, valid=valid,
               descriptive={c: [(k, round(Rs[("clean", c)][k]["nb"], 3), round(Rs[("clean", c)][k]["pg"], 3), Rs[("clean", c)][k]["n"]) for k in rank(Rs[("clean", c)])[:12]] for c in C3 + ["Maerlant (dum)"]})
    print(json.dumps(out, indent=1), flush=True)
    if valid:
        with ProcessPoolExecutor(3) as ex: V = dict(ex.map(job, [("vms", n) for n in ("VMS", "VMS A", "VMS B")]))
        v, a, b = (V[("vms", n)] for n in ("VMS", "VMS A", "VMS B"))
        cand = [k for k in v if v[k]["nb_ci"][0] > thr and k in a and k in b and a[k]["nb_ci"][0] > thr and b[k]["nb_ci"][0] > thr]
        out["vms"] = {n: strip(V[("vms", n)]) for n in ("VMS", "VMS A", "VMS B")}; out["candidates"] = cand
        out["vms_top"] = [(k, round(v[k]["nb"], 3), [round(x, 3) for x in v[k]["nb_ci"]], round(v[k]["pg"], 3), v[k]["n"]) for k in rank(v)[:20]]
        print("VMS top:", json.dumps(out["vms_top"]), "\ncandidates:", cand)
    else: print("GATE FAILED: VMS not run")
    json.dump(out, open(D / ("out_glyph_lump_v2.json" if V2 else "out_glyph_lump.json"), "w"), indent=1)

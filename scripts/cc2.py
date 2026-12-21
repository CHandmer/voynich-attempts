"""Crossed calibration v2 (declared final; NOTES 2026-12-02). Fixes from pass 1: the copier keeps its generated lines (split/join WITHIN
lines; no re-wrap), the decode checker searches all parses. DEV = 8 draws per cell + the pass-1 externals (burned, so dev material);
features are developed on DEV only. The SEALED set (fresh seeds, new Timm-port and Gemini seeds) is built and read only after the DEV
cross-fits pass, under a gate registered in NOTES at that point. The VMS is read only if that gate passes.

  python scripts/cc2.py dev        build DEV plants + features -> data/cc/v2_dev.json
  python scripts/cc2.py report     DEV report: per-cell feature means, knob checks, leave-one-out-by-factor fits
"""
import sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import cc
D = cc.D; GL = cc.GL
DEV_SEEDS = list(range(8))

def parses(stream, inv, target):
    n = len(stream); seen = set(); stack = [(0, 0)]; best = 0
    while stack:
        i, j = stack.pop()
        if (i, j) in seen: continue
        seen.add((i, j)); best = max(best, i)
        if i >= n: continue
        if stream[i] in "uv": stack.append((i + 1, j))
        for L in (1, 2):
            g = stream[i:i + L]
            if g in inv and j < len(target) and target[j] in inv[g]: stack.append((i + L, j + 1))
    return best >= n - 2
cc.parses = parses

def copier(shape, route, setting, rng, lay):
    """as cc.copier, but returns PAGES with the generation lines kept; re-spacing is done within each line."""
    pc = rng.uniform(0.3, 0.7); pp = rng.uniform(0.0, 0.6); ms = rng.uniform(0.05, 0.3); mi = rng.uniform(0.0, 0.1); back = rng.randint(1, 4)
    cls_share = rng.uniform(0.0, 1.0); perm = list(range(22)); rng.shuffle(perm); K = rng.randint(4, 8); cls = {GL[g]: i % K for i, g in enumerate(perm)}
    members = defaultdict(list)
    for g, c in cls.items(): members[c].append(g)
    mean_len = {"short": 5, "long": 10}[shape]
    if route == "respaced": mean_len = {"short": 10, "long": 5}[shape]
    lex, T = cc.lexicon(mean_len, 2000 if setting == "A" else 5000, rng); zipf = 1.0 if setting == "A" else 1.15
    wts = np.array([1 / (r + 1) ** zipf for r in range(len(lex))]); wts /= wts.sum(); nr = np.random.default_rng(rng.randrange(1 << 30))
    def mutate(w):
        out = []
        for ch in w:
            r = rng.random()
            if r < ms:
                if rng.random() < cls_share and len(members[cls[ch]]) > 1: out.append(rng.choice([g for g in members[cls[ch]] if g != ch]))
                else: out.append(GL[int(nr.choice(22, p=T[GL.index(out[-1]) if out else 22]))])
            elif r < ms + mi / 2: continue
            else: out.append(ch)
            if rng.random() < mi / 2: out.append(GL[int(nr.choice(22, p=T[GL.index(out[-1])]))])
        return "".join(out) or w
    pages, n = [], 0
    for pg in lay:
        lines = []
        for ln in pg:
            new = []
            for wi in range(len(ln)):
                src = lines[-back:]
                if src and rng.random() < pc:
                    cand = [l[wi] for l in src if wi < len(l)] if rng.random() < pp else []
                    w = mutate(rng.choice(cand) if cand else rng.choice([x for l in src for x in l]))
                else: w = lex[int(nr.choice(len(lex), p=wts))]
                new.append(w)
            lines.append(new)
        if route == "respaced":
            if shape == "short": lines = [[y for w in l for y in ([w[:len(w) // 2], w[len(w) // 2:]] if len(w) >= 6 else [w])] for l in lines]
            else: lines = [[l[i] + (l[i + 1] if i + 1 < len(l) else "") for i in range(0, len(l), 2)] for l in lines]
        pages.append(lines); n += sum(map(len, lines))
        if n >= 35000: break
    return pages, dict(copy=pc, same_position=pp, sub=ms, indel=mi, back_lines=back, class_share=cls_share)

def plant(ci, sd, pt):
    m, sh, ro, px = cc.CELLS[ci]; rng = random.Random(1000 * ci + sd + 7919)
    if m == "cipher": words, meta = cc.cipher(pt[px], sh, ro, rng); pages = cc.layout(words, sd + 7)
    else:
        lay = cc.layout(pt["bible"] * (2 if (sh, ro) == ("long", "respaced") else 1), sd); pages, meta = copier(sh, ro, px, rng, lay)
    return dict(mech=m, shape=sh, route=ro, src=px, seed=sd, meta=meta, mean_len=float(np.mean([len(w) for p in pages for l in p for w in l]))), pages

def _job(a):
    kind, x = a
    if kind == "plant":
        ci, sd = x; pt = _job.pt; info, pages = plant(ci, sd, pt); return dict(part="dev", **info, **FEAT(pages))
    return dict(part="dev-external", mech="copier", name=x[0], **FEAT(x[1]))
def FEAT(pages):
    f = cc.features(pages); adj = tot = 0
    for pg in pages:
        pg = [l for l in pg if l]
        for li in range(1, len(pg)):
            for w in pg[li]:
                if len(w) < 4: continue
                for l in pg[max(0, li - 3):li]:
                    for x in l:
                        if len(x) == len(w):
                            d = [i for i, (p, q) in enumerate(zip(w, x)) if p != q]
                            if len(d) == 2: tot += 1; adj += d[1] - d[0] == 1
    f["F5"] = (adj + 1) / (tot + 2); f["n_swaps2"] = tot; return f

def dev():
    from multiprocessing import Pool
    pt = {k: cc.plaintext(k) for k in ("bible", "herbal")}; _job.pt = pt
    jobs = [("plant", (ci, sd)) for ci in range(len(cc.CELLS)) for sd in DEV_SEEDS] + [("ext", (e["name"], e["pages"])) for e in cc.externals()]
    with Pool(2, initializer=_init, initargs=(pt,)) as pool: rows = pool.map(_job, jobs)
    json.dump(rows, open(D / "v2_dev.json", "w"), indent=1); print(len(rows), "DEV rows")
def _init(pt): _job.pt = pt

def report(feats=cc.FEATS):
    F = json.load(open(D / "v2_dev.json")); P = [r for r in F if r["part"] == "dev"]; E = [r for r in F if r["part"] == "dev-external"]
    print("per-cell means (F..., mean_len, near_share)")
    cells = defaultdict(list)
    for r in P: cells[(r["mech"], r["shape"], r["route"], r["src"])].append(r)
    for k, rs in sorted(cells.items()): print(" ", k, [round(float(np.mean([r[f] for r in rs])), 3) for f in feats], round(float(np.mean([r["mean_len"] for r in rs])), 2), round(float(np.mean([r["near_share"] for r in rs])), 3))
    cop = [r for r in P if r["mech"] == "copier"]; cip = [r for r in P if r["mech"] == "cipher"]
    print("knob: F1 vs copier same_position r = %.2f" % np.corrcoef([r["meta"]["same_position"] for r in cop], [r["F1"] for r in cop])[0, 1])
    print("knob: F2 vs cipher stickiness r = %.2f" % np.corrcoef([r["meta"]["stickiness"] for r in cip], [r["F2"] for r in cip])[0, 1])
    print("externals:", [(r["name"][:22], [round(r[f], 3) for f in feats]) for r in E])
    def acc(tr, te):
        if not te: return None
        sc, m = fitf(tr, feats); return float(np.mean([(p >= 0.5) == (r["mech"] == "cipher") for p, r in zip(predf(sc, m, te, feats), te)]))
    out = {}
    for fac, vals in (("shape", ("short", "long")), ("route", ("native", "respaced"))):
        for v in vals: out[f"leave {fac}={v} out"] = acc([r for r in P if r[fac] != v], [r for r in P if r[fac] == v])
    out["leave herbal ciphers out"] = acc([r for r in P if r["src"] != "herbal"], [r for r in P if r["src"] == "herbal"])
    out["leave copier lexicon B out"] = acc([r for r in P if r["src"] != "B"], [r for r in P if r["src"] == "B"])
    out["all DEV -> externals (copier)"] = acc(P, E)
    for k, v in out.items(): print(" ", k, v)
    return out
def fitf(rows, feats):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.array([[r[k] for k in feats] for r in rows]); y = np.array([r["mech"] == "cipher" for r in rows])
    sc = StandardScaler().fit(X); return sc, LogisticRegression(C=1.0).fit(sc.transform(X), y)
def predf(sc, m, rows, feats): return m.predict_proba(sc.transform(np.array([[r[k] for k in feats] for r in rows])))[:, 1]

def subsets():
    import itertools
    for k in (1, 2, 3):
        for fs in itertools.combinations(["F1", "F2", "F3", "F4", "F5"], k):
            print("=== features", fs); report(list(fs))
if __name__ == "__main__":
    {"dev": dev, "report": report, "subsets": subsets}[sys.argv[1]]()

"""2026-12-06 descriptive (advisor checks before registering the generator): W9 by edit-distance filter and line position, VMS vs Timm seeds."""
import sys, random, collections, pickle, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts")]
import census as C
def lev(a, b):
    a, b = C.glyphs(a), C.glyphs(b); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
def w9(P, keep):
    W = collections.Counter(w for p in P for l in p["lines"] for w in l); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter("".join(C.glyphs(w)[1:]) for p in P for l in p["lines"] for w in l); topr = {r for r, _ in RR.most_common(60)}
    def pairs(p):
        out = []
        for l in p["lines"]:
            for i, (a, b) in enumerate(zip(l, l[1:])):
                if not keep(a, b, i, len(l)): continue
                g = C.glyphs(b); r = "".join(g[1:]); out.append(((g[0], a if a in topw else "."), r if r in topr else "."))
        return out
    return C.pmi_terms(P, pairs)
def posnull(P, rng):
    """swap words between lines of the same page at the same (from-start) position; keeps position, breaks adjacency."""
    out = []
    for p in P:
        L = [list(l) for l in p["lines"]]; bypos = collections.defaultdict(list)
        for li, l in enumerate(L):
            for i in range(len(l)): bypos[i].append(li)
        for i, lis in bypos.items():
            vals = [L[li][i] for li in lis]; rng.shuffle(vals)
            for li, v in zip(lis, vals): L[li][i] = v
        out.append(C.cp(p, L))
    return out
C.NULLS["pos"] = posnull
D = {}
FILT = {"gross": lambda a, b, i, n: True, "d>=2": lambda a, b, i, n: lev(a, b) >= 2, "d>=3": lambda a, b, i, n: lev(a, b) >= 3, "d>=4": lambda a, b, i, n: lev(a, b) >= 4,
        "rest differs": lambda a, b, i, n: C.glyphs(a)[1:] != C.glyphs(b)[1:], "interior only": lambda a, b, i, n: i >= 1 and i + 1 <= n - 2}
def run(name, P, k=20):
    C.set_text_class(name); res = {}
    for fn, kf in FILT.items():
        for nl in ("line", "pos"):
            if nl == "pos" and fn not in ("gross", "interior only"): continue
            s = C.summarise(C.terms(dict(f=lambda Q, kf=kf: w9(Q, kf), null=nl), P, random.Random(1), k)); res[f"{fn} | {nl} null"] = (round(s["E"], 4), round(s["se"], 4))
    D[name] = res; print(name, res, flush=True)
run("VMS", C.vms_pages("ZL"))
T = pickle.load(open(C.CACHE, "rb"))
for nm in ("Timm:301", "Timm:302", "Timm:303", "Timm:304", "Timm:305"): run(nm, T[nm])
json.dump(D, open(R / "reports/w9_decompose.json", "w"), indent=1)

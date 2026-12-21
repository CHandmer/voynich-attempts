"""Registered 2026-12-06 (NOTES): corrected neighbour yardstick, both sides. -> reports/yardstick2.json"""
import os, sys, json, random, pickle, pathlib, collections, zlib, multiprocessing as mp
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C
ROW = {r["id"]: r for r in C.ROWS}
POS = ["W3", "W4", "W6", "W8", "W5pp"]; NUL = ["W1", "W2", "W7", "W9", "W9b"]; EDGE = ["first W3", "last W3", "L1", "L2", "L3", "L4"]
EVA_ONLY = {"W6", "W7", "W8"}
UNFIT = {"DMark": {"W3", "W6", "W8"}, "DEdge": {"W3"}}
K = 20
def interior(P): return [C.cp(p, [l[1:-1] for l in p["lines"] if len(l) >= 4]) for p in P]
def posnull(P, rng):
    out = []
    for p in P:
        L = [list(l) for l in p["lines"]]; by = collections.defaultdict(list)
        for li, l in enumerate(L):
            for i in range(len(l)): by[i].append(li)
        for i, lis in by.items():
            v = [L[li][i] for li in lis]; rng.shuffle(v)
            for li, w in zip(lis, v): L[li][i] = w
        out.append(C.cp(p, L))
    return out
def swap_null(pos):
    def f(P, rng):
        out = []
        for p in P:
            L = [list(l) for l in p["lines"]]; ix = [i for i, l in enumerate(L) if len(l) >= 3]; v = [L[i][pos] for i in ix]; rng.shuffle(v)
            for i, w in zip(ix, v): L[i][pos] = w
            out.append(C.cp(p, L))
        return out
    return f
C.NULLS["pp"] = posnull; C.NULLS["swapfirst"] = swap_null(0); C.NULLS["swaplast"] = swap_null(-1)
def edge_w3(which):
    def f(P):
        def pairs(p):
            out = []
            for l in p["lines"]:
                if len(l) < 3: continue
                a, b = (l[0], l[1]) if which == "first" else (l[-2], l[-1]); out.append((C.glyphs(a)[-1], C.glyphs(b)[0]))
            return out
        return C.pmi_terms(P, pairs)
    return f
def summ(f, null, P, seed=1):
    s = C.summarise(C.terms(dict(f=f, null=null), P, random.Random(seed), K)); return [round(s["E"], 5), round(s["se"], 5), round(s["z"], 2)]
def score(args):
    name, cls_, P, eva = args
    C.set_text_class(cls_); Pi = interior(P); out = {}
    for rid in ["W1", "W2", "W3", "W4", "W6", "W7", "W8", "W9", "W9b"]:
        if rid in EVA_ONLY and not eva: continue
        out[rid] = summ(ROW[rid]["f"], "line", Pi)
    out["W5pp"] = summ(ROW["W5"]["f"], "pp", Pi)
    out["first W3"] = summ(edge_w3("first"), "swapfirst", P); out["last W3"] = summ(edge_w3("last"), "swaplast", P)
    if eva or True:
        for rid in ("L1", "L2", "L3", "L4"):
            try: out[rid] = summ(ROW[rid]["f"], ROW[rid]["null"], P)
            except Exception as e: out[rid] = None
    print(name, {k: v[0] if v else None for k, v in out.items()}, flush=True); return name, out
def texts():
    V = C.vms_pages("ZL"); rng = random.Random(7)
    neg_line = [C.cp(p, [(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in V]
    # W5pp negative control: interior words swapped across lines within page at the same slot (applied to interior positions only)
    def neg_pp(P, rng):
        Q = interior(P); Q2 = posnull(Q, rng); out = []
        for p, q in zip(P, Q2):
            it = iter(q["lines"]); L = []
            for l in p["lines"]: L.append([l[0]] + next(it) + [l[-1]] if len(l) >= 4 else list(l))
            out.append(C.cp(p, L))
        return out
    T = [("VMS", "VMS", V, True), ("Takahashi", "Takahashi", C.vms_pages("T"), True), ("VMS negctrl-line", "VMS", neg_line, True), ("VMS negctrl-pp", "VMS", neg_pp(V, rng), True)]
    cache = pickle.load(open(C.CACHE, "rb"))
    for g in ("Timm", "D0", "Davoid", "Dpersev", "Ddrift", "D2tab", "Grille", "GrilleS", "GrilleL", "DMark", "DEdge"):
        for sd in range(301, 306):
            nm = f"{g}:{sd}"
            if nm in cache: T.append((nm, nm, cache[nm], True))
    for b in ("Latin", "Italian", "German"): T.append((f"Bible:{b}", f"Bible:{b}", cache[f"Bible:{b}"], False))
    import cc, w9_cipher_plants as WP
    pt = {k: cc.plaintext(k) for k in ("herbal", "bible")}
    for px in ("herbal", "bible"):
        for sh in ("short", "long"):
            for ro in ("native", "respaced"):
                for sd in range(3):
                    r_ = random.Random(zlib.crc32(f"{px}|{sh}|{ro}".encode()) + sd); words, meta = cc.cipher(pt[px], sh, ro, r_)
                    T.append((f"cipher:{px}:{sh}/{ro}:s{sd}", "plant", WP.pages(cc.layout(words, sd + 7)), False))
    return T
if __name__ == "__main__":
    T = texts(); print("texts", len(T), flush=True)
    with mp.Pool(2) as pool: res = dict(pool.map(score, T, chunksize=1))
    json.dump(res, open(R / "reports/yardstick2_raw.json", "w"), indent=1); print("done")

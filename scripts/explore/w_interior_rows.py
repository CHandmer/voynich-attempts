"""2026-12-06 descriptive (advisor items 2-3). (a) W1-W9b on interior-only text (each line -> l[1:-1], lines <4 words dropped), line null
== interior pairs under an edge-fixed null. (b) Edge pairs (first, last) with a position-keeping cross-line swap null (W9-style and W3-style)."""
import sys, random, json, pickle, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts")]
import census as C
ROW = {r["id"]: r for r in C.ROWS}; IDS = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W9b"]
def interior(P): return [C.cp(p, [l[1:-1] for l in p["lines"] if len(l) >= 4]) for p in P]
def swap_null(pos):
    def f(P, rng):
        out = []
        for p in P:
            L = [list(l) for l in p["lines"]]; ix = [i for i, l in enumerate(L) if len(l) >= 3]; v = [L[i][pos] for i in ix]; rng.shuffle(v)
            for i, w in zip(ix, v): L[i][pos] = w
            out.append(C.cp(p, L))
        return out
    return f
C.NULLS["swapfirst"] = swap_null(0); C.NULLS["swaplast"] = swap_null(-1)
def edge_stats(P, which, kind):
    W = collections.Counter(w for p in P for l in p["lines"] for w in l); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter("".join(C.glyphs(w)[1:]) for p in P for l in p["lines"] for w in l); topr = {r for r, _ in RR.most_common(60)}
    def pairs(p):
        out = []
        for l in p["lines"]:
            if len(l) < 3: continue
            a, b = (l[0], l[1]) if which == "first" else (l[-2], l[-1])
            if kind == "W9": g = C.glyphs(b); r = "".join(g[1:]); out.append(((g[0], a if a in topw else "."), r if r in topr else "."))
            else: out.append((C.glyphs(a)[-1], C.glyphs(b)[0]))
        return out
    return C.pmi_terms(P, pairs)
D = {}
def run(name, P, k=20):
    C.set_text_class(name.split(" ")[0]); res = {}
    Pi = interior(P)
    for rid in IDS:
        if not C.has(name.split(" ")[0], ROW[rid]["need"]): continue
        s = C.summarise(C.terms(ROW[rid], Pi, random.Random(1), k)); res["int " + rid] = (round(s["E"], 4), round(s["se"], 4), round(s["z"], 1))
    for which, nl in (("first", "swapfirst"), ("last", "swaplast")):
        for kind in ("W9", "W3"):
            s = C.summarise(C.terms(dict(f=lambda Q, w=which, kd=kind: edge_stats(Q, w, kd), null=nl), P, random.Random(1), k)); res[f"{which} {kind}"] = (round(s["E"], 4), round(s["se"], 4), round(s["z"], 1))
    D[name] = res; print(name, res, flush=True)
V = C.vms_pages("ZL"); rng = random.Random(7)
run("VMS", V)
neg = [C.cp(p, [(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in V]; run("VMS negctrl", neg)
run("Takahashi", C.vms_pages("T"))
T = pickle.load(open(C.CACHE, "rb"))
for nm in ("Timm:301", "Timm:302", "Timm:303", "DMark:301", "Bible:Latin"): run(nm, T[nm])
json.dump(D, open(R / "reports/w_interior_rows.json", "w"), indent=1)

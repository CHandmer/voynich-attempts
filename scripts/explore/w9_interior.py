"""2026-12-06 descriptive (advisor items 1,3,4): interior W9 under an edge-fixed null (permute only l[1:-1]).
Filters: interior; interior & d>=4; interior & both >=5 glyphs; interior & both >=5 & d>=4. Negative control: VMS with interior words permuted."""
import sys, random, json, pickle, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts")]
import census as C
ns = {"__file__": str(R / "scripts/explore/w9_decompose.py")}; exec(open(R / "scripts/explore/w9_decompose.py").read().split("D = {}")[0], ns)
lev, w9 = ns["lev"], ns["w9"]
def edge_fixed(P, rng):
    return [C.cp(p, [(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in P]
C.NULLS["edgefix"] = edge_fixed
n5 = lambda w: len(C.glyphs(w)) >= 5
INT = lambda i, n: i >= 1 and i + 1 <= n - 2
FILT = {"interior": lambda a, b, i, n: INT(i, n),
        "interior d>=4": lambda a, b, i, n: INT(i, n) and lev(a, b) >= 4,
        "interior both>=5": lambda a, b, i, n: INT(i, n) and n5(a) and n5(b),
        "interior both>=5 d>=4": lambda a, b, i, n: INT(i, n) and n5(a) and n5(b) and lev(a, b) >= 4}
def share(P, kf):
    t = k = 0
    for p in P:
        for l in p["lines"]:
            for i, (a, b) in enumerate(zip(l, l[1:])): t += 1; k += bool(kf(a, b, i, len(l)))
    return round(k / t, 3)
D = {}
def run(name, P, k=20):
    C.set_text_class(name.split(" ")[0] if name.startswith(("VMS", "Tak")) else name); res = {}
    for fn, kf in FILT.items():
        s = C.summarise(C.terms(dict(f=lambda Q, kf=kf: w9(Q, kf), null="edgefix"), P, random.Random(1), k))
        res[fn] = (round(s["E"], 4), round(s["se"], 4), share(P, kf))
    D[name] = res; print(name, res, flush=True)
V = C.vms_pages("ZL"); rng = random.Random(7)
run("VMS ZL", V)
run("VMS ZL negctrl (interior permuted)", edge_fixed(V, rng))
run("VMS A", [p for p in V if p["meta"]["lang"] == "A"]); run("VMS B", [p for p in V if p["meta"]["lang"] == "B"])
run("Takahashi", C.vms_pages("T"))
T = pickle.load(open(C.CACHE, "rb"))
for nm in ("Timm:301", "Timm:302", "Timm:303", "Timm:304", "Timm:305", "Bible:Latin", "Bible:Italian", "Verse:Dante (it)", "DMark:301"): run(nm, T[nm])
json.dump(D, open(R / "reports/w9_interior.json", "w"), indent=1)

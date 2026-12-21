"""2026-12-06 descriptive: interior-only W9 (line and pos nulls) + d>=4 for controls, k=10."""
import sys, random, json, pickle, pathlib
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts"), str(R / "scripts/explore")]
sys.argv = ["x"]
import census as C
import importlib.util
spec = importlib.util.spec_from_file_location("wd", R / "scripts/explore/w9_decompose.py")
src = open(R / "scripts/explore/w9_decompose.py").read().split('run("VMS"')[0]; ns = {"__file__": str(R / "scripts/explore/w9_decompose.py")}; exec(src, ns)
T = pickle.load(open(C.CACHE, "rb")); D = {}
for nm in ("Bible:Latin", "Bible:Italian", "Bible:German", "Verse:Dante (it)", "DMark:301", "Grille:301", "Dpersev:301"):
    P = T[nm]; C.set_text_class(nm); res = {}
    for fn in ("gross", "d>=4", "interior only"):
        for nl in ("line", "pos"):
            if nl == "pos" and fn == "d>=4": continue
            s = C.summarise(C.terms(dict(f=lambda Q, kf=ns["FILT"][fn]: ns["w9"](Q, kf), null=nl), P, random.Random(1), 10)); res[f"{fn} | {nl} null"] = (round(s["E"], 4), round(s["se"], 4))
    D[nm] = res; print(nm, res, flush=True)
json.dump(D, open(R / "reports/w9_decompose_ctrl.json", "w"), indent=1)

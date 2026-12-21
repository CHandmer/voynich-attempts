"""Registered 2026-12-12 (NOTES, "powered C/D rerun"). Arms C/D (in-text decoys) without the LM-vocab filter, test types from rank >= 30,
k in {0,10,30}; paired per-type D - C. -> reports/sparse_key_cd.json"""
import sys, json, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import sparse_key as SK, mcmc_dict as MD, nonsense_est as NE
SK.KS = (0, 10, 30); R = MD.R; OUT = R / "reports/sparse_key_cd.json"; NT = 120
nopmi = lambda w, s: 0.0
def tests(P):
    fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l); el = [t for t, c in fc.most_common() if c >= 3][30:]
    return [el[i] for i in np.linspace(0, len(el) - 1, min(NT, len(el))).astype(int)]
def boot(x, B=4000):
    x = np.array(x); m = x[np.random.default_rng(0).integers(0, len(x), (B, len(x)))].mean(1); return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]
if __name__ == "__main__":
    S = NE.Scorer(); out = {}
    for spec, ls in SK.PLANTS:
        P0, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P0, 0.75); der = SK.derange(truth, P); T = tests(P)
        for arm, tr in (("C", truth), ("D", der)):
            out[f"{spec} {arm}"] = SK.run2(S, f"{spec} {arm}", P, tr, None, nopmi, T, "text"); json.dump(out, open(OUT, "w"), indent=1)
    lm = MD.LM(MD.lm_tokens("Latin")); P = SK.shuffle(MD.nulls_text("Dstream"), 0.75); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    pt = {t: lm.words[min(i, len(lm.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}
    out["N1 Dstream"] = SK.run2(S, "N1 Dstream", P, pt, None, nopmi, tests(P), "text")
    summ = {}
    for k in SK.KS:
        for sc in ("LL", "ctx"):
            if k == 0 and sc == "ctx": continue
            c = [x for s, _ in SK.PLANTS for x in out[f"{s} C"][k][sc]]; d = [x for s, _ in SK.PLANTS for x in out[f"{s} D"][k][sc]]
            summ[f"k={k} {sc} C"] = dict(mean=round(float(np.mean(c)), 3), ci=boot(c), top1=round(float(np.mean(np.array(c) == 0)), 3), n=len(c))
            dd = list(np.array(d) - np.array(c)); summ[f"k={k} {sc} D-C"] = dict(mean=round(float(np.mean(dd)), 3), ci=boot(dd))
            for s, _ in SK.PLANTS:
                x = np.array(out[f"{s} D"][k][sc]) - np.array(out[f"{s} C"][k][sc]); summ[f"k={k} {sc} D-C {s}"] = dict(mean=round(float(x.mean()), 3), ci=boot(x), n=len(x))
            n1 = out["N1 Dstream"][k][sc]; summ[f"k={k} {sc} N1"] = dict(mean=round(float(np.mean(n1)), 3), ci=boot(n1))
    v = summ["k=0 LL C"]["ci"]; out["valid"] = bool(v[0] <= 0.5 <= v[1]); out["summary"] = summ; json.dump(out, open(OUT, "w"), indent=1)
    for k_, x in summ.items(): print(k_, x)
    print("VALID", out["valid"])

"""Registered 2026-12-12 (NOTES, "local identifiability of the true key"). Every within-band swap of the true key scored with filler-RAW
on all fit blocks and held blocks, at q = 0 and q = 0.75. -> reports/identify.json"""
import os, sys, json, itertools, collections, pathlib, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, sparse_key as SK, filler_search as FS
R = MD.R; OUT = R / "reports/identify.json"
if __name__ == "__main__":
    S = NE.Scorer(); ONLY = os.environ.get("ID_ONLY")   # resume (2026-12-13): run only these plants, keep earlier rows
    res = json.load(open(OUT)) if ONLY and OUT.exists() else {}
    for spec, ls in SK.PLANTS:
        if ONLY and spec not in ONLY.split(","): continue
        P0, truth = MD.plant(spec, "one-to-one", 5)
        for q in (0.0, 0.75):
            P = SK.shuffle(P0, q) if q else P0; fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]
            bands = [types[i:i + 5] for i in range(0, 100, 5)]; tk = {t: truth[t] for t in types}; FB, HB = FS.blocks(fit), FS.blocks(held)
            F = lambda B, k: (lambda v: float(v[0].sum() / v[1].sum()))(FS.raw(S, B, k)); t0 = time.time()
            tf, th = F(FB, tk), F(HB, tk); dF, dH = [], []
            for b in bands:
                for x, y in itertools.combinations(b, 2):
                    k2 = dict(tk); k2[x], k2[y] = tk[y], tk[x]; dF.append(tf - F(FB, k2)); dH.append(th - F(HB, k2))
            dF, dH = np.array(dF), np.array(dH)
            res[f"{spec} q={q}"] = dict(share_not_worse_fit=round(float(np.mean(dF <= 0)), 3), median_delta_fit=round(float(np.median(dF)), 4), share_not_worse_held=round(float(np.mean(dH <= 0)), 3),
                                        median_delta_held=round(float(np.median(dH)), 4), n=len(dF), blocks=[len(FB), len(HB)], minutes=round((time.time() - t0) / 60, 1), dF=dF.round(5).tolist(), dH=dH.round(5).tolist())
            print(spec, q, {k: v for k, v in res[f"{spec} q={q}"].items() if k not in ("dF", "dH")}, flush=True); json.dump(res, open(OUT, "w"), indent=1)
    sh = lambda q: [res[f"{s} q={q}"]["share_not_worse_held"] for s, _ in SK.PLANTS]
    res["vms_order_nonidentifiable"] = sum(a <= 0.10 and b >= 0.25 for a, b in zip(sh(0.0), sh(0.75))) >= 3; json.dump(res, open(OUT, "w"), indent=1); print("NONIDENT", res["vms_order_nonidentifiable"])

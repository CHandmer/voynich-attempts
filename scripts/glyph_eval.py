"""Evaluate saved glyph embeddings (glyph_simclr.py) with BOTH separation metrics:
  'prereg' = exactly as pre-registered: restrict to the clusters that together hold >= 80% of X u Y (largest first), majority-label accuracy, rescaled.
  'all'    = all clusters (the deviation used in run 1).
Gate and verdicts are decided on 'prereg'. Permutation null (100x) per pair at K=30. -> data/out_glyph_simclr{SUF}.json"""
import os, json, pathlib, numpy as np, torch
from sklearn.cluster import KMeans
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
SZ = int(os.environ.get("GLYPH_SZ", 48)); SUF = "" if SZ == 48 else f"_{SZ}"
def sep(lab, cl, X, Y, rng, n=1500, mode="prereg"):
    ix = np.where(lab == X)[0]; iy = np.where(lab == Y)[0]; m = min(n, len(ix), len(iy))
    if m < 50: return None
    idx = np.r_[rng.choice(ix, m, replace=False), rng.choice(iy, m, replace=False)]; y = np.r_[np.zeros(m), np.ones(m)]; c = cl[idx]
    if mode == "prereg":
        ks, cnt = np.unique(c, return_counts=True); o = np.argsort(-cnt); cum = np.cumsum(cnt[o]) / len(c)
        sel = ks[o[:int(np.searchsorted(cum, 0.8)) + 1]]; keep = np.isin(c, sel); c, y = c[keep], y[keep]
    ok = sum(max(y[c == k].sum(), (c == k).sum() - y[c == k].sum()) for k in np.unique(c))
    base = max(y.mean(), 1 - y.mean()); return float((ok / len(y) - base) / (1 - base))
if __name__ == "__main__":
    z = np.load(D / f"glyphs/crops{SUF}.npz"); X = torch.tensor(z["x"], dtype=torch.float32)[:, None] / 255
    keep = (X.flatten(1).sum(1) > 20 * (SZ / 48) ** 2).numpy(); lab = z["label"][keep]; ctx = z["ctx"][keep]
    H = np.load(D / f"glyphs/emb{SUF}.npy"); assert len(H) == len(lab)
    lab2 = np.where(np.isin(ctx, ["c(h)", "s(h)"]), ctx, lab); rng0 = np.random.default_rng(0)
    oi = np.where(lab2 == "o")[0]; lab3 = lab2.copy(); lab3[rng0.choice(oi, len(oi) // 2, replace=False)] = "o*"
    POS = [("o", "d"), ("k", "y"), ("e", "d"), ("i", "n")]; DIS = [("a", "o"), ("r", "s"), ("o", "y"), ("a", "y"), ("k", "t"), ("p", "f"), ("c(h)", "s(h)")]
    res = {}
    for K in (20, 30, 40):
        f = D / f"glyphs/clusters{SUF}_k{K}.npy"
        cl = np.load(f) if f.exists() else KMeans(K, n_init=4, random_state=0).fit_predict(H)
        if not f.exists(): np.save(f, cl)
        r = {}
        for mode in ("prereg", "all"):
            rng = np.random.default_rng(0); q = {f"{a}/{b}": sep(lab2, cl, a, b, rng, mode=mode) for a, b in POS + DIS}
            q["o/o* (negative)"] = sep(lab3, cl, "o", "o*", rng, mode=mode); r[mode] = q
        pm = float(np.mean([r["prereg"][f"{a}/{b}"] for a, b in POS])); neg = r["prereg"]["o/o* (negative)"]; gate = pm >= 0.6 and neg <= 0.05
        verd = {f"{a}/{b}": (("visibly distinct" if v >= 0.5 * pm else "not distinguished" if v < 0.1 else "intermediate") if gate else "no verdict (gate failed)")
                for a, b in DIS for v in [r["prereg"][f"{a}/{b}"]]}
        nulls = {}
        if K == 30:
            for a, b in POS + DIS:
                idx = np.where(np.isin(lab2, [a, b]))[0]; nv = []
                for s in range(100):
                    l = lab2.copy(); l[idx] = rng0.permutation(l[idx]); nv.append(sep(l, cl, a, b, np.random.default_rng(s)))
                nulls[f"{a}/{b}"] = (float(np.mean(nv)), float(np.std(nv)))
        res[K] = dict(sep=r, pos_mean=pm, neg=neg, gate=bool(gate), verdict=verd, null_prereg=nulls)
        print(f"K={K}  gate {'PASS' if gate else 'FAIL'}  pos_mean {pm:.3f}  neg {neg:.3f} (all-clusters neg {r['all']['o/o* (negative)']:.3f})")
        for k in r["prereg"]:
            nz = f"  null {nulls[k][0]:.3f}±{nulls[k][1]:.3f} z {(r['prereg'][k]-nulls[k][0])/(nulls[k][1]+1e-9):5.1f}" if k in nulls else ""
            print(f"   {k:18s} prereg {r['prereg'][k]:.3f}  all {r['all'][k]:.3f}{nz}  {verd.get(k, '')}")
    json.dump(res, open(D / f"out_glyph_simclr{SUF}.json", "w"), indent=1)

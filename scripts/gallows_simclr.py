"""Pre-registered (NOTES.md, 2026-11-19): k vs t / p vs f with gallows-only soft-ink crops; SimCLR as glyph_simclr.py at 64 px.
-> data/glyphs/gallows_simclr.pt, data/out_gallows_kt.json"""
import os; os.environ["GLYPH_SZ"] = "64"
import sys, json, pathlib, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import glyph_simclr as S
from glyph_context_control import sep
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; dev = "cuda"
z = np.load(D / "glyphs/gallows64.npz"); X = torch.tensor(z["x"], dtype=torch.float32)[:, None] / 255
lab, PV, NX = z["label"], z["pv"], z["nx"]; N = len(X); print(N, "crops", flush=True)
torch.manual_seed(0); enc = S.Enc().to(dev); opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)
steps = 20000; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); Xg = X.to(dev)
for st in range(steps):
    b = Xg[torch.randint(0, N, (512,), device=dev)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, z1 = enc(S.augment(b)); _, z2 = enc(S.augment(b)); loss = S.nt_xent(z1.float(), z2.float())
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if st % 4000 == 0: print(st, round(loss.item(), 3), flush=True)
torch.save(enc.state_dict(), D / "glyphs/gallows_simclr.pt"); enc.eval(); H = []
with torch.no_grad():
    for i in range(0, N, 4096): H.append(F.normalize(enc(Xg[i:i + 4096])[0].float(), dim=1).cpu())
H = torch.cat(H).numpy()
from sklearn.cluster import KMeans
W = lambda m: np.where(m)[0]; rng = np.random.default_rng(0)
def null(cl, ia, ib, reps=100):
    pool = np.r_[ia, ib]; r2 = np.random.default_rng(7); v = []
    for r in range(reps):
        p = r2.permutation(pool); v.append(sep(cl, p[:len(ia)], p[len(ia):], np.random.default_rng(r)))
    return float(np.mean(v)), float(np.std(v))
def matched(cl, a, b, min_n=20):
    """context-matched: equal n per (prev, next) context present >= min_n on both sides; pooled"""
    ctx = np.char.add(PV, np.char.add("|", NX)); ia, ib = [], []
    for c in np.unique(ctx[np.isin(lab, [a, b])]):
        A = W((lab == a) & (ctx == c)); B = W((lab == b) & (ctx == c)); m = min(len(A), len(B))
        if m >= min_n: ia += list(rng.choice(A, m, replace=False)); ib += list(rng.choice(B, m, replace=False))
    return np.array(ia), np.array(ib)
res = {}
for K in (20, 30):
    cl = KMeans(K, n_init=4, random_state=0).fit_predict(H); r = {}
    pair = lambda a, b: (W(lab == a), W(lab == b))
    for nm, (a, b) in {"k/p": ("k", "p"), "t/f": ("t", "f"), "k/o": ("k", "o"), "k/t raw": ("k", "t"), "p/f raw": ("p", "f")}.items():
        ia, ib = pair(a, b); r[nm] = sep(cl, ia, ib, rng); r[nm + " null"] = null(cl, ia, ib)
    k = W(lab == "k"); kp = rng.permutation(k); r["k/k random (negative)"] = sep(cl, kp[: len(k) // 2], kp[len(k) // 2:], rng)
    r["k after o vs k after other (context inflation)"] = sep(cl, W((lab == "k") & (PV == "o")), W((lab == "k") & (PV != "o")), rng)
    ia, ib = matched(cl, "k", "t"); r["k/t matched"] = sep(cl, ia, ib, rng, n=10 ** 6); r["k/t matched n"] = int(len(ia))
    nm_, sd_ = null(cl, ia, ib); r["k/t matched null"] = (nm_, sd_); r["k/t matched z"] = (r["k/t matched"] - nm_) / (sd_ + 1e-9)
    pm = float(np.mean([r["k/p"], r["t/f"], r["k/o"]])); gate = pm >= 0.5 and r["k/k random (negative)"] <= 0.05
    v = r["k/t matched"]; r["k/t verdict"] = ("no verdict (gate failed)" if not gate else "distinct" if v >= 0.5 * pm and r["k/t matched z"] >= 10 else
                                             "not distinguished" if v < 0.1 else "intermediate")
    r["_pos_mean"] = pm; r["_gate"] = bool(gate); res[K] = r
    print(f"K={K} gate={'PASS' if gate else 'FAIL'} pos_mean={pm:.3f}"); [print(f"   {k_:48s} {v_ if isinstance(v_, (str, tuple, int)) else round(v_, 3)}") for k_, v_ in r.items() if not k_.startswith("_")]
json.dump(res, open(D / "out_gallows_kt.json", "w"), indent=1)
# sample sheet: 12 crops from each of the top k-majority and t-majority clusters (K=20) for eye-checking

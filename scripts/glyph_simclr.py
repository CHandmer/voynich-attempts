"""Pre-registered (NOTES.md): self-supervised glyph encoder (SimCLR) on unlabelled glyph crops; labels used only for evaluation.
-> data/glyphs/simclr.pt, data/glyphs/emb.npy, data/out_glyph_simclr.json"""
import json, pathlib, math, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; dev = "cuda"
import os; SZ = int(os.environ.get("GLYPH_SZ", 48)); SUF = "" if SZ == 48 else f"_{SZ}"
def augment(x):
    """x: (B,1,48,48) in [0,1] on GPU"""
    B = x.shape[0]
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(8); sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.10
    sh = (torch.rand(B, 2, device=dev) * 2 - 1) * (3 / 24); shear = (torch.rand(B, device=dev) * 2 - 1) * 0.12
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc; th[:, 0, 1] = -torch.sin(ang) / sc + shear; th[:, 1, 0] = torch.sin(ang) / sc; th[:, 1, 1] = torch.cos(ang) / sc; th[:, :, 2] = sh
    g = F.affine_grid(th, x.shape, align_corners=False)
    disp = F.interpolate(torch.randn(B, 2, 6, 6, device=dev) * 0.03, size=(SZ, SZ), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    x = F.grid_sample(x, g + disp, align_corners=False, padding_mode="zeros")
    r = torch.rand(B, device=dev)                                       # stroke thickness
    x = torch.where((r < 0.33)[:, None, None, None], F.max_pool2d(x, 3 if SZ == 48 else 5, 1, 1 if SZ == 48 else 2), torch.where((r > 0.66)[:, None, None, None], -F.max_pool2d(-x, 3 if SZ == 48 else 5, 1, 1 if SZ == 48 else 2), x))
    gam = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.5); x = x.clamp(0, 1) ** gam * (0.6 + 0.4 * torch.rand(B, 1, 1, 1, device=dev))
    if True:
        k = torch.tensor([1., 2., 1.], device=dev); k = (k[:, None] * k[None]) / 16
        bl = F.conv2d(x, k[None, None], padding=1); m = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float(); x = m * bl + (1 - m) * x
    return (x + torch.randn_like(x) * 0.05 * torch.rand(B, 1, 1, 1, device=dev)).clamp(0, 1)
class Enc(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(blk(1, 32), nn.MaxPool2d(2), *([blk(32, 32), nn.MaxPool2d(2)] if SZ > 48 else []), blk(32, 64), nn.MaxPool2d(2), blk(64, 128), nn.MaxPool2d(2), blk(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.proj = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, d))
    def forward(s, x): h = s.f(x); return h, s.proj(h)
def nt_xent(z1, z2, t=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1); S = z @ z.T / t; n = z1.shape[0]
    S.fill_diagonal_(-1e9); tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(dev)
    return F.cross_entropy(S, tgt)
def separation(lab, cl, X, Y, rng, n=1500):
    ix = np.where(lab == X)[0]; iy = np.where(lab == Y)[0]; m = min(n, len(ix), len(iy))
    if m < 50: return None
    ix = rng.choice(ix, m, replace=False); iy = rng.choice(iy, m, replace=False); idx = np.r_[ix, iy]; y = np.r_[np.zeros(m), np.ones(m)]
    c = cl[idx]; correct = 0
    for k in np.unique(c):
        s = y[c == k]; correct += max(s.sum(), len(s) - s.sum())
    acc = correct / len(idx); return float((acc - 0.5) / 0.5)
if __name__ == "__main__":
    z = np.load(D / f"glyphs/crops{SUF}.npz"); X = torch.tensor(z["x"], dtype=torch.float32)[:, None] / 255
    keep = (X.flatten(1).sum(1) > 20 * (SZ / 48) ** 2).numpy()          # threshold scales with area (48 px: 20)                          # drop near-empty crops (lost ink)
    X = X[keep]; lab = z["label"][keep]; ctx = z["ctx"][keep]; N = len(X); print(N, "crops kept of", len(keep), flush=True)
    torch.manual_seed(0); enc = Enc().to(dev); opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); Xg = X.to(dev)
    for st in range(steps):
        b = Xg[torch.randint(0, N, (512,), device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, z1 = enc(augment(b)); _, z2 = enc(augment(b)); loss = nt_xent(z1.float(), z2.float())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if st % 2000 == 0: print(st, round(loss.item(), 3), flush=True)
    torch.save(enc.state_dict(), D / f"glyphs/simclr{SUF}.pt"); enc.eval(); H = []
    with torch.no_grad():
        for i in range(0, N, 4096): H.append(F.normalize(enc(Xg[i:i + 4096])[0].float(), dim=1).cpu())
    H = torch.cat(H).numpy(); np.save(D / f"glyphs/emb{SUF}.npy", H)
    from sklearn.cluster import KMeans
    lab2 = np.where(np.isin(ctx, ["c(h)", "s(h)"]), ctx, lab); rng = np.random.default_rng(0)
    o_idx = np.where(lab2 == "o")[0]; lab3 = lab2.copy(); lab3[rng.choice(o_idx, len(o_idx) // 2, replace=False)] = "o*"
    POS = [("o", "d"), ("k", "y"), ("e", "d"), ("i", "n")]; DIS = [("a", "o"), ("r", "s"), ("o", "y"), ("a", "y"), ("k", "t"), ("p", "f"), ("c(h)", "s(h)")]
    res = {}
    for K in (20, 30, 40):
        cl = KMeans(K, n_init=4, random_state=0).fit_predict(H); r = {}; np.save(D / f"glyphs/clusters{SUF}_k{K}.npy", cl)
        for a, b in POS + DIS: r[f"{a}/{b}"] = separation(lab2, cl, a, b, rng)
        r["o/o* (negative)"] = separation(lab3, cl, "o", "o*", rng)
        pm = float(np.mean([r[f"{a}/{b}"] for a, b in POS])); gate = pm >= 0.6 and r["o/o* (negative)"] <= 0.05
        for a, b in DIS:
            v = r[f"{a}/{b}"]; r[f"{a}/{b} verdict"] = ("visibly distinct" if v >= 0.5 * pm else "not distinguished" if v < 0.1 else "intermediate") if gate and v is not None else "no verdict (gate failed)"
        r["_pos_mean"] = pm; r["_gate"] = bool(gate)
        if K == 30:                                                  # permutation null per pair (labels shuffled within the pair)
            for a, b in POS + DIS:
                idx = np.where(np.isin(lab2, [a, b]))[0]; nul = []
                for s_ in range(100):
                    l = lab2.copy(); l[idx] = rng.permutation(l[idx]); v = separation(l, cl, a, b, np.random.default_rng(s_))
                    if v is not None: nul.append(v)
                if nul and r[f"{a}/{b}"] is not None: r[f"{a}/{b} null"] = [float(np.mean(nul)), float(np.std(nul))]; r[f"{a}/{b} z"] = float((r[f"{a}/{b}"] - np.mean(nul)) / (np.std(nul) + 1e-9))
        res[K] = r
        print(f"K={K} gate={'PASS' if gate else 'FAIL'} pos_mean={pm:.3f}"); [print(f"   {k:22s} {v if isinstance(v, str) else round(v, 3)}") for k, v in r.items() if not k.startswith("_") and not isinstance(v, list)]
    json.dump(res, open(D / f"out_glyph_simclr{SUF}.json", "w"), indent=1)

"""POST-HOC, corrected context ladder (replaces context_ladder.py, whose 'ctx' rungs saw ctx glyphs, not ctx-1).
One ctx-256 transformer per seed (5 seeds), test positions i >= 255 scored from exactly h preceding glyphs, h in HIST.
Corpora: Currier A, Currier B, and B with train/val cut to A's size (same test). KN-4 / KN-5 on the same positions.
Differences between rungs at word starts (glyph after a space): seed-averaged per position, SE by a 400-glyph block
bootstrap (300 resamples). -> data/out_context_ladder2.json"""
import sys, json, pathlib, math, time
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
HIST = [3, 4, 6, 8, 12, 16, 32, 64, 128, 255]; SEEDS = 5
A, B = vms("A"), vms("B")
Bs = dict(train=B["train"][:len(A["train"])], val=B["val"][:len(A["val"])], test=B["test"])
res = {}
for name, d in (("A", A), ("B", B), ("B_small", Bs)):
    t0 = time.time(); te = d["test"]; H0 = max(HIST)
    vs = [LR.transformer_bpc(d["train"], d["val"], te, seed=s, hist=HIST)["hist"] for s in range(SEEDS)]
    V = {h: np.mean([v[h] for v in vs], axis=0)[H0:] for h in HIST}
    for n in (4, 5):
        kn = LR.KN(d["train"], n); V[f"kn{n}"] = np.array([-math.log2(kn.prob(te[i - n + 1:i], te[i])) for i in range(H0, len(te))])
    after = np.array([te[i - 1] == " " for i in range(H0, len(te))]); nl = np.array([te[i] == "\n" for i in range(H0, len(te))])
    groups = {"all": np.ones(len(after), bool), "after_space": after, "newline": nl}
    rng = np.random.default_rng(0); nb = len(after) // 400
    boots = [np.concatenate([np.arange(b * 400, (b + 1) * 400) for b in rng.integers(0, nb, nb)]) for _ in range(300)]
    def diff(x, y, m):   # mean of V[x]-V[y] over group m, with block-bootstrap SE
        dd = V[x] - V[y]; return float(dd[m].mean()), float(np.std([dd[b][m[b]].mean() for b in boots]))
    r = {"n": {g: int(m.sum()) for g, m in groups.items()}, "seed_sd_after_space": {}}
    for g, m in groups.items():
        r[g] = {str(k): float(V[k][m].mean()) for k in V}
        keys = ["kn4", "kn5"] + HIST
        r[g + "_steps"] = {f"{keys[i]}->{keys[i+1]}": diff(keys[i], keys[i + 1], m) for i in range(1, len(keys) - 1)}
        r[g + "_steps"]["kn4->3"] = diff("kn4", 3, m)
    for h in HIST: r["seed_sd_after_space"][str(h)] = float(np.std([np.nanmean(v[h][H0:][after]) for v in vs], ddof=1))
    res[name] = r; json.dump(res, open(R / "data/out_context_ladder2.json", "w"), indent=1)
    print(f"== {name} [{time.time()-t0:.0f}s] n_after_space={after.sum()}")
    for g in groups: print(" ", g, " ".join(f"{k}:{v:.3f}" for k, v in r[g].items()))
    print("  after_space steps:", " ".join(f"{k}:{a:+.3f}±{b:.3f}" for k, (a, b) in r["after_space_steps"].items()), flush=True)

"""Registered 2026-12-14 (NOTES): occlusion attribution on full-context big4-config transformers (seeds 20, 21) for words where
transformers reliably beat CP6 (TF-WIN), where CP6 reliably wins (CP6-WIN), and all mid-line words; val half A. -> reports/remainder_attrib.json"""
import sys, json, pathlib, random, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL, glm as G, torch
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.03
ref = vms(); dl = DL.streams(); lab = {k: dl[k][1] for k in ("train", "val", "test")}; D = R / "data"
P = G.load(); e = G.stream(P["val"]); S = ref["val"]; LB = lab["val"]; assert S == e[0]
Sd = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)]); c6 = np.load(D / "glm_cp6_val_bits.npy")
pool = {}
for a, n, c, pi in e[2]: pool.setdefault(n - 1, []).append((pi, S[a:a + n - 1]))
rng = random.Random(0)
def other(L, pi):
    for dL in (0, -1, 1, -2, 2, -3, 3):
        c = [w for p, w in pool.get(L + dL, []) if p != pi]
        if c: return rng.choice(c)
T = {"TF-WIN": [], "CP6-WIN": [], "ALL": []}
for a, n, c, pi in e[2]:
    if pi % 2 or c != "L" or np.isnan(Sd[:, a:a + n]).any(): continue
    d01 = c6[a:a + n].sum() - Sd[:2, a:a + n].sum(1).mean(); d23 = c6[a:a + n].sum() - Sd[2:, a:a + n].sum(1).mean()
    T["ALL"].append((a, n, pi))
    if d01 > 0.5 and d23 > 0.5: T["TF-WIN"].append((a, n, pi))
    if d01 < -0.5 and d23 < -0.5: T["CP6-WIN"].append((a, n, pi))
CTX = 256
def occlude(seg_text, pi):   # replace each word (runs of non-space non-newline) with a same-length other-page word; keep separators
    out, i = [], 0
    for tok in __import__("re").split(r"([ \n])", seg_text):
        out.append(tok if tok in (" ", "\n", "") else other(len(tok), pi))
    return "".join(out)
SEGS = ["orig", "prev", "line", "above1", "above2+"]
def build(t, v):
    a, n, pi = t; ls = S.rfind("\n", 0, a) + 1; pl = S.rfind("\n", 0, ls - 1) + 1 if ls > 0 else 0; lo = max(0, a + n - CTX - 1)
    pw = S.rfind(" ", ls, a - 1) + 1 if " " in S[ls:a - 1] else ls   # start of previous word
    cut = {"prev": (pw, a - 1), "line": (ls, pw), "above1": (pl, ls - 1), "above2+": (lo, pl - 1)}
    if v == "orig": seq, lb = S[:a + n], LB[:a + n]
    else:
        x0, x1 = cut[v]
        if x1 <= x0 or x0 < lo: return None
        rep = occlude(S[x0:x1], pi)
        seq = S[:x0] + rep + S[x1:a + n]; lb = LB[:x0] + LB[x0] * len(rep) + LB[x1:a + n]
    pad = max(0, CTX + 1 - len(seq)); return "\n" * pad + seq, LB[0] * pad + lb, n
cases = []
for g, ts in T.items():
    for ti, t in enumerate(ts):
        for v in SEGS:
            for dr in (range(1) if v == "orig" else range(2)):
                r = build(t, v)
                if r is not None: cases.append((g, ti, v, dr) + r)
V_ = sorted(set(ref["train"] + ref["test"] + ref["val"]))
for c in cases: assert len(c[4]) >= CTX + 1 and len(c[4]) == len(c[5]) and all(ch in V_ for ch in c[4][-CTX - 1:])
print({g: len(v) for g, v in T.items()}, "cases", len(cases), flush=True)
def score(res):
    m, idx, nV = res["model"], res["idx"], res["nV"]; out = np.zeros(len(cases))
    with torch.no_grad():
        for b in range(0, len(cases), 256):
            cs = cases[b:b + 256]
            X = torch.tensor([[idx[ch] + nV * int(l, 36) for ch, l in zip(c[4][-CTX - 1:-1], c[5][-CTX - 1:-1])] for c in cs], device="cuda")
            Y = torch.tensor([[idx[ch] for ch in c[4][-CTX:]] for c in cs], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16): lo_ = m(X).float()
            nll = torch.nn.functional.cross_entropy(lo_.reshape(-1, lo_.shape[-1]), Y.reshape(-1), reduction="none").view(len(cs), CTX) / np.log(2)
            for j, c in enumerate(cs): out[b + j] = nll[j, CTX - c[6]:].sum().item()
    return out
probs = []
for s in (20, 21):
    r = CS.run(ref["train"], ref["test"], ref["val"], s, "full", per_char=True, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6, keep_model=True)
    torch.save(r["model"].state_dict(), D / f"big4_full_seed{s}.pt"); np.save(D / f"glm_seed_big4_full{s}_val.npy", r["per_char"])
    probs.append(2.0 ** -score(r)); print("seed", s, round(r["test"], 4), flush=True); del r; torch.cuda.empty_cache()
bits = -np.log2(np.mean(probs, axis=0))
tab = {}
for c, b in zip(cases, bits): tab.setdefault((c[0], c[1], c[2]), []).append(b)
res = {"n": {g: len(v) for g, v in T.items()}}
def costs(g):
    out = {}
    for v in SEGS[1:]:
        ids = [i for i in range(len(T[g])) if (g, i, v) in tab]
        dv = np.array([np.mean(tab[(g, i, v)]) - tab[(g, i, "orig")][0] for i in ids]); pg = np.array([T[g][i][2] for i in ids])
        up = np.unique(pg); by = {p: dv[pg == p] for p in up}; rr = np.random.default_rng(0)
        est = [np.concatenate([by[p] for p in rr.choice(up, len(up))]).mean() for _ in range(2000)]
        out[v] = dict(n=len(ids), cost=float(dv.mean()), ci95=[float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))], _dv=dv.tolist(), _pg=pg.tolist())
    return out
C = {g: costs(g) for g in T}
res["costs"] = {g: {v: {k: x for k, x in d.items() if not k.startswith("_")} for v, d in C[g].items()} for g in C}
# difference TF-WIN - ALL per segment, bootstrap over pages (independent resamples)
diff = {}
for v in SEGS[1:]:
    rr = np.random.default_rng(1); est = []
    for _ in range(2000):
        m_ = []
        for g in ("TF-WIN", "ALL"):
            dv, pg = np.array(C[g][v]["_dv"]), np.array(C[g][v]["_pg"]); up = np.unique(pg); by = {p: dv[pg == p] for p in up}
            m_.append(np.concatenate([by[p] for p in rr.choice(up, len(up))]).mean())
        est.append(m_[0] - m_[1])
    diff[v] = dict(diff=C["TF-WIN"][v]["cost"] - C["ALL"][v]["cost"], ci95=[float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))])
res["tfwin_minus_all"] = diff
res["stands_out"] = [v for v, d in diff.items() if d["diff"] >= 0.3 and d["ci95"][0] > 0]
print(json.dumps({k: res[k] for k in ("costs", "tfwin_minus_all", "stands_out")}, indent=1)); json.dump(res, open(R / "reports/remainder_attrib.json", "w"), indent=1)

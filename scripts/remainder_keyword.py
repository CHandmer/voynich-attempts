"""Exploratory 2026-12-14 (NOTES): single-word occlusion with the saved seed-20/21 big4 models; which earlier word drives each prediction."""
import sys, json, pathlib, random, re, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL, glm as G, torch
from vms.streams import vms
ref = vms(); dl = DL.streams(); lab = {k: dl[k][1] for k in ("train", "val", "test")}; D = R / "data"
P = G.load(); e = G.stream(P["val"]); S = ref["val"]; LB = lab["val"]
Sd = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)]); c6 = np.load(D / "glm_cp6_val_bits.npy")
UN = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
def units(w):
    o = []; i = 0
    while i < len(w):
        for u in UN:
            if w.startswith(u, i): o.append(u); i += len(u); break
        else: o.append(w[i]); i += 1
    return o
def ed(x, y):
    x, y = units(x), units(y); d = list(range(len(y) + 1))
    for i in range(1, len(x) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(y) + 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x[i - 1] != y[j - 1]))
    return d[-1]
pool = {}
for a, n, c, pi in e[2]: pool.setdefault(n - 1, []).append((pi, S[a:a + n - 1]))
rng = random.Random(0)
def other(L, pi):
    for dL in (0, -1, 1, -2, 2, -3, 3):
        c = [w for p, w in pool.get(L + dL, []) if p != pi]
        if c: return rng.choice(c)
G3 = {"TF-WIN": [], "CP6-WIN": [], "ALL": []}
for a, n, c, pi in e[2]:
    if pi % 2 or c != "L" or np.isnan(Sd[:, a:a + n]).any(): continue
    d01 = c6[a:a + n].sum() - Sd[:2, a:a + n].sum(1).mean(); d23 = c6[a:a + n].sum() - Sd[2:, a:a + n].sum(1).mean()
    G3["ALL"].append((min(d01, d23), a, n, pi))
    if d01 > 0.5 and d23 > 0.5: G3["TF-WIN"].append((min(d01, d23), a, n, pi))
    if d01 < -0.5 and d23 < -0.5: G3["CP6-WIN"].append((-max(d01, d23), a, n, pi))
r0 = random.Random(1)
T = {"TF-WIN": sorted(G3["TF-WIN"], reverse=True)[:150], "CP6-WIN": sorted(G3["CP6-WIN"], reverse=True)[:150], "ALL": r0.sample(G3["ALL"], 150)}
CTX = 256; cases = []; meta = {}
for g, ts in T.items():
    for ti, (_, a, n, pi) in enumerate(ts):
        lo = max(0, a + n - CTX - 1); cases.append((g, ti, -1, 0, S[:a + n], LB[:a + n], n))
        ls = S.rfind("\n", 0, a) + 1
        spans = [(m.start() + lo, m.end() + lo) for m in re.finditer(r"[^ \n]+", S[lo:a])]
        spans = [sp for sp in spans if sp[0] >= lo + 1][-24:]
        meta[(g, ti)] = []
        for k, (x0, x1) in enumerate(spans):
            w = S[x0:x1]; where = "prev" if k == len(spans) - 1 and x0 >= ls else "line" if x0 >= ls else "above1" if x0 >= S.rfind("\n", 0, ls - 1) + 1 else "above2+"
            meta[(g, ti)].append(dict(w=w, where=where))
            for dr in range(2):
                rep = other(len(w), pi); cases.append((g, ti, k, dr, S[:x0] + rep + S[x1:a + n], LB[:x0] + LB[x0] * len(rep) + LB[x1:a + n], n))
cases = [(g, ti, k, dr, "\n" * max(0, CTX + 1 - len(sq)) + sq, LB[0] * max(0, CTX + 1 - len(sq)) + lb, n) for g, ti, k, dr, sq, lb, n in cases]
print("cases", len(cases), flush=True)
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
    r = CS.run(ref["train"], ref["test"], ref["val"], s, "full", per_char=False, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6, keep_model=True, init_state=D / f"big4_full_seed{s}.pt")
    probs.append(2.0 ** -score(r)); del r; torch.cuda.empty_cache()
bits = -np.log2(np.mean(probs, axis=0)); tab = {}
for c, b in zip(cases, bits): tab.setdefault((c[0], c[1], c[2]), []).append(b)
res = {}
for g, ts in T.items():
    rows = []
    for ti, (_, a, n, pi) in enumerate(ts):
        o = tab[(g, ti, -1)][0]; costs = [np.mean(tab[(g, ti, k)]) - o for k in range(len(meta[(g, ti)]))]
        if not costs: continue
        k = int(np.argmax(costs)); kw = meta[(g, ti)][k]; tw = S[a:a + n - 1]
        sp = sum(1 for x, y in zip(tw, kw["w"]) if x == y) if True else 0
        pre = next((i for i, (x, y) in enumerate(zip(tw, kw["w"])) if x != y), min(len(tw), len(kw["w"])))
        suf = next((i for i, (x, y) in enumerate(zip(tw[::-1], kw["w"][::-1])) if x != y), min(len(tw), len(kw["w"])))
        rows.append(dict(target=tw, key=kw["w"], where=kw["where"], key_cost=float(costs[k]), second=float(sorted(costs)[-2]) if len(costs) > 1 else 0.0,
                         ed=ed(tw, kw["w"]), same=tw == kw["w"], prefix=pre, suffix=suf))
    def frac(f): return float(np.mean([f(r) for r in rows]))
    res[g] = dict(n=len(rows), key_cost=frac(lambda r: r["key_cost"]), second_cost=frac(lambda r: r["second"]),
                  where={w: frac(lambda r, w=w: r["where"] == w) for w in ("prev", "line", "above1", "above2+")},
                  same_type=frac(lambda r: r["same"]), ed_le1=frac(lambda r: r["ed"] <= 1), ed_le2=frac(lambda r: r["ed"] <= 2),
                  prefix_ge2=frac(lambda r: r["prefix"] >= 2), suffix_ge2=frac(lambda r: r["suffix"] >= 2), examples=rows[:25])
    print(g, json.dumps({k: v for k, v in res[g].items() if k != "examples"}), flush=True)
json.dump(res, open(R / "reports/remainder_keyword.json", "w"), indent=1)

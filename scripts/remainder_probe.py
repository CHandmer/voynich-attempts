"""Registered 2026-12-14 (NOTES): line-context intervention probe on line-tier big4-config transformers. -> reports/remainder_probe.json"""
import sys, json, pathlib, random, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL, glm as G, torch
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.03
ref = vms(); dl = DL.streams(); lab = {k: dl[k][1] for k in ("train", "val", "test")}; D = R / "data"
P = G.load(); e = G.stream(P["val"]); S = ref["val"]; LB = lab["val"]
# lines of val: (start, end) and word spans in each
words = []   # (a, n, cls, page, line_id, k)
lid = 0; prevpage = None; k = 0; lstart = 0
for a, n, c, pi in e[2]:
    ls = S.rfind("\n", 0, a) + 1
    if ls != lstart or pi != prevpage: lid += 1; k = 0; lstart = ls; prevpage = pi
    words.append((a, n, c, pi, lid, k)); k += 1
byline = {}
for w in words: byline.setdefault(w[4], []).append(w)
pool_other = {}; pool_page = {}
for a, n, c, pi, li, k in words:
    w = S[a:a + n - 1]
    pool_other.setdefault(len(w), []).append((pi, w)); pool_page.setdefault((pi, len(w)), []).append((li, w))
tf = np.load(D / "glm_floor_big4_val.npy")
T = [w for w in words if w[3] % 2 == 0 and w[2] == "L" and w[5] >= 2 and not np.isnan(tf[w[0]:w[0] + w[1]]).any()]
rng = random.Random(0)
def other(L, pi):
    for dL in (0, -1, 1, -2, 2, -3, 3):   # nearest available length if no other-page word has this length (declared fix after a crash)
        c = [w for p, w in pool_other.get(L + dL, []) if p != pi]
        if c: return rng.choice(c)
def samepage(L, pi, li):
    c = [w for l, w in pool_page.get((pi, L), []) if l != li]; return rng.choice(c) if c else None
import os
PROPS = os.environ.get("PROBE") == "props"   # registered 2026-12-14 follow-up: which property of the far words carries the information
UN = sorted(["cth", "ckh", "cph", "cfh", "ch", "sh"], key=len, reverse=True)
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UN:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out
pool_prop = {}
for a, n, c, pi, li, k in words:
    w = S[a:a + n - 1]; u = units(w)
    for key in (("first", len(w), u[0]), ("last", len(w), u[-1]), ("fl", len(w), u[0], u[-1])): pool_prop.setdefault(key, []).append((pi, w))
def other_prop(w, pi, kind):
    u = units(w); key = {"first": ("first", len(w), u[0]), "last": ("last", len(w), u[-1]), "fl": ("fl", len(w), u[0], u[-1])}[kind]
    c = [x for p, x in pool_prop.get(key, []) if p != pi and x != w]
    return rng.choice(c) if c else None
VARS = ["orig", "far_len", "far_first", "far_last", "far_fl"] if PROPS else ["orig", "prev_len", "far_len", "far_page", "far_shuf"]
def build(t, v):
    a, n, c, pi, li, k = t; line = byline[li][:k]; ws = [S[x[0]:x[0] + x[1] - 1] for x in line]
    if v == "prev_len": ws[-1] = other(len(ws[-1]), pi)
    if v == "far_len": ws[:-1] = [other(len(w), pi) for w in ws[:-1]]
    if v == "far_page":
        r = [samepage(len(w), pi, li) for w in ws[:-1]]
        if any(x is None for x in r): return None
        ws[:-1] = r
    if v in ("far_first", "far_last", "far_fl"):
        r = [other_prop(w, pi, v[4:]) for w in ws[:-1]]
        if any(x is None for x in r): return None
        ws[:-1] = r
    if v == "far_shuf":
        if k < 3: return None
        f = ws[:-1][:]
        for _ in range(10):
            rng.shuffle(f)
            if f != ws[:-1]: break
        ws[:-1] = f
    ls = line[0][0]; prefix = " ".join(ws) + " "; tgt = S[a:a + n]
    return S[:ls] + prefix + tgt, LB[:ls] + LB[a] * len(prefix) + LB[a:a + n], n
CTX = 256
cases = []   # (target index, variant, draw, seq, labs, n)
for ti, t in enumerate(T):
    for v in VARS:
        for dr in (range(1) if v == "orig" else range(2)):
            r = build(t, v)
            if r is not None: cases.append((ti, v, dr) + r)
# declared fix after a crash: targets near the start of val have < CTX+1 chars of history; left-pad with newlines (label of val's first char)
cases = [(ti, v, dr, "\n" * max(0, CTX + 1 - len(seq)) + seq, LB[0] * max(0, CTX + 1 - len(seq)) + lb, n) for ti, v, dr, seq, lb, n in cases]
print("targets", len(T), "cases", len(cases), flush=True)
def score(res):
    m, idx, nV = res["model"], res["idx"], res["nV"]; out = np.zeros(len(cases))
    if m is None: return out
    with torch.no_grad():
        for b in range(0, len(cases), 256):
            cs = cases[b:b + 256]
            X = torch.tensor([[idx[ch] + nV * int(l, 36) for ch, l in zip(seq[-CTX - 1:-1], lb[-CTX - 1:-1])] for _, _, _, seq, lb, _ in cs], device="cuda")
            Y = torch.tensor([[idx[ch] for ch in seq[-CTX:]] for _, _, _, seq, lb, _ in cs], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(X).float()
            nll = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), Y.reshape(-1), reduction="none").view(len(cs), CTX) / np.log(2)
            for j, c in enumerate(cs): out[b + j] = nll[j, CTX - c[5]:].sum().item()
    return out
_V = sorted(set(ref["train"] + ref["test"] + ref["val"])); _dry = score(dict(model=None, idx=None, nV=None))
for c in cases: assert len(c[3]) >= CTX + 1 and len(c[3]) == len(c[4]) and all(ch in _V for ch in c[3][-CTX - 1:]), c[:3]   # shape check before training
probs = []
for s in range(4):
    r = CS.run(ref["train"], ref["test"], ref["val"], 10 + s, "line", per_char=True, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6, keep_model=True)
    probs.append(2.0 ** -score(r)); print("seed", s, round(r["test"], 4), flush=True)
    del r; torch.cuda.empty_cache()
bits = -np.log2(np.mean(probs, axis=0))
# per target, per variant (mean over draws)
tab = {}
for (ti, v, dr, *_), b in zip(cases, bits): tab.setdefault((ti, v), []).append(b)
line_tier = np.load(D / "glm_tier_tf_line_val.npy")
res = {"targets": len(T), "orig_bpw": float(np.mean([tab[(i, "orig")][0] for i in range(len(T))])),
       "tier_line_bpw_same_targets": float(np.mean([line_tier[t[0]:t[0] + t[1]].sum() for t in T]))}
def cost(v):
    ids = [i for i in range(len(T)) if (i, v) in tab]; dv = np.array([np.mean(tab[(i, v)]) - tab[(i, "orig")][0] for i in ids]); pg = np.array([T[i][3] for i in ids])
    up = np.unique(pg); bs = np.random.default_rng(0); est = []
    by = {p: dv[pg == p] for p in up}
    for _ in range(2000):
        ch = bs.choice(up, len(up)); est.append(np.concatenate([by[p] for p in ch]).mean())
    return dict(n=len(ids), cost=float(dv.mean()), ci95=[float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))])
for v in VARS[1:]: res[v] = cost(v); print(v, res[v], flush=True)
if PROPS:
    # common-sample comparison: targets where every property variant exists
    ids = [i for i in range(len(T)) if all((i, v) in tab for v in VARS)]
    cm = {v: float(np.mean([np.mean(tab[(i, v)]) - tab[(i, "orig")][0] for i in ids])) for v in VARS[1:]}
    res["common"] = dict(n=len(ids), cost=cm, recovery={v: 1 - cm[v] / cm["far_len"] for v in VARS[2:]})
    # near-copy split (registered secondary): does a far word lie within unit edit distance <= 2 of the target?
    def ed(x, y):
        x, y = units(x), units(y); d = list(range(len(y) + 1))
        for i in range(1, len(x) + 1):
            p, d[0] = d[0], i
            for j in range(1, len(y) + 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x[i - 1] != y[j - 1]))
        return d[-1]
    nc = []
    for i, t in enumerate(T):
        tw = S[t[0]:t[0] + t[1] - 1]; far = [S[x[0]:x[0] + x[1] - 1] for x in byline[t[4]][:t[5] - 1]]
        nc.append(any(ed(tw, f) <= 2 for f in far))
    dv = np.array([np.mean(tab[(i, "far_len")]) - tab[(i, "orig")][0] for i in range(len(T))]); nc = np.array(nc)
    res["nearcopy"] = dict(n_with=int(nc.sum()), n_without=int((~nc).sum()), cost_with=float(dv[nc].mean()), cost_without=float(dv[~nc].mean()), share_of_total=float(dv[nc].sum() / dv.sum()))
    print(json.dumps({k: res[k] for k in ("common", "nearcopy")}), flush=True)
    json.dump(dict(res, per_case=[[c[0], c[1], c[2], float(b)] for c, b in zip(cases, bits)]), open(R / "reports/remainder_probe_props.json", "w")); sys.exit()
fl, fp = res["far_len"], res["far_page"]
res["readings"] = dict(far_identity_matters=fl["ci95"][0] > 0,
                       far_is=("page vocabulary" if fp["cost"] <= 0.5 * fl["cost"] else "line-specific") if fl["ci95"][0] > 0 else "n/a",
                       order_matters=res["far_shuf"]["ci95"][0] > 0)
print(res["readings"]); json.dump(res, open(R / "reports/remainder_probe.json", "w"), indent=1)

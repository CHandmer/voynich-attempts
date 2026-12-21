"""Advisor checks 2026-12-14 (NOTES), val half A, saved arrays only: (2) word2->line step by in-line index; (3) near-copy chance rate + CI;
(4) CP5-vs-big4 gap by CP5 cache state (word seen earlier on the line / on the page / neither). -> reports/remainder_split.json"""
import sys, json, pathlib, random, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); S = e[0]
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
tf = {m: np.load(D / f"glm_tier_tf_{m}_val.npy") for m in ("word2", "line")}; tf["full"] = np.load(D / "glm_floor_big4_val.npy")
gl = {t: np.load(D / f"glm_tier_glm_{t}_val.npy") for t in ("word2", "line")}; gl["full"] = np.load(D / "glm_cp5_val_bits.npy")
ok = ~np.isnan(tf["full"]) & ~np.isnan(tf["word2"]) & ~np.isnan(tf["line"])
rows = []; line = []; page = []; lstart = -1; pp = None; lines_of_page = {}
for a, n, c, pi in e[2]:
    ls = S.rfind("\n", 0, a) + 1
    if pi != pp: page = []; pp = pi
    if ls != lstart: line = []; lstart = ls
    w = S[a:a + n - 1]; lines_of_page.setdefault(pi, {}).setdefault(ls, []).append(w)
    if pi % 2 == 0 and c == "L" and ok[a:a + n].all():
        D_ = {t: float(gl[t][a:a + n].sum() - tf[t][a:a + n].sum()) for t in gl}
        rows.append(dict(D=D_, k=len(line), w=w, ls=ls, pi=pi, far=line[:-1], prev=line[-1] if line else None,
                         state="line" if w in line else "page" if w in page else "neither"))
    line.append(w); page.append(w)
def boot(vals, pis, B=2000, seed=0):
    vals, pis = np.array(vals), np.array(pis); up = np.unique(pis); by = {p: vals[pis == p] for p in up}; rng = np.random.default_rng(seed)
    est = [np.concatenate([by[p] for p in rng.choice(up, len(up))]).mean() for _ in range(B)]
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]
res = {"n": len(rows)}
# (2) step word2 -> line by in-line index
st = {}
for name, sel in (("k=1", lambda r: r["k"] == 1), ("k>=2", lambda r: r["k"] >= 2)):
    rr = [r for r in rows if sel(r)]; v = [r["D"]["line"] - r["D"]["word2"] for r in rr]
    st[name] = dict(n=len(rr), step=float(np.mean(v)), ci95=boot(v, [r["pi"] for r in rr]),
                    gap_word2=float(np.mean([r["D"]["word2"] for r in rr])), gap_line=float(np.mean([r["D"]["line"] for r in rr])), gap_full=float(np.mean([r["D"]["full"] for r in rr])))
res["step_by_index"] = st
# (3) near-copy: observed vs chance (far words replaced by same-count words from another line of the same page), and CI of the gap difference
rng = random.Random(0); obs = []; chance = []
for r in rows:
    if not r["far"]: continue
    obs.append(any(ed(r["w"], f) <= 2 for f in r["far"]))
    others = [ws for ls, ws in lines_of_page[r["pi"]].items() if ls != r["ls"] and len(ws) >= len(r["far"])]
    if others: o = rng.choice(others); chance.append(any(ed(r["w"], f) <= 2 for f in o[:len(r["far"])]))
nc = [r for r in rows if r["far"] and any(ed(r["w"], f) <= 2 for f in r["far"])]; nn = [r for r in rows if r["far"] and r not in nc]
diff_by_page = {}
res["nearcopy"] = dict(rate_observed=float(np.mean(obs)), rate_chance_other_line_same_page=float(np.mean(chance)),
                       gap_with=float(np.mean([r["D"]["full"] for r in nc])), ci_with=boot([r["D"]["full"] for r in nc], [r["pi"] for r in nc]),
                       gap_without=float(np.mean([r["D"]["full"] for r in nn])), ci_without=boot([r["D"]["full"] for r in nn], [r["pi"] for r in nn]))
# (4) by CP5 cache state
cs = {}
for s in ("line", "page", "neither"):
    rr = [r for r in rows if r["state"] == s]
    cs[s] = {t: dict(gap=float(np.mean([r["D"][t] for r in rr])), ci95=boot([r["D"][t] for r in rr], [r["pi"] for r in rr])) for t in ("line", "full")}
    cs[s]["n"] = len(rr); cs[s]["share_full"] = float(sum(r["D"]["full"] for r in rr) / sum(r["D"]["full"] for r in rows))
res["by_cache_state"] = cs
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/remainder_split.json", "w"), indent=1)

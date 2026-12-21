"""Correction check (2026-12-20) of scripts/gap_onset.py after GPT's gpt_breaks.md (12-16): the original null shuffled the lower member of
each compared pair within page; in chained comparisons (C0 row firsts, Q3 gap starts) a token is the lower member of one pair and the upper of the
next, so the shuffle can pair a sign with itself. Here the null permutes onsets across PLACES (row first, or row x gap index) within each page and
recomputes every comparison from the permuted page. -> reports/gap_onset_placenull.json"""
import sys, re, json, random, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
src = (R / "scripts/gap_onset.py").read_text(); src = src[:src.index("def test(")]
exec(compile(src, "gap_onset_defs", "exec"))
def permuted(L, r, which):
    toks = [l["first"] for l in L] if which == "C0" else [g for l in L for g in l["gaps"]]
    r.shuffle(toks); it = iter(toks); out = []
    for l in L:
        if which == "C0": out.append(dict(l, first=next(it)))
        else: out.append(dict(l, gaps=[next(it) for _ in l["gaps"]]))
    return out
def test2(pg, q, B=2000, seed=0):
    r = random.Random(seed); cnt = lambda P: sum(a == b for v in pairs(P, q).values() for a, b in v)
    obs = cnt(pg); null = [cnt({f: permuted(L, r, "C0" if q == "C0" else "G") for f, L in pg.items()}) for _ in range(B)]
    mu = sum(null) / B; p = (sum(x <= obs for x in null) + 1) / (B + 1)
    return dict(matches=obs, null_mean=round(mu, 2), ratio=round(obs / mu, 3), p_low=p, avoid=bool(obs / mu <= 0.8 and p < 0.05))
res = {}
for name, f in (("ZL", "ZL3b-n.txt"), ("IT2a", "IT2a-n.txt")):
    pg = pages(f); res[name] = {q: test2(pg, q) for q in ("C0", "Q3")}; print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(R / "reports/gap_onset_placenull.json", "w"), indent=1)

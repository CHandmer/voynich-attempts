"""Registered 2026-12-13 (NOTES): drawing gaps as a natural experiment for line-start marking. -> reports/gap_starts.json"""
import re, sys, json, math, collections, pathlib
import os
import numpy as np
SEED, NB, SIDES, OUTF = int(os.environ.get("GS_SEED", 0)), int(os.environ.get("GS_NB", 1000)), os.environ.get("GS_SIDES", "start,end").split(","), os.environ.get("GS_OUT", "gap_starts.json")
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from repeat_by_word import LISTS
from kober import units
R = HERE.parents[1]
def parse():
    pages = collections.defaultdict(list)
    for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
        m = re.match(r"<(f\w+)\.(\d+),([@+*=&~]?)(\w)\w*>\s*(.*)", line)
        if not m or m.group(1) in LISTS or m.group(4) != "P" or m.group(3) == "@" or "<%>" in m.group(5): continue   # 2026-12-13 fix: <%> = paragraph start (registered exclusion)
        b = m.group(5).replace("<->", " | "); b = re.sub(r"<[^>]*>", "", b); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$]", "", b)
        if os.environ.get("GS_COMMA") == "join": b = b.replace(",", "")
        ws = [w for w in re.split(r"[.,\s]+", b) if w and "?" not in w]
        while ws and ws[0] == "|": ws.pop(0)
        while ws and ws[-1] == "|": ws.pop()
        if sum(w != "|" for w in ws) >= 3: pages[m.group(1)].append(ws)
    return pages
def roles(l):
    """yield (role, word, previous real word or None)"""
    idx = [i for i, w in enumerate(l) if w != "|"]
    for j, i in enumerate(idx):
        w = l[i]; prev = l[i - 1] if i > 0 else None; nxt = l[i + 1] if i + 1 < len(l) else None
        pw = l[idx[j - 1]] if j > 0 else None
        if j == 0: yield "S", w, None
        elif prev == "|": yield "G", w, pw
        if j == len(idx) - 1: yield "E", w, pw
        elif nxt == "|": yield "GE", w, pw
        if 0 < j < len(idx) - 1 and prev != "|" and nxt != "|": yield "I", w, pw
def feats(P, pages, lines_sel, side):
    out = collections.defaultdict(list)
    for p in pages:
        for li, l in enumerate(P[p]):
            if not lines_sel(li): continue
            for r, w, pw in roles(l):
                g = units(w); f = g[0] if side == "start" else g[-1]
                out[r].append((f, units(pw)[-1] if pw else None))
    return out
def dist(xs, V): c = collections.Counter(x[0] for x in xs); n = len(xs) + 0.5 * len(V); return {v: (c[v] + 0.5) / n for v in V}
def cdist(xs, V):
    d = collections.defaultdict(collections.Counter)
    for f, pl in xs: d[pl][f] += 1
    marg = dist(xs, V); return lambda f, pl: (d[pl][f] + 5 * marg[f]) / (sum(d[pl].values()) + 5)
def fitlam(x, ps, pi):
    lam = np.linspace(0, 1, 201); ll = [sum(math.log(l * ps(f, pl) + (1 - l) * pi(f, pl)) for f, pl in x) for l in lam]; return float(lam[int(np.argmax(ll))])
def run(P, pages, side, start_role, gap_role):
    tr = feats(P, pages, lambda i: i % 2 == 0, side); te = feats(P, pages, lambda i: i % 2 == 1, side); al = feats(P, pages, lambda i: True, side)
    V = sorted({f for d in (tr, al) for r in d for f, _ in d[r]})
    S, I = dist(tr[start_role], V), dist(tr["I"], V); ps = lambda f, pl: S[f]; pi = lambda f, pl: I[f]; pic = cdist(tr["I"], V)
    return dict(lam_G=fitlam(al[gap_role], ps, pi), lam_G_cond=fitlam(al[gap_role], ps, lambda f, pl: pic(f, pl) if pl else pi(f, pl)),
                cal_S=fitlam(te[start_role], ps, pi), cal_I=fitlam(te["I"], ps, pi), n_G=len(al[gap_role]), n_S=len(al[start_role]), n_I=len(al["I"])), al, V
if __name__ == "__main__":
    P = parse(); gp = sorted(p for p in P if any("|" in l for l in P[p])); res = dict(n_gap_pages=len(gp))
    for side, sr, gr in [x for x in (("start", "S", "G"), ("end", "E", "GE")) if x[0] in SIDES]:
        pt, al, V = run(P, gp, side, sr, gr); rng = np.random.default_rng(SEED); B = []
        for _ in range(NB):
            bp = list(rng.choice(gp, len(gp)))
            Q = {f"{p}#{i}": P[p] for i, p in enumerate(bp)}; B.append(run(Q, list(Q), side, sr, gr)[0])
        ci = {k: [round(float(np.percentile([b[k] for b in B], q)), 3) for q in (2.5, 97.5)] for k in ("lam_G", "lam_G_cond", "cal_S", "cal_I")}
        shares = {r: {v: round(sum(f == v for f, _ in al[r]) / max(1, len(al[r])), 3) for v in V} for r in (sr, gr, "I")}
        top = sorted(V, key=lambda v: -abs(shares[sr][v] - shares["I"][v]))[:10]
        res[side] = dict(point=pt, ci=ci, shares={v: [shares[sr][v], shares[gr][v], shares["I"][v]] for v in top})
        whole, _, _ = run(P, sorted(P), side, sr, gr); res[side]["whole_ms"] = whole
        print(side, pt, ci, flush=True)
    json.dump(res, open(R / "reports" / OUTF, "w"), indent=1)

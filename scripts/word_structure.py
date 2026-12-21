"""Pre-registered 2026-11-21 (NOTES): T1 zodiac label counter, T2 shift-key check, T3 word-space gaps + Word map data.
-> data/out_word_structure.json, site/data/wordmap.json"""
import sys, json, re, math, random, itertools, pathlib, numpy as np
from collections import Counter, defaultdict
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M
from zodiac_ring_match import ws
from zodiac_variants import units
rng = random.Random(0); OUT = {}
# ------------------------------------------------------------------ T1
P = json.load(open(R / "site/data/pages.json")); LAB = {}
for p in P:
    if p.get("section") != "zodiac": continue
    for f, lines in p["zl"].items(): LAB[f] = [" ".join(ws(l[2])) for l in lines if l[1].startswith("L") and ws(l[2])]
SIGNS = [["f70v2"], ["f70v1", "f71r"], ["f71v", "f72r1"], ["f72r2"], ["f72r3"], ["f72v3"], ["f72v2"], ["f72v1"], ["f73r"], ["f73v"]]
S = [[l for f in g for l in LAB[f]] for g in SIGNS]
FEAT = {"i_count": lambda l: l.count("i"), "e_count": lambda l: l.count("e"), "length": lambda l: sum(len(units(w)) for w in l.split())}
def cyc_rho(x):
    n = len(x); pos = np.arange(n); best = 0.0
    if np.ptp(x) == 0: return 0.0
    for k in range(n):
        r = spearmanr(pos, np.roll(x, -k))[0]
        if not np.isnan(r): best = max(best, abs(r))
    return best
def stat(seqs): return float(np.mean([cyc_rho(np.array(s, float)) for s in seqs]))
t1 = {}
for name, f in FEAT.items():
    seqs = [[f(l) for l in s] for s in S]; obs = stat(seqs); null = []
    for _ in range(2000): null.append(stat([rng.sample(q, len(q)) for q in seqs]))
    null = np.array(null); p_ = float((1 + (null >= obs).sum()) / (1 + len(null)))
    # power: planted counter in 5 of 10 signs
    hits = []
    for _ in range(100):
        pl = []
        for j, q in enumerate(seqs):
            q = rng.sample(q, len(q))
            if j < 5:
                q = [math.floor(4 * i / len(q)) if rng.random() > 0.2 else rng.randint(0, 3) for i in range(len(q))]; k = rng.randrange(len(q)); q = q[k:] + q[:k]
            pl.append(q)
        hits.append(stat(pl) > np.percentile(null, 100 * (1 - 0.05 / 3)))
    t1[name] = dict(obs=obs, null_mean=float(null.mean()), p=p_, power=float(np.mean(hits)), share_nonzero=float(np.mean([v > 0 for s in seqs for v in s])))
    print(f"T1 {name}: mean max|rho| {obs:.3f} vs null {null.mean():.3f}, p = {p_:.4f} (alpha 0.0167); planted-counter power {np.mean(hits):.2f}; labels with feature>0: {t1[name]['share_nonzero']:.2f}", flush=True)
OUT["T1"] = t1
# ------------------------------------------------------------------ T2 + T3 slot model
V = M.vms_words("own"); toks = [units(w) for w in V]
PRE = ["qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
SUF = ["aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
def dec(u):
    w = "".join(u); p = next((x for x in PRE if w.startswith(x) and len(w) > len(x)), "")
    rest = w[len(p):]; s = next((x for x in SUF if rest.endswith(x) and len(rest) > len(x)), "")
    return p or "-", tuple(units(rest[:len(rest) - len(s)])) if rest[:len(rest) - len(s)] else (), s or "-"
def jsd(a, b):
    m = (a + b) / 2; f = lambda x, y: np.sum(np.where(x > 0, x * np.log(x / np.where(y > 0, y, 1)), 0)); return 0.5 * f(a, m) + 0.5 * f(b, m)
def R_ratio(decs, alphabet):
    cls = defaultdict(Counter)
    for p, c, s in decs:
        for g in c: cls[(p, s)][g] += 1
    big = [k for k, v in cls.items() if sum(v.values()) >= 300]
    vec = {k: np.array([cls[k][g] for g in alphabet], float) for k in big}; vec = {k: v / v.sum() for k, v in vec.items()}
    pr = list(itertools.combinations(big, 2))
    ju = np.mean([jsd(vec[a], vec[b]) for a, b in pr]); js = np.mean([jsd(np.sort(vec[a]), np.sort(vec[b])) for a, b in pr])
    return float(ju / js), float(ju), float(js), len(big)
decV = [dec(u) for u in toks]; alphaV = sorted({g for _, c, _ in decV for g in c})
rv = R_ratio(decV, alphaV)
C = M.corpora(10 ** 9); L = [w for w in C["Latin (Descartes+Pliny)"] if len(w) >= 4][:35000]
decL = [(w[0], tuple(w[1:-2]), w[-2:]) for w in L]; alphaL = sorted({g for _, c, _ in decL for g in c})
rl = R_ratio(decL, alphaL)
shift = {}; idx = {g: i for i, g in enumerate(alphaL)}
def sh(k): return shift.setdefault(k, rng.randrange(1, len(alphaL)))
decLs = [(p, tuple(alphaL[(idx[g] + sh((p, s))) % len(alphaL)] for g in c), s) for p, c, s in decL]
rs = R_ratio(decLs, alphaL)
OUT["T2"] = dict(VMS=rv, Latin=rl, Latin_shifted=rs)
print(f"T2 R (unsorted/sorted JSD): VMS {rv[0]:.2f} ({rv[3]} classes) | Latin {rl[0]:.2f} ({rl[3]}) | Latin, class-shifted cores {rs[0]:.2f}", flush=True)
# ------------------------------------------------------------------ T3 gaps
def gaps(decs, kp=9, kc=40, ks=21):
    cp, cc, cs = Counter(d[0] for d in decs), Counter(d[1] for d in decs), Counter(d[2] for d in decs); N = len(decs)
    TP, TC, TS = [x for x, _ in cp.most_common(kp)], [x for x, _ in cc.most_common(kc)], [x for x, _ in cs.most_common(ks)]
    obs = Counter(d for d in decs if d[0] in TP and d[1] in TC and d[2] in TS); n = sum(obs.values())
    tot = sum(cp[p] for p in TP) * sum(cc[c] for c in TC) * sum(cs[s] for s in TS)
    exp = {(p, c, s): n * cp[p] * cc[c] * cs[s] / tot for p in TP for c in TC for s in TS}
    used = sum(1 for k in exp if obs[k] > 0); absent = sorted([(v, k) for k, v in exp.items() if obs[k] == 0], reverse=True)
    lo = sum(1 for k, v in exp.items() if v >= 5 and obs[k] == 0); hi = sum(1 for k, v in exp.items() if v >= 5)
    return dict(combos=len(exp), used=used, share_used=used / len(exp), expected_ge5=hi, expected_ge5_absent=lo,
                top_absent=[("".join(k[0].strip("-")) + "".join(k[1]) + k[2].strip("-"), round(v, 1)) for v, k in absent[:25]])
gV = gaps(decV); gL = gaps([(p, c, s) for p, c, s in decL])
OUT["T3"] = dict(VMS=gV, Latin=gL)
print(f"T3 VMS: {gV['used']}/{gV['combos']} slot combinations used ({gV['share_used']:.2f}); expected >= 5 but absent: {gV['expected_ge5_absent']}/{gV['expected_ge5']}")
print(f"T3 Latin: {gL['used']}/{gL['combos']} ({gL['share_used']:.2f}); expected >= 5 but absent: {gL['expected_ge5_absent']}/{gL['expected_ge5']}")
print("VMS most-expected absent words:", gV["top_absent"][:20])
json.dump(OUT, open(D / "out_word_structure.json", "w"), indent=1, default=str)
# ------------------------------------------------------------------ Word map data (top types, 1-edit graph, slot classes)
import networkx as nx
from zodiac_ring_match import lev
cnt = Counter(V); top = [w for w, _ in cnt.most_common(400)]; U = {w: units(w) for w in top}
G = nx.Graph(); G.add_nodes_from(top)
for a, b in itertools.combinations(top, 2):
    if abs(len(U[a]) - len(U[b])) <= 1 and lev(U[a], U[b]) == 1: G.add_edge(a, b)
pos = nx.spring_layout(G, seed=3, k=0.9 / math.sqrt(len(top)), iterations=300)
xs = np.array([pos[w] for w in top]); xs = (xs - xs.min(0)) / np.ptp(xs, 0)
def endcls(w):
    s = dec(units(w))[2]
    return {"y": "-y", "dy": "-dy", "edy": "-edy", "eedy": "-edy", "ey": "-ey", "eey": "-ey", "aiin": "-aiin/-ain", "ain": "-aiin/-ain", "aiiin": "-aiin/-ain",
            "ol": "-ol/-or", "or": "-ol/-or", "al": "-al/-ar", "ar": "-al/-ar"}.get(s, "other")
def precls(w):
    p = dec(units(w))[0]; return {"qo": "qo-", "o": "o-", "ch": "ch-", "sh": "sh-", "d": "d-", "y": "y-"}.get(p, "other")
nodes = [dict(w=w, n=cnt[w], x=round(float(x), 4), y=round(float(y), 4), end=endcls(w), pre=precls(w), deg=G.degree(w)) for w, (x, y) in zip(top, xs)]
comp = sorted(nx.connected_components(G), key=len, reverse=True)
wm = dict(n_tokens=len(V), n_types=len(cnt), nodes=nodes, edges=[[top.index(a), top.index(b)] for a, b in G.edges()],
          giant=len(comp[0]), isolated=sum(1 for c in comp if len(c) == 1), T1=t1, T2=OUT["T2"], T3=OUT["T3"])
# beginning x ending token matrix (all tokens) for the grid view
PR = ["qo", "o", "ch", "sh", "d", "y", "s", "l", "-"]; SF = ["y", "dy", "edy", "eedy", "ey", "eey", "aiin", "ain", "in", "ol", "or", "al", "ar", "r", "l", "s", "am", "o", "-"]
mat = Counter((p, s) for p, c, s in decV)
wm["grid"] = dict(pre=PR, suf=SF, n=[[mat[(p, s)] for s in SF] for p in PR], types=[[len({c for pp, c, ss in set(decV) if pp == p and ss == s}) for s in SF] for p in PR])
_old = json.load(open(R / "site/data/wordmap.json")) if (R / "site/data/wordmap.json").exists() else {}
for _k in ("islands", "langs"):   # added by word_islands.py / build_wordmap_langs.py; keep them when this script rewrites the file
    if _k in _old: wm[_k] = _old[_k]
json.dump(wm, open(R / "site/data/wordmap.json", "w"))
print(f"word map: {len(top)} types, {G.number_of_edges()} one-glyph links, giant component {len(comp[0])}, isolated {wm['isolated']}")

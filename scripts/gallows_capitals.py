"""Registered 2026-12-05 (NOTES): are gallows display (capital) forms of ordinary glyphs? -> reports/gallows_capitals.json"""
import sys, re, json, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
G = ["p", "f", "k", "t"]; X = ["k", "t", "p", "f", "ch", "sh", "d", "s", "o", "y", "e", "l", "r", "q", "a", "c"]
toks = []  # (word, pos) pos in {'pword','pline','line2','body'}
lineno = 0
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    lineno = 1 if l.para_start else lineno + 1
    ws = [w for w in l.words if "?" not in w and "*" not in w]
    for i, w in enumerate(ws):
        pos = "pword" if (lineno == 1 and i == 0) else "pline" if lineno == 1 else "line2" if lineno == 2 else "body"
        toks.append((w, pos))
glyph = lambda w: re.findall(r"ch|sh|.", w)
# (1) positional profile
prof = {}
for pos in ("pword", "pline", "line2", "body"):
    gl = Counter(g for w, p in toks if p == pos for g in glyph(w)); n = sum(gl.values())
    prof[pos] = {g: 1000 * gl[g] / n for g in G + ["ch", "sh", "d", "o", "y"]}; prof[pos]["n_glyphs"] = n
share = {g: {pos: sum(glyph(w).count(g) for w, p in toks if p == pos) for pos in ("pword", "pline", "line2", "body")} for g in G}
# (2) substitution test; lexicon = types with >=3 tokens outside paragraph-first lines
lex = Counter(w for w, p in toks if p not in ("pword", "pline"))
def hit(w, g, x):
    i = w.find(g)
    if i < 0: return None
    v = w[:i] + x + w[i + len(g):]
    return lex[v] >= 3
disp = lambda p: p in ("pword", "pline")
res = {}; rng = random.Random(0)
for g in G:
    gt = [(w, p) for w, p in toks if g in w and (disp(p) or p == "body")]
    res[g] = {}
    for x in X:
        if x == g: continue
        h = [(hit(w, g, x), disp(p)) for w, p in gt]
        hd = np.mean([a for a, d in h if d]) if any(d for _, d in h) else float("nan"); hb = np.mean([a for a, d in h if not d])
        obs = hd - hb; a = np.array([a for a, _ in h], float); lab = np.array([d for _, d in h]); nd = lab.sum(); cnt = 0
        for _ in range(2000):
            pl = rng.sample(range(len(a)), nd); m = np.zeros(len(a), bool); m[pl] = True
            cnt += (a[m].mean() - a[~m].mean()) >= obs
        res[g][x] = dict(h_disp=float(hd), h_body=float(hb), diff=float(obs), p=(cnt + 1) / 2001, n_disp=int(nd), n_body=int(len(a) - nd))
verdict = {}
for g in G:
    best = max(res[g], key=lambda x: res[g][x]["h_disp"]); r = res[g][best]
    verdict[g] = dict(best_x=best, **r, supported=bool(r["diff"] >= 0.10 and r["p"] < 0.01))
out = dict(profile=prof, gallows_tokens_by_position=share, substitution=res, verdict=verdict)
json.dump(out, open(R / "reports/gallows_capitals.json", "w"), indent=1)
print("rate per 1000 glyphs:"); [print(f"  {pos:6s}", {k: round(v, 1) for k, v in prof[pos].items()}) for pos in prof]
print("gallows glyph counts by position:", share)
for g in G:
    top = sorted(res[g].items(), key=lambda kv: -kv[1]["h_disp"])[:4]
    print(g, "top x by display hit rate:", [(x, round(v["h_disp"], 3), round(v["h_body"], 3), round(v["diff"], 3), v["p"]) for x, v in top])
print("VERDICT", {g: (v["best_x"], v["supported"]) for g, v in verdict.items()})

import sys, json, collections, re
sys.path.insert(0, "scripts/explore")
import repeat_by_word as RB
from scipy.stats import spearmanr
L = json.load(open(RB.R / "reports/repeat_by_word_linebase.json"))
def units(w): return re.findall(r"qo|ch|sh|cth|ckh|cph|cfh|[a-z]", w)
res = {}
for name, path in [("ZL", "data/raw/ZL3b-n.txt"), ("Takahashi", "data/raw/IT2a-n.txt")]:
    lines = [ws for p in RB.load(RB.R / path).values() for ws in p]
    j = collections.Counter(); e = collections.Counter(); s = collections.Counter()
    for ws in lines:
        for a, b in zip(ws, ws[1:]):
            ua, ub = units(a), units(b)
            if ua and ub: j[(ua[-1], ub[0])] += 1; e[ua[-1]] += 1; s[ub[0]] += 1
    T = sum(s.values())
    lift = lambda w: (j[(units(w)[-1], units(w)[0])] / e[units(w)[-1]]) / (s[units(w)[0]] / T)
    # all words with expected (line shuffle) >= 1, from a fresh count
    rows = [(w, o, ex, r, round(lift(w), 2)) for w, o, ex, r in L[name]["rows"]]
    rho, p = spearmanr([r[3] for r in rows], [r[4] for r in rows])
    res[name] = dict(rho=round(rho, 3), p=p, rows=rows)
    print(name, "spearman(repeat ratio vs junction lift)", round(rho, 3), "p", p)
    print("  ", [(w, r, l) for w, o, ex, r, l in rows])
json.dump(res, open(RB.R / "reports/repeat_by_word_junction.json", "w"), indent=1, default=float)

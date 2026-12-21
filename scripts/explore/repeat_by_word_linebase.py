import sys, random, collections, math, json
sys.path.insert(0, "scripts/explore")
import repeat_by_word as RB
from scipy.stats import chi2
out = {}
for name, path, d in [("ZL", "data/raw/ZL3b-n.txt", False), ("Takahashi", "data/raw/IT2a-n.txt", False)]:
    pages = RB.load(RB.R / path, definite=d); lines = [ws for p in pages.values() for ws in p]
    O = RB.reps(lines); rng = random.Random(2); acc = collections.Counter(); NS = 400
    for _ in range(NS): acc.update(RB.reps(RB.shuffled(pages, "line", rng)))
    E = {w: acc[w] / NS for w in acc}; k = sum(O.values()) / sum(E.values())
    # lines holding >=2 copies of w: how many of those copies are adjacent vs chance
    big = [w for w in set(O) | set(E) if k * E.get(w, 0) >= 1]
    cells = [(O[w], k * E.get(w, 0)) for w in big]; ro = sum(O.values()) - sum(o for o, _ in cells); re_ = sum(O.values()) - sum(e for _, e in cells); cells.append((ro, re_))
    G = 2 * sum(o * math.log(o / e) - (o - e) for o, e in cells if o > 0) + 2 * sum(e for o, e in cells if o == 0)
    rows = sorted([(w, O[w], round(E.get(w, 0), 2), round(O[w] / E[w], 2)) for w in big], key=lambda r: -r[2])
    # same-line co-occurrence of a word with itself (any distance) vs page shuffle: is the clustering line-level?
    same = collections.Counter(); 
    for ws in lines:
        c = collections.Counter(ws)
        for w, n in c.items():
            if n > 1: same[w] += n * (n - 1) // 2
    accp = collections.Counter()
    for _ in range(100):
        for ws in RB.shuffled(pages, "page", rng):
            c = collections.Counter(ws)
            for w, n in c.items():
                if n > 1: accp[w] += n * (n - 1) // 2
    sl = sum(same.values()); slp = sum(accp.values()) / 100
    out[name] = dict(k=round(k, 2), G=round(G, 1), df=len(cells) - 1, p=chi2.sf(G, len(cells) - 1), rows=rows[:25], same_line_pairs=sl, same_line_pairs_page_shuffle=round(slp, 1), same_line_ratio=round(sl / slp, 2),
                     same_line_by_word=sorted([(w, same[w], round(accp[w] / 100, 1), round(same[w] / (accp[w] / 100), 2)) for w in same if accp[w] / 100 >= 5], key=lambda r: -r[2])[:20])
    print(name, "k", out[name]["k"], "G", out[name]["G"], "df", out[name]["df"], "p", out[name]["p"])
    print("  per-word vs line shuffle", rows[:25])
    print("  same-line self-pairs any distance", sl, "page-shuffle", round(slp, 1), "ratio", out[name]["same_line_ratio"])
    print("  by word", out[name]["same_line_by_word"])
json.dump(out, open(RB.R / "reports/repeat_by_word_linebase.json", "w"), indent=1, default=float)

"""Compressor step 1 (measurement, held-out): bits per word for the (prefix, suffix) choice under each context, and a tuned mixture.
Contexts: previous word's pair, line position, word above (previous line, proportional position), page cache, own core. -> data/out_affix_context_bits.json"""
import sys, json, math, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import core_syllable as CS
from genre_wordorder import OWN
def pos(i, n): return "first" if i == 0 else "last" if i == n - 1 else "second" if i == 1 else "penult" if i == n - 2 else "mid"
def events(pages):
    """yield per word: (page, pair, contexts dict)"""
    E = []
    for k in sorted(pages):
        prevline = None
        for l in pages[k]:
            d = [CS.dec(w) for w in l]; n = len(d)
            for i, (p, c, s) in enumerate(d):
                above = None
                if prevline: j = min(len(prevline) - 1, int(round(i * (len(prevline) - 1) / max(n - 1, 1)))); above = (prevline[j][0], prevline[j][2])
                E.append((k, (p, s), {"prev": (d[i - 1][0], d[i - 1][2]) if i else "<s>", "linepos": pos(i, n), "above": above or "<none>", "core": c, "prevsuf": d[i - 1][2] if i else "<s>"}))
            prevline = d
    return E
CTX = ["prev", "prevsuf", "linepos", "above", "core"]
def fit(E):
    u = collections.Counter(x[1] for x in E); T = {c: collections.defaultdict(collections.Counter) for c in CTX}
    for _, y, cx in E:
        for c in CTX: T[c][cx[c]][y] += 1
    return u, T
def comp_probs(E, u, T, alpha=5.0):
    V = len(u) + 1; tot = sum(u.values()); P = collections.defaultdict(list); cache = collections.defaultdict(collections.Counter)
    for k, y, cx in E:
        pu = (u[y] + .5) / (tot + .5 * V); P["unigram"].append(pu)
        for c in CTX:
            t = T[c].get(cx[c]); n = sum(t.values()) if t else 0; P[c].append(((t[y] if t else 0) + alpha * pu) / (n + alpha))
        cc = cache[k]; n = sum(cc.values()); P["pagecache"].append((cc[y] + alpha * pu) / (n + alpha)); cc[y] += 1
    return {k: np.array(v) for k, v in P.items()}
def em(P, keys, it=60):
    w = np.ones(len(keys)) / len(keys); M = np.stack([P[k] for k in keys])
    for _ in range(it): r = w[:, None] * M; r /= r.sum(0); w = r.mean(1)
    return w
if __name__ == "__main__":
    keys = sorted(OWN); test = set(keys[::5]); trk = [k for k in keys if k not in test]; val = set(trk[::4])
    Etr = events({k: OWN[k] for k in trk if k not in val}); Eva = events({k: OWN[k] for k in val}); Ete = events({k: OWN[k] for k in test})
    u, T = fit(Etr); al = min((1, 2, 5, 10, 20, 50), key=lambda a: -np.log2(comp_probs(Eva, u, T, a)["core"]).mean())
    Pv = comp_probs(Eva, u, T, al); comps = ["unigram"] + CTX + ["pagecache"]; w = em(Pv, comps)
    u, T = fit(Etr + Eva); Pt = comp_probs(Ete, u, T, al); wpp = np.mean([sum(map(len, OWN[k])) for k in test]); h0 = -np.log2(Pt["unigram"]).mean(); OUT = {"alpha": al, "words_per_page": wpp}
    print(f"held-out pages {len(test)}, {len(Ete)} words, {wpp:.0f} words/page; alpha {al}")
    print(f"{'context':12s} bits/word  saved/word  saved/page")
    for c in comps:
        h = -np.log2(Pt[c]).mean(); OUT[c] = h; print(f"{c:12s} {h:9.3f} {h0 - h:11.3f} {(h0 - h) * wpp:11.0f}")
    hm = -np.log2((w[:, None] * np.stack([Pt[k] for k in comps])).sum(0)).mean(); OUT["mixture"] = dict(h=hm, weights=dict(zip(comps, map(float, w))))
    print(f"{'MIXTURE':12s} {hm:9.3f} {h0 - hm:11.3f} {(h0 - hm) * wpp:11.0f}   weights " + ", ".join(f"{k} {x:.2f}" for k, x in zip(comps, w)))
    json.dump(OUT, open(D / "out_affix_context_bits.json", "w"), indent=1, default=float)

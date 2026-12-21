"""Registered 2026-12-04 (NOTES): grounding pharma half replicated on ZL3b by folio. -> reports/grounding_pharma_zl.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
def load(types):
    txt, lang, sec = {}, {}, {}
    for l in W.parse(R / "data/raw/ZL3b-n.txt"):
        if l.ltype[:1] not in types or not l.words: continue
        ws = [w for w in l.words if "?" not in w and "*" not in w]
        txt.setdefault(l.page, []).extend(ws); lang.setdefault(l.page, l.props.get("L")); sec.setdefault(l.page, l.props.get("I"))
    return txt, lang, sec
PP = [p for p in json.load(open(R / "data/pharma/petersen_pairs.json"))["pairs"] if p["use"]]
def run(types, rng_seed):
    txt, lang, sec = load(types); allc = Counter(w for v in txt.values() for w in v)
    RARE = lambda w: 2 <= allc[w] <= 10 and len(w) >= 4
    herb = [f for f in txt if sec[f] == "H" and lang[f] in ("A", "B") and len(txt[f]) >= 20]
    pairs = sorted({(p["pharma_page"], p["herbal"]) for p in PP if p["pharma_page"] in txt and p["herbal"] in herb})
    S0 = {f: {w for w in v if RARE(w)} for f, v in txt.items()}
    paired = {a: {b for x, b in pairs if x == a} for a, _ in pairs}
    C = {(a, b): [h for h in herb if h not in paired[a] and lang[h] == lang[b] and 1 / 1.5 <= len(txt[h]) / len(txt[b]) <= 1.5] for a, b in pairs}
    def T(S, prs): return sum(len(S[a] & S[b]) - np.mean([len(S[a] & S[c]) for c in C[(a, b0)]]) for (a, b), (_, b0) in zip(prs, pairs))
    rng = np.random.default_rng(rng_seed)
    def null(S, k=2000): return np.array([T(S, [(a, C[(a, b)][rng.integers(len(C[(a, b)]))]) for a, b in pairs]) for _ in range(k)])
    nl = null(S0); crit = float(np.quantile(nl, 0.99)); pw = {}
    for f in (1.0, 0.5, 0.3):
        hits = 0
        for r in range(200):
            S = {k: set(v) for k, v in S0.items()}; m = len(pairs) if f == 1 else max(1, round(f * len(pairs)))
            for t, k in enumerate(rng.choice(len(pairs), m, replace=False)):
                a, b = pairs[k]; S[a].add(f"§{r}_{t}"); S[b].add(f"§{r}_{t}")
            hits += T(S, pairs) > crit
        pw[f] = hits / 200
    t = float(T(S0, pairs)); p = float((1 + (nl >= t).sum()) / (1 + len(nl)))
    return dict(n_pairs=len(pairs), missing=[(p_["pharma_page"], p_["herbal"]) for p_ in PP if (p_["pharma_page"], p_["herbal"]) not in pairs],
                null_mean=float(nl.mean()), null_sd=float(nl.std()), crit=crit, power=pw, T=t, p=p,
                per_pair=[[a, b, len(S0[a] & S0[b]), sorted(S0[a] & S0[b])] for a, b in pairs])
out = dict(primary_PL=run("PL", 7), secondary_P=run("P", 8))
for k, v in out.items(): print(k, {x: v[x] for x in ("n_pairs", "null_mean", "null_sd", "crit", "power", "T", "p")}, "missing", len(v["missing"]))
json.dump(out, open(R / "reports/grounding_pharma_zl.json", "w"), indent=1, default=str)

"""Cipher vs copying discriminator for the local glyph climate (registered NOTES 2026-12-02 before running on the VMS).
Idea: under a sticky homophonic cipher the climate is choice among interchangeable variants, so substitutable glyphs (same left and right
neighbours) trade off page by page: their page rates are NEGATIVELY correlated beyond the stratum mean. Under copy-and-mutate, substitutes
are not forced to trade off. Statistic S = mean Pearson r, across pages (>= 300 glyphs), of the page rates of the top-K substitutable glyph
pairs (context cosine on the whole text; rates demeaned within section x hand for the VMS), K = 15. Page-bootstrap 95% CI.
Calibration texts: own sticky cipher (s = 0, 0.8), Timm generator, Gemini generator, Latin Bible. -> data/out_variant_swap.json"""
import sys, json, math, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, glm_controls6 as C6
def pages_text(pages):
    return [(p, s, " ".join(" ".join(ws) for ws, _, _ in ls)) for p, s, ls in pages]
def stat(pages, strata=True, K=15, B=500, seed=0):
    T = [(p, s if strata else "x", t) for p, s, t in pages_text(pages) if len(t.replace(" ", "")) >= 300]
    ctx = defaultdict(Counter); allc = Counter()
    for _, _, t in T:
        t = " " + t + " "
        for i in range(1, len(t) - 1):
            if t[i] != " ": ctx[t[i]][(t[i - 1], t[i + 1])] += 1; allc[t[i]] += 1
    gl = [g for g, n in allc.most_common() if n >= 200]
    def cos(a, b):
        ks = set(ctx[a]) | set(ctx[b]); va = np.array([ctx[a][k] for k in ks], float); vb = np.array([ctx[b][k] for k in ks], float)
        return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
    pairs = sorted(((cos(a, b), a, b) for i, a in enumerate(gl) for b in gl[i + 1:]), reverse=True)[:K]
    rates = np.array([[t.count(g) / len(t.replace(" ", "")) for g in gl] for _, _, t in T]); st = [s for _, s, _ in T]
    for s in set(st):   # demean within stratum
        m = np.array([x == s for x in st]); rates[m] -= rates[m].mean(0)
    ix = {g: j for j, g in enumerate(gl)}
    def S(rows):
        rs = [np.corrcoef(rates[rows, ix[a]], rates[rows, ix[b]])[0, 1] for _, a, b in pairs]; return float(np.nanmean(rs))
    n = len(T); s0 = S(np.arange(n)); rng = np.random.default_rng(seed); bs = [S(rng.integers(0, n, n)) for _ in range(B)]
    return dict(S=s0, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], pages=n, pairs=[(round(c, 3), a, b) for c, a, b in pairs])
if __name__ == "__main__":
    res = {}
    for name, pg, strata in [("cipher s=0", C6.sticky_cipher(0.0), False), ("cipher s=0.8", C6.sticky_cipher(0.8), False), ("gen:Timm", IL.get("gen:Timm"), False),
                             ("gen:Gemini", IL.get("gen:Gemini"), False), ("Latin Bible", IL.get("wrap:bible:Latin"), False), ("VMS", IL.get("VMS"), True)]:
        res[name] = stat(pg, strata); print(name, json.dumps({k: v for k, v in res[name].items() if k != "pairs"}), res[name]["pairs"][:6], flush=True)
    json.dump(res, open(R / "data/out_variant_swap.json", "w"), indent=1)

"""Cipher vs copying, second design (registered NOTES 2026-12-02 before running on the VMS).
Under a sticky homophonic cipher the page's glyph climate is a per-letter CHOICE, so it is carried by every earlier word on the page,
related or not. Under copy-and-mutate it is carried mainly by near-copies (the same word family). Statistic, per word token on a page:
gain = mean over its glyph pairs of log2 p_page(pair) / p_global(pair), where p_page is built from a subset of EARLIER words on the page
(add-alpha, interpolated 50/50 with the global pair distribution). Two subsets of equal size per token:
FAR = earlier words at edit distance >= 3 from the token (unrelated), RND = a random subset of all earlier words of the same size.
R = sum gain_FAR / sum gain_RND over tokens with >= 10 FAR words. Cipher predicts R near 1; copying predicts R well below 1.
Page-bootstrap 95% CI. Calibration: own sticky cipher s=0.8 and s=0.95, Timm, Gemini; then VMS (ZL), VMS (Takahashi). -> out_climate_family.json"""
import sys, json, math, random, pathlib, numpy as np
from collections import Counter
R_ = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R_ / "scripts"), str(R_)]
import info_ledger as IL, glm_controls6 as C6
from glm_controls3 import pages as tpages
def ed(a, b):
    if abs(len(a) - len(b)) >= 3: return 3
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def prs(w): w = "^" + w + "$"; return [w[i:i + 2] for i in range(len(w) - 1)]
def run(pages, seed=0, B=500):
    allw = [w for _, _, ls in pages for ws, _, _ in ls for w in ws]; G = Counter(p for w in allw for p in prs(w)); NG = sum(G.values()); NT = len(G) + 1
    pg_res = []; rng = random.Random(seed)
    for _, _, ls in pages:
        ws = [w for l, _, _ in ls for w in l]
        if len(ws) < 60: continue
        sf = sr = 0.0
        for t in range(20, len(ws)):
            w = ws[t]; earlier = ws[:t]; far = [x for x in earlier if ed(x, w) >= 3]
            if len(far) < 10: continue
            rnd = rng.sample(earlier, len(far))
            for sub, acc in ((far, "f"), (rnd, "r")):
                C = Counter(p for x in sub for p in prs(x)); N = sum(C.values())
                g = sum(math.log2((0.5 * (C[p] + 0.5) / (N + 0.5 * NT) + 0.5 * (G[p] + 0.5) / (NG + 0.5 * NT)) / ((G[p] + 0.5) / (NG + 0.5 * NT))) for p in prs(w))
                if acc == "f": sf += g
                else: sr += g
        pg_res.append((sf, sr))
    a = np.array(pg_res); r0 = a[:, 0].sum() / a[:, 1].sum(); nr = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ix = nr.integers(0, len(a), len(a)); bs.append(a[ix, 0].sum() / a[ix, 1].sum())
    return dict(R=float(r0), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], pages=len(a), gain_rnd_per_page=float(a[:, 1].mean()))
if __name__ == "__main__":
    res = {}
    for name, pg in [("cipher s=0.8", C6.sticky_cipher(0.8)), ("cipher s=0.95", C6.sticky_cipher(0.95)), ("gen:Timm", IL.get("gen:Timm")), ("gen:Gemini", IL.get("gen:Gemini")),
                     ("VMS ZL", IL.get("VMS")), ("VMS Takahashi", tpages("IT2a-n.txt", True))]:
        res[name] = run(pg); print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(R_ / "data/out_climate_family.json", "w"), indent=1)

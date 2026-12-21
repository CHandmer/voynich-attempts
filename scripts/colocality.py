"""Pre-registered 2026-11-21 (NOTES): do form-UNRELATED words co-occur on the same pages? Copy-like vs topic-like. -> data/out_colocality.json"""
import sys, json, pathlib, random, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import multilang_stats as M
from zodiac_variants import units
rng = np.random.default_rng(0)
def enc_pages(pages):
    inv = sorted({u for p in pages for w in p for u in units(w)}); e = {u: chr(0x4e00 + i) for i, u in enumerate(inv)}
    return [["".join(e[u] for u in units(w)) for w in p] for p in pages]
def analyse(pages, name, nnull=50, lo=15, hi=10 ** 9):
    pages = [p for p in pages if len(p) >= 60]
    cnt = Counter(w for p in pages for w in p); T = [w for w, c in cnt.items() if lo <= c <= hi]; ix = {w: i for i, w in enumerate(T)}
    sizes = np.array([len(p) for p in pages])
    def assoc(pp):
        X = np.zeros((len(T), len(pp)))
        for j, p in enumerate(pp):
            for w in p:
                if w in ix: X[ix[w], j] += 1
        X /= sizes[None, :]; X -= X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X @ X.T
    dist = cdist(T, T, scorer=Levenshtein.distance, workers=8); iu = np.triu_indices(len(T), 1); dv = dist[iu]
    bins = {"1": dv == 1, "2": dv == 2, ">=3": dv >= 3}
    real = assoc(pages)[iu]; rm = {b: real[m].mean() for b, m in bins.items()}
    flat = np.array([w for p in pages for w in p]); nm = {b: [] for b in bins}
    for _ in range(nnull):
        rng.shuffle(flat); cut = np.cumsum(sizes)[:-1]; pp = np.split(flat, cut); a = assoc(pp)[iu]
        for b, m in bins.items(): nm[b].append(a[m].mean())
    E = {b: float(rm[b] - np.mean(nm[b])) for b in bins}; z = {b: float(E[b] / (np.std(nm[b]) + 1e-12)) for b in bins}
    Q = E[">=3"] / E["1"] if E["1"] > 0 else float("nan")
    out = dict(pages=len(pages), types=len(T), npairs={b: int(m.sum()) for b, m in bins.items()}, E=E, z=z, Q=Q)
    print(f"{name:34s} pages {len(pages):3d} types {len(T):4d} | E(1) {E['1']:.4f} z {z['1']:6.1f} | E(2) {E['2']:.4f} z {z['2']:6.1f} | E(>=3) {E['>=3']:.4f} z {z['>=3']:6.1f} | Q {Q:.3f}", flush=True)
    return out
if __name__ == "__main__":
    OUT = {}
    own = json.load(open(D / "ocr/own_transcription.json"))
    P = [[w for _, t in own[sc] for w in t.split() if w and "?" not in w] for sc in sorted(own)]
    P = [p for p in P if len(p) >= 60]
    isB = lambda p: sum(w.endswith("edy") for w in p) / len(p) >= 0.05
    E = enc_pages(P)
    OUT["VMS own A"] = analyse([e for e, p in zip(E, P) if not isB(p)], "VMS own OCR, A-like pages")
    OUT["VMS own B"] = analyse([e for e, p in zip(E, P) if isB(p)], "VMS own OCR, B-like pages")
    import shootout as SH
    ZA = [[w for l in v for w in l] for k, v in SH.PAGES.items() if SH.LANG[k] == "A"]; ZB = [[w for l in v for w in l] for k, v in SH.PAGES.items() if SH.LANG[k] == "B"]
    OUT["ZL A"] = analyse(enc_pages(ZA), "ZL (external check), Currier A"); OUT["ZL B"] = analyse(enc_pages(ZB), "ZL (external check), Currier B")
    seq = [len(p) for p in P]
    C = M.corpora(10 ** 9)
    LK = ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)", "Old Czech (ces_old)"]
    for k in ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)", "Old Czech (ces_old)"]:
        w = [x for x in C[k] if x][:35000]; pg, i = [], 0
        while i < len(w): n = seq[len(pg) % len(seq)]; pg.append(w[i:i + n]); i += n
        OUT[k] = analyse(pg, k[:34])
    for g in ("G2 self-citation", "G0 independent words"):
        pg = [[w for l in v for w in l] for s in range(3) for v in SH.GENS[g](s).values()]
        OUT[g] = analyse(enc_pages(pg), g)
    json.dump(OUT, open(D / "out_colocality.json", "w"), indent=1)
    langs = [OUT[k] for k in LK]
    ok = all(o["z"][">=3"] > 3 for o in langs) and OUT["G2 self-citation"]["z"][">=3"] < 2
    qlo = min(o["Q"] for o in langs); a, b = OUT["VMS own A"], OUT["VMS own B"]
    if not ok: v = "VOID (controls did not behave)"
    elif a["z"][">=3"] < 2 and b["z"][">=3"] < 2: v = "copy-like"
    elif a["z"][">=3"] > 3 and b["z"][">=3"] > 3 and min(a["Q"], b["Q"]) >= qlo: v = "topic-like"
    else: v = "intermediate"
    print("controls ok:", ok, "| language Q min", round(qlo, 3), "| VERDICT:", v); OUT["verdict"] = v
    json.dump(OUT, open(D / "out_colocality.json", "w"), indent=1)

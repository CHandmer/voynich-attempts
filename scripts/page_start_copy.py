"""Page-start test for copy-generation (Casey 2026-11-19). R(k) = 1-edit pair rate between rows k and k+1 (pair-level), relative to its mean over
k = 5..12. Copy-generated text (rows can only copy from rows above) should show R(1) > 1 (row 2 has only row 1 as a source).
Stage 1 = power check on generators and languages ONLY (run with --controls); stage 2 (VMS) only after pre-registration. -> data/out_page_start_copy.json"""
import sys, json, pathlib, numpy as np
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
K = 12
def page_counts(rows, minlen=4):
    C = np.zeros((K, 2))
    for k in range(min(K, len(rows) - 1)):
        for w in rows[k]:
            for v in rows[k + 1]:
                if len(w) < minlen and len(v) < minlen: continue
                C[k, 1] += 1; C[k, 0] += Levenshtein.distance(w, v, score_cutoff=2) == 1
    return C
def curve(pages, nb=500, seed=0):
    pages = [p for p in pages if len(p) >= K + 1]; M = np.array([page_counts(p) for p in pages]); rng = np.random.default_rng(seed)
    def st(T): r = T[:, 0] / T[:, 1]; return r / r[4:K].mean()
    real = st(M.sum(0)); bs = np.array([st(M[rng.integers(0, len(pages), len(pages))].sum(0)) for _ in range(nb)])
    return dict(pages=len(pages), R=real.tolist(), se=bs.std(0).tolist())
def show(name, r): print(f"{name:26s} pages {r['pages']:3d}  R1 {r['R'][0]:.2f}±{r['se'][0]:.2f}  R2 {r['R'][1]:.2f}±{r['se'][1]:.2f}  R3 {r['R'][2]:.2f}±{r['se'][2]:.2f}  R4 {r['R'][3]:.2f}", flush=True)
def lang(words, wpl=8, lpp=25):
    rows = [words[k:k + wpl] for k in range(0, len(words) - wpl, wpl)]; return [rows[p:p + lpp] for p in range(0, len(rows) - lpp, lpp)]
if __name__ == "__main__":
    out = json.load(open(R / "data/out_page_start_copy.json")) if (R / "data/out_page_start_copy.json").exists() else {}
    if "--controls" in sys.argv:
        import shootout as SH, multilang_stats as MS
        for name, g in (("G2 self-citation", SH.G2), ("G0 independent words", SH.G0), ("G1 word bigram", SH.G1)):
            pages = [p for s in range(4) for p in g(s).values()]; out[name] = curve(pages); show(name, out[name])
        for name, ws in MS.corpora(30000).items():
            if name in ("Latin (Descartes+Pliny)", "Italian (Dante)", "Spanish (Quijote)", "German (Faust)", "English (KJV)"): out[name] = curve(lang(ws[:60000])); show(name, out[name])
    if "--vms" in sys.argv:
        import copy_direction as CD
        out["VMS own OCR"] = curve([[[w for w, _ in r] for r in p["rows"]] for p in CD.own_pages().values()]); show("VMS own OCR", out["VMS own OCR"])
        Z = CD.zl_pages(); out["VMS ZL"] = curve([[[w for w, _ in r] for r in p["rows"]] for p in Z.values()]); show("VMS ZL", out["VMS ZL"])
        paras = []
        for p in Z.values():
            cur = []
            for r, st in zip(p["rows"], p["pstart"]):
                if st and cur: paras.append(cur); cur = []
                cur.append([w for w, _ in r])
            paras.append(cur)
        out["VMS ZL from paragraph start"] = curve(paras); show("VMS ZL para start", out["VMS ZL from paragraph start"])
        r = out["VMS own OCR"]; R2, se = r["R"][1], r["se"][1]
        out["verdict"] = "page-start copying signature" if R2 - 3 * se > 1.15 else "absent" if R2 + 2 * se < 1.52 else "inconclusive"; print("verdict:", out["verdict"])
    json.dump(out, open(R / "data/out_page_start_copy.json", "w"), indent=1)

"""Pre-registered (NOTES.md 2026-11-19): is near-copying directional (more 1-edit neighbours in the rows above than below)?
-> data/out_copy_direction.json"""
import sys, json, pathlib, numpy as np
from collections import defaultdict
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
meta = json.load(open(D / "ocr/frags/_meta.json")); own = json.load(open(D / "ocr/own_transcription.json"))
def own_pages():
    P = {}
    for s, rows in own.items():
        fr = [(meta[f"{s}_{fid}"]["bbox"], t) for fid, t in rows if f"{s}_{fid}" in meta]
        if len(fr) < 7: continue
        fr.sort(key=lambda r: (r[0][1] + r[0][3]) / 2); hmed = sorted(b[3] - b[1] for b, _ in fr)[len(fr) // 2]; rr = []
        for b, t in fr:
            c = (b[1] + b[3]) / 2
            if rr and abs(c - rr[-1][0]) <= 0.5 * hmed: rr[-1][1].append((b, t)); rr[-1][0] = sum((x[1] + x[3]) / 2 for x, _ in rr[-1][1]) / len(rr[-1][1])
            else: rr.append([c, [(b, t)]])
        xs = [x for _, g in rr for b, _ in g for x in (b[0], b[2])]; x0, x1 = min(xs), max(xs); mid = (x0 + x1) / 2; rows = []
        for _, g in rr:
            row = []
            for b, t in sorted(g, key=lambda r: r[0][0]):
                ws = [w for w in t.split() if "?" not in w]; L = sum(map(len, ws)) or 1; acc = 0
                for w in ws: row.append((w, b[0] + (b[2] - b[0]) * (acc + len(w) / 2) / L >= mid)); acc += len(w)
            if len(row) >= 3: rows.append(row)
        P[s] = dict(rows=rows, pstart=[False] * len(rows))
    return P
def zl_pages():
    from vms.ivtff import parse
    P = defaultdict(lambda: dict(rows=[], pstart=[]))
    for l in parse(D / "raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P"): continue
        ws = [w for w in l.words if "?" not in w and "*" not in w]
        if len(ws) < 3: continue
        n = len(ws); P[l.page]["rows"].append([(w, i >= n / 2) for i, w in enumerate(ws)]); P[l.page]["pstart"].append(bool(l.para_start))
    return dict(P)
def lang_pages(words, wpl=8, lpp=25):
    rows = [[(w, i >= wpl / 2) for i, w in enumerate(words[k:k + wpl])] for k in range(0, len(words) - wpl, wpl)]
    return {str(p): dict(rows=rows[p:p + lpp], pstart=[False] * lpp) for p in range(0, len(rows), lpp) if len(rows[p:p + lpp]) == lpp}
def counts(page, same_half=False):
    """per d: [matches_above, pairs_above, matches_below, pairs_below, exact_above, exact_below]"""
    rows, ps = page["rows"], page["pstart"]; C = np.zeros((3, 6))
    for i in range(3, len(rows) - 3):
        for w, h in rows[i]:
            if len(w) < 4: continue
            for d in (1, 2, 3):
                for sgn, col in ((-1, 0), (1, 2)):
                    j = i + sgn * d
                    if (sgn < 0 and any(ps[k] for k in range(j + 1, i + 1))) or (sgn > 0 and any(ps[k] for k in range(i + 1, j + 1))): continue
                    for v, hv in rows[j]:
                        if same_half and hv != h: continue
                        e = Levenshtein.distance(w, v, score_cutoff=2); C[d - 1, col + 1] += 1
                        if e == 1: C[d - 1, col] += 1
                        if e == 0: C[d - 1, 4 + col // 2] += 1
    return C
def analyse(P, same_half=False, nb=500, seed=0):
    keys = list(P); M = np.array([counts(P[k], same_half) for k in keys]); rng = np.random.default_rng(seed)
    def stat(T):
        A = T[:, 0] / T[:, 1]; B = T[:, 2] / T[:, 3]; EA = T[:, 4] / T[:, 1]; EB = T[:, 5] / T[:, 3]
        return np.r_[(A - B) / ((A + B) / 2), A, B, (EA - EB) / ((EA + EB) / 2 + 1e-12)]
    real = stat(M.sum(0)); bs = np.array([stat(M[rng.integers(0, len(keys), len(keys))].sum(0)) for _ in range(nb)]); se = bs.std(0)
    return dict(pages=len(keys), D=real[:3].tolist(), D_se=se[:3].tolist(), A=real[3:6].tolist(), B=real[6:9].tolist(), Dexact=real[9:12].tolist(), Dexact_se=se[9:12].tolist())
if __name__ == "__main__":
    import multilang_stats as MS
    out = {}
    sets = {"VMS own OCR": own_pages(), "VMS ZL (paragraph-aware)": zl_pages()}
    for name, ws in MS.corpora(30000).items():
        if name in ("Latin (Descartes+Pliny)", "Italian (Dante)", "Spanish (Quijote)", "German (Faust)", "English (KJV)"): sets[name] = lang_pages(ws[:30000])
    for name, P in sets.items():
        r = analyse(P); out[name] = r
        print(f"{name:28s} pages {r['pages']:4d}  D1 {r['D'][0]:+.3f} ± {r['D_se'][0]:.3f}  D2 {r['D'][1]:+.3f} ± {r['D_se'][1]:.3f}  D3 {r['D'][2]:+.3f} ± {r['D_se'][2]:.3f}  "
              f"A1 {r['A'][0]:.4f} B1 {r['B'][0]:.4f}  exact D1 {r['Dexact'][0]:+.3f} ± {r['Dexact_se'][0]:.3f}", flush=True)
    r = analyse(sets["VMS own OCR"], same_half=True); out["VMS own OCR, same half"] = r
    print(f"{'VMS own, same half':28s} D1 {r['D'][0]:+.3f} ± {r['D_se'][0]:.3f}  D2 {r['D'][1]:+.3f}  D3 {r['D'][2]:+.3f}")
    v = out["VMS own OCR"]; ctrl = [k for k in out if not k.startswith("VMS")]
    beats = all((v["D"][0] - out[k]["D"][0]) > 3 * np.hypot(v["D_se"][0], out[k]["D_se"][0]) for k in ctrl)
    out["verdict"] = ("directional copying" if v["D"][0] > 3 * v["D_se"][0] and beats else "symmetric" if abs(v["D"][0]) < 2 * v["D_se"][0] else "intermediate")
    print("verdict:", out["verdict"]); json.dump(out, open(D / "out_copy_direction.json", "w"), indent=1)

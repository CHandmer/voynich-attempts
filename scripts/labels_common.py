"""Shared: own-OCR label candidates (isolated single-word fragments) paired with their nearest drawing component."""
import json, pathlib, re, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
def load(max_dist=40):
    meta = json.load(open(D / "ocr/frags/_meta.json")); own = json.load(open(D / "ocr/own_transcription.json"))
    z = np.load(D / "img/embed_drawings.npz", allow_pickle=True); pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
    dr = collections.defaultdict(list)
    for j, (s, k) in enumerate(zip(z["scan"], z["k"])):
        if k >= 0: dr[s[:3]].append(j)
    labs = []
    for sc, rows in own.items():
        p = pages[int(sc)]; s = 1024 / max(p["w"], p["h"])
        B = {fid: np.array(meta[f"{sc}_{fid}"]["bbox"], float) for fid, _ in rows if f"{sc}_{fid}" in meta}
        if not B: continue
        hmed = np.median([b[3] - b[1] for b in B.values()])
        for fid, t in rows:
            ws = [w for w in re.split(r"[.\s,]+", t) if w]
            if fid not in B or len(ws) != 1 or len(ws[0]) < 3: continue
            b = B[fid]; cy = (b[1] + b[3]) / 2; iso = True
            for g, o in B.items():
                if g == fid: continue
                ocy = (o[1] + o[3]) / 2
                same_row = abs(ocy - cy) < 0.6 * hmed and max(o[0] - b[2], b[0] - o[2]) < 3 * hmed
                stacked = min(b[2], o[2]) - max(b[0], o[0]) > 0 and abs(ocy - cy) < 1.4 * hmed
                if same_row or stacked: iso = False; break
            if not iso: continue
            bs = b * s; best = None
            for j in dr.get(sc, []):
                x0, y0, x1, y1 = z["bbox"][j]; d = np.hypot(max(x0 - bs[2], bs[0] - x1, 0), max(y0 - bs[3], bs[1] - y1, 0))
                if best is None or d < best[0]: best = (d, j)
            if best and best[0] <= max_dist:
                labs.append(dict(scan=sc, frag=fid, word=ws[0], obj=int(best[1]), dist=float(best[0])))
    feats = z["feats"] / np.linalg.norm(z["feats"], axis=1, keepdims=True)
    return labs, feats, z
if __name__ == "__main__":
    labs, F, z = load(); c = collections.Counter(l["word"] for l in labs)
    print(len(labs), "isolated single-word labels near a drawing on", len({l["scan"] for l in labs}), "scans;", len(c), "distinct")
    print(c.most_common(25))
    rep = {w for w in c if len({l["scan"] for l in labs if l["word"] == w}) >= 2}
    print("words on >=2 scans", len(rep), "cross-scan pairs", sum(1 for i, a in enumerate(labs) for b in labs[i + 1:] if a["word"] == b["word"] and a["scan"] != b["scan"]))
    print(collections.Counter(l["scan"] for l in labs).most_common(12))

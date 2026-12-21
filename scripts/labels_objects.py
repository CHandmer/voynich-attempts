"""Pre-registered (NOTES.md): do labels track the objects they sit next to? Own-OCR isolated single-word labels, text-masked image patches around
them (ConvNeXt-L), Mantel-style r between label string similarity and patch similarity, permutation within page clusters, planted power control.
-> data/out_labels_objects.json, data/labels/patches/*.png"""
import json, re, pathlib, collections, glob
import numpy as np, torch, torchvision
from PIL import Image
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUTP = D / "labels/patches"; OUTP.mkdir(parents=True, exist_ok=True)
meta = json.load(open(D / "ocr/frags/_meta.json")); own = json.load(open(D / "ocr/own_transcription.json"))
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
clus = {int(n[:3]): c for c, ns in json.load(open(D / "img/page_clusters.json")).items() for n in ns}
stem = {int(pathlib.Path(p).stem[:3]): pathlib.Path(p).stem for p in glob.glob(str(D / "img/masked/*.jpg"))}
def leaf(i):
    m = re.match(r"(\d+)", pages[i]["label"]); return int(m[1]) if m else None
def labels():
    out = []
    for sc, rows in own.items():
        i = int(sc); B = {fid: np.array(meta[f"{sc}_{fid}"]["bbox"], float) for fid, _ in rows if f"{sc}_{fid}" in meta}
        if not B or i not in stem or i not in clus or leaf(i) is None: continue
        hmed = np.median([b[3] - b[1] for b in B.values()])
        for fid, t in rows:
            ws = [w for w in re.split(r"[.\s,]+", t) if w]
            if fid not in B or len(ws) != 1 or len(ws[0]) < 3: continue
            b = B[fid]; cy = (b[1] + b[3]) / 2; row = above = below = False
            for g, o in B.items():
                if g == fid: continue
                ocy = (o[1] + o[3]) / 2; ov = min(b[2], o[2]) - max(b[0], o[0]) > 0
                if abs(ocy - cy) < 0.6 * hmed and max(o[0] - b[2], b[0] - o[2]) < 3 * hmed: row = True; break
                if ov and 0 < cy - ocy < 1.4 * hmed: above = True
                if ov and 0 < ocy - cy < 1.4 * hmed: below = True
            if row or (above and below): continue
            out.append(dict(scan=i, frag=fid, word=ws[0], bbox=b.tolist()))
    return out
def patches(L):
    w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
    feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)); norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    F = []
    for l in L:
        p = pages[l["scan"]]; W, H = p["w"], p["h"]; s = 1024 / max(W, H); ox, oy = (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
        x0, y0, x1, y1 = l["bbox"]; cx, cy = (x0 + x1) / 2 * s + ox, (y0 + y1) / 2 * s + oy; side = max(4 * (x1 - x0) * s, 100)
        im = Image.open(D / "img/masked" / f"{stem[l['scan']]}.jpg").convert("RGB")
        cr = im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        a = np.asarray(cr, float); g = a.mean(2); vel = g > 70; bgc = np.median(a[vel], 0) if vel.sum() > 50 else np.array([200, 180, 160.])
        a = np.clip(a * (np.array([200, 180, 160.]) / np.maximum(bgc, 1)), 0, 255).astype(np.uint8)
        l["vellum"] = float(vel.mean()); sq = Image.fromarray(a).resize((384, 384), Image.LANCZOS); sq.save(OUTP / f"{l['scan']:03d}_{l['frag']}.png")
        x = torchvision.transforms.functional.to_tensor(sq)
        with torch.no_grad(): F.append(feat(norm(x[None]).cuda())[0].cpu().numpy())
    F = np.array(F); return F / np.linalg.norm(F, axis=1, keepdims=True)
def strsim(words): return 1 - cdist(words, words, scorer=Levenshtein.normalized_distance)
def stat(S, I, mask): return float(np.corrcoef(S[mask], I[mask])[0, 1])
def perm_test(words, I, mask, strata, rng, nperm=2000):
    S = strsim(words); real = stat(S, I, mask); idx = np.arange(len(words)); null = []
    groups = [np.where(strata == g)[0] for g in np.unique(strata)]
    for _ in range(nperm):
        p = idx.copy()
        for g in groups: p[g] = rng.permutation(g)
        null.append(stat(S[np.ix_(p, p)], I, mask))
    null = np.array(null); return real, float((null >= real).mean()), float(null.mean()), float(null.std())
if __name__ == "__main__":
    L = labels(); n = len(L); print(n, "labels on", len({l["scan"] for l in L}), "scans", flush=True)
    F = patches(L); keep = [k for k, l in enumerate(L) if l["vellum"] >= 0.6]; L = [L[k] for k in keep]; F = F[keep]; n = len(L); I = F @ F.T
    print(n, "labels after the vellum filter", flush=True)
    sc = np.array([l["scan"] for l in L]); cl = np.array([clus[s] for s in sc]); lf = np.array([leaf(s) for s in sc]); words = [l["word"] for l in L]
    base = (sc[:, None] != sc[None, :]) & (cl[:, None] == cl[None, :]) & np.triu(np.ones((n, n), bool), 1)
    prim = base & (np.abs(lf[:, None] - lf[None, :]) >= 6)
    blk = np.array([f"{c}:{x // 6}" for c, x in zip(cl, lf)])
    rng = np.random.default_rng(0); out = dict(n_labels=n, n_scans=len(set(sc)), n_pairs_primary=int(prim.sum()), n_pairs_all=int(base.sum()))
    out["real_primary"] = perm_test(words, I, base, blk, rng); out["real_v1_primary"] = perm_test(words, I, prim, cl, rng)
    same = np.array([[a == b for b in words] for a in words]); sp = same & base
    nperm = 2000; ex_real = float(I[sp].mean()) if sp.sum() else float("nan"); exn = []
    for _ in range(nperm):
        p = np.arange(n)
        for g in np.unique(blk): ix = np.where(blk == g)[0]; p[ix] = rng.permutation(ix)
        w2 = [words[j] for j in p]; s2 = np.array([[a == b for b in w2] for a in w2]) & base
        if s2.sum(): exn.append(I[s2].mean())
    out["exact"] = dict(n_pairs=int(sp.sum()), real=ex_real, p=float((np.array(exn) >= ex_real).mean()) if exn else None)
    print("primary r, p, null mean, null sd:", out["real_primary"], "| v1 primary:", out["real_v1_primary"], "| exact:", out["exact"], flush=True)
    # planted power control
    from sklearn.cluster import KMeans
    vocab = sorted(set(words)); power = {}
    for q in (1.0, 0.5, 0.3):
        hits = []
        for rep in range(20):
            r2 = np.random.default_rng(100 + rep); km = KMeans(max(2, n // 3), n_init=3, random_state=rep).fit(F)
            cw = {c: r2.choice(vocab) for c in range(km.n_clusters)}
            def noisy(w):
                return "".join(r2.choice(list("acdehiklnoqrsty")) if r2.random() < 0.2 else ch for ch in w)
            pw = [noisy(cw[c]) if r2.random() < q else r2.choice(vocab) for c in km.labels_]
            hits.append(perm_test(pw, I, base, blk, r2, nperm=500)[1] < 0.01)
        power[str(q)] = float(np.mean(hits)); print("power q", q, power[str(q)], flush=True)
    out["power"] = power; powered = power["0.5"] >= 0.8; p = out["real_primary"][1]
    out["verdict"] = ("no verdict (not powered)" if not powered else "labels track objects" if p < 0.01 else
                      "no association detectable" if p >= 0.05 else "inconclusive (0.01 <= p < 0.05)")
    print("verdict:", out["verdict"]); json.dump(dict(out, labels=L), open(D / "out_labels_objects_v2.json", "w"), indent=1)

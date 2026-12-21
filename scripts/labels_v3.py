"""Pre-registered v3 (NOTES.md): labels vs objects with the improved label set (relaxed own fragments + rotated/faint-text lines); v2 statistic,
null (within (cluster, 6-leaf block)), planted power control and rules unchanged. -> data/out_labels_objects_v3.json"""
import json, re, pathlib, glob, collections
import numpy as np, torch, torchvision
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUTP = D / "labels/patches_v3"; OUTP.mkdir(parents=True, exist_ok=True)
import sys; sys.path.insert(0, str(R / "scripts")); import labels_objects as LO
Image.MAX_IMAGE_PIXELS = None
def labels():
    out = []
    for sc, rows in LO.own.items():
        i = int(sc); B = {fid: np.array(LO.meta[f"{sc}_{fid}"]["bbox"], float) for fid, _ in rows if f"{sc}_{fid}" in LO.meta}
        if not B or i not in LO.stem or i not in LO.clus or LO.leaf(i) is None: continue
        hmed = np.median([b[3] - b[1] for b in B.values()])
        for fid, t in rows:
            ws = [w for w in re.split(r"[.\s,]+", t) if w]
            if fid not in B or not 1 <= len(ws) <= 2 or len("".join(ws)) < 3: continue
            b = B[fid]; cy = (b[1] + b[3]) / 2
            if any(abs((o[1] + o[3]) / 2 - cy) < 0.6 * hmed and max(o[0] - b[2], b[0] - o[2]) < 3 * hmed for g, o in B.items() if g != fid): continue
            out.append(dict(scan=i, src="frag", word=".".join(ws), bbox=b.tolist()))
    for f in glob.glob(str(D / "ocr/rotated/*.json")):
        i = int(pathlib.Path(f).stem)
        if i not in LO.stem or i not in LO.clus or LO.leaf(i) is None: continue
        for r in json.load(open(f)):
            ws = [w for w in re.split(r"[.\s,]+", r["text"]) if w]
            if 1 <= len(ws) <= 2 and len("".join(ws)) >= 3: out.append(dict(scan=i, src="rot", word=".".join(ws), bbox=r["bbox"]))
    return out
def patches(L):
    w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
    feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)); norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    F = []; cache = {}
    for k, l in enumerate(L):
        p = LO.pages[l["scan"]]; W, H = p["w"], p["h"]; s = 1024 / max(W, H); ox, oy = (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
        x0, y0, x1, y1 = l["bbox"]; cx, cy = (x0 + x1) / 2 * s + ox, (y0 + y1) / 2 * s + oy; side = min(max(4 * max(x1 - x0, y1 - y0) * s, 100), 300)
        if l["scan"] not in cache: cache = {l["scan"]: Image.open(D / "img/masked" / f"{LO.stem[l['scan']]}.jpg").convert("RGB")}
        cr = cache[l["scan"]].crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        a = np.asarray(cr, float); vel = a.mean(2) > 70; bgc = np.median(a[vel], 0) if vel.sum() > 50 else np.array([200, 180, 160.])
        a = np.clip(a * (np.array([200, 180, 160.]) / np.maximum(bgc, 1)), 0, 255).astype(np.uint8)
        sq = Image.fromarray(a).resize((384, 384), Image.LANCZOS)
        if k % 10 == 0: sq.save(OUTP / f"{l['scan']:03d}_{k}.png")
        x = torchvision.transforms.functional.to_tensor(sq)
        with torch.no_grad(): F.append(feat(norm(x[None]).cuda())[0].cpu().numpy())
    F = np.array(F); return F / np.linalg.norm(F, axis=1, keepdims=True)
if __name__ == "__main__":
    L = labels(); n = len(L); print(n, "labels on", len({l["scan"] for l in L}), "scans;", collections.Counter(l["src"] for l in L), flush=True)
    secs = collections.Counter(LO.pages[l["scan"]].get("section") for l in L)
    zl = collections.Counter(); [zl.update({p.get("section"): sum(1 for f in p["folios"] for r in p.get("zl", {}).get(f, []) if r[1][0] == "L")}) for p in LO.pages.values()]
    print("by section (ours / ZL labels, external yardstick):", {k: (v, zl[k]) for k, v in secs.items()}, flush=True)
    F = patches(L); I = F @ F.T; words = [l["word"] for l in L]
    sc = np.array([l["scan"] for l in L]); cl = np.array([LO.clus[s] for s in sc]); lf = np.array([LO.leaf(s) for s in sc])
    base = (sc[:, None] != sc[None, :]) & (cl[:, None] == cl[None, :]) & np.triu(np.ones((n, n), bool), 1)
    blk = np.array([f"{c}:{x // 6}" for c, x in zip(cl, lf)]); rng = np.random.default_rng(0)
    out = dict(n_labels=n, n_scans=len(set(sc)), n_pairs=int(base.sum()), by_section={k: [v, zl[k]] for k, v in secs.items()},
               n_repeated_words=sum(1 for w, c in collections.Counter(words).items() if c > 1))
    out["real"] = LO.perm_test(words, I, base, blk, rng, nperm=1000)
    print("real r, p, null mean, sd:", out["real"], "repeated words", out["n_repeated_words"], flush=True)
    from sklearn.cluster import KMeans
    vocab = sorted(set(words)); power = {}
    for q in (1.0, 0.5, 0.3):
        hits = []
        for rep in range(20):
            r2 = np.random.default_rng(100 + rep); km = KMeans(max(2, n // 3), n_init=2, random_state=rep).fit(F)
            cw = {c: r2.choice(vocab) for c in range(km.n_clusters)}
            noisy = lambda w: "".join(r2.choice(list("acdehiklnoqrsty")) if r2.random() < 0.2 else ch for ch in w)
            pw = [noisy(cw[c]) if r2.random() < q else r2.choice(vocab) for c in km.labels_]
            hits.append(LO.perm_test(pw, I, base, blk, r2, nperm=300)[1] < 0.01)
        power[str(q)] = float(np.mean(hits)); print("power q", q, power[str(q)], flush=True)
    out["power"] = power; p = out["real"][1]
    out["verdict"] = ("no verdict (not powered)" if power["0.5"] < 0.8 else "labels track objects" if p < 0.01 else
                      "no association detectable" if p >= 0.05 else "inconclusive (0.01 <= p < 0.05)")
    print("verdict:", out["verdict"]); json.dump(dict(out, labels=L), open(D / "out_labels_objects_v3.json", "w"), indent=1)

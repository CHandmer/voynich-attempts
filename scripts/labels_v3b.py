"""POST-HOC v3b (NOTES.md): v3 gave r=0.046 (null 0.009+-0.006), but its rotated-text patches contained unmasked text (the label's own ink,
gutter text of neighbouring pages) and many were mostly mask fill. Fixes, decided after seeing v3 and before seeing v3b:
- every rotated-text polygon on the scan is painted with the mask fill colour before the patch is cut (as the masked images already do for fragments)
- labels near the scan border (outer 6%) dropped (gutter / neighbour-page text); rotated labels need >= 4 glyphs
- patches with < 35% unmasked pixels dropped
- figure sections only: zodiac, pharmaceutical, biological, astronomical, cosmological
- pairs: different scans AND different leaves AND no shared folio; null permutes within (cluster, 6-leaf block, source, length bin)
- reported overall and per source (frag / rot). -> data/out_labels_objects_v3b.json"""
import json, re, pathlib, collections, sys
import numpy as np, torch, torchvision
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
sys.path.insert(0, str(R / "scripts")); import labels_objects as LO, labels_v3 as V3
FILL = (190, 166, 142); SECS = {"zodiac", "pharmaceutical", "biological", "astronomical", "cosmological"}
rotpolys = {}
for f in (D / "ocr/rotated").glob("*.json"): rotpolys[int(f.stem)] = [r["poly"] for r in json.load(open(f))]
def keep(l):
    p = LO.pages[l["scan"]]; W, H = p["w"], p["h"]; x0, y0, x1, y1 = l["bbox"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if p.get("section") not in SECS: return False
    if not (0.06 * W < cx < 0.94 * W and 0.06 * H < cy < 0.94 * H): return False
    return l["src"] == "frag" or len(l["word"].replace(".", "")) >= 4
def patches(L):
    w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
    feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)); norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    F, frac = [], []; cache = {}; out = D / "labels/patches_v3b"; out.mkdir(parents=True, exist_ok=True)
    for k, l in enumerate(L):
        p = LO.pages[l["scan"]]; W, H = p["w"], p["h"]; s = 1024 / max(W, H); ox, oy = (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
        if l["scan"] not in cache:
            im = Image.open(D / "img/masked" / f"{LO.stem[l['scan']]}.jpg").convert("RGB"); d = ImageDraw.Draw(im)
            for poly in rotpolys.get(l["scan"], []): d.polygon([(x * s + ox, y * s + oy) for x, y in poly], fill=FILL)
            cache = {l["scan"]: im}
        x0, y0, x1, y1 = l["bbox"]; cx, cy = (x0 + x1) / 2 * s + ox, (y0 + y1) / 2 * s + oy; side = min(max(4 * max(x1 - x0, y1 - y0) * s, 100), 300)
        cr = cache[l["scan"]].crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        a = np.asarray(cr, float); unm = (np.abs(a - np.array(FILL)).max(2) > 14) & (a.mean(2) > 40); frac.append(float(unm.mean()))
        sq = Image.fromarray(a.astype(np.uint8)).resize((384, 384), Image.LANCZOS)
        if k % 15 == 0: sq.save(out / f"{l['scan']:03d}_{k}_{l['src']}.png")
        x = torchvision.transforms.functional.to_tensor(sq)
        with torch.no_grad(): F.append(feat(norm(x[None]).cuda())[0].cpu().numpy())
    F = np.array(F); return F / np.linalg.norm(F, axis=1, keepdims=True), np.array(frac)
if __name__ == "__main__":
    L = [l for l in V3.labels() if keep(l)]; print(len(L), "labels after section/border/length filters", collections.Counter(l["src"] for l in L), flush=True)
    F, frac = patches(L); ok = frac >= 0.35; L = [l for l, o in zip(L, ok) if o]; F = F[ok]; n = len(L)
    print(n, "after the unmasked-fraction filter", collections.Counter(l["src"] for l in L), flush=True)
    I = F @ F.T; words = [l["word"] for l in L]; sc = np.array([l["scan"] for l in L]); cl = np.array([LO.clus[s] for s in sc]); lf = np.array([LO.leaf(s) for s in sc])
    fol = [set(LO.pages[s]["folios"]) for s in sc]; src = np.array([l["src"] for l in L]); ln = np.array([min(len(w.replace(".", "")), 8) // 2 for w in words])
    nofol = np.array([[not (fol[i] & fol[j]) for j in range(n)] for i in range(n)])
    base = (sc[:, None] != sc[None, :]) & (lf[:, None] != lf[None, :]) & nofol & (cl[:, None] == cl[None, :]) & np.triu(np.ones((n, n), bool), 1)
    strata = np.array([f"{c}:{x // 6}:{s}:{b}" for c, x, s, b in zip(cl, lf, src, ln)]); rng = np.random.default_rng(0)
    out = dict(n=n, by_src=dict(collections.Counter(src.tolist())), n_pairs=int(base.sum()))
    out["all"] = LO.perm_test(words, I, base, strata, rng, nperm=2000); print("all  r, p, null mean, sd:", out["all"], flush=True)
    for s_ in ("frag", "rot"):
        msk = base & (src[:, None] == s_) & (src[None, :] == s_)
        out[s_] = LO.perm_test(words, I, msk, strata, rng, nperm=2000); print(s_, "r, p, null mean, sd:", out[s_], int(msk.sum()), "pairs", flush=True)
    # top pairs for inspection
    S = LO.strsim(words); prod = np.where(base, S * I, -1); top = np.dstack(np.unravel_index(np.argsort(prod.ravel())[::-1][:30], prod.shape))[0]
    out["top_pairs"] = [dict(a=L[i], b=L[j], s=float(S[i, j]), i=float(I[i, j])) for i, j in top]
    for d in out["top_pairs"][:15]: print(f"  {d['a']['word']:14s} {d['a']['scan']:3d} | {d['b']['word']:14s} {d['b']['scan']:3d}  str {d['s']:.2f} img {d['i']:.2f}")
    json.dump(dict(out, labels=L), open(D / "out_labels_objects_v3b.json", "w"), indent=1)

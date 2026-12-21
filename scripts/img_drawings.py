"""Own image analysis, step 2: cut drawings out of the text-masked scans (data/img/masked, 1024 px).
Vellum = brightness > 70 (excludes the black surround). Foreground = pixels whose colour differs from a heavily blurred local
background by more than T (T chosen to exclude faint show-through), then closed and labelled. Components covering
>= 0.15% of the vellum are kept; each gets a crop (padded to a square on the vellum colour) and an embedding (ConvNeXt-L,
as step 1). -> data/img/drawings/<scan>_<k>.png, data/img/embed_drawings.npz (names, scan, k, bbox, area_frac, feats)"""
import glob, pathlib, sys
import numpy as np, torch, torchvision
from PIL import Image
from scipy import ndimage as ndi
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; T = 38
def text_mask(stem, size):
    """our own kraken line polygons, scaled to the 1024 letterboxed frame used for data/img/masked, dilated"""
    import re
    from PIL import ImageDraw
    xml = D / "ocr/seg_all" / (stem.split("_")[0] + ".xml"); W, H = Image.open(D / "scans" / f"{stem}.jpg").size
    s = 1024 / max(W, H); ox, oy = (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
    m = Image.new("L", size, 0); dr = ImageDraw.Draw(m)
    if xml.exists():
        t = open(xml).read()
        for mm in re.finditer(r"<TextLine.*?</TextLine>", t, re.S):
            pp = re.search(r'<Polygon POINTS="([^"]+)"', mm.group(0))
            if pp:
                v = list(map(float, pp.group(1).split())); dr.polygon([(x * s + ox, y * s + oy) for x, y in zip(v[0::2], v[1::2])], fill=255)
    return ndi.binary_dilation(np.asarray(m) > 0, iterations=8)
def comps(path, seed_t=45, weak_t=28, group=22, min_area=0.004):
    stem = pathlib.Path(path).stem; W, H = Image.open(D / "scans" / f"{stem}.jpg").size
    orig = Image.open(D / "scans" / f"{stem}.jpg").convert("RGB"); s = 1024 / max(W, H); orig = orig.resize((int(W * s), int(H * s)), Image.LANCZOS)
    sq = Image.new("RGB", (1024, 1024), (0, 0, 0)); sq.paste(orig, ((1024 - orig.size[0]) // 2, (1024 - orig.size[1]) // 2))
    im = np.asarray(sq, float); g = im.mean(2); tm = text_mask(stem, (1024, 1024))
    vel = ndi.binary_erosion(g > 70, iterations=12)
    bg = np.stack([ndi.median_filter(im[::4, ::4, c], size=31) for c in range(3)], 2).repeat(4, 0).repeat(4, 1)[:1024, :1024]
    diff = np.abs(im - bg).max(2); dark = bg.mean(2) - g
    seed = ((diff > seed_t) | (dark > 40)) & vel & ~tm
    seed = ndi.binary_opening(seed, iterations=1)
    grp = ndi.binary_dilation(seed, iterations=group) & vel
    weak = (diff > weak_t) & vel & ~tm
    lab, n = ndi.label(grp); va = vel.sum(); out = []
    cols = np.where(vel.any(0))[0]; L, Rr = cols.min(), cols.max(); wv = Rr - L
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        region = (lab[sl] == k) & (weak[sl] | seed[sl]); a = region.sum()
        thin_edge = (sl[1].stop - sl[1].start) < 0.07 * wv and (sl[1].start < L + 0.10 * wv or sl[1].stop > Rr - 0.10 * wv)
        if a >= min_area * va and seed[sl][lab[sl] == k].sum() > 0.0005 * va and not thin_edge: out.append((sl, a / va))
    im2 = np.asarray(Image.open(path).convert("RGB"))     # crops are taken from the text-masked image
    return Image.fromarray(im2), out, tuple(int(x) for x in np.median(im[vel & ~tm], 0))
if __name__ == "__main__":
    od = D / "img/drawings"; od.mkdir(parents=True, exist_ok=True)
    w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
    feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)); norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    rec = []
    def emb(sq):
        x = torchvision.transforms.functional.to_tensor(sq)
        crops = torch.stack([x, torchvision.transforms.functional.resized_crop(x, 16, 16, 352, 352, [384, 384])])
        with torch.no_grad(): return feat(norm(crops).cuda()).mean(0).cpu().numpy()
    def square(im, box, bgc):
        x0, y0, x1, y1 = box; pad = 12; cr = im.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad)); s = max(cr.size)
        a = np.asarray(cr, float); T = np.array([200, 180, 160.]); a = np.clip(a * (T / np.maximum(np.array(bgc, float), 1)), 0, 255).astype(np.uint8)
        cr = Image.fromarray(a); sq = Image.new("RGB", (s, s), (200, 180, 160)); sq.paste(cr, ((s - cr.size[0]) // 2, (s - cr.size[1]) // 2))
        return sq.resize((384, 384), Image.LANCZOS)
    for p in sorted(glob.glob(str(D / "img/masked/*.jpg"))):
        im, cs, bgc = comps(p); st = pathlib.Path(p).stem
        if not cs: continue
        boxes = [(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop) for sl, _ in cs]
        U = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        sq = square(im, U, bgc); sq.save(od / f"{st}_U.png"); rec.append((st, -1, U, sum(a for _, a in cs), emb(sq)))   # k = -1: union of all drawings
        for k, ((sl, af), b) in enumerate(sorted(zip(cs, boxes), key=lambda x: -x[0][1])):
            sq = square(im, b, bgc); sq.save(od / f"{st}_{k}.png"); rec.append((st, k, b, af, emb(sq)))
    np.savez(D / "img/embed_drawings.npz", scan=np.array([r[0] for r in rec]), k=np.array([r[1] for r in rec]), bbox=np.array([r[2] for r in rec]),
             area=np.array([r[3] for r in rec]), feats=np.array([r[4] for r in rec]))
    print(len(rec), "drawings from", len(set(r[0] for r in rec)), "scans")

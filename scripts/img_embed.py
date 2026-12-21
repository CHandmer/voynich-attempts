"""Own image analysis, step 1: mask text (our own kraken line polygons, dilated) on every scan, letterbox to a square on
the vellum colour, and embed with torchvision ConvNeXt-Large (ImageNet weights; features = global-pooled last stage,
averaged over 5 jittered crops). No transliteration or page notes are used.
-> data/img/masked/<scan>.jpg (1024 px), data/img/embed_pages.npz (names, feats, ink_frac)"""
import sys, glob, pathlib, re
import numpy as np, torch, torchvision
from PIL import Image, ImageDraw, ImageFilter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
Image.MAX_IMAGE_PIXELS = None
def polys(xml):
    t = open(xml).read(); out = []
    for m in re.finditer(r"<TextLine.*?</TextLine>", t, re.S):
        p = re.search(r'<Polygon POINTS="([^"]+)"', m.group(0))
        if p:
            v = list(map(float, p.group(1).split())); out.append(list(zip(v[0::2], v[1::2])))
    return out
def masked(path):
    im = Image.open(path).convert("RGB"); W, H = im.size
    stem = pathlib.Path(path).stem; xml = D / "ocr/seg_all" / (stem.split("_")[0] + ".xml")
    a = np.asarray(im.resize((W // 8, H // 8))).reshape(-1, 3); bg = tuple(int(x) for x in np.median(a, 0))
    m = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(m); n = 0
    if xml.exists():
        for p in polys(xml): dr.polygon(p, fill=255); n += 1
        m = m.filter(ImageFilter.MaxFilter(31))
    im.paste(Image.new("RGB", (W, H), bg), mask=m)
    s = 1024 / max(W, H); im = im.resize((int(W * s), int(H * s)), Image.LANCZOS)
    g = np.asarray(im.convert("L"), float); ink = float((g < np.median(g) - 40).mean())
    sq = Image.new("RGB", (1024, 1024), bg); sq.paste(im, ((1024 - im.size[0]) // 2, (1024 - im.size[1]) // 2))
    return sq, ink, n
if __name__ == "__main__":
    out = D / "img/masked"; out.mkdir(parents=True, exist_ok=True)
    w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
    feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1))
    norm = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    names, F, INK, NL = [], [], [], []
    for p in sorted(glob.glob(str(D / "scans/*.jpg"))):
        sq, ink, n = masked(p); sq.save(out / (pathlib.Path(p).stem + ".jpg"), quality=88)
        x = torchvision.transforms.functional.to_tensor(sq)
        crops = [torchvision.transforms.functional.resized_crop(x, t, l, s, s, [448, 448]) for t, l, s in ((0, 0, 1024), (40, 40, 944), (0, 80, 944), (80, 0, 944), (60, 60, 904))]
        with torch.no_grad(): f = feat(norm(torch.stack(crops)).cuda()).mean(0).cpu().numpy()
        names.append(pathlib.Path(p).stem); F.append(f); INK.append(ink); NL.append(n)
    np.savez(D / "img/embed_pages.npz", names=np.array(names), feats=np.array(F), ink=np.array(INK), nlines=np.array(NL))
    print(len(names), "scans embedded")

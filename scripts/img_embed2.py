"""Step 1b: remove the framing confound found in step 3 (clusters split by recto/verso). From the saved text-masked
1024 px images: crop to the bounding box of the vellum (brightness > 70), mirror verso scans (name ends in 'v' before any
suffix) so the gutter is on the same side, letterbox, embed (ConvNeXt-L, 5 jittered crops). -> data/img/embed_pages2.npz"""
import glob, pathlib, re
import numpy as np, torch, torchvision
from PIL import Image, ImageOps
from scipy import ndimage as ndi
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1; m = torchvision.models.convnext_large(weights=w).cuda().eval()
feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)); norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
names, F = [], []
for p in sorted(glob.glob(str(D / "img/masked/*.jpg"))):
    st = pathlib.Path(p).stem; im = Image.open(p).convert("RGB"); a = np.asarray(im, float).mean(2)
    vel = ndi.binary_opening(a > 70, iterations=6); lab, n = ndi.label(vel)
    if n:
        k = np.argmax(ndi.sum(vel, lab, range(1, n + 1))) + 1; ys, xs = np.where(lab == k); im = im.crop((xs.min(), ys.min(), xs.max(), ys.max()))
    folio = st.split("_")[1] if "_" in st else ""
    if re.match(r"\d+v", folio): im = ImageOps.mirror(im)
    s = max(im.size); bg = tuple(int(x) for x in np.median(np.asarray(im).reshape(-1, 3), 0))
    sq = Image.new("RGB", (s, s), bg); sq.paste(im, ((s - im.size[0]) // 2, (s - im.size[1]) // 2)); sq = sq.resize((768, 768), Image.LANCZOS)
    x = torchvision.transforms.functional.to_tensor(sq)
    crops = [torchvision.transforms.functional.resized_crop(x, t, l, s_, s_, [448, 448]) for t, l, s_ in ((0, 0, 768), (30, 30, 708), (0, 60, 708), (60, 0, 708), (45, 45, 678))]
    with torch.no_grad(): F.append(feat(norm(torch.stack(crops)).cuda()).mean(0).cpu().numpy())
    names.append(st)
np.savez(D / "img/embed_pages2.npz", names=np.array(names), feats=np.array(F)); print(len(names))

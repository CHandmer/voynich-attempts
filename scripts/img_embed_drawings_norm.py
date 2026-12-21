"""Step 2b: re-embed the saved drawing crops after colour normalisation (each crop scaled per channel so its border median,
i.e. the vellum, maps to (200,180,160)). Removes the small recto/verso vellum-colour difference (verso 2 levels darker,
paired p = 0.0004). -> data/img/embed_drawings_norm.npz (same order as embed_drawings.npz)"""
import pathlib, numpy as np, torch, torchvision
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
z = np.load(D / "img/embed_drawings.npz"); w = torchvision.models.ConvNeXt_Large_Weights.IMAGENET1K_V1
m = torchvision.models.convnext_large(weights=w).cuda().eval(); feat = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1))
norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]); F = []; T = np.array([200, 180, 160.])
for s, k in zip(z["scan"], z["k"]):
    a = np.asarray(Image.open(D / f"img/drawings/{s}_{k}.png").convert("RGB"), float)
    b = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    a = np.clip(a * (T / np.maximum(np.median(b, 0), 1)), 0, 255) / 255.
    x = torch.tensor(a, dtype=torch.float32).permute(2, 0, 1)
    crops = torch.stack([x, torchvision.transforms.functional.resized_crop(x, 16, 16, 352, 352, [384, 384])])
    with torch.no_grad(): F.append(feat(norm(crops).cuda()).mean(0).cpu().numpy())
np.savez(D / "img/embed_drawings_norm.npz", feats=np.array(F)); print(len(F))

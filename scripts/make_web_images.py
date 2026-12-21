"""Web derivatives of the Beinecke scans for the dashboard viewer: 2000px long edge (q85) + 220px thumbs."""
import json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
D = pathlib.Path(__file__).resolve().parents[1] / "data"
OUT = D / "web"; (OUT / "pages").mkdir(parents=True, exist_ok=True); (OUT / "thumbs").mkdir(exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
def one(rec):
    src = D / "scans" / rec["file"]; i = rec["i"]
    p, t = OUT / "pages" / f"{i:03d}.jpg", OUT / "thumbs" / f"{i:03d}.jpg"
    im = Image.open(src).convert("RGB"); w, h = im.size
    if not p.exists():
        a = im.copy(); a.thumbnail((2000, 2000), Image.LANCZOS); a.save(p, quality=85, optimize=True, progressive=True)
    if not t.exists():
        b = im.copy(); b.thumbnail((220, 220), Image.LANCZOS); b.save(t, quality=80)
    return dict(i=i, label=rec["label"], file=rec["file"], w=w, h=h)
if __name__ == "__main__":
    idx = json.load(open(D / "scans/index.json"))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(one, idx))
    json.dump(res, open(OUT / "pages_meta.json", "w"))
    print(len(res), "pages")

"""Registered 2026-12-04 (NOTES), grounding step 1: candidate pairs (DINO top-3 far neighbours among herbal pages) + equal random decoys,
rendered side by side from the text-masked scans under random IDs. Key -> data/grounding/key.json (never shown to the rater)."""
import sys, json, pathlib, random, numpy as np
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from genre_wordorder import OWN
OUTD = pathlib.Path(sys.argv[1])
P = json.load(open(R / "site/data/pages.json")); herb = {p["i"]: p for p in P if p.get("section") == "herbal" and f"{p['i']:03d}" in OWN and sum(len(l) for l in OWN[f"{p['i']:03d}"]) >= 50}
z = np.load(R / "data/img/embed_plants_dino.npz"); names = list(z["names"]); F = z["feats"]; F = F / np.linalg.norm(F, axis=1, keepdims=True)
idx = {}
for k, nm in enumerate(names):
    i = int(nm[:3])
    if i in herb and i not in idx: idx[i] = k
pages = sorted(idx); S = F[[idx[i] for i in pages]] @ F[[idx[i] for i in pages]].T
cand = set()
for a, i in enumerate(pages):
    order = [b for b in np.argsort(-S[a]) if b != a and abs(pages[b] - i) >= 10][:3]
    for b in order: cand.add(tuple(sorted((i, pages[b]))))
rng = random.Random(4); dec = set()
while len(dec) < len(cand):
    a, b = sorted(rng.sample(pages, 2))
    if b - a >= 10 and (a, b) not in cand: dec.add((a, b))
items = [(a, b, "cand") for a, b in cand] + [(a, b, "decoy") for a, b in dec]; rng.shuffle(items)
img = {int(p.name[:3]): p for p in (R / "data/img/masked").glob("*.jpg")}
key = []
for n, (a, b, kind) in enumerate(items):
    if rng.random() < 0.5: a, b = b, a
    ims = [Image.open(img[x]).convert("RGB").resize((640, 640)) for x in (a, b)]
    sheet = Image.new("RGB", (1300, 640), (255, 255, 255)); sheet.paste(ims[0], (0, 0)); sheet.paste(ims[1], (660, 0))
    sheet.save(OUTD / f"p{n:03d}.jpg", quality=85); key.append(dict(id=f"p{n:03d}", a=a, b=b, kind=kind, label_a=herb[a]["label"], label_b=herb[b]["label"]))
json.dump(key, open(R / "data/grounding/key.json", "w"), indent=0)
print("pages", len(pages), "candidates", len(cand), "decoys", len(dec), "sheets", len(key))

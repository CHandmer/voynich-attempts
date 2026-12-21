"""Shared setup of text_plant.py (pages, own-OCR words, DINOv2 similarity, far pairs, null strata), importable without running the test."""
import sys, json, re, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from genre_wordorder import OWN
from minimal_order_types import page_types
from rapidfuzz.distance import Levenshtein
z = np.load(D / "img/embed_plants_dino.npz"); names = list(z["names"]); XI = z["feats"]
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
T, _ = page_types(OWN)
def leaf(i): m = re.match(r"(\d+)", pages[i]["label"]); return int(m[1]) if m else None
import os
SECTION = os.environ.get("TP_SECTION")
keep = [k for k, n in enumerate(names) if (SECTION is None or pages[int(n[:3])].get("section") == SECTION) and n[:3] in OWN and sum(len(l) for l in OWN[n[:3]]) >= 50 and leaf(int(n[:3])) is not None]
names = [names[k] for k in keep]; XI = XI[keep]; n = len(names); sc = [nm[:3] for nm in names]
words = [[w for l in OWN[s] for w in l if len(w) >= 2] for s in sc]
typ = np.array([T[s] for s in sc]); lf = np.array([leaf(int(s)) for s in sc]); side = np.array([pages[int(s)]["label"].strip()[-1:] for s in sc])
def tfidf(W):
    V = sorted({w for ws in W for w in ws}); ix = {w: i for i, w in enumerate(V)}; M = np.zeros((len(W), len(V)))
    for r, ws in enumerate(W):
        for w, c in Counter(ws).items(): M[r, ix[w]] = 1 + np.log(c)
    df = (M > 0).sum(0); M *= np.log(len(W) / df)[None]; M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12; return M @ M.T
SI = XI @ XI.T
far = (np.abs(lf[:, None] - lf[None, :]) >= 6) & (typ[:, None] == typ[None, :]) & np.triu(np.ones((n, n), bool), 1)
near = (np.abs(lf[:, None] - lf[None, :]).astype(int) >= 1) & (np.abs(lf[:, None] - lf[None, :]) <= 5) & (typ[:, None] == typ[None, :]) & np.triu(np.ones((n, n), bool), 1)
strata = [np.where((typ == t) & (side == s))[0] for t in set(typ) for s in set(side)]

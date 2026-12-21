"""Public write-up (draft, 2026-12-20): chart data from langbank v1.1 + tuned imitations + entropy scoreboard.
-> site/public/voynich/data/charts.json (no text content, only derived statistics and public text names)."""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path.insert(0, str(R / "scripts/langbank")); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from features import feats
from tok import words as lb_words
WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"]; CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"]
N = 34863
cat = {e["id"]: e for e in map(json.loads, open(LB / "catalog.jsonl"))}
F = [f for f in map(json.loads, open(LB / "features.jsonl")) if f.get("N") == N and "error" not in f]
nat = [f for f in F if f["id"] in cat and not cat[f["id"]]["constructed"] and cat[f["id"]]["iso3"] and cat[f["id"]]["tier"] == "full" and f["C"]]
vms = {f["id"]: f for f in F if f["id"].startswith("VMS:")}
X = np.array([[f["W"][k] for k in WK] + [f["C"][k] for k in CK] for f in nat], float)
med = np.nanmedian(X, 0); mad = np.nanmedian(np.abs(X - med), 0) * 1.4826; mad[mad == 0] = 1; Z = (X - med) / mad
D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); nn = D.min(1)
def vec(f): return (np.array([f["W"][k] for k in WK] + [f["C"][k] for k in CK], float) - med) / mad
def dnn(f): return float(np.sqrt(((Z - vec(f)) ** 2).sum(1)).min())
imit = {}
for name, fn in [("Naibbe cipher (Greshko 2025)", "T3naibbe_pliny.txt"), ("LLM improvising 'Voynichese'", "T4llm_vms.txt"),
                 ("Self-citation generator (our reimplementation)", "T1selfcite_vms.txt"), ("Table-and-grille (Rugg-style)", "T2grille_vms.txt")]:
    ws = lb_words((LB / "synthetic/pseudo/tuned" / fn).read_text()); W, C = feats(ws[:N]); f = dict(W=W, C=C)
    zv = vec(f); zz = (np.array([vms["VMS:zl"]["W"][k] for k in WK] + [vms["VMS:zl"]["C"][k] for k in CK]) - med) / mad
    imit[name] = dict(h1=C["h1"], h2=C["h2"], redup=W["redup"], R2=W["R2"], hapax=W["hapax"], wlen=C["wlen"], d_nat=dnn(f), d_vms=float(np.sqrt(((zv - zz) ** 2).sum())))
fam = lambda e: e.get("family") or "?"
pts = [dict(n=cat[f["id"]]["name"], fam=fam(cat[f["id"]]), per=cat[f["id"]]["period"], g=cat[f["id"]]["genre"], src=cat[f["id"]]["source"],
            h1=round(f["C"]["h1"], 3), h2=round(f["C"]["h2"], 3), redup=round(f["W"]["redup"], 5), R2=round(f["W"]["R2"], 3), hapax=round(f["W"]["hapax"], 3),
            wlen=round(f["C"]["wlen"], 2), nn=round(float(nn[i]), 2)) for i, f in enumerate(nat)]
V = {k: dict(h1=v["C"]["h1"], h2=v["C"]["h2"], redup=v["W"]["redup"], R2=v["W"]["R2"], hapax=v["W"]["hapax"], wlen=v["C"]["wlen"], nn=dnn(v)) for k, v in vms.items() if v["C"]}
zl = vec(vms["VMS:zl"]); zprof = {k: round(float(a), 2) for k, a in zip(WK + CK, zl)}
es = json.load(open(R / "site/data/entropy_score.json"))
hist = [dict(date=h["date"], gap=round(h["gap_strong_bpw"], 3), gap_ref=round(h["gap_bpw"], 3), named=round(h["named_bpw"], 3), floor=round(h["floor_strong_bpw"], 3)) for h in es["history"]]   # gap to the strongest black box (big4 ensemble)
out = dict(note="Derived statistics only. Fingerprint = 14 statistics, robust z (median/MAD over natural texts), Euclidean distance; 34,863-word samples.",
           n_texts=len(pts), n_lang=len({cat[f['id']]['iso3'] for f in nat}), points=pts, vms=V, imitations=imit, vms_z=zprof,
           p95=float(np.percentile(nn, 95)), entropy=hist, entropy_groups=es.get("groups"))
json.dump(out, open(R / "site/public/voynich/data/charts.json", "w"), ensure_ascii=False)
print(len(pts), out["n_lang"], "p95", round(out["p95"], 2), {k: round(v["nn"], 2) for k, v in V.items()}, {k: (round(v["d_nat"], 2), round(v["d_vms"], 2)) for k, v in imit.items()})

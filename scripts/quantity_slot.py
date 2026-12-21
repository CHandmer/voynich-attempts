"""Registered 2026-12-05 (NOTES): quantity-slot detector. -> reports/quantity_slot.json (v2; v1 VOID kept in quantity_slot_v1.json)"""
import sys, re, json, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
N = 10000; NS = 200
UNITS = {"pondo", "uncias", "unciam", "scripulos", "libras", "sextarios", "cyathos", "pound", "unce", "ounce", "peny", "half"}
def ctrl(name):
    t = open(R / f"data/corpora/genre/{name}.txt", encoding="utf-8", errors="replace").read()
    units, n = [], 0
    for s in re.split(r"[.;:!?\n]+", t):
        ws = re.findall(r"[^\W\d_]+|[ivxlcIVXLC]+", s.lower())
        ws = [w for w in re.findall(r"\w+", s.lower()) if not w.isdigit()]
        if ws: units.append(ws); n += len(ws)
        if n >= N: break
    return units
def vms(pred):
    units, n = [], 0
    for l in W.parse(R / "data/raw/ZL3b-n.txt"):
        if l.ltype.startswith("L") or not pred(l.props): continue
        ws = [w for w in l.words if "?" not in w and "*" not in w]
        if ws: units.append(ws); n += len(ws)
        if n >= N: break
    return units
def K(units):  # v2: slot-bound left types grouped by their top right type
    uni = Counter(w for u in units for w in u); rn = defaultdict(Counter)
    for u in units:
        for a, b in zip(u, u[1:]): rn[a][b] += 1
    k = defaultdict(int)
    for a, c in rn.items():
        if uni[a] < 5: continue
        top = c.most_common(2); tot = sum(c.values()); b = top[0][0]
        if sum(x for _, x in top) / tot >= 0.5 and uni[b] >= 5 and b != a: k[b] += 1
    return k
def run(name, units, seed=0):
    k = K(units); rng = random.Random(seed); nulls = []; nk = defaultdict(list)
    for _ in range(NS):
        s = [rng.sample(u, len(u)) for u in units]; ks = K(s); nulls.append(max(ks.values(), default=0))
        for w in k: nk[w].append(ks.get(w, 0))
    ks_ = max(k.values(), default=0); nm, sd = np.mean(nulls), np.std(nulls) or 1.0
    exc = sorted(((k[w] - np.mean(nk[w]), w) for w in k), reverse=True)[:5]
    big = Counter((a, b) for u in units for a, b in zip(u, u[1:]))
    top = [dict(u=w, K=k[w], excess=round(e, 2), left=[a for (a, b), c in big.most_common() if b == w][:8]) for e, w in exc]
    r = dict(n=sum(map(len, units)), Kstar=ks_, null_mean=float(nm), z=float((ks_ - nm) / sd), p=(1 + sum(x >= ks_ for x in nulls)) / (NS + 1), top=top)
    print(f"{name:14s} n={r['n']} K*={ks_} null {nm:.1f} z={r['z']:.1f} p={r['p']:.3f} top:", [(t['u'], t['K'], t['excess']) for t in top[:3]]); return r
out = {}
for c in ["lat_apicius", "enm_henslow"]: out[c] = run(c, ctrl(c))
gate = {c: out[c]["p"] < 0.01 and any(t["u"] in UNITS for t in out[c]["top"][:3]) for c in ["lat_apicius", "enm_henslow"]}
out["gate"] = gate; print("GATE", gate)
for c in ["enm_cury", "frm_menagier", "lat_celsus5", "ita_cucina"]: out[c] = run(c, ctrl(c))
if all(gate.values()):
    out["vms_stars"] = run("VMS stars", vms(lambda p: p.get("I") == "S" and p.get("L") == "B"))
    out["vms_herbalA"] = run("VMS herbal A", vms(lambda p: p.get("I") == "H" and p.get("L") == "A"))
    out["vms_bioB"] = run("VMS bio B", vms(lambda p: p.get("I") == "B"))
    zmin = min(out[c]["z"] for c in gate); s = out["vms_stars"]
    out["verdict"] = "quantity-like slot found" if s["p"] < 0.01 and s["z"] >= zmin / 2 else "no quantity-like slot detected at this power"
else: out["verdict"] = "VOID (validity gate failed)"
print("VERDICT", out["verdict"]); json.dump(out, open(R / "reports/quantity_slot.json", "w"), indent=1)

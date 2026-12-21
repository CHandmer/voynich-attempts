"""Pre-registered 2026-12-16 (NOTES): sheet re-sequencing within scribe strata, with a power gate and a split-half replication gate."""
import re, sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import kendalltau, binom
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
hdr = {}
for line in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"<(f\w+)>\s+<!(.*)>", line)
    if m: hdr[m.group(1)] = dict(kv.split("=") for kv in m.group(2).replace("$", "").split() if "=" in kv)
lines = defaultdict(list)   # sheet -> list of word lists (in binding order)
for l in parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    d = hdr.get(l.page); ws = [w for w in l.words if "?" not in w and "*" not in w]
    if d and ws: lines[(d["Q"], d["B"], d["H"], d["I"], d.get("L", "?"))].append(ws)
sheet = defaultdict(list); meta = {}
for (q, b, h, i, lg), ls in lines.items():
    sheet[(q, b)] += [(h, i, lg, ws) for ws in ls]
def major(v): return Counter(v).most_common(1)[0][0]
for k, v in sheet.items(): meta[k] = dict(H=major([x[0] for x in v]), I=major([x[1] for x in v]), L=major([x[2] for x in v]), words=sum(len(x[3]) for x in v))
strata = {"hand1_herbal": [k for k, m in meta.items() if m["H"] == "1" and m["I"] == "H" and m["words"] >= 150],
          "hand2": [k for k, m in meta.items() if m["H"] == "2" and m["words"] >= 150],
          "hand3": [k for k, m in meta.items() if m["H"] == "3" and m["words"] >= 150]}
def prof(lls, kind):
    if kind == "word": return Counter(w for ws in lls for w in ws)
    return Counter(bg for ws in lls for w in ws for bg in zip("_" + w, w + "_"))
def hel(a, b):
    na, nb = sum(a.values()), sum(b.values()); return sum(math.sqrt(a[k] / na * b[k] / nb) for k in set(a) & set(b))
def simm(ps): n = len(ps); return np.array([[hel(ps[i], ps[j]) for j in range(n)] for i in range(n)])
def seriate(S):
    W = S.copy(); np.fill_diagonal(W, 0); L = np.diag(W.sum(1)) - W; v = np.linalg.eigh(L)[1][:, 1]; return np.argsort(np.argsort(v)), v
res = {}
for name, ks in strata.items():
    ks = sorted(ks, key=lambda k: (k[0], int(k[1]))); N = len(ks); out = dict(n=N, sheets=[f"{q}{b}" for q, b in ks])
    for kind in ("bigram", "word"):
        odd = [prof([x[3] for x in sheet[k]][0::2], kind) for k in ks]; even = [prof([x[3] for x in sheet[k]][1::2], kind) for k in ks]
        C = np.array([[hel(odd[i], even[j]) for j in range(N)] for i in range(N)]); top1 = int((C.argmax(1) == np.arange(N)).sum())
        g1 = dict(top1=top1, rate=top1 / N, chance=1 / N, p=float(binom.sf(top1 - 1, N, 1 / N)), passes=bool(top1 / N >= 3 / N and binom.sf(top1 - 1, N, 1 / N) < 0.01))
        ro, _ = seriate(simm(odd)); re_, _ = seriate(simm(even)); tau = abs(kendalltau(ro, re_)[0])
        Se = simm(even); rng = np.random.default_rng(0); null = []
        for _ in range(1000):
            pm = rng.permutation(N); r2, _ = seriate(Se[np.ix_(pm, pm)]); r2u = np.empty(N, int); r2u[pm] = r2   # even order with labels shuffled
            null.append(abs(kendalltau(ro, r2)[0]))
        g2 = dict(tau=float(tau), null95=float(np.percentile(null, 95)), passes=bool(tau > np.percentile(null, 95)))
        out[kind] = dict(gate1=g1, gate2=g2)
        if kind == "bigram" and g1["passes"] and g2["passes"]:
            full = [prof([x[3] for x in sheet[k]], kind) for k in ks]; rk, v = seriate(simm(full))
            aside = np.mean([v[i] for i, k in enumerate(ks) if meta[k]["L"] == "A"]) if any(meta[k]["L"] == "A" for k in ks) else None
            if aside is not None and aside > np.median(v): rk = N - 1 - rk
            boots = []
            for bi in range(200):
                rb = random.Random(bi); fb = []
                for k in ks:
                    ls = [x[3] for x in sheet[k]]; fb.append(prof([rb.choice(ls) for _ in ls], kind))
                b, _ = seriate(simm(fb)); b = b if np.corrcoef(b, rk)[0, 1] >= 0 else N - 1 - b; boots.append(b)
            boots = np.array(boots)
            order = sorted(range(N), key=lambda i: rk[i])
            out["order"] = [dict(sheet=f"{ks[i][0]}{ks[i][1]}", pos=int(rk[i]) + 1, ci=[int(np.percentile(boots[:, i], 5)) + 1, int(np.percentile(boots[:, i], 95)) + 1],
                                 L=meta[ks[i]]["L"], words=meta[ks[i]]["words"]) for i in order]
            qi = {q: n for n, q in enumerate("ABCDEFGHIJKLMNOPQRST")}
            out["binding_rho"] = float(np.corrcoef(np.argsort(np.argsort([qi[k[0]] * 10 + int(k[1]) for k in ks])), rk)[0, 1])
    res[name] = out; print(name, json.dumps({k: v for k, v in out.items() if k not in ("order", "sheets")}), flush=True)
    if "order" in out: print("  ORDER:", " ".join(f"{o['sheet']}({o['ci'][0]}-{o['ci'][1]})" for o in out["order"]), "| binding rho", round(out["binding_rho"], 2))
json.dump(res, open(R / "reports/sheet_order.json", "w"), indent=1, default=str)

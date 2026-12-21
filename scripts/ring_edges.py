"""Pre-registered 2026-12-16 (NOTES): ring texts' edges vs line edges. ZL external."""
import sys, json, random, pathlib
from collections import Counter, defaultdict
from scipy.stats import fisher_exact
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
from vms.streams import _sp
UN = ("cth", "ckh", "cph", "cfh", "ch", "sh")
def on(w): return next((u for u in UN if w.startswith(u)), w[:1])
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
L = [l for l in parse(R / "data/raw/ZL3b-n.txt") if l.words]
P = [l for l in L if l.ltype.startswith("P") and _sp(l.page, split0) == "train"]; C = [l for l in L if l.ltype.startswith("C")]
end = lambda w: w[-1] in "mg"
res = {}
def rates(lines):
    fin = [l.words[-1] for l in lines]; inn = [w for l in lines for w in l.words[:-1]]
    return fin, inn
for name, lines in (("para", P), ("ring", C)):
    fin, inn = rates(lines); a, b = sum(map(end, fin)), sum(map(end, inn))
    res[f"R1_{name}"] = dict(final_rate=a / len(fin), internal_rate=b / len(inn), n_final=len(fin), ratio=(a / len(fin)) / (b / len(inn)) if b else None,
                             p=fisher_exact([[a, len(fin) - a], [b, len(inn) - b]], alternative="greater")[1])
first = Counter(on(l.words[0]) for l in P if not l.para_start); rest = Counter(on(w) for l in P for w in l.words[1:])
nf, nr = sum(first.values()), sum(rest.values())
start_typ = sorted(o for o in first if first[o] >= 10 and first[o] / nf >= 2 * rest.get(o, 0.5) / nr)
res["start_typical_onsets"] = {o: round((first[o] / nf) / (rest.get(o, 0.5) / nr), 2) for o in start_typ}
for name, lines in (("para", [l for l in P if not l.para_start]), ("ring", C)):
    f = [on(l.words[0]) in start_typ for l in lines]; i = [on(w) in start_typ for l in lines for w in l.words[1:]]
    a, b = sum(f), sum(i)
    res[f"R2_{name}"] = dict(first_rate=a / len(f), internal_rate=b / len(i), n_first=len(f), ratio=(a / len(f)) / (b / len(i)) if b else None,
                             p=fisher_exact([[a, len(f) - a], [b, len(i) - b]], alternative="greater")[1])
for k, nm in (("R1_ring", "R1"), ("R2_ring", "R2")):
    r = res[k]; res[f"{nm}_edge_like"] = bool(r["ratio"] and r["ratio"] >= (3 if nm == "R1" else 2) and r["p"] < 0.01)
pg = defaultdict(list)
for l in C: pg[l.page].append(on(l.words[0]))
pairs = {p: list(zip(v, v[1:])) for p, v in pg.items() if len(v) > 1}
obs = sum(a == b for v in pairs.values() for a, b in v); rng = random.Random(0); null = []
for _ in range(2000):
    m = 0
    for v in pg.values():
        if len(v) < 2: continue
        s = v[:]; rng.shuffle(s); m += sum(a == b for a, b in zip(s, s[1:]))
    null.append(m)
mu = sum(null) / len(null)
res["R3"] = dict(n_pairs=sum(len(v) for v in pairs.values()), matches=obs, null_mean=mu, ratio=obs / mu if mu else None,
                 p_low=(sum(x <= obs for x in null) + 1) / 2001, underpowered=mu < 15)
res["ring_first_onsets"] = Counter(pg_ for v in pg.values() for pg_ in v).most_common(10)
res["ring_final_words"] = Counter(l.words[-1] for l in C).most_common(10)
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/ring_edges.json", "w"), indent=1)

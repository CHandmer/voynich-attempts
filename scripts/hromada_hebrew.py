"""Hromada (2021) HEBREW key on held-out labels (registered NOTES 2026-12-02 before running). Deviation, declared: his jewish_women crib is gone;
rebuilt from the Wayback copy (2019) of its stated source, finejudaica.com/pages/hebrew_names.htm (female page): 218 unique Hebrew-script
names (he reports 283). Final letters normalised to regular forms in the crib (the key outputs only regular forms). Key (audit A3, his p.15,
transcribed and checked against his 14 examples): reverse each EVA token, then map a c d e f g h i k l m n o p q r s t y.
Step 1 validation: hits on calendar.uniq must include his published examples. Step 2: held-out labels (as hromada_test) vs 10,000
permuted keys and 10,000 i.i.d. keys (crib letter frequencies); transfers if > p99 of both. Step 3: frequency-matched controls
(as hromada_control2: VMS paragraph, Timm, Gemini); 'names/label class' survives only if labels > p97.5 of every control."""
import sys, json, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import hromada_test as H
FIN = str.maketrans("ךםןףץ", "כמנפצ")
crib = {l.strip().translate(FIN) for l in open("data/hromada_hebrew_src/female_hebrew.txt", encoding="utf-8") if l.strip()}
KEY = dict(zip(H.EVA, "יהדינענרנלבבהצמדתלג"))
EX = {"okam": "בינה", "otaly": "גלילה", "okaly": "גלינה", "oky": "גנה", "ched": "דינה", "otald": "דלילה", "orara": "ידידה", "salal": "לילית", "opalg": "עליצה", "otainy": "גברילה"}
tr = lambda w, m: "".join(m.get(c, c) for c in w[::-1])
def fit(tokens, m): hit = {t for t in tokens if tr(t, m) in crib}; return sum(map(len, hit)), len(hit)
if __name__ == "__main__":
    res = dict(crib=len(crib), examples_ok={k: tr(k, KEY) == v for k, v in EX.items()})
    fc, hc = fit(H.cal, KEY); fh, hh = fit(H.held, KEY); res.update(calendar_fitness=fc, calendar_hits=hc, heldout_fitness=fh, heldout_hits=hh, heldout_share=hh / len(H.held))
    vals = [KEY[c] for c in H.EVA]; rng = random.Random(0); nr = np.random.default_rng(0)
    lf = Counter(c for w in sorted(crib) for c in w); letters = sorted(lf); p = np.array([lf[c] for c in letters], float); p /= p.sum()
    perm = [fit(H.held, dict(zip(H.EVA, rng.sample(vals, len(vals)))))[0] for _ in range(10000)]
    iid = [fit(H.held, dict(zip(H.EVA, nr.choice(letters, len(vals), p=p))))[0] for _ in range(10000)]
    res.update(perm_p99=float(np.percentile(perm, 99)), p_perm=float(np.mean([x >= fh for x in perm])), iid_p99=float(np.percentile(iid, 99)), p_iid=float(np.mean([x >= fh for x in iid])))
    res["transfers"] = bool(fh > res["perm_p99"] and fh > res["iid_p99"])
    import hromada_control2 as C2   # reuse its counters/cells (importing runs its Slavic loop; output ignored)
    hit = lambda w: tr(w, KEY) in crib; lab = float(np.mean([hit(w) for w in H.held])); ctl = {}
    for cname, cnt in (("VMS paragraph words", C2.pc), ("Timm port words", C2.tc), ("Gemini generator words", C2.gc)):
        cell = defaultdict(list)
        for w, n in cnt.items(): cell[(len(w), C2.band(n))].append(w)
        rr = random.Random(2); sh = []
        for _ in range(1000):
            s = []
            for (L, b), n in C2.lab_cells.items():
                alts = [k for k in cell if k[0] == L] or [min(cell, key=lambda k: abs(k[0] - L))]
                src = cell.get((L, b)) or cell[min(alts, key=lambda k: abs(k[1] - b))]; s += [rr.choice(src) for _ in range(n)]
            sh.append(np.mean([hit(w) for w in s]))
        ctl[cname] = dict(mean=float(np.mean(sh)), p975=float(np.percentile(sh, 97.5)), p=float(np.mean([x >= lab for x in sh])))
    res["controls"] = ctl; res["label_specific"] = bool(all(lab > v["p975"] for v in ctl.values()))
    print(json.dumps(res, ensure_ascii=False, indent=1)); json.dump(res, open(R / "data/out_hromada_hebrew.json", "w"), ensure_ascii=False, indent=1)

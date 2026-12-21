"""Section split of the Hromada held-out label hits (registered NOTES 2026-12-02 before running). 'Labels are feminine names' predicts hits
concentrate on labels beside female figures (balneological section B) and are rare on pharmaceutical labels (section P: jars, plant parts).
Rule: names reading favoured only if the B hit share exceeds the P hit share with a one-sided Fisher p < 0.05 for BOTH keys; if P >= B,
the transfer is label word-shape, not names. Other sections (S stars, C cosmological, A astronomical-other, H herbal) reported."""
import sys, json, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.ivtff import parse
from scipy.stats import fisher_exact
EVA = "acdefghiklmnopqrsty"; import hromada_test as H
sec = {}; types = collections.defaultdict(set)
for l in parse(R / "data/raw/IT2a-n.txt"): sec.setdefault(l.page, l.props.get("I", "?"))
for l in parse(R / "data/raw/IT2a-n.txt"):
    if l.ltype.startswith("L") and not H.zodiac(l.page):
        for w in l.words:
            if w in set(H.held): types[sec[l.page]].add(w)
res = {}
for name, key in H.KEYS.items():
    m = dict(zip(EVA, key)); hit = lambda w: "".join(m.get(c, c) for c in w[::-1]) in H.crib
    r = {s: dict(types=len(ws), hits=sum(map(hit, ws)), share=sum(map(hit, ws)) / max(1, len(ws))) for s, ws in sorted(types.items())}
    if "B" in r and "P" in r:
        b, p = r["B"], r["P"]; r["fisher_B_gt_P_p"] = float(fisher_exact([[b["hits"], b["types"] - b["hits"]], [p["hits"], p["types"] - p["hits"]]], alternative="greater")[1])
    res[name] = r; print(name, json.dumps(r), flush=True)
res["names_favoured"] = bool(all(res[k].get("fisher_B_gt_P_p", 1) < 0.05 for k in H.KEYS))
print("names favoured:", res["names_favoured"]); json.dump(res, open(R / "data/out_hromada_sections.json", "w"), indent=1)

"""Descriptive survey (Casey 2026-12-04: "The A/B spelling types. How much is of each, in which hands, and where do they mix? How consistent
is the variation?"). ZL3b. Leave-one-page-out naive Bayes A-vs-B score per page and per line (words; glyph trigrams as a check),
within-page line dispersion vs a word-permutation null, unlabelled pages scored. -> reports/ab_survey.json"""
import sys, json, math, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
P = {}; order = []
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    ws = [w for w in l.words if "?" not in w and "*" not in w]
    if not ws: continue
    if l.page not in P: P[l.page] = dict(L=l.props.get("L"), H=l.props.get("H"), I=l.props.get("I"), Q=l.props.get("Q"), lines=[]); order.append(l.page)
    P[l.page]["lines"].append(dict(t=l.ltype, w=ws))
def feats_word(ws): return ws
def feats_tri(ws): return [w2[i:i + 3] for w in ws for w2 in ["<" + w + ">"] for i in range(len(w2) - 2)]
def model(pages, F, alpha=0.5):
    c = {"A": Counter(), "B": Counter()}
    for p in pages:
        for ln in P[p]["lines"]: c[P[p]["L"]].update(F(ln["w"]))
    V = set(c["A"]) | set(c["B"]); nA, nB = sum(c["A"].values()), sum(c["B"].values())
    def lo(x): return math.log((c["B"][x] + alpha) / (nB + alpha * (len(V) + 1))) - math.log((c["A"][x] + alpha) / (nA + alpha * (len(V) + 1)))
    return lo
lab = [p for p in order if P[p]["L"] in ("A", "B")]
out = dict(pages={}, lines={})
for name, F in (("word", feats_word), ("tri", feats_tri)):
    full = model(lab, F)
    for p in order:
        lo = model([q for q in lab if q != p], F) if p in lab else full
        ls = [[lo(x) for x in F(ln["w"])] for ln in P[p]["lines"]]
        allx = [v for s in ls for v in s]
        out["pages"].setdefault(p, dict(L=P[p]["L"], H=P[p]["H"], I=P[p]["I"], Q=P[p]["Q"], n=sum(len(ln["w"]) for ln in P[p]["lines"])))
        out["pages"][p][name] = float(np.mean(allx))
        if name == "word": out["lines"][p] = [float(np.mean(s)) if s else None for s in ls]; out["pages"][p]["_lo"] = lo
# line dispersion vs within-page word permutation (word model, LOO)
rng = random.Random(0); disp = {}
for p in order:
    lo = out["pages"][p].pop("_lo"); lines = P[p]["lines"]
    if len(lines) < 4: continue
    sizes = [len(ln["w"]) for ln in lines]; words = [w for ln in lines for w in ln["w"]]; vals = [lo(w) for w in words]
    def sd(v):
        i = 0; m = []
        for s in sizes: m.append(np.mean(v[i:i + s])); i += s
        return float(np.std(m))
    obs = sd(vals); nul = []
    for _ in range(200): rng.shuffle(vals); nul.append(sd(vals))
    disp[p] = dict(obs=obs, null=float(np.mean(nul)), z=(obs - np.mean(nul)) / (np.std(nul) + 1e-9), p=float((1 + sum(x >= obs for x in nul)) / 201))
for p in out["pages"]: out["pages"][p].pop("_lo", None)
out["line_dispersion"] = disp
json.dump(out, open(R / "reports/ab_survey.json", "w"), indent=0)
# summary
pg = out["pages"]
for name in ("word", "tri"):
    acc = np.mean([(pg[p][name] > 0) == (pg[p]["L"] == "B") for p in lab]); print(name, "LOO page accuracy", round(acc, 3))
print("misclassified (word):", [(p, pg[p]["L"], pg[p]["H"], round(pg[p]["word"], 2)) for p in lab if (pg[p]["word"] > 0) != (pg[p]["L"] == "B")])

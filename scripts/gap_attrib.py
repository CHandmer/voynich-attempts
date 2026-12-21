"""Advisor check (NOTES 2026-11-24): where is the mixture behind the transformer, within the word or across words?
v3 mixture ablations (online train+val -> test) against per-word losses of the word-only and word2 transformers (pooled VMS, 2 seeds).
-> data/out_gap_attrib.json"""
import sys, json, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, context_split as CS
from vms.streams import vms, _sp
hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]; split0 = json.load(open(D / "ocr/split/folio_split.json"))
ABL = {"M0 spell3+cache": ([], []), "M1 +spell5,var": (["SPELL5", "VAR"], []), "M2 +pos,lps": (["SPELL5", "VAR", "POS"], ["LPS"]),
       "M3 +prev,xw": (["SPELL5", "VAR", "POS", "PREV"], ["LPS", "XW"]), "M4 full": (IL.ALL2, IL.ALL3)}
d = vms(); pg = IL.vms_pages()
tr = [x for x in pg if _sp(x[0], split0) != "test"]; te = [(p, s, [(ws, ps, "T") for ws, ps, _ in ls]) for p, s, ls in pg if _sp(p, split0) == "test"]
mix = {}
for k, (b, e) in ABL.items():
    log = []; IL.code3(tr + te, e, base_experts=b, log=log, **hp); mix[k] = log; print(k, round(sum(x["bits"] for x in log)), flush=True)
tfw = {}
for mode in ("word", "word2"):
    tfw[mode] = np.nanmean([CS.run(d["train"], d["val"], d["test"], s, mode, per_char=True)["per_char"] for s in range(2)], axis=0)
t = d["test"]; spans, i = [], 0
for line in t.split("\n")[:-1]:
    ws = line.split(" ")
    for j, w in enumerate(ws): spans.append((w, i, len(w) + 1, j == len(ws) - 1)); i += len(w) + 1
L0 = mix["M0 spell3+cache"]; assert len(spans) == len(L0) and all(a[0] == b["w"] for a, b in zip(spans, L0))
first_ok = [not np.isnan(tfw["word"][a:a + n]).any() for _, a, n, _ in spans]
out = {"words": len(spans), "rows": {}}
for sub, sel in (("all", lambda k: first_ok[k]), ("mid-line (not line-final)", lambda k: first_ok[k] and not spans[k][3])):
    ks = [k for k in range(len(spans)) if sel(k)]; r = {}
    for mode in ("word", "word2"): r["tf " + mode] = float(sum(np.sum(tfw[mode][spans[k][1]:spans[k][1] + spans[k][2]]) for k in ks))
    for m in mix: r[m] = float(sum(mix[m][k]["bits"] for k in ks))
    r["n"] = len(ks); out["rows"][sub] = r
    print(sub, {a: round(v / len(ks), 3) for a, v in r.items() if a != "n"}, "bits/word, n", len(ks), flush=True)
# by word length, mid-line: context-free mixture (M1) vs word-only transformer; full mixture vs word2
bl = collections.defaultdict(lambda: collections.Counter())
for k in range(len(spans)):
    if not first_ok[k] or spans[k][3]: continue
    a, n = spans[k][1], spans[k][2]; c = bl[min(len(spans[k][0]), 9)]; c["n"] += 1
    c["M1-tfword"] += mix["M1 +spell5,var"][k]["bits"] - float(np.sum(tfw["word"][a:a + n])); c["M4-tfword2"] += mix["M4 full"][k]["bits"] - float(np.sum(tfw["word2"][a:a + n]))
out["by_len_mid"] = {str(k): dict(v) for k, v in sorted(bl.items())}
for k, v in sorted(bl.items()): print(k, v["n"], round(v["M1-tfword"] / v["n"], 2), round(v["M4-tfword2"] / v["n"], 2))
json.dump(out, open(D / "out_gap_attrib.json", "w"), indent=1)

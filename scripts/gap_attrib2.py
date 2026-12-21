"""Advisor check (NOTES 2026-11-24): tier-by-tier mixture (best base KN-4 + class-6) vs dialect-labelled transformers (word, word2, line, full),
per word class (P/C first word of paragraph-initial/continuation line, L later words) plus newlines vs mixture test layout bits. -> data/out_gap_attrib2.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, context_split as CS, spell_class as SC, dialect_label as DL
from vms.streams import vms, _sp
hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]; split0 = json.load(open(D / "ocr/split/folio_split.json"))
TIERS = {"T0 no context": (["SPELL5", "VAR"], []), "T1 +line position": (["SPELL5", "VAR", "POS"], ["LPS"]),
         "T2 +previous word": (["SPELL5", "VAR", "POS", "PREV"], ["LPS", "XW"]), "T3 +page/section (full)": (IL.ALL2, IL.ALL3)}
if __name__ == "__main__":
    pg = IL.vms_pages(); tr = [x for x in pg if _sp(x[0], split0) != "test"]
    te = [(p, s, [(ws, ps, "T") for ws, ps, _ in ls]) for p, s, ls in pg if _sp(p, split0) == "test"]
    cl = SC.classes(SC.vms_train_words(), 6); mix = {}
    for k, (b, e) in TIERS.items():
        log = []; r = IL.code3(tr + te, e, base_experts=b, log=log, spell=lambda: SC.Mix(cl), **hp)
        mix[k] = (log, r["layout_by_status"].get("T", 0.0)); print(k, round(sum(x["bits"] for x in log)), "layout_T", round(mix[k][1]), flush=True)
    ref = vms(); d = DL.streams(); labs = tuple(d[k][1] for k in ("train", "val", "test"))
    tf = {m: np.nanmean([CS.run(ref["train"], ref["val"], ref["test"], s, m, labs=labs, per_char=True)["per_char"] for s in range(2)], axis=0) for m in ("word", "word2", "line", "full")}
    t = ref["test"]; spans, i = [], 0
    for line in t.split("\n")[:-1]:
        ws = line.split(" ")
        for j, w in enumerate(ws): spans.append((w, i, len(w) + (0 if j == len(ws) - 1 else 1), j, j == len(ws) - 1)); i += len(w) + 1
    L0 = mix["T0 no context"][0]; assert len(spans) == len(L0) and all(a[0] == b["w"] for a, b in zip(spans, L0))
    nl = [i for i, c in enumerate(t) if c == "\n"]
    cls = ["L" if sp[3] else ("P" if lg["pfirst"] else "C") for sp, lg in zip(spans, L0)]
    ok = [not np.isnan(tf["word"][a:a + n]).any() for _, a, n, _, _ in spans]
    out = {"n_words": int(sum(ok)), "classes": {}, "newline": {}}
    for c in ("P", "C", "L", "all"):
        ks = [k for k in range(len(spans)) if ok[k] and (c == "all" or cls[k] == c)]; row = {"n": len(ks)}
        for m in tf: row["tf " + m] = float(sum(np.sum(tf[m][spans[k][1]:spans[k][1] + spans[k][2]]) for k in ks)) / len(ks)
        for m in mix: row[m] = float(sum(mix[m][0][k]["bits"] for k in ks)) / len(ks)
        out["classes"][c] = row; print(c, {a: round(v, 3) for a, v in row.items()}, flush=True)
    for m in tf: out["newline"]["tf " + m] = float(np.nansum(tf[m][nl]))
    for m in mix: out["newline"][m + " (layout bits)"] = mix[m][1]
    out["totals"] = {**{"tf " + m: float(np.nansum(tf[m])) for m in tf}, **{m: float(sum(x["bits"] for x in mix[m][0]) + mix[m][1]) for m in mix}}
    print("newline/layout", {a: round(v) for a, v in out["newline"].items()}); print("totals", {a: round(v) for a, v in out["totals"].items()})
    json.dump(out, open(D / "out_gap_attrib2.json", "w"), indent=1)

"""Pre-registered (NOTES 2026-11-24): dialect-labelled pooled VMS transformer. -> data/out_dialect_label.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS
from vms.ivtff import parse
from vms.streams import _sp, vms
def streams():
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        lab = {"A": "0", "B": "1"}.get(l.props.get("L"), "2"); t = " ".join(l.words) + "\n"
        pages.setdefault(l.page, []).append((t, lab * len(t)))
    d = {k: ["", ""] for k in ("train", "val", "test")}
    for f, ls in pages.items():
        k = _sp(f, split0); d[k][0] += "".join(t for t, _ in ls); d[k][1] += "".join(b for _, b in ls)
    return d
if __name__ == "__main__":
    d = streams(); ref = vms(); assert all(d[k][0] == ref[k] for k in ref), "stream mismatch with vms.streams"
    labs = tuple(d[k][1] for k in ("train", "val", "test")); tl = np.array([int(c) for c in labs[2]])
    print("label counts test", np.bincount(tl), flush=True); out = {}
    for lab in (False, True):
        for mode in ("word", "word2", "line", "full"):
            rs = [CS.run(ref["train"], ref["val"], ref["test"], s, mode, per_char=True, labs=labs if lab else None) for s in range(2)]
            pc = np.nanmean([r["per_char"] for r in rs], axis=0); ok = ~np.isnan(pc)
            row = dict(test=[r["test"] for r in rs], mean=float(np.mean([r["test"] for r in rs])), half_spread=float(abs(rs[0]["test"] - rs[1]["test"]) / 2),
                       A=float(np.mean(pc[ok & (tl == 0)])), B=float(np.mean(pc[ok & (tl == 1)])))
            out[f"{'lab' if lab else 'nolab'}:{mode}"] = row; print(lab, mode, row, flush=True)
            json.dump(out, open(D / "out_dialect_label.json", "w"), indent=1)
    g = lambda p, a, b: out[f"{p}:{a}"]["mean"] - out[f"{p}:{b}"]["mean"]
    v = dict(beyond_line_nolab=g("nolab", "line", "full"), beyond_line_lab=g("lab", "line", "full"), D1=bool(g("lab", "line", "full") <= 0.03),
             word_label_gain=out["nolab:word"]["mean"] - out["lab:word"]["mean"], D2=bool(out["nolab:word"]["mean"] - out["lab:word"]["mean"] >= 0.03),
             prev_word_lab=g("lab", "word", "word2"), rest_line_lab=g("lab", "word2", "line"))
    out["_verdict"] = v; print(json.dumps(v, indent=1)); json.dump(out, open(D / "out_dialect_label.json", "w"), indent=1)

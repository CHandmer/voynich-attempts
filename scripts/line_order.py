"""Pre-registered (NOTES 2026-11-24): beyond-line gain under line shuffles (within page, across pages). Dialect-labelled pooled VMS. -> data/out_line_order.json"""
import sys, json, pathlib, random
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS
from vms.ivtff import parse
from vms.streams import _sp
def streams(shuf):
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        lab = {"A": "0", "B": "1"}.get(l.props.get("L"), "2"); t = " ".join(l.words) + "\n"; pages.setdefault(l.page, []).append((t, lab * len(t)))
    rng = random.Random(0); sp = {k: [] for k in ("train", "val", "test")}
    for f, ls in pages.items():
        ls = list(ls)
        if shuf == "page": rng.shuffle(ls)
        sp[_sp(f, split0)].append(ls)
    out = {}
    for k, pl in sp.items():
        ls = [x for p in pl for x in p]
        if shuf == "global": rng.shuffle(ls)
        out[k] = ("".join(t for t, _ in ls), "".join(b for _, b in ls))
    return out
if __name__ == "__main__":
    res = {}
    for shuf in ("none", "page", "global"):
        d = streams(shuf); txt = [d[k][0] for k in ("train", "val", "test")]; labs = tuple(d[k][1] for k in ("train", "val", "test")); r = {}
        for mode in ("line", "full"):
            rs = [CS.run(*txt, s, mode, labs=labs)["test"] for s in range(2)]; r[mode] = dict(seeds=rs, mean=float(np.mean(rs)))
        r["G"] = r["line"]["mean"] - r["full"]["mean"]; res[shuf] = r; print(shuf, r, flush=True)
        json.dump(res, open(D / "out_line_order.json", "w"), indent=1)
    Ga, Gb, Gc = res["none"]["G"], res["page"]["G"], res["global"]["G"]
    res["_verdict"] = dict(Gb_over_Ga=Gb / Ga, Gc_over_Ga=Gc / Ga, page_bag=bool(Gb >= 0.8 * Ga and Gc <= 0.5 * Ga), sequence=bool(Gb <= 0.5 * Ga))
    print(res["_verdict"]); json.dump(res, open(D / "out_line_order.json", "w"), indent=1)

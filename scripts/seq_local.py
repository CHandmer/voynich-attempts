"""Pre-registered (NOTES 2026-11-24): localise the line-sequence gain by character class. -> data/out_seq_local.json"""
import sys, json, pathlib, random
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS
from vms.ivtff import parse
from vms.streams import _sp
def streams(shuf):
    """as line_order.streams (same rng use), plus a per-char class: P/C first word (+its space) of paragraph-initial/continuation line, L later words, N newline."""
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        lab = {"A": "0", "B": "1"}.get(l.props.get("L"), "2"); t = " ".join(l.words) + "\n"
        f = len(l.words[0]) + (1 if len(l.words) > 1 else 0); cl = ("P" if l.para_start else "C") * f + "L" * (len(t) - 1 - f) + "N"
        pages.setdefault(l.page, []).append((t, lab * len(t), cl))
    rng = random.Random(0); sp = {k: [] for k in ("train", "val", "test")}
    for f, ls in pages.items():
        ls = list(ls)
        if shuf == "page": rng.shuffle(ls)
        sp[_sp(f, split0)].append(ls)
    return {k: tuple("".join(x[j] for p in pl for x in p) for j in range(3)) for k, pl in sp.items()}
if __name__ == "__main__":
    import line_order as LO
    res = {}
    for shuf in ("none", "page"):
        d = streams(shuf); ref = LO.streams(shuf); assert all(d[k][0] == ref[k][0] for k in d), "stream mismatch with line_order"
        txt = [d[k][0] for k in ("train", "val", "test")]; labs = tuple(d[k][1] for k in ("train", "val", "test")); cls = np.array(list(d["test"][2]))
        pc = {m: np.nanmean([CS.run(*txt, s, m, labs=labs, per_char=True)["per_char"] for s in range(2)], axis=0) for m in ("line", "full")}
        g = pc["line"] - pc["full"]; ok = ~np.isnan(g)
        res[shuf] = {c: dict(n=int((ok & (cls == c)).sum()), sum=float(g[ok & (cls == c)].sum()), mean=float(g[ok & (cls == c)].mean())) for c in "PCLN"}
        res[shuf]["total_mean"] = float(g[ok].mean()); print(shuf, res[shuf], flush=True)
        json.dump(res, open(D / "out_seq_local.json", "w"), indent=1)
    sq = {c: res["none"][c]["sum"] - res["page"][c]["sum"] for c in "PCLN"}; T = sum(sq.values())
    v = dict(seq_bits=sq, total=T, share={c: sq[c] / T for c in sq}, layout=bool((sq["P"] + sq["C"] + sq["N"]) / T >= 0.5), content=bool(sq["L"] / T >= 0.5))
    res["_verdict"] = v; print(json.dumps(v, indent=1)); json.dump(res, open(D / "out_seq_local.json", "w"), indent=1)

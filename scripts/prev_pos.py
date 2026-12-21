"""Post hoc localisation (NOTES 2026-11-24): where inside the current word does the previous word help? Labelled pooled VMS (and Italian, unlabelled),
exact word vs word2 per-character gain by position in word and by word length; also by the previous word's last character. -> data/out_prev_pos.json"""
import sys, json, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS, dialect_label as DL
from vms.streams import vms, corpora
out = {}
for name in ("VMS", "Italian"):
    if name == "VMS": ref = vms(); d = DL.streams(); labs = tuple(d[k][1] for k in ("train", "val", "test"))
    else: ref = corpora()["Italian"]; labs = None
    pc = {m: np.nanmean([CS.run(ref["train"], ref["val"], ref["test"], s, m, labs=labs, per_char=True)["per_char"] for s in range(2)], axis=0) for m in ("word", "word2")}
    g = pc["word"] - pc["word2"]; t = ref["test"]; i = 0; pos = collections.defaultdict(list); prevend = collections.defaultdict(list); first = collections.defaultdict(list)
    for line in t.split("\n")[:-1]:
        ws = line.split(" ")
        for j, w in enumerate(ws):
            for k in range(len(w) + 1):
                if np.isnan(g[i + k]): continue
                pos["end" if k == len(w) else str(min(k, 7))].append(g[i + k])
            if j > 0 and not np.isnan(g[i:i + len(w) + 1]).any():
                prevend[ws[j - 1][-1:]].append(float(np.sum(g[i:i + len(w) + 1]))); first[w[:1]].append(float(np.sum(g[i:i + len(w) + 1])))
            i += len(w) + 1
    tot = float(np.nansum(g))
    out[name] = dict(total=tot, by_pos={k: dict(n=len(v), mean=float(np.mean(v)), share=float(np.sum(v)) / tot) for k, v in sorted(pos.items())},
                     by_prev_last={k: dict(n=len(v), mean=float(np.mean(v))) for k, v in sorted(prevend.items(), key=lambda kv: -len(kv[1]))[:12]},
                     by_first={k: dict(n=len(v), mean=float(np.mean(v))) for k, v in sorted(first.items(), key=lambda kv: -len(kv[1]))[:12]})
    print(name, round(tot), {k: (round(v["mean"], 3), round(v["share"], 2)) for k, v in out[name]["by_pos"].items()}, flush=True)
    print("  prev last char", {k: (v["n"], round(v["mean"], 2)) for k, v in out[name]["by_prev_last"].items()}, flush=True)
    print("  cur first char", {k: (v["n"], round(v["mean"], 2)) for k, v in out[name]["by_first"].items()}, flush=True)
    json.dump(out, open(D / "out_prev_pos.json", "w"), indent=1)

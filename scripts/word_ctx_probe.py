"""Localisation probe (post hoc, NOTES 2026-11-24): word-only transformer vs word-only with context capped at k chars (k=2,3,4).
Per position inside the word (by word length), where does long within-word context pay? Pooled VMS, 2 seeds. -> data/out_word_ctx_probe.json"""
import sys, json, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS
from vms.streams import vms, corpora
out = {}
for name in ("VMS", "Italian"):
    d = vms() if name == "VMS" else corpora()["Italian"]
    pc = {m: np.nanmean([CS.run(d["train"], d["val"], d["test"], s, m, per_char=True)["per_char"] for s in range(2)], axis=0) for m in ("wordd", "wordk2", "wordk3", "wordk4")}
    t = d["test"]; i = 0; G = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in t.split("\n")[:-1]:
        for w in line.split(" "):
            L = min(len(w), 9)
            for j in range(len(w) + 1):           # j = predicted char index inside word; j == len(w) is the separator
                if np.isnan(pc["wordd"][i + j]): continue
                jj = "end" if j == len(w) else str(min(j, 8))
                for k in (2, 3, 4): G[(L, jj)][k].append(pc[f"wordk{k}"][i + j] - pc["wordd"][i + j])
            i += len(w) + 1
    tot = {m: float(np.nansum(pc[m])) for m in pc}; out[name] = dict(total_bits=tot, cells={f"{L}|{j}": {str(k): [float(np.mean(v)), len(v)] for k, v in g.items()} for (L, j), g in sorted(G.items())})
    print(name, {m: round(v) for m, v in tot.items()}, flush=True)
    for L in range(4, 10):
        print(" len", L, " ".join(f"{j}:{np.mean(G[(L, j)][2]):+.2f}/{np.mean(G[(L, j)][4]):+.2f}" for j in [str(x) for x in range(min(L, 9))] + ["end"] if G[(L, j)][2]), flush=True)
json.dump(out, open(D / "out_word_ctx_probe.json", "w"), indent=1)

"""Pre-registered (NOTES 2026-11-24): previous-word dependence, lexical or glyph junction? -> data/out_junction.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import context_split as CS
from vms.streams import corpora
if __name__ == "__main__":
    C = corpora(); prev = json.load(open(D / "out_context_split.json")); out = {}
    for name, dd in C.items():
        o = {m: prev[name][m]["mean"] for m in ("word", "word2")}
        for K in (1, 2, 3):
            rs = [CS.run(dd["train"], dd["val"], dd["test"], s, f"wordp{K}")["test"] for s in range(2)]; o[f"wordp{K}"] = float(np.mean(rs)); o[f"wordp{K}_seeds"] = rs
        g = o["word"] - o["word2"]; o["F"] = {K: (o["word"] - o[f"wordp{K}"]) / g for K in (1, 2, 3)}
        o["junction_dominated"] = bool(o["F"][1] >= 0.7); o["lexical"] = bool(o["F"][2] < 0.5); out[name] = o
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if not k.endswith("seeds")}, flush=True)
        json.dump(out, open(D / "out_junction.json", "w"), indent=1)

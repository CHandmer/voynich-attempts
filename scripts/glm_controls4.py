"""Owed control columns for the local glyph profile (registered NOTES 2026-12-02): PU1+PU2 added LAST over
NG+IDX+XW+XP+LP+LEN+PC+RC (+DIA for VMS texts), all words, page-bootstrap CI, test pages (split mod 7), lambda 1e-5.
Texts: VMS ZL, VMS Takahashi, Latin Bible, Maerlant, Timm, Gemini. -> data/out_glm_controls4.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import glm_controls2_lib as C, glm as G, info_ledger as IL
from glm_controls3 import pages as tpages
BASE = ["NG", "IDX", "XW", "XP", "LP", "LEN", "PC", "RC"]
def measure(P, groups):
    V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
    b0, e, _, _ = G.run_split(groups, P, 1e-5, V, ev="test"); b1, _, _, _ = G.run_split(groups + ["PU1", "PU2"], P, 1e-5, V, ev="test")
    sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    return dict(gain=G.per_word(b0, e[2])[0] - G.per_word(b1, e[2])[0], ci95=G.boot_diff(b1, b0, sp, "X"), base_bpw=G.per_word(b0, e[2])[0], words=len(e[2]))
if __name__ == "__main__":
    res = {}
    for name in ["VMS ZL", "VMS Takahashi", "wrap:bible:Latin", "verse:Maerlant", "gen:Timm", "gen:Gemini"]:
        if name == "VMS ZL": P = C.split(IL.get("VMS"), vms=True); g = BASE + ["DIA"]
        elif name == "VMS Takahashi": P = C.split(tpages("IT2a-n.txt", True), vms=True); g = BASE + ["DIA"]
        else: P = C.split(IL.get(name)); g = BASE
        res[name] = measure(P, g); print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in res[name].items()}), flush=True)
    json.dump(res, open(C.D / "out_glm_controls4.json", "w"), indent=1)

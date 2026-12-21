"""Junction effect sized fairly against controls (advisor 2026-12-02; registered in NOTES before running):
XW added LAST to the full model (VMS with DIA), scored on later-in-line words only (class L), page-bootstrap 95% CI;
plus the VMS with its training pages thinned to Gemini's training size. -> data/out_glm_controls2.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, glm as G
D = R / "data"; REST = ["NG", "IDX", "XP", "LP", "LEN", "PC", "RC"]
def split(pages, vms=False):
    out = {"train": [], "val": [], "test": []}
    for i, (p, s, ls) in enumerate(pages):
        lab = {"A": 0, "B": 1}.get(s.split("|")[0], 2) if vms else 2
        ls2 = [(list(ws), bool(ps), lab) for ws, ps, _ in ls if ws]
        if ls2: out["test" if i % 7 == 3 else "val" if i % 7 == 6 else "train"].append((p, ls2))
    return out
def nwords(pp): return sum(len(ws) for _, ls in pp for ws, _, _ in ls)
def measure(P, groups):
    V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
    b0, e, _, _ = G.run_split(groups, P, 1e-5, V, ev="test"); b1, _, _, _ = G.run_split(groups + ["XW"], P, 1e-5, V, ev="test")
    g = G.per_word(b0, e[2], "L")[0] - G.per_word(b1, e[2], "L")[0]
    return dict(xw_last_L=g, ci95=G.boot_diff(b1, b0, e[2], "L"), train_words=nwords(P["train"]), test_L_words=sum(1 for s in e[2] if s[2] == "L"))

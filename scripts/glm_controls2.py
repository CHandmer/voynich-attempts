"""Junction effect sized fairly against controls (advisor 2026-12-02; registered in NOTES before running):
XW added LAST to the full model (VMS with DIA), scored on later-in-line words only (class L), page-bootstrap 95% CI;
plus the VMS with its training pages thinned to Gemini's training size. -> data/out_glm_controls2.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, glm as G
from glm_controls2_lib import *
res = {}; gem_train = nwords(split(IL.get("gen:Gemini"))["train"])
for name in ["VMS", "VMS thinned", "wrap:bible:Latin", "verse:Maerlant", "gen:Timm", "gen:Gemini"]:
    if name.startswith("VMS"):
        P = split(IL.get("VMS"), vms=True); grp = REST + ["DIA"]
        if name == "VMS thinned":
            k = nwords(P["train"]) / gem_train; P["train"] = [pg for j, pg in enumerate(P["train"]) if int(j / k) != int((j - 1) / k) or j == 0]
    else: P = split(IL.get(name)); grp = REST
    res[name] = measure(P, grp); print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in res[name].items()}), flush=True)
json.dump(res, open(D / "out_glm_controls2.json", "w"), indent=1)

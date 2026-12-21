"""Junction effect robustness (registered in NOTES 2026-12-02 before running): the glm_controls2 measure (XW added last, DIA on,
later-in-line words, page-bootstrap CI) on the VMS with uncertain (comma) spaces merged instead of split, and on a second
transcription (Takahashi IT2a-n), both ways. -> data/out_glm_controls3.json"""
import sys, json, collections, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glm_controls2_lib as C
from vms.ivtff import parse
def pages(path, usp):
    pg = collections.OrderedDict()
    for l in parse(R / "data/raw" / path, uncertain_space_is_space=usp):
        t = l.ltype[:1]
        if t != "P" or "?" in l.text or "*" in l.text or not l.words: continue
        pg.setdefault(l.page, [f"{l.props.get('L', '?')}|{l.props.get('H', '?')}", []])[1].append((list(l.words), bool(l.para_start), t))
    return [(k, s, ls) for k, (s, ls) in pg.items()]
if __name__ == "__main__":
    res = {}
    for name, path, usp in [("ZL split", "ZL3b-n.txt", True), ("ZL merged", "ZL3b-n.txt", False), ("IT split", "IT2a-n.txt", True), ("IT merged", "IT2a-n.txt", False)]:
        P = C.split(pages(path, usp), vms=True); res[name] = C.measure(P, C.REST + ["DIA"])
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in res[name].items()}), flush=True)
    json.dump(res, open(C.D / "out_glm_controls3.json", "w"), indent=1)

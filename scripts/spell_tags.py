"""Pre-registered (NOTES 2026-11-24): tagged order-3 spelling (IDX = position in word, FIRST = first unit, BOTH) as v3's spelling base.
-> data/out_spell_tags.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL
from info_ledger import units, LOG2
class SpellT:
    """order-3 Witten-Bell over units; above it, levels (tag,h-1) and (tag,h-2,h-1)."""
    def __init__(self, tag): self.tag = tag; self.C = collections.defaultdict(collections.Counter); self.A = set(["</w>"])
    def _ctx(self, u, i):            # i indexes the symbol being predicted (0 = first unit, len(u) = end)
        h = (["<w>", "<w>"] + u)[i:i + 2]
        t = None if self.tag is None else (min(i, 6) if self.tag == "IDX" else (u[0] if i else "<f>") if self.tag == "FIRST" else (min(i, 6), u[0] if i else "<f>"))
        ks = [(), (h[1],), (h[0], h[1])] + ([("T", t, h[1]), ("T", t, h[0], h[1])] if t is not None else [])
        return ks
    def p(self, w):
        u = units(w); s = u + ["</w>"]; lp = 0.0; V = len(self.A) + 50
        for i, c in enumerate(s):
            pr = 1.0 / V
            for k in self._ctx(u, i):
                t = self.C.get(k)
                if not t: break
                N = sum(t.values()); T = len(t); pr = (t[c] + T * pr) / (N + T)
            lp += LOG2(pr)
        return 2.0 ** lp
    def update(self, w):
        u = units(w); s = u + ["</w>"]
        for i, c in enumerate(s):
            self.A.add(c)
            for k in self._ctx(u, i): self.C[k][c] += 1
TAGS = [None, "IDX", "FIRST", "BOTH"]
hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]
M1 = (["SPELL5", "VAR"], []); M4 = (IL.ALL2, IL.ALL3)
def heldout(a):
    tag, cfg = a
    from vms.streams import _sp
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pg = IL.vms_pages()
    tr = [x for x in pg if _sp(x[0], split0) != "test"]; te = [(p, s, [(ws, ps, "T") for ws, ps, _ in ls]) for p, s, ls in pg if _sp(p, split0) == "test"]
    b, e = M1 if cfg == "M1" else M4; log = []; IL.code3(tr + te, e, base_experts=b, log=log, spell=lambda: SpellT(tag), **hp)
    mid = [x for x in log if x["pos"] != "e"]          # mid-line = not line-final (line starts included, as in gap_attrib)
    longw = [x for x in mid if len(units(x["w"])) >= 5]
    return dict(kind="heldout", tag=str(tag), cfg=cfg, mid=float(np.mean([x["bits"] for x in mid])), n=len(mid),
                long_bits=float(sum(x["bits"] for x in longw)), short_bits=float(sum(x["bits"] for x in mid) - sum(x["bits"] for x in longw)))
def whole(a):
    tag, name = a
    pages = IL.get(name); r = IL.code3(pages, [], base_experts=M1[0], spell=lambda: SpellT(tag), **hp)
    w = sum(v for k, v in r["words"].items()); b = sum(v for k, v in r["bits"].items() if k != "layout")
    return dict(kind="whole", tag=str(tag), text=name, bpw=b / w, words=w)
if __name__ == "__main__":
    jobs_h = [(t, c) for t in TAGS for c in ("M1", "M4")]; jobs_w = [(t, n) for t in TAGS for n in ("VMS", "wrap:bible:Latin", "verse:Maerlant")]
    with ProcessPoolExecutor(8) as ex: H = list(ex.map(heldout, jobs_h)); W = list(ex.map(whole, jobs_w))
    for r in H + W: print(r, flush=True)
    hb = {(r["tag"], r["cfg"]): r for r in H}; wb = {(r["tag"], r["text"]): r["bpw"] for r in W}; summ = {}
    for t in TAGS[1:]:
        t = str(t); d1 = hb[("None", "M1")]["mid"] - hb[(t, "M1")]["mid"]; n = hb[("None", "M1")]["n"]
        dl = (hb[("None", "M1")]["long_bits"] - hb[(t, "M1")]["long_bits"]) / n
        g = {x: wb[("None", x)] - wb[(t, x)] for x in ("VMS", "wrap:bible:Latin", "verse:Maerlant")}
        summ[t] = dict(M1_mid_gain=d1, long_share=dl / d1 if d1 else None, M4_mid_gain=hb[("None", "M4")]["mid"] - hb[(t, "M4")]["mid"],
                       share_of_0p217=d1 / 0.217, carries=bool(d1 >= 0.05 and d1 and dl / d1 > 0.5), whole_gain=g,
                       vms_specific=bool(g["VMS"] >= 2 * max(g["wrap:bible:Latin"], g["verse:Maerlant"], 1e-9)))
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, heldout=H, whole=W), open(D / "out_spell_tags.json", "w"), indent=1)

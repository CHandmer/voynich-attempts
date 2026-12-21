import sys, json, random, pathlib
G = pathlib.Path("-gemini/collab/gemini"); sys.path[:0] = [str(G)]
R = pathlib.Path(""); sys.path[:0] = [str(R / "scripts"), str(R)]
import numpy as np
from ivtff_parser import RAW_DIR, parse_ivtff
from phase7b_unified_generator import UnifiedCompactVoynichModel
from vms.battery import battery
import key_invariant as KI
zl = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); pf = [f for f in zl if f.paragraph_words()]
alpha = sorted(set("".join(w for f in pf for w in f.paragraph_words())))
real = {f.folio_id: [l.words for l in f.loci if l.locus_type == "P" and l.words] for f in pf}
# fit on even folios only, compare to odd-folio real text (held out), plus full fit as Gemini did
def run(train, tag):
    m = UnifiedCompactVoynichModel(alpha, k_tri=250, k_bi=80); m.fit(train); out = []
    for sd in (42, 43, 44):
        sp = m.generate_unified_manuscript(pf, seed=sd); out.append(battery({p[0]: p[2] for p in sp}, seed=sd))
    st = {k: float(np.mean([o[k] for o in out])) for k in KI.INV}; return st
rz = battery(real, seed=0)
rows = {"real ZL paragraphs": {k: rz[k] for k in KI.INV}, "Gemini gen, full fit": run(pf, "full"), "Gemini gen, fit even folios": run(pf[::2], "even")}
print(f"{'':28s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in KI.INV))
print(f"{'own-OCR ref':28s} " + " ".join(f"{KI.REF[k]:7.3f}" for k in KI.INV)); print(f"{'tol':28s} " + " ".join(f"{KI.TOL[k]:7.3f}" for k in KI.INV))
for n, st in rows.items(): print(f"{n:28s} " + " ".join(f"{st[k]:7.3f}" for k in KI.INV))
json.dump(rows, open(R / "data/collab_audit_gemini_gen.json", "w"), indent=1)

"""AUDIT (pre-registered NOTES 2026-11-23): Gemini's final WorkshopCribGenerator (phase 21, ~572 params) on the six INVU statistics.
-> data/collab_audit_gemini_gen572.json"""
import sys, json, pathlib
G = pathlib.Path("-gemini/collab/gemini"); sys.path[:0] = [str(G)]
R = pathlib.Path(""); sys.path[:0] = [str(R / "scripts"), str(R)]
import numpy as np
from ivtff_parser import RAW_DIR, parse_ivtff
from phase21_final_workshop_benchmark import WorkshopCribGenerator, extract_obstacle_flags_per_folio
from vms.battery_inv import battery_inv, INVU
zl = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); pf = [f for f in zl if f.paragraph_words()]
alpha = sorted(set("".join(w for f in pf for w in f.paragraph_words()))); obs = extract_obstacle_flags_per_folio(RAW_DIR / "ZL3b-n.txt")
ref = json.load(open(R / "data/out_invariant_recheck.json")); REF, TOL = ref["ref"], ref["tol"]
def stats(pages, seed): b = battery_inv(pages, seed=seed); return {k: float(b[k]) for k in INVU}
def run(train):
    g = WorkshopCribGenerator(alpha, k_tri=250, k_bi=80); g.fit(train); out = []
    for sd in (42, 43, 44):
        sp, _ = g.generate_workshop_manuscript(pf, obs, seed=sd); out.append(stats({p[0]: p[2] for p in sp}, sd))
    return {k: float(np.mean([o[k] for o in out])) for k in INVU}
rows = {"real ZL paragraphs": stats({f.folio_id: [l.words for l in f.loci if l.locus_type == "P" and l.words] for f in pf}, 0),
        "Gemini 572p, full fit": run(pf), "Gemini 572p, even folios": run(pf[::2])}
print(f"{'':28s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU))
print(f"{'own-OCR ref':28s} " + " ".join(f"{REF[k]:7.3f}" for k in INVU)); print(f"{'tol':28s} " + " ".join(f"{TOL[k]:7.3f}" for k in INVU))
out = {}
for n, st in rows.items():
    ins = [k for k in INVU if abs(st[k] - REF[k]) <= TOL[k]]; out[n] = dict(stats=st, inside=ins)
    print(f"{n:28s} " + " ".join(f"{st[k]:7.3f}{'' if k in ins else '*'}" for k in INVU) + f"  {len(ins)}/6")
json.dump(out, open(R / "data/collab_audit_gemini_gen572.json", "w"), indent=1)

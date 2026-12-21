"""POST-HOC sensitivity for vert_copy_audit (2026-11-26, after the registered VMS read): V2 null with partner pages drawn from the same
illustration section and Currier language; also V2 within Currier A and within B. -> data/out_vert_copy_posthoc.json. python -I."""
import sys, json, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import vert_copy_audit as V, byear_curB2 as B
fs = [f for f in B.ZL if any(l.locus_type == "P" and l.words for l in f.loci)]
P = [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in fs]; G = [(f.meta.get("I"), f.meta.get("L")) for f in fs]
def run(idx, strat):
    pages = [P[i] for i in idx]; grp = [G[i] for i in idx]; rng = random.Random(11)
    o, n = V.v2_of(pages); nul = []
    for _ in range(V.NPERM):
        def partner(p):
            pool = [q for q in range(len(pages)) if q != p and (not strat or grp[q] == grp[p])] or [q for q in range(len(pages)) if q != p]
            return rng.choice(pages[rng.choice(pool)])
        nul.append(V.v2_of(pages, partner)[0])
    d = o - np.mean(nul); return dict(V2=float(d), z=float(d / np.std(nul)), n=n, pages=len(pages))
out = {}
allx = range(len(P)); out["all_strat"] = run(allx, True)
for L in ("A", "B"):
    ix = [i for i in allx if G[i][1] == L]; out[L + "_unstrat"] = run(ix, False); out[L + "_strat"] = run(ix, True)
for k, v in out.items(): print(k, {a: round(b, 5) if isinstance(b, float) else b for a, b in v.items()}, flush=True)
json.dump(out, open(R / "data/out_vert_copy_posthoc.json", "w"), indent=1)

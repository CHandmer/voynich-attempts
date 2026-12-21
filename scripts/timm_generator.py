"""Pre-registered (NOTES 2026-11-23, P4, with deviation): Timm & Schinner's shipped self-citation output (seed 19) on the six INVU statistics,
size-matched against VMS windows of the same token count. -> data/out_timm_generator.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import invariant_recheck as IR, key_invariant as KI, bible_families as BF
from vms.battery_inv import battery_inv, INVU
from genre_wordorder import OWN
F = D / "ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt"
def score(lines, n): L = IR.trunc(lines, n); return {k: float(v) for k, v in battery_inv(KI.paginate(L), seed=0).items() if k in INVU}, sum(map(len, L))
if __name__ == "__main__":
    timm = [l.split() for l in open(F) if not l.startswith("#") and l.strip()]; n = sum(map(len, timm))
    vl = [l for k in sorted(OWN) for l in OWN[k]]; win = []
    cum = np.cumsum([0] + [len(l) for l in vl])
    for i in range(3): j = int(np.searchsorted(cum, i * n)); win.append(score(vl[j:], n)[0])
    ref = json.load(open(D / "out_invariant_recheck.json")); tol = ref["tol"]
    lo = {k: min(w[k] for w in win) - tol[k] for k in INVU}; hi = {k: max(w[k] for w in win) + tol[k] for k in INVU}
    its, c = [], 0
    for v in BF.verses(BF.RAW / "Latin.xml"):
        w = BF.words("Latin", v)
        if w: its.append(w); c += len(w)
        if c >= n: break
    import genre_wordorder as GW
    out = {"n_tokens": n, "vms_windows": win, "band": {k: [lo[k], hi[k]] for k in INVU}, "texts": {}}
    for name, lines in (("Timm & Schinner shipped output (seed 19)", timm), ("[check] Latin Bible, same size", [l for v in GW.wrap(IR.trunc(its, n), 0).values() for l in v])):
        st, m = score(lines, n); ins = [k for k in INVU if lo[k] <= st[k] <= hi[k]]; out["texts"][name] = dict(tokens=m, stats=st, inside=ins)
        print(f"{name:42s} {m:6d} " + " ".join(f"{k}={st[k]:.3f}{'' if k in ins else '*'}" for k in INVU) + f"  {len(ins)}/6")
    print("VMS band:", {k: [round(lo[k], 3), round(hi[k], 3)] for k in INVU})
    wl = [len(w) for l in timm for w in l]; vw = [len(w) for l in vl for w in l]
    out["descriptive"] = dict(timm_mean_wlen=float(np.mean(wl)), vms_mean_wlen=float(np.mean(vw)), timm_words_per_line=n / len(timm), vms_words_per_line=float(np.mean([len(l) for l in vl])),
                              timm_types_per_token=len({w for l in timm for w in l}) / n)
    print(out["descriptive"]); json.dump(out, open(D / "out_timm_generator.json", "w"), indent=1)

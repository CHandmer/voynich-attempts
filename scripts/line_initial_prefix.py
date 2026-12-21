"""Pre-registered (NOTES 2026-11-22): are line-initial words ordinary words with a prefixed glyph? -> data/out_line_initial_prefix.json"""
import sys, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import verse_lines as VL, s7_cause as S7
from genre_wordorder import OWN
def analyse(lines, name):
    L = [l for l in lines if len(l) >= 3]; init = [l[0] for l in L]; mid = [w for l in L for w in l[1:-1]]
    fi, fm = collections.Counter(w[0] for w in init), collections.Counter(w[0] for w in mid); ni, nm = len(init), len(mid)
    enr = {g: (fi[g] / ni) / (fm[g] / nm) for g in fi if fm[g] >= 20 and fi[g] >= 20}; G = sorted([g for g, e in enr.items() if e >= 2], key=lambda g: -enr[g])
    known = {w for w, c in collections.Counter(mid).items() if c >= 3}; rng = random.Random(0); res = {}
    excess = {g: fi[g] - ni * fm[g] / nm for g in G}; tot = sum(excess.values()) or 1
    for g in G:
        a = [w[1:] in known for w in init if w[0] == g and len(w) > 1]; b = [w[1:] in known for w in mid if w[0] == g and len(w) > 1]
        if not a or not b: continue
        d = np.mean(a) - np.mean(b); pool = a + b; k = len(a); cnt = 0
        for _ in range(2000):
            rng.shuffle(pool); cnt += (np.mean(pool[:k]) - np.mean(pool[k:])) >= d
        res[g] = dict(enrich=enr[g], excess_share=excess[g] / tot, n_init=len(a), n_mid=len(b), R_init=float(np.mean(a)), R_mid=float(np.mean(b)), delta=float(d), p=(cnt + 1) / 2001,
                      supported=bool(d >= 0.15 and (cnt + 1) / 2001 < 0.01))
    def s5(ls):
        S, M = collections.Counter(l[0][0] for l in ls if len(l) >= 3), collections.Counter(w[0] for l in ls if len(l) >= 3 for w in l[1:-1]); return S7.jsd(S, M)
    stripped = [[(l[0][1:] if l[0][0] in G and l[0][1:] in known else l[0])] + l[1:] for l in L]
    out = dict(G=G, per_glyph=res, S5=s5(L), S5_stripped=s5(stripped))
    print(f"== {name}: G = {G}; S5 {out['S5']:.3f} -> stripped {out['S5_stripped']:.3f}")
    for g, r in res.items(): print(f"   {g}: enrich {r['enrich']:.1f}x share {r['excess_share']:.2f} | R_init {r['R_init']:.3f} (n {r['n_init']}) R_mid {r['R_mid']:.3f} (n {r['n_mid']}) delta {r['delta']:+.3f} p {r['p']:.4f} {'SUPPORTED' if r['supported'] else ''}")
    return out
if __name__ == "__main__":
    OUT = {"VMS own OCR": analyse([l for v in OWN.values() for l in v], "VMS own OCR")}
    for k in ("Dalimil (ces_old)", "Dante (it)", "Chaucer (enm)"): OUT[k] = analyse(VL.lines_of(VL.SRC[k], 40000), k)
    v = OUT["VMS own OCR"]["per_glyph"]; ctrl = any(r["delta"] >= 0.15 for k in ("Dalimil (ces_old)", "Dante (it)", "Chaucer (enm)") for r in OUT[k]["per_glyph"].values())
    big = [g for g, r in v.items() if r["supported"]]; share = sum(v[g]["excess_share"] for g in big)
    verdict = "VOID (a control reaches delta >= 0.15)" if ctrl else ("prefix SUPPORTED" if share >= 0.5 else f"not supported (supported glyphs {big} carry {share:.2f} of the excess)")
    print("VERDICT:", verdict); OUT["verdict"] = verdict
    json.dump(OUT, open(D / "out_line_initial_prefix.json", "w"), indent=1)

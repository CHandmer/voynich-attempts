"""Pre-registered (NOTES 2026-11-23): near-repeat (edit distance 0/1) locality, horizontal and vertical, VMS vs natural texts and generators. -> data/out_near_repeats.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
def ed1(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]: i += 1
    return a[i:] == b[i + 1:]
def rates(pairs):
    n = len(pairs); e0 = sum(a == b for a, b in pairs); e1 = sum(1 for a, b in pairs if len(a) > 1 and len(b) > 1 and ed1(a, b)); return e0 / n, e1 / n
def H(pages): return [(l[i], l[i + 1]) for p in pages for l in p for i in range(len(l) - 1)]
def V(pages): return [(p[j - 1][i], p[j][i]) for p in pages for j in range(1, len(p)) for i in range(min(len(p[j]), len(p[j - 1])))]
def profile(a):
    name, pages = a; pages = [[l for l in p if l] for p in pages]; pages = [p for p in pages if p]; out = {"name": name, "tokens": sum(len(l) for p in pages for l in p)}
    for tag, f, sh in (("H", H, lambda p, r: [[r.sample(l, len(l)) for l in q] for q in p]), ("V", V, lambda p, r: [r.sample(q, len(q)) for q in p])):
        r0 = rates(f(pages)); ss = [rates(f(sh(pages, random.Random(s)))) for s in range(5)]; b0 = np.mean([x[0] for x in ss]); b1 = np.mean([x[1] for x in ss])
        out[tag] = dict(ED0=r0[0], ED1=r0[1], ED0_ratio=r0[0] / b0 if b0 else None, ED1_ratio=r0[1] / b1 if b1 else None)
    return out
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW, key_invariant as KI, verse_followup as VF, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zlp = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]
    T = [("VMS ZL", zlp), ("VMS own OCR", [GW.OWN[k] for k in sorted(GW.OWN)])]
    C = load_comparison_corpora(min_tokens=20000)
    for k in C: T.append((k, list(GW.wrap([C[k][1][:35000]], 0).values())))
    for nm, pre_, bk in (("Ovid Met I-VIII", "met", range(1, 9)), ("Ovid Met IX-XV", "met", range(9, 16)), ("Vergil Aen I-VIII", "aen", range(1, 9)), ("Lucan I-VIII", "luc", range(1, 9)), ("Statius Theb I-VIII", "theb", range(1, 9))):
        L, c = [], 0
        for l in VF.lines_of(pre_, bk):
            L.append(l); c += len(l)
            if c >= 35000: break
        T.append(("verse: " + nm, list(KI.paginate(L).values())))
    P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42); T.append(("gen: Gemini generator (defaults)", [ls for _, _, ls in sp]))
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T.append(("gen: Timm & Schinner shipped", [timm[i:i + 29] for i in range(0, len(timm), 29)])); NT = sum(map(len, timm))
    def trunc(ps, st, N):
        out, c = [], 0
        for p in ps[st:]:
            out.append(p); c += sum(map(len, p))
            if c >= N: break
        return out
    for i, st in enumerate((0, len(zlp) // 3, 2 * len(zlp) // 3)): T.append((f"VMS window {i} (Timm size)", trunc(zlp, st, NT)))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(profile, T))
    D = {r["name"]: r for r in res}; nat = [r for r in res if not r["name"].startswith(("VMS", "gen:"))]
    print(f"{'text':42s}  H: ED0 ratio  ED1 ratio |  V: ED0 ratio  ED1 ratio")
    for r in sorted(res, key=lambda r: -(r["H"]["ED1_ratio"] or 0)):
        f = lambda x: f"{x:6.2f}" if x is not None else "  n/a "
        print(f"{r['name'][:42]:42s}  {r['H']['ED0']:.4f} {f(r['H']['ED0_ratio'])} {r['H']['ED1']:.4f} {f(r['H']['ED1_ratio'])} | {r['V']['ED0']:.4f} {f(r['V']['ED0_ratio'])} {r['V']['ED1']:.4f} {f(r['V']['ED1_ratio'])}")
    mx = lambda t: max(r[t]["ED1_ratio"] or 0 for r in nat)
    pred = {f"P1_H_ED1_above_all_natural": all(D[v]["H"]["ED1_ratio"] > mx("H") for v in ("VMS ZL", "VMS own OCR")),
            f"P2_V_ED1_above_all_natural": all(D[v]["V"]["ED1_ratio"] > mx("V") for v in ("VMS ZL", "VMS own OCR")),
            "P3_generators_ratios_above_1": all(D[g][t]["ED1_ratio"] > 1 for g in ("gen: Gemini generator (defaults)", "gen: Timm & Schinner shipped") for t in "HV")}
    print("natural max ED1 ratio H", round(mx("H"), 2), "V", round(mx("V"), 2)); print("predictions", pred)
    json.dump(dict(rows=res, predictions=pred), open(R / "data/out_near_repeats.json", "w"), indent=1, default=float)

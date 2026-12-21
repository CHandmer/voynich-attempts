"""Pre-registered (NOTES 2026-11-23): near-repeat (ED1/ED0) clustering within line and within page vs a cross-page null, page-bootstrap CIs. -> data/out_near_cluster.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from near_repeats import ed1
def page_counts(pages, seed=0):
    """per page: [n_line_pairs, ed1_line, ed0_line, n_page_pairs, ed1_page, ed0_page, n_null, ed1_null, ed0_null]"""
    rng = random.Random(seed); out = []
    for pi, p in enumerate(pages):
        c = np.zeros(9)
        for li, l in enumerate(p):
            for i in range(len(l)):
                for j in range(i + 1, len(l)):
                    a, b = l[i], l[j]; c[0] += 1; c[1] += len(a) > 1 and len(b) > 1 and ed1(a, b); c[2] += a == b
            for l2 in p[li + 1:]:
                for a in l:
                    for b in l2: c[3] += 1; c[4] += len(a) > 1 and len(b) > 1 and ed1(a, b); c[5] += a == b
        for l in p:                                         # null: each word paired with words of a random line on another page
            for a in l:
                q = pages[rng.choice([k for k in range(len(pages)) if k != pi]) if len(pages) > 1 else pi]; l2 = q[rng.randrange(len(q))]
                for b in l2: c[6] += 1; c[7] += len(a) > 1 and len(b) > 1 and ed1(a, b); c[8] += a == b
        out.append(c)
    return np.array(out)
def analyse(a):
    name, pages = a; pages = [[l for l in p if l] for p in pages]; pages = [p for p in pages if len(p) >= 2]; M = page_counts(pages)
    def rat(m):
        s = m.sum(0); nl = s[7] / s[6]; nl0 = s[8] / s[6]
        return dict(line_ED1=(s[1] / s[0]) / nl, page_ED1=(s[4] / s[3]) / nl, line_ED0=(s[2] / s[0]) / nl0 if nl0 else None, page_ED0=(s[5] / s[3]) / nl0 if nl0 else None)
    est = rat(M); rng = np.random.default_rng(0); bs = [rat(M[rng.integers(0, len(M), len(M))]) for _ in range(200)]
    for k in ("line_ED1", "page_ED1"): est[k + "_ci"] = [float(np.percentile([b[k] for b in bs], 5)), float(np.percentile([b[k] for b in bs], 95))]
    est["name"] = name; return est
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW, key_invariant as KI, verse_followup as VF, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    T = [("VMS ZL", [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]), ("VMS own OCR", [GW.OWN[k] for k in sorted(GW.OWN)])]
    C = load_comparison_corpora(min_tokens=20000)
    for k in C: T.append((k, list(GW.wrap([C[k][1][:35000]], 0).values())))
    for nm, pre_, bk in (("verse: Ovid Met I-VIII", "met", range(1, 9)), ("verse: Ovid Met IX-XV", "met", range(9, 16)), ("verse: Vergil", "aen", range(1, 9)), ("verse: Lucan", "luc", range(1, 9)), ("verse: Statius", "theb", range(1, 9))):
        L, c = [], 0
        for l in VF.lines_of(pre_, bk):
            L.append(l); c += len(l)
            if c >= 35000: break
        T.append((nm, list(KI.paginate(L).values())))
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T.append(("gen: Timm & Schinner shipped", [timm[i:i + 29] for i in range(0, len(timm), 29)])); P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42); T.append(("gen: Gemini generator", [ls for _, _, ls in sp]))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(analyse, T))
    D = {r["name"]: r for r in res}; nat = [r for r in res if not r["name"].startswith(("VMS", "gen:"))]
    for r in sorted(res, key=lambda r: -r["line_ED1"]):
        print(f"{r['name'][:40]:40s} line ED1 {r['line_ED1']:.2f} [{r['line_ED1_ci'][0]:.2f},{r['line_ED1_ci'][1]:.2f}] page ED1 {r['page_ED1']:.2f} [{r['page_ED1_ci'][0]:.2f},{r['page_ED1_ci'][1]:.2f}] | line ED0 {r['line_ED0'] or 0:.2f} page ED0 {r['page_ED0'] or 0:.2f}")
    pr = {k: all(D[v][k + "_ci"][0] > max(n[k + "_ci"][1] for n in nat) for v in ("VMS ZL", "VMS own OCR")) for k in ("line_ED1", "page_ED1")}
    print("natural max upper CI: line", round(max(n["line_ED1_ci"][1] for n in nat), 2), "page", round(max(n["page_ED1_ci"][1] for n in nat), 2)); print("prediction (VMS-specific clustering):", pr)
    json.dump(dict(rows=res, predictions=pr), open(R / "data/out_near_cluster.json", "w"), indent=1, default=float)

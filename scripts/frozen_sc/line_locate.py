"""Pre-registered (NOTES 2026-11-23): where does the line-edge effect live? T1 paragraph lines, T2 trimmed lines, T3 lag-3 dependency across vs within lines.
-> data/out_line_locate.json"""
import sys, json, pathlib, random, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path(__file__).resolve().parent; R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(G)]; sys.path += [str(R / "scripts"), str(R)]
def lp(pages):
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    words = [w for _, _, ls in pages for l in ls for w in l]; sm = fit_mdl_slots(words, max_affix=3, n_iter=8, seed=0); sc = evaluate_mdl_slot_channels(pages, sm, seed=0)
    return float(sc["I_P_linepos"]), float(sc["I_S_linepos"])
def mi(a, b):
    n = len(a); ca = collections.Counter(a); cb = collections.Counter(b); cab = collections.Counter(zip(a, b))
    return sum(v / n * np.log2(v * n / (ca[x] * cb[y])) for (x, y), v in cab.items())
def mi_c(pairs, rng):
    a = [p[0] for p in pairs]; b = [p[1] for p in pairs]; base = []
    for _ in range(50): bb = b[:]; rng.shuffle(bb); base.append(mi(a, bb))
    return mi(a, b) - float(np.mean(base))
def t3(paras, seed=0):
    """paras: list of paragraphs, each a list of lines (word lists). Returns MI_across, MI_within, R and bootstrap CIs."""
    c = collections.Counter(w for p in paras for l in p for w in l); top = {w for w, _ in c.most_common(30)}; f = lambda w: w if w in top else "_"
    units = []                                    # per line: (within pairs, across pairs to the next line)
    for p in paras:
        for i, l in enumerate(p):
            wi = [(f(l[j]), f(l[j + 3])) for j in range(1, len(l) - 4)] if len(l) >= 6 else []
            ac = [(f(l[-2]), f(p[i + 1][1]))] if i + 1 < len(p) and len(l) >= 4 and len(p[i + 1]) >= 4 else []
            units.append((wi, ac))
    rng = random.Random(seed)
    def est(us): W = [x for u in us for x in u[0]]; A = [x for u in us for x in u[1]]; mw, ma = mi_c(W, rng), mi_c(A, rng); return ma, mw, len(A), len(W)
    ma, mw, nA, nW = est(units); bs = []
    for _ in range(200): bs.append(est([units[rng.randrange(len(units))] for _ in units])[:2])
    bs = np.array(bs); Rb = bs[:, 0] / np.where(np.abs(bs[:, 1]) < 1e-9, np.nan, bs[:, 1])
    q = lambda x: [float(np.nanpercentile(x, 5)), float(np.nanpercentile(x, 95))]
    return dict(MI_across=ma, MI_within=mw, R=ma / mw if abs(mw) > 1e-9 else None, n_across=nA, n_within=nW, ci_across=q(bs[:, 0]), ci_within=q(bs[:, 1]), ci_R=q(Rb))
def trim(pages): return [(k, s, [l[1:-1] for l in ls if len(l) >= 6]) for k, s, ls in pages]
def analyse(name, kind, paras):
    """paras: list of (page, paragraphs); lines grouped by paragraph."""
    pages = [(k, "x", [l for p in ps for l in p]) for k, ps in paras]
    r = dict(name=name, kind=kind, LP_all=lp(pages), LP_trim=lp(trim(pages)), T3=t3([p for _, ps in paras for p in ps]))
    return r
def job(a):
    name, kind = a
    import noneu_invariant as NE, genre_wordorder as GW, key_invariant as KI, freq_align as F
    if kind == "wrapped":
        if name == "Latin herbal":
            C = F.M.corpora(10 ** 6); k = next(k for k in C if "lat_med_herbal" in k); words = [w for l in F.chunk(F.GS.clean(C[k])) for w in l]
        else: words = [w for l in F.bible_lines(name.split()[1]) for w in l]
        pg = GW.wrap([words[:35000]], 0); return analyse(name, kind, [(k, [v]) for k, v in pg.items()])          # one paragraph per page
    src = dict((n, L) for n, _, L in NE.sources() if n == name); k, L, n = NE.cap("lines", src[name]); pg = KI.paginate(L)
    return analyse(name, kind, [(k2, [v]) for k2, v in pg.items()])
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    def zl_paras(drop_first=False, drop_last=False):
        out = []
        for f in ZL:
            ps, cur = [], []
            for l in f.loci:
                if l.locus_type != "P" or not l.words: continue
                if l.is_para_start and cur: ps.append(cur); cur = []
                cur.append((l.words, l.is_para_start, l.is_para_end))
            if cur: ps.append(cur)
            keep = [[w for w, a, b in p if not (drop_first and a) and not (drop_last and b)] for p in ps]
            out.append((f.folio_id, [p for p in keep if p]))
        return out
    res = {}
    T1 = {}
    for tag, df, dl in (("all", 0, 0), ("no_para_first", 1, 0), ("no_para_first_last", 1, 1)):
        T1[tag] = lp([(k, "x", [l for p in ps for l in p]) for k, ps in zl_paras(df, dl)])
    res["T1"] = T1; print("T1", T1, flush=True)
    jobs = [("Bible Latin", "wrapped"), ("Bible Italian", "wrapped"), ("Bible German", "wrapped"), ("Latin herbal", "wrapped"),
            ("Sanskrit Rgveda", "lines"), ("Sanskrit Rajanighantu (plant lexicon)", "lines"), ("Sanskrit Astangahrdaya (Ayurveda)", "lines")]
    with ProcessPoolExecutor(7) as ex:
        fut = [ex.submit(job, j) for j in jobs]; vz = analyse("VMS ZL", "vms", zl_paras()); ctl = [f.result() for f in fut]
    import genre_wordorder as GW
    vo = dict(name="VMS own OCR (no paragraph flags)", kind="vms", LP_all=lp([(k, "x", v) for k, v in GW.OWN.items()]), LP_trim=lp(trim([(k, "x", v) for k, v in GW.OWN.items()])))
    rows = ctl + [vz, vo]; res["rows"] = rows
    for r in rows:
        t = r.get("T3")
        print(f"{r['kind']:7s} {r['name'][:38]:38s} LP_P/S {r['LP_all'][0]:.4f}/{r['LP_all'][1]:.4f} trimmed {r['LP_trim'][0]:.4f}/{r['LP_trim'][1]:.4f}"
              + (f" | T3 across {t['MI_across']:+.4f} {np.round(t['ci_across'],4)} within {t['MI_within']:+.4f} {np.round(t['ci_within'],4)} R {t['R'] if t['R'] is None else round(t['R'],2)} CI {np.round(t['ci_R'],2)} (n {t['n_across']}/{t['n_within']})" if t else ""), flush=True)
    W = [r for r in ctl if r["kind"] == "wrapped"]; U = [r for r in ctl if r["kind"] == "lines"]; t = vz["T3"]
    wR = [r["T3"]["R"] for r in W if r["T3"]["R"] is not None]; uR = [r["T3"]["R"] for r in U if r["T3"]["R"] is not None]; wmax = max(r["LP_trim"][0] for r in W)
    void = t["ci_within"][0] <= 0
    E = vz["LP_trim"][0] < 0.021 and (not void) and t["ci_R"][1] >= min(wR) and t["ci_R"][0] <= max(wR)
    Uf = vz["LP_trim"][0] >= wmax + 0.021 or ((not void) and t["ci_R"][1] < min(wR) and t["ci_R"][1] >= min(uR) and t["ci_R"][0] <= max(uR))
    res["verdict"] = dict(T3_void=void, E_favoured=bool(E), U_favoured=bool(Uf), wrapped_R=wR, lines_R=uR, wrapped_trim_LP_P_max=wmax)
    print("verdict", res["verdict"]); json.dump(res, open(R / "data/out_line_locate.json", "w"), indent=1, default=float)

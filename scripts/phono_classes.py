"""Pre-registered (NOTES 2026-11-24): labelled phonotactics. Part 1: sound-class adjacency table across 103 WikiPron languages.
Part 2: glyph-to-class search against the cross-language model, with recovery and discrimination gates, then the VMS. Run with python -I.
-> data/out_phono_classes.json"""
import sys, json, pathlib, random, math, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import phonotactics as PH
CL = "VGHNLPAF"; COARSE = {"V": "V", "G": "S", "N": "S", "L": "S", "P": "O", "A": "O", "F": "F", "H": "F"}; K4 = "VSOF"
SON = {"P": 0, "A": 0, "F": 1, "H": 1, "N": 2, "L": 3, "G": 4}
_ft = None; _cache = {}
def seg_info(seg):
    """-> (class, place, base) or None."""
    global _ft
    if seg in _cache: return _cache[seg]
    if _ft is None:
        import panphon; _ft = panphon.FeatureTable()
    base = "".join(ch for ch in seg if ch not in "ːˑ")
    out = None
    if seg[:1] in "hɦʔ": out = ("H", "LAR", base)
    else:
        v = _ft.word_to_vector_list(seg, numeric=True)
        if v:
            f = dict(zip(_ft.names, v[0]))
            if f["syl"] == 1: c = "V"
            elif f["nas"] == 1: c = "N"
            elif f["cons"] == -1 and f["son"] == 1: c = "G"
            elif f["son"] == 1: c = "L"
            elif f["delrel"] == 1 or (len(v) > 1 and dict(zip(_ft.names, v[1]))["cont"] == 1): c = "A"
            elif f["cont"] == -1: c = "P"
            else: c = "F"
            pl = "LAB" if f["lab"] == 1 else "COR" if f["cor"] == 1 else "DOR" if (f["hi"] == 1 or f["back"] == 1) else "OTH"
            out = (c, pl, base)
    _cache[seg] = out; return out

def part1(words):
    """words: list of IPA segment tuples -> per-language stats."""
    n_all = n_ok = 0; cw = []
    for w in words:
        inf = [seg_info(s) for s in w]; n_all += len(inf); inf = [x for x in inf if x]; n_ok += len(inf)
        if inf: cw.append(inf)
    big = collections.Counter();
    for w in cw:
        s = ["#"] + [x[0] for x in w] + ["#"]
        for a, b in zip(s, s[1:]): big[(a, b)] += 1
    N = sum(big.values()); pa = collections.Counter(); pb = collections.Counter()
    for (a, b), v in big.items(): pa[a] += v; pb[b] += v
    S = ["#"] + list(CL); oe = {}
    for a in S:
        for b in S:
            if a == "#" and b == "#": continue
            e = pa[a] * pb[b] / N
            if e >= 5: oe[a + b] = math.log2((big[(a, b)] + 0.5) / e)
    # OCP-place and identical consonants among adjacent consonant pairs
    cc = [(x, y) for w in cw for x, y in zip(w, w[1:]) if x[0] not in "VG" and y[0] not in "VG"]
    pl1 = collections.Counter(x[1] for x, y in cc); pl2 = collections.Counter(y[1] for x, y in cc); n = len(cc)
    same = sum(x[1] == y[1] for x, y in cc); esame = sum(pl1[p] * pl2[p] for p in pl1) / n if n else 0
    b1 = collections.Counter(x[2] for x, y in cc); b2 = collections.Counter(y[2] for x, y in cc)
    ident = sum(x[2] == y[2] for x, y in cc); eident = sum(b1[p] * b2[p] for p in b1) / n if n else 0
    ini = [(w[0][0], w[1][0]) for w in cw if len(w) >= 2 and w[0][0] not in "V" and w[1][0] not in "V"]
    rise = [SON[a] < SON[b] for a, b in ini if a in SON and b in SON]
    P = np.zeros((5, 5)); ix = {c: i for i, c in enumerate(K4 + "#")}
    for (a, b), v in big.items(): P[ix[COARSE.get(a, "#")], ix[COARSE.get(b, "#")]] += v
    return dict(coverage=n_ok / max(n_all, 1), oe=oe, ocp_place=math.log2((same + .5) / (esame + .5)) if n else None, ident=math.log2((ident + .5) / (eident + .5)) if n else None,
                n_cc=n, rising_onset=float(np.mean(rise)) if rise else None, n_onset_cc=len(rise), coarse=P.tolist())

# ---------- part 2: assignment search ----------
def counts(words):
    syms = sorted({s for w in words for s in w}); ix = {s: i for i, s in enumerate(syms)}; n = len(syms); M = np.zeros((n + 1, n + 1))
    for w in words:
        s = [n] + [ix[c] for c in w] + [n]
        for a, b in zip(s, s[1:]): M[a, b] += 1
    return syms, M / M.sum()
def fit(M, W, restarts=30, seed=0):
    n = M.shape[0] - 1; rng = np.random.default_rng(seed); res = []
    for r in range(restarts):
        a = np.append(rng.integers(0, 4, n), 4)
        def G(a): return float((M * W[a][:, a]).sum())
        g = G(a); improved = True
        while improved:
            improved = False
            for i in rng.permutation(n):
                best_c, best_g = a[i], g
                for c in range(4):
                    if c == a[i]: continue
                    old = a[i]; a[i] = c; gc = G(a); a[i] = old
                    if gc > best_g + 1e-12: best_c, best_g = c, gc
                if best_c != a[i]: a[i] = best_c; g = best_g; improved = True
        res.append((g, a[:-1].copy()))
    res.sort(key=lambda t: -t[0]); return res
def Wmat(T, q): return np.log2(np.maximum(T, 1e-9)) - np.log2(np.maximum(q, 1e-9))[None, :]
def shuffles(words, k=5, seed=0):
    rng = random.Random(seed); return [[tuple(rng.sample(list(w), len(w))) for w in words] for _ in range(k)]
def excess(words, W, seed=0):
    syms, M = counts(words); r = fit(M, W, seed=seed); gs = [fit(counts(s)[1], W, restarts=10, seed=seed + 1 + i)[0][0] for i, s in enumerate(shuffles(words, seed=seed))]
    return dict(G=r[0][0], G_shuf=float(np.mean(gs)), excess=r[0][0] - float(np.mean(gs)), syms=syms, best=r[0][1].tolist(),
                agree=[float(np.mean([x[1][i] == r[0][1][i] for x in r[:10]])) for i in range(len(syms))])
def verbose(words, seed):
    rng = random.Random(seed); m = {}
    def code(s):
        if s not in m: m[s] = (f"v{rng.randrange(20)}", f"v{rng.randrange(20)}")
        return m[s]
    return [tuple(x for s in w for x in code(s)) for w in words]
HAND = {**{c: "V" for c in "aeiouyäöüáéíóúàèìòùâêîôûıõåæø"}, **{c: "O" for c in "pbtdkgcq"}, **{c: "F" for c in "fvszxhşçğßšžćč"}, **{c: "S" for c in "mnñlrjwŋ"}}

def job_lang(row):
    f, n, name, script = row; iso = f[:3]; lx = PH.lexicon(f)
    return dict(iso=iso, name=name, script=script.split(" / ")[0], family=PH.FAM.get(iso, "?"), p1=part1([b for a, b in lx]))
def model(langs, exclude=None):
    fam = collections.defaultdict(list)
    for x in langs:
        if x["family"] != exclude and x["p1"]["coverage"] >= 0.95: fam[x["family"]].append(np.array(x["p1"]["coarse"]))
    P = np.mean([np.mean([m / m.sum() for m in ms], 0) for ms in fam.values()], 0); T = P / P.sum(1, keepdims=True); q = P.sum(0); return Wmat(T, q)
def job_fit(a):
    kind, key, words, W, truth = a
    r = excess(words, W)
    if truth is not None:
        tc = collections.Counter(s for w in words for s in w); ok = tot = okv = 0
        for i, s in enumerate(r["syms"]):
            t = truth.get(s)
            if t is None: continue
            tot += tc[s]; ok += tc[s] * (K4[r["best"][i]] == t); okv += tc[s] * ((K4[r["best"][i]] == "V") == (t == "V"))
        r["acc"] = ok / tot if tot else None; r["accV"] = okv / tot if tot else None
    return kind, key, r

if __name__ == "__main__":
    pick = [l.rstrip("\n").split("\t") for l in open(PH.WP / "pick.txt")]
    with ProcessPoolExecutor(6) as ex: L = list(ex.map(job_lang, pick))
    good = [x for x in L if x["p1"]["coverage"] >= 0.95]; print("languages with coverage >= 0.95:", len(good), "of", len(L), flush=True)
    # part 1 summary
    fams = collections.defaultdict(list)
    for x in good: fams[x["family"]].append(x)
    keys = sorted({k for x in good for k in x["p1"]["oe"]}); tab = {}
    for k in keys:
        v = [x["p1"]["oe"][k] for x in good if k in x["p1"]["oe"]]
        fm = [np.median([x["p1"]["oe"][k] for x in xs if k in x["p1"]["oe"]]) for xs in fams.values() if any(k in x["p1"]["oe"] for x in xs)]
        if len(v) < 20: continue
        neg = float(np.mean(np.array(v) < 0)); fneg = float(np.mean(np.array(fm) < 0))
        tab[k] = dict(n=len(v), median=float(np.median(v)), fam_median=float(np.median(fm)), share_under=neg, fam_share_under=fneg, n_fam=len(fm),
                      universal=("avoided" if neg >= .9 and fneg >= .9 else "favoured" if neg <= .1 and fneg <= .1 else None))
    extra = {k: dict(median=float(np.median([x["p1"][k] for x in good if x["p1"][k] is not None])), share_under=float(np.mean([x["p1"][k] < 0 for x in good if x["p1"][k] is not None])))
             for k in ("ocp_place", "ident")}
    extra["rising_onset"] = dict(median=float(np.median([x["p1"]["rising_onset"] for x in good if x["p1"]["rising_onset"] is not None and x["p1"]["n_onset_cc"] >= 30])),
                                 n=sum(x["p1"]["rising_onset"] is not None and x["p1"]["n_onset_cc"] >= 30 for x in good))
    print(json.dumps({k: v for k, v in tab.items() if v["universal"]}, indent=0)); print(json.dumps(extra), flush=True)
    # part 2: gates
    jobs = []
    for x in good:
        f = [r for r in pick if r[0][:3] == x["iso"]][0][0]; lx = PH.lexicon(f); W = model(good, exclude=x["family"])
        words = [tuple(s for s in b if seg_info(s)) for a, b in lx]; words = [w for w in words if w]
        truth = {s: COARSE[seg_info(s)[0]] for w in words for s in w}
        jobs.append(("ipa", x["iso"], words, W, truth)); jobs.append(("verbose", x["iso"], verbose(words, 1), W, None))
        if x["iso"] in ("fin", "tur", "spa", "ita", "ind", "tgl"): jobs.append(("orth", x["iso"], [a for a, b in lx], W, HAND))
    Wall = model(good)
    import info_ledger as IL
    pg = IL.get("VMS")
    for name, inv in [("VMS", t) for t in PH.INV] + [("VMS A", "T2"), ("VMS B", "T2")]:
        U = sorted(PH.INV[inv], key=len, reverse=True); ws = PH.vms_types(pg, None if name == "VMS" else name[-1])
        jobs.append(("vms", f"{name} {inv}", [tuple(PH.toks(w, U)) for w in ws], Wall, None))
    for g in ("gen:Timm", "gen:Gemini"):
        U = sorted(PH.INV["T2"], key=len, reverse=True); jobs.append(("gen", g, [tuple(PH.toks(w, U)) for w in PH.vms_types(IL.get(g))], Wall, None))
    with ProcessPoolExecutor(6) as ex: F = list(ex.map(job_fit, jobs))
    res = collections.defaultdict(dict)
    for kind, key, r in F: res[kind][key] = r
    ipa = res["ipa"]; acc = [r["acc"] for r in ipa.values()]; accV = [r["accV"] for r in ipa.values()]
    gateR = bool(np.mean(np.array(acc) >= .7) >= .8 and np.mean(np.array(accV) >= .9) >= .8)
    disc = [ipa[k]["excess"] > res["verbose"][k]["excess"] for k in ipa]; gateD = bool(np.mean(disc) >= .8)
    ex_l = np.array([r["excess"] for r in ipa.values()])
    summ = dict(gateR=gateR, acc_median=float(np.median(acc)), share_acc07=float(np.mean(np.array(acc) >= .7)), share_accV09=float(np.mean(np.array(accV) >= .9)),
                gateD=gateD, share_beats_verbose=float(np.mean(disc)), lang_excess=[float(ex_l.min()), float(np.median(ex_l)), float(ex_l.max())],
                verbose_excess_median=float(np.median([r["excess"] for r in res["verbose"].values()])),
                orth={k: (round(r["acc"], 3), round(r["accV"], 3), round(r["excess"], 3)) for k, r in res["orth"].items()})
    if gateR and gateD:
        summ["vms"] = {k: dict(excess=r["excess"], pct=float((ex_l < r["excess"]).mean()), classes={s: (K4[c], round(ag, 2)) for s, c, ag in zip(r["syms"], r["best"], r["agree"])}) for k, r in res["vms"].items()}
        summ["gen"] = {k: dict(excess=r["excess"], pct=float((ex_l < r["excess"]).mean())) for k, r in res["gen"].items()}
    print(json.dumps(summ, indent=1))
    json.dump(dict(part1=dict(table=tab, extra=extra, langs=[dict(iso=x["iso"], name=x["name"], family=x["family"], coverage=x["p1"]["coverage"], ocp_place=x["p1"]["ocp_place"], ident=x["p1"]["ident"], rising_onset=x["p1"]["rising_onset"]) for x in L]),
                   part2=dict(summary=summ, fits={k: {kk: {a: b for a, b in vv.items()} for kk, vv in v.items()} for k, v in res.items()})), open(D / "out_phono_classes.json", "w"), indent=1, default=float)

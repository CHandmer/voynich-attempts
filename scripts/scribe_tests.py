"""Pre-registered (NOTES 2026-11-22): T1 copying slips, T2 continuity across scribe changes, T3 scribe-1 drift gradual vs quire steps.
-> data/out_scribe_tests.json"""
import sys, json, random, pathlib, collections, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import core_syllable as CS, multilang_stats as M, ga_scheme as GS
from genre_wordorder import OWN
META = {str(p["i"]).zfill(3): p for p in json.load(open(R / "site/data/pages.json"))}
KEYS = [k for k in sorted(OWN) if k in META]
def writer(words_all, lam, salt):
    c = collections.Counter(words_all); al = sorted(set("".join(c))); cache = {}
    def var(w):
        if w not in cache:
            rng = random.Random(zlib.crc32(w.encode()) * 7 + int(lam) + 1000003 * salt); k = max(1, int(round(lam * np.log1p(c.get(w, 1))))); vs = []
            for _ in range(k):
                i = rng.randrange(len(w) + 1); op = rng.random()
                if op < 0.4 and i < len(w): x = w[:i] + rng.choice(al) + w[i + 1:]
                elif op < 0.7 and len(w) > 2 and i < len(w): x = w[:i] + w[i + 1:]
                else: x = w[:i] + rng.choice(al) + w[i:]
                vs.append(x)
            cache[w] = vs
        return cache[w]
    return var
def write(words, var, v, rng): return [(rng.choice(var(w)) if rng.random() < v else w) for w in words]
# ---------------------------------------------------------------- T1
def Dstat(pages, n=3, gap=1):
    d = 0
    for ls in pages.values():
        flat = [(li, i, w) for li, l in enumerate(ls) for i, w in enumerate(l)]; seen = collections.defaultdict(list)
        for j in range(len(flat) - n + 1):
            g = tuple(x[2] for x in flat[j:j + n])
            if len(set(g)) == 1 or any(flat[j + q][0] != flat[j][0] for q in range(n)): continue
            li = flat[j][0]
            if any(j - j0 >= n and li - l0 <= gap for j0, l0 in seen[g]): d += 1
            seen[g].append((j, li))
    return d
def shuf(pages, rng):
    out = {}
    for k, ls in pages.items():
        ws = [w for l in ls for w in l]; rng.shuffle(ws); it = iter(ws); out[k] = [[next(it) for _ in l] for l in ls]
    return out
def slips(words, r, rng):
    out = []
    for w in words:
        out.append(w)
        if rng.random() < r / 1000 and len(out) >= 6: k = rng.randint(3, 6); out += out[-k:]
    return out
def t1_job(a):
    kind, src, r, seed = a; rng = random.Random(seed); var = writer(src, 2, 0); w = write(src, var, .35, rng)
    if r: w = slips(w, r, rng)
    return kind, r, seed, Dstat(CS.lay(w, 34985))
def t1_null(a):
    seed = a; return Dstat(shuf(OWN, random.Random(seed)))
# ---------------------------------------------------------------- T2
def vecs(pages, vocab):
    idx = {w: i for i, w in enumerate(vocab)}; V = {}
    for k, ls in pages.items():
        x = np.zeros(len(vocab))
        for l in ls:
            for w in l:
                if w in idx: x[idx[w]] += 1
        x = np.sqrt(x); V[k] = x / (np.linalg.norm(x) or 1)
    return V
def t2_book(a):
    mode, seed, X, Y = a; rng = random.Random(seed); zs = []
    for b in range(3):
        s1 = rng.randrange(0, len(X) - 4000); first = write(X[s1:s1 + 1900], writer(X, 2, 2 * seed + b * 7), .35, rng)
        if mode == "cont": second_src = X[s1 + 1900:s1 + 3800]
        else: s2 = rng.randrange(0, len(Y) - 2000); second_src = Y[s2:s2 + 1900]
        second = write(second_src, writer(X + Y, 2, 2 * seed + b * 7 + 1), .35, rng)
        P1 = CS.lay(first, len(first)); P2 = CS.lay(second, len(second)); pages = [v for v in P1.values()][:10] + [v for v in P2.values()][:10]
        pg = {i: p for i, p in enumerate(pages)}; cnt = collections.Counter(w for p in pages for l in p for w in l); vocab = [w for w, c in cnt.items() if c >= 3]
        V = vecs(pg, vocab); n1 = min(10, len(P1)); sims = [float(V[i] @ V[i + 1]) for i in range(len(pages) - 1)]
        ref = [s for i, s in enumerate(sims) if i != n1 - 1]; zs.append((sims[n1 - 1] - np.mean(ref)) / (np.std(ref) or 1))
    return mode, float(np.mean(zs))
# ---------------------------------------------------------------- T3
def slopes(x, y, q):
    bg = np.polyfit(x, y, 1)[0]; xd, yd = x.copy(), y.copy()
    for g in set(q):
        m = q == g; xd[m] -= x[m].mean(); yd[m] -= y[m].mean()
    bw = float((xd @ yd) / (xd @ xd)); return float(bg), bw, yd - bw * xd
def classify(x, y, q, rng, B=2000):
    bg, bw, _ = slopes(x, y, q); qs = sorted(set(q)); rs = []
    for _ in range(B):
        pick = [rng.choice(qs) for _ in qs]; ix = np.concatenate([np.where(q == g)[0] for g in pick]); qq = np.concatenate([[f"{g}{j}"] * int((q == g).sum()) for j, g in enumerate(pick)])
        a, b, _ = slopes(x[ix], y[ix], qq)
        if abs(a) > 1e-12: rs.append(b / a)
    lo, hi = np.percentile(rs, [5, 95]); lab = "gradual" if lo > 0.5 else ("steps" if hi < 0.5 else "undetermined"); return bg, bw, bw / bg if bg else np.nan, float(lo), float(hi), lab
def t3_sim(a):
    kind, x, q, bg, a0, sd, seed = a; rng = np.random.default_rng(seed); trend = a0 + bg * x
    if kind == "J":
        trend = trend.copy()
        for g in set(q): m = q == g; trend[m] = trend[m].mean()
    y = trend + rng.normal(0, sd, len(x)); return kind, classify(x, y, q, random.Random(seed), B=300)[-1]
if __name__ == "__main__":
    OUT = {}; C = M.corpora(10 ** 6); LAT = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]); LAT2 = GS.clean(C["Latin (Descartes+Pliny)"])
    TX = CS.texts(); DAL = TX["Dalimil (ces_old)"]
    with ProcessPoolExecutor(8) as ex:
        # T1
        dv = Dstat(OWN); null = list(ex.map(t1_null, range(200))); p = (1 + sum(x >= dv for x in null)) / 201
        jobs = [("lat", LAT, 0, s) for s in range(20)] + [("dal", DAL, 0, s) for s in range(20)] + [("lat", LAT, r, 100 + s) for r in (0.5, 1, 2, 4) for s in range(20)]
        res = list(ex.map(t1_job, jobs)); base = {k: [d for kk, r, s, d in res if kk == k and r == 0] for k in ("lat", "dal")}
        thr = {k: float(np.percentile(v, 95)) for k, v in base.items()}
        power = {r: float(np.mean([d > thr["lat"] for kk, rr, s, d in res if kk == "lat" and rr == r])) for r in (0.5, 1, 2, 4)}
        rstar = next((r for r in (0.5, 1, 2, 4) if power[r] >= 0.8), None)
        # VMS instances
        inst = []
        for k, ls in OWN.items():
            if Dstat({k: ls}): inst.append(k)
        sig = rstar is not None and p < 0.01 and dv > thr["lat"] and dv > thr["dal"]
        OUT["T1"] = dict(D_vms=dv, null_mean=float(np.mean(null)), p=p, noslip={k: dict(mean=float(np.mean(v)), p95=thr[k]) for k, v in base.items()}, power=power, rstar=rstar, valid=rstar is not None, signal=sig, pages_with_instances=inst)
        print(f"T1: D_VMS {dv} | page-shuffle null {np.mean(null):.1f} (p {p:.3f}) | no-slip variant Latin mean {np.mean(base['lat']):.1f} p95 {thr['lat']:.0f}, Dalimil mean {np.mean(base['dal']):.1f} p95 {thr['dal']:.0f}")
        print(f"    power by slip rate per 1000 words {power} -> r* {rstar} | {'VALID' if rstar else 'VOID'} | signal: {sig} | pages with instances {inst}", flush=True)
        # T2
        rows = [(k, META[k]["hand"], META[k]["lang"], META[k]["section"], sum(map(len, OWN[k]))) for k in KEYS]
        cnt = collections.Counter(w for k in KEYS for l in OWN[k] for w in l); vocab = [w for w, c in cnt.items() if c >= 5]; V = vecs({k: OWN[k] for k in KEYS}, vocab)
        pairs = [(a, b, float(V[a[0]] @ V[b[0]])) for a, b in zip(rows, rows[1:]) if a[4] >= 50 and b[4] >= 50]
        ref = [s for a, b, s in pairs if a[1] == b[1] and a[2] == b[2] and a[3] == b[3]]; mu, sd = np.mean(ref), np.std(ref)
        bnd = [(a[0], b[0], a[1], b[1], (s - mu) / sd) for a, b, s in pairs if a[1] != b[1] and a[2] == b[2] and a[3] == b[3]]
        dl = [(a[0], b[0], a[1], b[1], (s - mu) / sd) for a, b, s in pairs if a[1] != b[1] and a[2] != b[2] and a[3] == b[3]]
        T = float(np.mean([z for *_, z in bnd])); bk = list(ex.map(t2_book, [(m, s, LAT, LAT2) for m in ("cont", "diff") for s in range(200)]))
        Tc = [t for m, t in bk if m == "cont"]; Td = [t for m, t in bk if m == "diff"]; c5, d95 = float(np.percentile(Tc, 5)), float(np.percentile(Td, 95))
        valid2 = c5 > d95; verdict = ("continuous" if T >= c5 and T > d95 else "separate material" if T < c5 and T <= d95 else "undetermined") if valid2 else "cannot be decided with 3 boundaries"
        OUT["T2"] = dict(T=T, boundaries=bnd, difflang_boundaries=dl, ref_mean=mu, ref_sd=sd, cont_p5=c5, diff_p95=d95, cont_mean=float(np.mean(Tc)), diff_mean=float(np.mean(Td)), valid=valid2, verdict=verdict)
        print(f"\nT2: same-language hand changes {[(a, b, h1 + '->' + h2, round(z, 2)) for a, b, h1, h2, z in bnd]} -> T {T:.2f}")
        print(f"    different-language hand changes, same section (descriptive): mean z {np.mean([z for *_, z in dl]):.2f} (n {len(dl)})")
        print(f"    controls: continue-same-text T mean {np.mean(Tc):.2f} (p5 {c5:.2f}); different-text T mean {np.mean(Td):.2f} (p95 {d95:.2f}) | gate {'VALID' if valid2 else 'FAILED'} | verdict: {verdict}", flush=True)
        # T3
        h1 = [r for r in rows if r[1] == "1" and r[4] >= 50]; x = np.arange(len(h1), dtype=float); q = np.array([META[r[0]]["quire"] for r in h1]); OUT["T3"] = {}
        for feat, f in (("eo", lambda w: "eo" in w), ("e", lambda w: "e" in w)):
            y = np.array([np.mean([f(w) for l in OWN[r[0]] for w in l]) for r in h1]); rng = random.Random(0)
            bg, bw, ratio, lo, hi, lab = classify(x, y, q, rng); perm = [np.polyfit(x, rng.sample(list(y), len(y)), 1)[0] for _ in range(2000)]; pp = (1 + sum(abs(b) >= abs(bg) for b in perm)) / 2001
            _, _, res_ = slopes(x, y, q); sdr = float(np.std(res_)); a0 = float(np.polyfit(x, y, 1)[1])
            sims = list(ex.map(t3_sim, [(k, x, q, bg, a0, sdr, s) for k in ("G", "J") for s in range(200)]))
            accG = np.mean([l == "gradual" for k, l in sims if k == "G"]); accJ = np.mean([l == "steps" for k, l in sims if k == "J"]); valid3 = accG >= 0.8 and accJ >= 0.8
            qm = {g: float(y[q == g].mean()) for g in dict.fromkeys(q)}
            OUT["T3"][feat] = dict(b_global=bg, b_within=bw, ratio=ratio, ci=[lo, hi], label=lab, perm_p=pp, control_G=float(accG), control_J=float(accJ), valid=bool(valid3), quire_means=qm, n_pages=len(h1))
            print(f"\nT3 [{feat}]: hand-1 pages {len(h1)}; global slope {bg:.5f}/page (perm p {pp:.4f}); within-quire {bw:.5f}; ratio {ratio:.2f} CI [{lo:.2f}, {hi:.2f}] -> {lab}")
            print(f"    controls: gradual recovered {accG:.2f}, steps recovered {accJ:.2f} -> {'VALID' if valid3 else 'VOID'} | quire means in binding order {({g: round(v, 3) for g, v in qm.items()})}", flush=True)
    json.dump(OUT, open(D / "out_scribe_tests.json", "w"), indent=1, default=float)

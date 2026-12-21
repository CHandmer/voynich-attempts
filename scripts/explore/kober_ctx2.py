# POST-HOC control (2026-12-13): baseline conditions on the last TWO stem glyphs; stems need >= 3 units.
"""Registered 2026-12-13 (NOTES, "Kober-style internal analysis"; Casey: study the VMS on its own terms). CPU only, VMS (ZL) only.
Q1 paradigm classes: does a word's STEM predict its ENDING beyond the stem's last glyph? Q2 agreement: do adjacent words' endings
co-vary beyond a within-line shuffle and beyond last-glyph/first-glyph boundary coupling? -> reports/kober_ctx2.json"""
import sys, json, math, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB, core_syllable as CS
R = HERE.parents[1]; OUT = R / "reports/kober_ctx2.json"; K = 12; A = 0.5
def units(w):
    g, i = [], 0
    while i < len(w): u = next((u for u in CS.UNITS if w.startswith(u, i)), w[i]); g.append(u); i += len(u)
    return tuple(g)
def split(w, e):
    g = units(w); return ("".join(g[:-e]), "".join(g[-e:]), g[-e - 2] + "|" + g[-e - 1]) if len(g) >= e + 3 else None
def logloss(test, prob): return -np.mean([math.log2(prob(*x)) for x in test])
def boot(a, b, B=1000):   # paired bootstrap over tokens of (a - b) per-token loss
    d = np.asarray(a) - np.asarray(b); i = np.random.default_rng(0).integers(0, len(d), (B, len(d))); return [round(float(np.percentile(d[i].mean(1), q)), 4) for q in (2.5, 97.5)]
if __name__ == "__main__":
    P = RB.load(R / "data/raw/ZL3b-n.txt"); pages = sorted(P); fitp = set(pages[0::2]); res = {"n_pages": len(pages)}
    for e in (1, 2, 3):
        tok = {s: [x for p in pages if (p in fitp) == (s == "fit") for l in P[p] for w in l if (x := split(w, e))] for s in ("fit", "held")}
        E = collections.Counter(x[1] for x in tok["fit"]); ends = [x for x, c in E.most_common() if c >= 20]; V = len(ends) + 1
        def en(x): return x if x in set(ends) else "_"
        # baseline: P(ending | last stem glyph)
        LG = collections.defaultdict(collections.Counter)
        for s, x, g in tok["fit"]: LG[g][en(x)] += 1
        pg = lambda s, x, g: (LG[g][en(x)] + A) / (sum(LG[g].values()) + A * V)
        # stem classes: stems with >= 30 fit tokens clustered by ending profile (KMeans on sqrt profiles), others fall back to baseline
        ST = collections.defaultdict(collections.Counter)
        for s, x, g in tok["fit"]: ST[s][en(x)] += 1
        big = [s for s in ST if sum(ST[s].values()) >= 30]; idx = {x: i for i, x in enumerate(ends + ["_"])}
        X = np.array([[math.sqrt(ST[s][x] / sum(ST[s].values())) for x in ends + ["_"]] for s in big])
        rng = np.random.default_rng(0); C = X[rng.choice(len(X), min(K, len(X)), replace=False)]
        for _ in range(50): lab = ((X[:, None] - C[None]) ** 2).sum(2).argmin(1); C = np.array([X[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(len(C))])
        cls = dict(zip(big, lab)); CL = collections.defaultdict(collections.Counter)
        for s, x, g in tok["fit"]:
            if s in cls: CL[(cls[s], g)][en(x)] += 1
        def pc(s, x, g):
            if s not in cls: return pg(s, x, g)
            c = CL[(cls[s], g)]; return (c[en(x)] + 5 * pg(s, x, g)) / (sum(c.values()) + 5)
        def ps(s, x, g):   # stem-specific (upper reference)
            c = ST[s]; return (c[en(x)] + 5 * pg(s, x, g)) / (sum(c.values()) + 5) if s in ST else pg(s, x, g)
        H = tok["held"]; lg = [-math.log2(pg(*x)) for x in H]; lc = [-math.log2(pc(*x)) for x in H]; ls = [-math.log2(ps(*x)) for x in H]
        q1 = dict(n_held=len(H), endings=len(ends), stems_classified=len(big), share_tokens_classified=round(float(np.mean([x[0] in cls for x in H])), 3),
                  bits_lastglyph=round(float(np.mean(lg)), 4), bits_class=round(float(np.mean(lc)), 4), bits_stem=round(float(np.mean(ls)), 4),
                  class_gain=round(float(np.mean(lg) - np.mean(lc)), 4), class_gain_ci=boot(lg, lc), stem_gain=round(float(np.mean(lg) - np.mean(ls)), 4), stem_gain_ci=boot(lg, ls),
                  classes={int(k): dict(n_stems=int((lab == k).sum()), top_endings=[ends[j] if j < len(ends) else "_" for j in np.argsort(-C[k])[:4]], example_stems=[s for s in big if cls[s] == k][:6]) for k in range(len(C))})
        # Q2 agreement: excess MI between adjacent endings (held pages), within-line shuffle null; and controlling boundary glyphs
        def pairs(lines):
            out = []
            for l in lines:
                xs = [split(w, e) for w in l]
                for a, b, wa, wb in zip(xs, xs[1:], l, l[1:]):
                    if a and b: out.append((en(a[1]), en(b[1]), units(wa)[-1], units(wb)[0]))
            return out
        def mi(pr, f):
            c = collections.Counter(f(p) for p in pr); n = sum(c.values()); a = collections.Counter(); b = collections.Counter()
            for (x, y), k in c.items(): a[x] += k; b[y] += k
            return sum(k / n * math.log2(k * n / (a[x] * b[y])) for (x, y), k in c.items())
        HL = [l for p in pages if p not in fitp for l in P[p]]; pr = pairs(HL); r = random.Random(1)
        sh = [pairs([r.sample(l, len(l)) for l in HL]) for _ in range(20)]
        ee = mi(pr, lambda p: (p[0], p[1])); ee0 = [mi(s, lambda p: (p[0], p[1])) for s in sh]
        bb = mi(pr, lambda p: (p[2], p[3])); bb0 = [mi(s, lambda p: (p[2], p[3])) for s in sh]
        # conditional: ending-ending MI within strata of boundary glyph pair (b-glyph of word i = its last unit; f-glyph of i+1)
        def cmi(pr):
            g = collections.defaultdict(list)
            for p in pr: g[(p[2], p[3])].append(p)
            n = len(pr); return sum(len(v) / n * mi(v, lambda p: (p[0], p[1])) for v in g.values() if len(v) >= 30)
        ce = cmi(pr); ce0 = [cmi(s) for s in sh]
        q2 = dict(n_pairs=len(pr), ending_mi=round(ee, 4), ending_mi_null=[round(float(np.mean(ee0)), 4), round(float(np.std(ee0)), 4)], ending_excess=round(ee - float(np.mean(ee0)), 4),
                  boundary_glyph_excess=round(bb - float(np.mean(bb0)), 4), ending_cmi_given_boundary=round(ce, 4), cmi_null=[round(float(np.mean(ce0)), 4), round(float(np.std(ce0)), 4)],
                  ending_excess_given_boundary=round(ce - float(np.mean(ce0)), 4), z_given_boundary=round((ce - float(np.mean(ce0))) / max(1e-9, float(np.std(ce0))), 1))
        res[f"ending_{e}"] = dict(Q1=q1, Q2=q2); print(e, {k: v for k, v in q1.items() if k != "classes"}, q2, flush=True)
    json.dump(res, open(OUT, "w"), indent=1)

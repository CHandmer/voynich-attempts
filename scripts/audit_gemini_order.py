"""AUDIT (pre-registered NOTES 2026-11-23): is Gemini's phase-14.1 vowel-stripped validation of its optimised quire order circular?
-> data/collab_audit_gemini_order.json"""
import sys, json, math, random, re, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); sys.path.insert(0, str(G))
OUT = pathlib.Path(__file__).resolve().parents[1] / "data/collab_audit_gemini_order.json"
Q = ["A", "B", "C", "D", "E", "F", "G", "O", "Q", "S"]
def setup():
    global TSP, JSD, FOL, BOS, EOS
    from ivtff_parser import RAW_DIR, parse_ivtff
    from phase14_chronology_validation import _exact_open_tsp as TSP
    from phase13_bifolio_implications import _jsd_counters as JSD
    from phase6_compact_collapse import BOS, EOS
    FOL = [(f.quire, f.paragraph_words()) for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.hand == "1" and len(f.paragraph_words()) >= 40 and f.quire in Q]
def tri(words, strip):
    c = collections.Counter()
    for w in words:
        sk = re.sub(r"[eoai]", "", w) if strip else w
        if sk:
            seq = [BOS, BOS] + list(sk) + [EOS]
            for i in range(2, len(seq)): c[(seq[i - 2], seq[i - 1], seq[i])] += 1
    return c
def dmat(groups, strip):
    C = [tri([w for ws in g for w in ws], strip) for g in groups]; M = len(C); D = np.zeros((M, M))
    for i in range(M):
        for j in range(i + 1, M): D[i, j] = D[j, i] = JSD(C[i], C[j])
    return D
def cost(D, o): return float(sum(D[o[i], o[i + 1]] for i in range(len(o) - 1)))
def pval(D, o, rng, n=5000):
    r = []
    for _ in range(n): p = list(range(len(o))); rng.shuffle(p); r.append(cost(D, p))
    r = np.array(r); c = cost(D, o); return float((np.sum(r <= c) + 1) / (n + 1)), c / float(r.mean())
def kendall(o1, o2):
    from scipy.stats import kendalltau
    r1 = np.argsort(o1); r2 = np.argsort(o2); t1 = abs(kendalltau(r1, r2)[0]); return float(t1)   # path direction is arbitrary
def pipeline(labels, seed):
    """labels: list of quire index per folio. Returns full-pipeline p and ratio, plus split-half results."""
    if "FOL" not in globals(): setup()
    rng = random.Random(seed); groups = [[ws for (q, ws), l in zip(FOL, labels) if l == i] for i in range(len(Q))]
    _, o = TSP(dmat(groups, False)); p, ratio = pval(dmat(groups, True), o, rng)
    ev = [g[0::2] for g in groups]; od = [g[1::2] for g in groups]
    _, oe = TSP(dmat(ev, False)); _, oo = TSP(dmat(od, False))
    pe, _ = pval(dmat(od, True), oe, rng); po, _ = pval(dmat(ev, True), oo, rng)
    return dict(order=[Q[i] for i in o], p_full=p, ratio=ratio, p_even_on_odd=pe, p_odd_on_even=po, tau_halves=kendall(oe, oo))
def null(seed):
    if "FOL" not in globals(): setup()
    lab = [Q.index(q) for q, _ in FOL]; random.Random(1000 + seed).shuffle(lab); return pipeline(lab, seed)
if __name__ == "__main__":
    setup(); real = pipeline([Q.index(q) for q, _ in FOL], 42); print("REAL", real, flush=True)
    with ProcessPoolExecutor(4, initializer=setup) as ex: nl = list(ex.map(null, range(200)))
    frac = float(np.mean([r["p_full"] <= 0.001 for r in nl])); taus = [r["tau_halves"] for r in nl]
    summ = dict(real=real, null_frac_p_le_0001=frac, circular=frac >= 0.5, null_ratio_mean=float(np.mean([r["ratio"] for r in nl])), null_ratio_p05=float(np.percentile([r["ratio"] for r in nl], 5)),
                real_ratio_percentile_in_null=float(np.mean([r["ratio"] <= real["ratio"] for r in nl])), null_tau_95=float(np.percentile(taus, 95)),
                null_frac_B_pass=float(np.mean([r["p_even_on_odd"] < 0.01 and r["p_odd_on_even"] < 0.01 for r in nl])))
    summ["B_replicates"] = bool(real["p_even_on_odd"] < 0.01 and real["p_odd_on_even"] < 0.01 and real["tau_halves"] > summ["null_tau_95"])
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, null=nl), open(OUT, "w"), indent=1)

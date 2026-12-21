"""Pre-registered label category-marker test (see PREREG.md in this directory).
Run: nice -n 10 .venv/bin/python data/label_test/label_test.py
"""
import sys, os, json, time
from collections import Counter, defaultdict
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
if not os.path.exists(os.path.join(ROOT, "vms")):
    ROOT = ""
sys.path.insert(0, ROOT)
from vms.ivtff import parse

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RNG = np.random.default_rng(20261117)
MEASURES = ["pre2", "suf2", "sub3", "ned"]
NDRAW = 10000

L = parse(os.path.join(ROOT, "data/raw/ZL3b-n.txt"))
ok = lambda w: "?" not in w and "*" not in w

GROUPS = {
    "PH_plant": (lambda l: l.ltype == "Lf", "P"),
    "PH_jar": (lambda l: l.ltype == "Lc", "P"),
    "ZOD": (lambda l: l.ltype == "Lz", "Z"),
    "AST": (lambda l: l.ltype in ("Ls", "L0", "La") and l.props.get("I") == "A", "A"),
    "COS": (lambda l: l.ltype in ("L0", "La") and l.props.get("I") == "C", "C"),
    "BIO_nymph": (lambda l: l.ltype == "Ln", "B"),
    "BIO_tube": (lambda l: l.ltype == "Lt", "B"),
    "HERB": (lambda l: l.ltype in ("L0", "Lp", "Lx") and l.props.get("I") == "H", "H"),
    "TXT": (lambda l: l.ltype in ("L0", "Lx") and l.props.get("I") == "T", "T"),
}
labels, label_pages = {}, {}
for g, (f, sec) in GROUPS.items():
    ws, ps = [], []
    for l in L:
        if l.ltype.startswith("L") and l.props.get("I") == sec and f(l):
            for w in l.words:
                if ok(w) and len(w) >= 2:
                    ws.append(w); ps.append(l.page)
    labels[g], label_pages[g] = ws, ps

def is_text(l): return l.ltype[0] in "PCR"
pools = {}
for sec in "PZACBHT":
    pools[sec] = [w for l in L if is_text(l) and l.props.get("I") == sec for w in l.words if ok(w) and len(w) >= 2]
all_text = [w for l in L if is_text(l) for w in l.words if ok(w)]
text_counts = Counter(all_text)
top100 = set(w for w, _ in text_counts.most_common(100))

MAIN = [g for g in GROUPS if len(labels[g]) >= 20]
SMALL = [g for g in GROUPS if g not in MAIN]

# ---------- global type index and similarity matrices ----------
types = sorted(set(w for ws in labels.values() for w in ws) | set(w for ws in pools.values() for w in ws))
# positive-control marked words are added below
def add_types(ws):
    global types
    new = sorted(set(ws) - set(types))
    types += new
MARK_P, MARK_S = "ar", "al"
for w in pools["P"]:
    pass
add_types([MARK_P + w for w in pools["P"]] + [w + MARK_S for w in pools["P"]] +
          [MARK_P + w for w in pools["B"]] + [w + MARK_S for w in pools["B"]])
tid = {w: i for i, w in enumerate(types)}
T = len(types)
print("types", T, "main", MAIN, "small", SMALL, flush=True)

def build_mats():
    t0 = time.time()
    tt = types
    p2 = np.array([w[:2] for w in tt]); s2 = np.array([w[-2:] for w in tt])
    _, p2c = np.unique(p2, return_inverse=True); _, s2c = np.unique(s2, return_inverse=True)
    M = {}
    pc = torch.tensor(p2c, device=DEV); sc = torch.tensor(s2c, device=DEV)
    M["pre2"] = (pc[:, None] == pc[None, :]).to(torch.float16)
    M["suf2"] = (sc[:, None] == sc[None, :]).to(torch.float16)
    tri = {}
    rows, cols = [], []
    for i, w in enumerate(tt):
        for k in set(w[j:j + 3] for j in range(len(w) - 2)):
            rows.append(i); cols.append(tri.setdefault(k, len(tri)))
    A = torch.zeros((T, len(tri)), device=DEV, dtype=torch.float16)
    A[torch.tensor(rows, device=DEV), torch.tensor(cols, device=DEV)] = 1
    M["sub3"] = ((A @ A.T) > 0).to(torch.float16)
    del A
    d = cdist(tt, tt, scorer=Levenshtein.normalized_similarity, dtype=np.float32, workers=8)
    M["ned"] = torch.tensor(d, device=DEV, dtype=torch.float16)
    print("matrices built %.1fs" % (time.time() - t0), flush=True)
    return M
M = build_mats()

# ---------- helpers ----------
def bucket(n): return min(n, 9)
def pool_sampler(pool):
    by = defaultdict(list)
    for w in pool: by[bucket(len(w))].append(tid[w])
    return {k: np.array(v) for k, v in by.items()}
samplers = {sec: pool_sampler(p) for sec, p in pools.items()}
samplers["P_marked_pre"] = pool_sampler([MARK_P + w for w in pools["P"]] + pools["P"])
samplers["P_marked_suf"] = pool_sampler([w + MARK_S for w in pools["P"]] + pools["P"])

def null_idx(words, sampler, nd, rng=RNG, minc=20):
    """(nd, n) indices: each word replaced by a same-length-bucket pool token."""
    out = np.empty((nd, len(words)), dtype=np.int64)
    for j, w in enumerate(words):
        b = bucket(len(w))
        cand = sampler.get(b)
        if cand is None or len(cand) < minc:  # fall back to nearest populated bucket
            ks = sorted(sampler, key=lambda k: (abs(k - b), -k))
            cand = next(sampler[k] for k in ks if len(sampler[k]) >= minc)
        out[:, j] = cand[rng.integers(0, len(cand), nd)]
    return out

def mean_pair(idx, m, batch=None):
    """idx (B, n) -> mean over i<j of M[idx_i, idx_j]; returns np array (B,)."""
    idx = torch.as_tensor(idx, device=DEV)
    B, n = idx.shape
    batch = batch or max(1, int(4e7 // (n * n)))
    res = []
    for s in range(0, B, batch):
        ii = idx[s:s + batch]
        sub = M[m][ii[:, :, None], ii[:, None, :]].float()
        tot = sub.sum((1, 2)) - sub.diagonal(dim1=1, dim2=2).sum(1)
        res.append(tot / (n * (n - 1)))
    return torch.cat(res).cpu().numpy()

def block_D(idx, groups_slices, m, batch=None):
    """D = mean within-group pair sim - mean between-group pair sim, for (B, N) idx."""
    idx = torch.as_tensor(idx, device=DEV)
    B, N = idx.shape
    gid = torch.empty(N, dtype=torch.long, device=DEV)
    for k, (a, b) in enumerate(groups_slices): gid[a:b] = k
    same = (gid[:, None] == gid[None, :]).float()
    same.fill_diagonal_(0)
    diff = (gid[:, None] != gid[None, :]).float()
    nw, nb = same.sum(), diff.sum()
    batch = batch or max(1, int(4e7 // (N * N)))
    res = []
    for s in range(0, B, batch):
        ii = idx[s:s + batch]
        sub = M[m][ii[:, :, None], ii[:, None, :]].float()
        res.append((sub * same).sum((1, 2)) / nw - (sub * diff).sum((1, 2)) / nb)
    return torch.cat(res).cpu().numpy()

def perm_D(idx1, gid, m, nperm, rng=RNG):
    """Permutation of group labels for a fixed token set. idx1 (N,), gid (N,) ints."""
    idx1 = torch.as_tensor(idx1, device=DEV)
    sub = M[m][idx1[:, None], idx1[None, :]].float()
    N = len(gid)
    G = torch.as_tensor(np.stack([gid] + [rng.permutation(gid) for _ in range(nperm)]), device=DEV)
    res = []
    for s in range(0, nperm + 1, 200):
        g = G[s:s + 200]
        same = (g[:, :, None] == g[:, None, :]).float()
        same = same * (1 - torch.eye(N, device=DEV))
        diff = (g[:, :, None] != g[:, None, :]).float()
        w = (sub * same).sum((1, 2)) / same.sum((1, 2))
        b = (sub * diff).sum((1, 2)) / diff.sum((1, 2))
        res.append(w - b)
    r = torch.cat(res).cpu().numpy()
    return r[0], r[1:]

def pval(obs, null): return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))

def within_test(words, sampler, nd):
    obs_idx = np.array([[tid[w] for w in words]])
    nidx = null_idx(words, sampler, nd)
    out = {}
    for m in MEASURES:
        o = float(mean_pair(obs_idx, m)[0]); nl = mean_pair(nidx, m)
        out[m] = dict(obs=o, null_mean=float(nl.mean()), null_sd=float(nl.std()),
                      z=float((o - nl.mean()) / (nl.std() + 1e-12)),
                      ratio=float(o / nl.mean()) if nl.mean() > 0 else None, p=pval(o, nl))
    return out, nidx

results = {"prereg": "PREREG.md", "n_draws": NDRAW, "main_groups": MAIN, "small_groups": SMALL}

# ---------- descriptives ----------
desc = {}
for g in GROUPS:
    ws = labels[g]
    c = Counter(ws)
    desc[g] = dict(n_tokens=len(ws), n_types=len(c), n_pages=len(set(label_pages[g])),
                   pool=GROUPS[g][1], pool_tokens=len(pools[GROUPS[g][1]]),
                   top15=c.most_common(15),
                   frac_tokens_in_text=float(np.mean([w in text_counts for w in ws])) if ws else None,
                   frac_tokens_in_top100=float(np.mean([w in top100 for w in ws])) if ws else None,
                   frac_types_in_text=float(np.mean([w in text_counts for w in c])) if ws else None,
                   initial_glyph=Counter(w[0] for w in ws).most_common(5),
                   mean_len=float(np.mean([len(w) for w in ws])) if ws else None)
    # same stats for the pool, for comparison
    pc = Counter(pools[GROUPS[g][1]])
    desc[g]["pool_initial_glyph"] = [(k, round(v / len(pools[GROUPS[g][1]]), 3)) for k, v in
                                     Counter(w[0] for w in pools[GROUPS[g][1]]).most_common(5)]
results["descriptives"] = desc

# ---------- Test 1 ----------
t0 = time.time()
test1, nidx_by_group = {}, {}
for g in GROUPS:
    if len(labels[g]) < 3: continue
    test1[g], nidx_by_group[g] = within_test(labels[g], samplers[GROUPS[g][1]], NDRAW)
    # secondary: types
    ty = sorted(set(labels[g]))
    if len(ty) >= 3:
        pool_types = sorted(set(pools[GROUPS[g][1]]))
        test1[g]["types"], _ = within_test(ty, pool_sampler(pool_types), NDRAW)
    print(g, {m: (round(test1[g][m]["ratio"] or 0, 2), round(test1[g][m]["z"], 1), test1[g][m]["p"]) for m in MEASURES}, flush=True)
results["test1"] = test1
print("test1 %.1fs" % (time.time() - t0), flush=True)

# ---------- Test 2 ----------
allw, gid, slices, a = [], [], [], 0
for k, g in enumerate(MAIN):
    allw += labels[g]; gid += [k] * len(labels[g]); slices.append((a, a + len(labels[g]))); a += len(labels[g])
gid = np.array(gid); idx1 = np.array([tid[w] for w in allw])
nidx_all = np.concatenate([nidx_by_group[g] for g in MAIN], axis=1)
test2 = {}
for m in MEASURES:
    obs, permnull = perm_D(idx1, gid, m, NDRAW)
    dnull = block_D(nidx_all, slices, m)
    test2[m] = dict(D_obs=float(obs), perm_null_mean=float(permnull.mean()), p_perm=pval(obs, permnull),
                    dialect_null_mean=float(dnull.mean()), dialect_null_sd=float(dnull.std()),
                    p_dialect=pval(obs, dnull), z_dialect=float((obs - dnull.mean()) / dnull.std()))
    print("test2", m, test2[m], flush=True)
results["test2"] = test2

# Pairwise group-group similarity matrix (descriptive)
gg = {}
for m in MEASURES:
    sub = M[m][torch.as_tensor(idx1, device=DEV)[:, None], torch.as_tensor(idx1, device=DEV)[None, :]].float().cpu().numpy()
    np.fill_diagonal(sub, np.nan)
    gg[m] = {g: {h: float(np.nanmean(sub[slices[i][0]:slices[i][1], slices[j][0]:slices[j][1]]))
                 for j, h in enumerate(MAIN)} for i, g in enumerate(MAIN)}
results["group_by_group_similarity"] = gg

# ---------- Test 3: same page within group ----------
test3 = {}
for g in ["PH_plant", "ZOD", "COS"]:
    ws, ps = labels[g], label_pages[g]
    pg = {p: i for i, p in enumerate(sorted(set(ps)))}
    gi = np.array([pg[p] for p in ps])
    test3[g] = {"n_pages": len(pg)}
    for m in MEASURES:
        obs, nl = perm_D(np.array([tid[w] for w in ws]), gi, m, NDRAW)
        test3[g][m] = dict(D_obs=float(obs), null_mean=float(nl.mean()), p=pval(obs, nl))
    print("test3", g, {m: (round(test3[g][m]["D_obs"], 4), test3[g][m]["p"]) for m in MEASURES}, flush=True)
results["test3"] = test3

# ---------- Decision ----------
mtests = len(MAIN) * len(MEASURES)
alpha = 0.01 / mtests
sig_groups = [g for g in MAIN if any(test1[g][m]["p"] < alpha for m in MEASURES)]
any_unc = [g for g in MAIN if any(test1[g][m]["p"] < 0.05 for m in MEASURES)]
t2_sig = [m for m in MEASURES if test2[m]["p_perm"] < 0.01 and test2[m]["p_dialect"] < 0.01]
if len(sig_groups) >= 2 and t2_sig: verdict = "SUPPORTED"
elif not any_unc: verdict = "NOT SUPPORTED"
else: verdict = "MIXED"
results["decision"] = dict(bonferroni_m=mtests, alpha=alpha, test1_sig_groups=sig_groups,
                           test1_sig_detail={g: [m for m in MEASURES if test1[g][m]["p"] < alpha] for g in MAIN},
                           test1_uncorrected_groups=any_unc, test2_sig_measures=t2_sig, verdict=verdict)
print("DECISION", results["decision"], flush=True)
json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ---------- Controls ----------
t0 = time.time()
rng = np.random.default_rng(7)
ND_C = 10000  # DEVIATION: prereg said 2000; min p=1/2001 cannot reach Bonferroni alpha, so 10000 (bug fix)
ctrl = {"positive": {}, "negative": {}, "between": {}}
for kind, mk in [("prefix", lambda w: MARK_P + w), ("suffix", lambda w: w + MARK_S)]:
    for n in (40, 150):
        for f in (0.25, 0.5):
            det = Counter(); reps = 50
            for r in range(reps):
                base = list(rng.choice(pools["P"], n))
                flag = rng.random(n) < f
                ws = [mk(w) if fl else w for w, fl in zip(base, flag)]
                obs_idx = np.array([[tid[w] for w in ws]])
                nidx = null_idx(ws, samplers["P"], ND_C, rng)
                for m in MEASURES:
                    o = mean_pair(obs_idx, m)[0]; nl = mean_pair(nidx, m)
                    if pval(o, nl) < alpha: det[m] += 1
            key = f"{kind}_n{n}_f{f}"
            ctrl["positive"][key] = {m: det[m] / reps for m in MEASURES}
            print("pos", key, ctrl["positive"][key], flush=True)
for sec in ("P", "B"):
    fp = Counter(); fpb = Counter(); reps = 100
    for r in range(reps):
        ws = list(rng.choice(pools[sec], 40))
        obs_idx = np.array([[tid[w] for w in ws]])
        nidx = null_idx(ws, samplers[sec], ND_C, rng)
        for m in MEASURES:
            p = pval(mean_pair(obs_idx, m)[0], mean_pair(nidx, m))
            fp[m] += p < 0.05; fpb[m] += p < alpha
    ctrl["negative"][sec] = {"fpr_p05": {m: fp[m] / reps for m in MEASURES},
                             "fpr_bonf": {m: fpb[m] / reps for m in MEASURES}}
    print("neg", sec, ctrl["negative"][sec], flush=True)
for marked in (False, True):
    hits_perm, hits_dia = Counter(), Counter(); reps = 20
    for r in range(reps):
        g1 = list(rng.choice(pools["P"], 60)); g2 = list(rng.choice(pools["B"], 60))
        if marked:
            g1 = [MARK_P + w if rng.random() < 0.5 else w for w in g1]
            g2 = [w + MARK_S if rng.random() < 0.5 else w for w in g2]
        ws = g1 + g2; gi = np.array([0] * 60 + [1] * 60)
        nidx = np.concatenate([null_idx(g1, samplers["P"], ND_C, rng), null_idx(g2, samplers["B"], ND_C, rng)], 1)
        for m in MEASURES:
            obs, pn = perm_D(np.array([tid[w] for w in ws]), gi, m, ND_C, rng)
            dn = block_D(nidx, [(0, 60), (60, 120)], m)
            hits_perm[m] += pval(obs, pn) < 0.01; hits_dia[m] += pval(obs, dn) < 0.01
    key = "marked" if marked else "unmarked"
    ctrl["between"][key] = {"perm_p01": {m: hits_perm[m] / reps for m in MEASURES},
                            "dialect_p01": {m: hits_dia[m] / reps for m in MEASURES}}
    print("between", key, ctrl["between"][key], flush=True)
results["controls"] = ctrl
print("controls %.1fs" % (time.time() - t0), flush=True)
json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("done")

# =====================================================================
# POST HOC (not pre-registered; added after seeing the results above).
# Own RNG so the pre-registered numbers above reproduce exactly.
# =====================================================================
ph = {}
prng = np.random.default_rng(99)

# (a) Test-3 baseline: same-page clustering in running text of the same pages,
#     length-matched to each page's label words.
page_text = defaultdict(list)
for l in L:
    if is_text(l):
        page_text[l.page] += [w for w in l.words if ok(w) and len(w) >= 2]
def page_baseline(g, exclude=()):
    ws = [w for w, p in zip(labels[g], label_pages[g]) if p not in exclude and len(page_text[p]) >= 30]
    ps = [p for w, p in zip(labels[g], label_pages[g]) if p not in exclude and len(page_text[p]) >= 30]
    pages = sorted(set(ps)); pg = {p: i for i, p in enumerate(pages)}
    order = np.argsort([pg[p] for p in ps], kind="stable")
    ws = [ws[i] for i in order]; ps = [ps[i] for i in order]
    gi = np.array([pg[p] for p in ps])
    slices, a = [], 0
    for p in pages:
        n = int(np.sum(gi == pg[p])); slices.append((a, a + n)); a += n
    nidx = np.concatenate([null_idx([w for w, q in zip(ws, ps) if q == p], pool_sampler(page_text[p]), 5000, prng, minc=3)
                           for p in pages], 1)
    out = {"n_tokens": len(ws), "pages": {p: int(np.sum(gi == pg[p])) for p in pages}}
    for m in MEASURES:
        obs, _ = perm_D(np.array([tid[w] for w in ws]), gi, m, 10, prng)
        tn = block_D(nidx, slices, m)
        out[m] = dict(D_labels=float(obs), D_text_mean=float(tn.mean()), D_text_sd=float(tn.std()),
                      p_labels_exceed_text=pval(obs, tn))
    return out
ph["test3_text_baseline"] = {}
for g, ex in [("PH_plant", ()), ("ZOD", ()), ("COS", ()), ("COS_excl_fRos", ("fRos",))]:
    gg_ = g.replace("_excl_fRos", "")
    try:
        ph["test3_text_baseline"][g] = page_baseline(gg_, ex)
    except (StopIteration, ValueError) as e:
        ph["test3_text_baseline"][g] = {"error": str(e)}
    print("PH test3 baseline", g, json.dumps(ph["test3_text_baseline"][g])[:600], flush=True)

# (b) types null matched on first glyph + length bucket; and with q-initial pool words removed
def sampler_fg(pool):
    by = defaultdict(list)
    for w in pool: by[(w[0], bucket(len(w)))].append(tid[w])
    return {k: np.array(v) for k, v in by.items()}
def null_idx_fg(words, sfg, sl, nd):
    out = np.empty((nd, len(words)), dtype=np.int64)
    for j, w in enumerate(words):
        cand = sfg.get((w[0], bucket(len(w))))
        if cand is None or len(cand) < 5:
            cand = sl[bucket(len(w))] if bucket(len(w)) in sl and len(sl[bucket(len(w))]) >= 20 else \
                next(sl[k] for k in sorted(sl, key=lambda k: abs(k - bucket(len(w)))) if len(sl[k]) >= 20)
        out[:, j] = cand[prng.integers(0, len(cand), nd)]
    return out
ph["types_firstglyph_matched"], ph["types_no_q_pool"] = {}, {}
for g in MAIN:
    ty = sorted(set(labels[g])); pt = sorted(set(pools[GROUPS[g][1]]))
    obs_idx = np.array([[tid[w] for w in ty]])
    nidx = null_idx_fg(ty, sampler_fg(pt), pool_sampler(pt), NDRAW)
    nq = null_idx(ty, pool_sampler([w for w in pt if not w.startswith("q")]), NDRAW, prng)
    r1, r2 = {}, {}
    for m in MEASURES:
        o = float(mean_pair(obs_idx, m)[0])
        for r, ni in ((r1, nidx), (r2, nq)):
            nl = mean_pair(ni, m)
            r[m] = dict(obs=o, ratio=float(o / nl.mean()), z=float((o - nl.mean()) / nl.std()), p=pval(o, nl))
    ph["types_firstglyph_matched"][g], ph["types_no_q_pool"][g] = r1, r2
    print("PH fg", g, {m: (round(r1[m]["ratio"], 2), r1[m]["p"]) for m in MEASURES},
          "noq", {m: (round(r2[m]["ratio"], 2), r2[m]["p"]) for m in MEASURES}, flush=True)

# (c) larger negative control for B (1000 reps) to check the 2/100 suf2 Bonferroni hits
fpb, fp5 = Counter(), Counter(); reps = 1000
for r in range(reps):
    ws = list(prng.choice(pools["B"], 40))
    obs_idx = np.array([[tid[w] for w in ws]])
    nidx = null_idx(ws, samplers["B"], NDRAW, prng)
    for m in MEASURES:
        p = pval(mean_pair(obs_idx, m)[0], mean_pair(nidx, m))
        fpb[m] += p < alpha; fp5[m] += p < 0.05
ph["negative_B_1000"] = {"fpr_p05": {m: fp5[m] / reps for m in MEASURES}, "fpr_bonf": {m: fpb[m] / reps for m in MEASURES}}
print("PH neg B 1000", ph["negative_B_1000"], flush=True)
results["post_hoc"] = ph
json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("post hoc done")

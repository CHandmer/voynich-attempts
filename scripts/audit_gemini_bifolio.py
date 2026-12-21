"""AUDIT (NOTES 2026-11-23): Gemini phase 11.2B conjugate-bifolio effect under a sheet-label permutation null. -> data/collab_audit_gemini_bifolio.json"""
import sys, json, random, pathlib, collections
import numpy as np
G = "-gemini/collab/gemini"; sys.path.insert(0, G); R = pathlib.Path(__file__).resolve().parents[1]
from ivtff_parser import RAW_DIR, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase3_4_grounding import subsampled_jsd
from phase11_mdl_and_codex import _folio_num_side
ZL = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); all_w = [w for f in ZL for w in f.paragraph_words()]
seg = fit_mdl_slots(all_w, max_affix=3, n_iter=8, seed=42); seed = 42
by_q = collections.defaultdict(list)
for f in ZL:
    if len(f.paragraph_words()) >= 50 and f.quire != "?" and f.meta.get("B", "?") != "?": by_q[f.quire].append(f)
pairs = []   # (quire, leafA, leafB, sep, jsd)
leafB = collections.defaultdict(dict)
for q, fl in sorted(by_q.items()):
    for f in fl:
        n, _ = _folio_num_side(f.folio_id)
        if n is not None: leafB[q][n] = f.meta["B"]
    m = len(fl)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = fl[i], fl[j]
            if a.hand != b.hand or a.hand == "?": continue
            na, _ = _folio_num_side(a.folio_id); nb, _ = _folio_num_side(b.folio_id)
            if na is None or nb is None or na == nb or abs(na - nb) < 2: continue
            dc = subsampled_jsd([seg[w][1] for w in a.paragraph_words()], [seg[w][1] for w in b.paragraph_words()], n_sample=50, n_draws=6, seed=seed + i * 100 + j)
            pairs.append((q, na, nb, abs(na - nb), dc, a.hand))
def stat(lab):
    c = [d for q, a, b, s, d, *_ in pairs if lab[q][a] == lab[q][b]]; n = [d for q, a, b, s, d, *_ in pairs if lab[q][a] != lab[q][b]]
    diff = np.mean(c) - np.mean(n); st = collections.defaultdict(lambda: ([], []))
    for q, a, b, s, d, *_ in pairs: st[(q, s)][0 if lab[q][a] == lab[q][b] else 1].append(d)
    w = [(len(x), np.mean(x) - np.mean(y)) for x, y in st.values() if x and y]
    return diff, (sum(k * v for k, v in w) / sum(k for k, _ in w)) if w else np.nan, len(c), len(n)
obs = stat(leafB); print("observed conj-nonconj diff", obs)
rng = random.Random(1); nd, ns = [], []
for _ in range(2000):
    lab = {}
    for q, d in leafB.items():
        ks = list(d); vs = list(d.values()); rng.shuffle(vs); lab[q] = dict(zip(ks, vs))
    d1, d2, *_ = stat(lab); nd.append(d1); ns.append(d2)
p1 = float(np.mean([x <= obs[0] for x in nd])); p2 = float(np.mean([x <= obs[1] for x in ns if not np.isnan(x)]))
verdict = "not supported" if p1 > 0.05 and p2 > 0.05 else ("supported" if p1 < 0.01 and p2 < 0.01 else "weak")
out = dict(n_conj=obs[2], n_nonconj=obs[3], diff=float(obs[0]), diff_stratified=float(obs[1]), p_perm=p1, p_perm_stratified=p2, null_sd=float(np.std(nd)), verdict=verdict)
brk = {}
for key, fn in (("quire", lambda p: p[0]), ("hand", lambda p: "H" + p[5])):
    st = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
    for p in pairs: st[fn(p)][(p[0], p[3])][0 if leafB[p[0]][p[1]] == leafB[p[0]][p[2]] else 1].append(p[4])
    for g, strata in sorted(st.items()):
        w = [(len(x), np.mean(x) - np.mean(y)) for x, y in strata.values() if x and y]
        if w: brk[f"{key}:{g}"] = dict(n_conj=sum(k for k, _ in w), diff=float(sum(k * v for k, v in w) / sum(k for k, _ in w)))
out["breakdown_stratified"] = brk
for k, v in brk.items(): print(k, v)
print(out); json.dump(out, open(R / "data/collab_audit_gemini_bifolio.json", "w"), indent=1)

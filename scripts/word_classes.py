"""Pre-registered (NOTES 2026-11-23, Casey task 2): unsupervised word classes (exchange-algorithm class-bigram clustering) on the VMS
vs Latin/Italian Bibles and shuffled VMS. Held-out class MI, stability (seeds, halves, hands), function-word KL, line-position slots.
-> data/out_word_classes.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
from numba import njit
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import genre_wordorder as GW, bible_families as BF, invariant_recheck as IR
from genre_wordorder import OWN
K, V = 20, 1000
META = {str(p["i"]).zfill(3): p for p in json.load(open(R / "site/data/pages.json"))}
@njit(cache=True)
def f(x): return x * math.log(x) if x > 0 else 0.0
@njit(cache=True)
def exchange(nw, K, a_ptr, a_nb, a_ct, b_ptr, b_nb, b_ct, selfc, uL, uR, cls, sweeps):
    """nw words (last id = UNK, fixed in class K). a_*: out-neighbours (w -> x), b_*: in-neighbours (x -> w), CSR with counts (excluding self)."""
    KK = K + 1; C = np.zeros((KK, KK)); row = np.zeros(KK); col = np.zeros(KK)
    for w in range(nw):
        row[cls[w]] += uL[w]; col[cls[w]] += uR[w]; C[cls[w], cls[w]] += selfc[w]
        for q in range(a_ptr[w], a_ptr[w + 1]): C[cls[w], cls[a_nb[q]]] += a_ct[q]
    Rw = np.zeros(KK); Lw = np.zeros(KK)
    for sw in range(sweeps):
        moved = 0
        for w in range(nw - 1):
            a = cls[w]; Rw[:] = 0; Lw[:] = 0
            for q in range(a_ptr[w], a_ptr[w + 1]): Rw[cls[a_nb[q]]] += a_ct[q]
            for q in range(b_ptr[w], b_ptr[w + 1]): Lw[cls[b_nb[q]]] += b_ct[q]
            # remove w from a
            for k in range(KK): C[a, k] -= Rw[k]; C[k, a] -= Lw[k]
            C[a, a] -= selfc[w]
            # (Rw[a] and Lw[a] were each subtracted once from C[a,a]: correct, they are distinct bigrams)
            row[a] -= uL[w]; col[a] -= uR[w]
            best, bb = -1e300, a
            for b in range(K):
                d = 0.0
                for k in range(KK):
                    if k != b: d += f(C[b, k] + Rw[k]) - f(C[b, k]) + f(C[k, b] + Lw[k]) - f(C[k, b])
                d += f(C[b, b] + Rw[b] + Lw[b] + selfc[w]) - f(C[b, b])
                d -= f(row[b] + uL[w]) - f(row[b]) + f(col[b] + uR[w]) - f(col[b])
                if d > best: best, bb = d, b
            for k in range(KK): C[bb, k] += Rw[k]; C[k, bb] += Lw[k]
            C[bb, bb] += selfc[w]; row[bb] += uL[w]; col[bb] += uR[w]
            if bb != a: moved += 1
            cls[w] = bb
        if moved == 0: break
    return cls
def vocab(lines): return [w for w, _ in collections.Counter(w for l in lines for w in l).most_common(V)]
def cluster(lines, voc, seed, sweeps=40):
    idx = {w: i for i, w in enumerate(voc)}; U = len(voc); nw = U + 1
    big = collections.Counter(); uL = np.zeros(nw); uR = np.zeros(nw)
    for l in lines:
        ids = [idx.get(w, U) for w in l]
        for a, b in zip(ids, ids[1:]): big[a, b] += 1; uL[a] += 1; uR[b] += 1
    selfc = np.zeros(nw); out = collections.defaultdict(list); inn = collections.defaultdict(list)
    for (a, b), c in big.items():
        if a == b: selfc[a] = c
        else: out[a].append((b, c)); inn[b].append((a, c))
    def csr(d):
        ptr = np.zeros(nw + 1, np.int64); nb, ct = [], []
        for w in range(nw): ptr[w + 1] = ptr[w] + len(d[w]); nb += [x for x, _ in d[w]]; ct += [c for _, c in d[w]]
        return ptr, np.array(nb, np.int64), np.array(ct, np.float64)
    rng = np.random.default_rng(seed); cls = rng.integers(0, K, nw).astype(np.int64); cls[U] = K
    cls = exchange(nw, K, *csr(out), *csr(inn), selfc, uL, uR, cls, sweeps)
    return {w: int(cls[i]) for i, w in enumerate(voc)}
def tag(lines, cm): return [[cm.get(w, K) for w in l] for l in lines]
def mi(pairs):
    j = collections.Counter(pairs); n = sum(j.values()); a = collections.Counter(x for x, _ in pairs); b = collections.Counter(y for _, y in pairs)
    return sum(c / n * math.log2(c * n / (a[x] * b[y])) for (x, y), c in j.items())
def adj_mi(lines, cm): T = tag(lines, cm); return mi([(a, b) for t in T for a, b in zip(t, t[1:])])
def ari(c1, c2):
    ws = [w for w in c1 if w in c2]
    if len(ws) < 20: return float("nan")
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score([c1[w] for w in ws], [c2[w] for w in ws]))
def pos_mi(lines, cm):
    pr = []
    for l in lines:
        if len(l) < 4: continue
        for i, w in enumerate(l): pr.append((0 if i == 0 else 1 if i == 1 else 3 if i == len(l) - 1 else 2, cm.get(w, K)))
    return mi(pr)
def fw_kl(lines, cm, top=50):
    nxt = collections.defaultdict(collections.Counter); marg = collections.Counter()
    for l in lines:
        for a, b in zip(l, l[1:]): nxt[a][cm.get(b, K)] += 1; marg[cm.get(b, K)] += 1
    n = sum(marg.values()); out = {}
    for w, _ in collections.Counter(w for l in lines for w in l).most_common(top):
        c = nxt[w]; m = sum(c.values())
        if m: out[w] = sum(v / m * math.log2((v / m) / (marg[k] / n)) for k, v in c.items())
    return out
def shuf_within(pages, seed, keep_ends=False):
    rng = random.Random(seed); out = {}
    for k, v in pages.items():
        pg = []
        for l in v:
            l = list(l)
            if keep_ends and len(l) > 3: mid = l[1:-1]; rng.shuffle(mid); l = [l[0]] + mid + [l[-1]]
            elif not keep_ends: rng.shuffle(l)
            pg.append(l)
        out[k] = pg
    return out
def shuf_global(pages, seed):
    rng = random.Random(seed); toks = [w for v in pages.values() for l in v for w in l]; rng.shuffle(toks); out, i = {}, 0
    for k, v in pages.items():
        out[k] = []
        for l in v: out[k].append(toks[i:i + len(l)]); i += len(l)
    return out
def analyse(a):
    name, pages, groups = a; keys = sorted(pages); L = [l for k in keys for l in pages[k]]
    voc = vocab(L); runs = [cluster(L, voc, s) for s in range(5)]
    seed_ari = float(np.nanmean([ari(runs[0], r) for r in runs[1:]]))
    ev = [l for k in keys[::2] for l in pages[k]]; od = [l for k in keys[1::2] for l in pages[k]]
    ce, co = cluster(ev, vocab(ev), 0), cluster(od, vocab(od), 0)
    half_ari = ari(ce, co); ho_mi = (adj_mi(od, ce) + adj_mi(ev, co)) / 2      # classes fitted on one half, MI measured on the other
    g1, g2 = groups if groups else (keys[: len(keys) // 2], keys[len(keys) // 2:])
    l1 = [l for k in g1 for l in pages[k]]; l2 = [l for k in g2 for l in pages[k]]; grp_ari = ari(cluster(l1, vocab(l1), 0), cluster(l2, vocab(l2), 0))
    kl = fw_kl(L, runs[0]); cm = runs[0]
    members = collections.defaultdict(list)
    for w in voc: members[cm[w]].append(w)
    r = dict(name=name, tokens=len([w for l in L for w in l]), seed_ari=seed_ari, half_ari=half_ari, group_ari=grp_ari, heldout_class_mi=ho_mi,
             train_class_mi=adj_mi(L, cm), pos_mi=pos_mi(L, cm), fw_share=float(np.mean([v > 0.5 for v in kl.values()])), fw_top=sorted(kl.items(), key=lambda x: -x[1])[:12],
             classes={int(c): ws[:12] for c, ws in sorted(members.items(), key=lambda x: -len(x[1]))})
    print(f"{name:34s} seedARI {seed_ari:.3f} halfARI {half_ari:.3f} groupARI {grp_ari:.3f} heldoutMI {ho_mi:.3f} posMI {r['pos_mi']:.4f} fw>0.5 {r['fw_share']:.2f}", flush=True)
    return r
def bible_pages(lang, seed=0):
    its, n = [], 0
    for v in BF.verses(BF.RAW / f"{lang}.xml"):
        w = BF.words(lang, v)
        if w: its.append(w); n += len(w)
        if n >= IR.N: break
    return GW.wrap(IR.trunc(its), seed)
if __name__ == "__main__":
    pages = {k: v for k, v in OWN.items() if v}
    h1 = [k for k in sorted(pages) if META.get(k, {}).get("hand") == "1"]; h2 = [k for k in sorted(pages) if META.get(k, {}).get("hand") in ("2", "3", "5")]
    print("hand 1 pages", len(h1), "hands 2/3/5 pages", len(h2))
    jobs = [("VMS own OCR", pages, (h1, h2)), ("[ctrl] Latin Bible", bible_pages("Latin"), None), ("[ctrl] Italian Bible", bible_pages("Italian"), None)]
    for s in range(3):
        jobs += [(f"[null] VMS within-line shuffle {s}", shuf_within(pages, s), (h1, h2)), (f"[null] VMS fixed-ends shuffle {s}", shuf_within(pages, s, True), (h1, h2)),
                 (f"[null] VMS global shuffle {s}", shuf_global(pages, s), (h1, h2)), (f"[null] Latin within-line shuffle {s}", shuf_within(jobs[1][1], s), None)]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(analyse, jobs))
    R_ = {r["name"]: r for r in res}; v, la = R_["VMS own OCR"], R_["[ctrl] Latin Bible"]
    def mean(prefix, key): return float(np.mean([r[key] for n, r in R_.items() if n.startswith(prefix)]))
    vex = v["heldout_class_mi"] - mean("[null] VMS within-line", "heldout_class_mi"); lex = la["heldout_class_mi"] - mean("[null] Latin within-line", "heldout_class_mi")
    call = vex >= 0.5 * lex and v["half_ari"] >= 0.5 * la["half_ari"] and v["half_ari"] > max(r["half_ari"] for n, r in R_.items() if n.startswith("[null] VMS"))
    summ = dict(vms_mi_excess=vex, latin_mi_excess=lex, vms_half_ari=v["half_ari"], latin_half_ari=la["half_ari"], null_half_ari_max=max(r["half_ari"] for n, r in R_.items() if n.startswith("[null] VMS")),
                vms_posmi_excess_full=v["pos_mi"] - mean("[null] VMS within-line", "pos_mi"), vms_posmi_excess_fixedends=v["pos_mi"] - mean("[null] VMS fixed-ends", "pos_mi"),
                latin_posmi_excess=la["pos_mi"] - mean("[null] Latin within-line", "pos_mi"), syntax_like=bool(call))
    print("\nSUMMARY", json.dumps(summ, indent=1)); print("\nVMS classes (top members):")
    for c, ws in v["classes"].items(): print(f"  {c:2d}: {' '.join(ws)}")
    print("VMS strongest next-class predictors:", [(w, round(x, 2)) for w, x in v["fw_top"]]); print("Latin:", [(w, round(x, 2)) for w, x in la["fw_top"]])
    json.dump(dict(summary=summ, runs=res), open(D / "out_word_classes.json", "w"), indent=1, default=float)

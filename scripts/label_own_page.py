"""Pre-registered (NOTES 2026-11-24): do labels recur in the running text of their own page more than on other pages of the same section?
Controls first (planted naming labels in Latin herbal, Chaucer, Dalimil laid out like the 52 VMS label pages); the VMS is scored only if the gate passes.
-> data/out_label_own_page.json. Run with python -I, 2 workers."""
import sys, re, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
NPERM = 2000; SEEDS = 20; PIS = [0.0, 0.1, 0.2, 0.3, 0.5]; ALPHA = 0.01
CTRLS = ["Latin herbal", "Chaucer (enm)", "Dalimil (ces_old)"]
OK = re.compile(r"[a-z]{3,}")

def vms_pages():
    from ivtff_parser import RAW_DIR, parse_ivtff
    out = []
    for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt"):
        L = sorted({w for l in f.loci if l.locus_type == "L" for w in l.words if OK.fullmatch(w)})
        T = [w for l in f.loci if l.locus_type in "PCR" for w in l.words if OK.fullmatch(w)]
        if L and len(T) >= 20: out.append(dict(pid=f.folio_id, stratum=f.section, quire=f"{f.section}|{f.quire}", labels=L, text=T))
    c = collections.Counter(p["stratum"] for p in out)
    return [p for p in out if c[p["stratum"]] >= 3]

def dels(w): return {w} | {w[:i] + w[i + 1:] for i in range(len(w))}
def hitmats(pages):
    """H[k][i, j] = share of page i's label types found in page j's running text, by match kind k."""
    n = len(pages); H = {k: np.zeros((n, n)) for k in ("exact", "del1", "ostrip")}
    texts = [set(p["text"]) for p in pages]; dsets = [set().union(*(dels(t) for t in ts)) for ts in texts]
    for i, p in enumerate(pages):
        L = p["labels"]; Ld = [dels(l) for l in L]; Lo = [l[1:] if l.startswith("o") and len(l) >= 4 else l for l in L]
        for j in range(n):
            H["exact"][i, j] = np.mean([l in texts[j] for l in L])
            H["del1"][i, j] = np.mean([bool(d & dsets[j]) for d in Ld])
            H["ostrip"][i, j] = np.mean([l in texts[j] or o in texts[j] for l, o in zip(L, Lo)])
    return H

def perm_test(H, strata, seed=0):
    rng = np.random.default_rng(seed); n = len(strata); obs = float(np.trace(H) / n)
    groups = [np.array([i for i in range(n) if strata[i] == s]) for s in sorted(set(strata))]
    null = np.empty(NPERM)
    for b in range(NPERM):
        perm = np.arange(n)
        for g in groups: perm[g] = rng.permutation(g)
        null[b] = H[np.arange(n), perm].mean()
    return dict(obs=obs, null_mean=float(null.mean()), null_sd=float(null.std()), p=float((1 + (null >= obs).sum()) / (NPERM + 1)))

# ---------------- controls laid out like the VMS label pages
def ctrl_words(name):
    import verse_lines as VL, ga_scheme as GS
    p = {"Latin herbal": D / "corpora/medieval/lat_med_herbal.txt", **VL.SRC}[name]
    return [w for l in VL.lines_of(p, 400000) for w in GS.clean(l) if w.isalpha()]

def build_ctrl(words, template, pi, seed, mode="plant"):
    import scribe_tests as ST
    rng = random.Random(seed); var = ST.writer(words, 2, seed); off = rng.randrange(0, max(1, len(words) - sum(len(t["text"]) for t in template) - 1))
    pages, k = [], off
    for t in template:
        n = len(t["text"]); src = words[k:k + n]; k += n; pages.append(dict(stratum=t["stratum"], quire=t["quire"], src=src, nlab=len(t["labels"])))
    df = collections.Counter(w for p in pages for w in set(p["src"])); NP = len(pages); glob = [w for w in words if len(w) >= 3]
    for i, p in enumerate(pages):
        tf = collections.Counter(p["src"])
        names = [w for w, c in tf.items() if len(w) >= 4 and c >= 2 and df[w] <= 0.2 * NP] or [w for w in tf if len(w) >= 4] or list(tf)
        wts = [tf[w] / df[w] for w in names]
        if mode == "neighbour":                                 # labels taken from another page of the same stratum: drift-only negative control
            js = [j for j, q in enumerate(pages) if q["stratum"] == p["stratum"] and j != i]; j = min(js, key=lambda j: abs(j - i)); src2 = [w for w in pages[j]["src"] if len(w) >= 3]
            lab = [rng.choice(src2) for _ in range(p["nlab"])]
        else:
            lab = [rng.choices(names, wts)[0] if rng.random() < pi else rng.choice(glob) for _ in range(p["nlab"])]
        p["labels_src"] = lab
    for p in pages:                                             # independent variant spelling of text and labels (VMS-like hapax), as in scribe_tests
        p["text"] = ST.write(p["src"], var, .35, rng); p["labels"] = sorted({w for w in ST.write(p["labels_src"], var, .35, rng) if len(w) >= 3}) or ["zzz"]
    return pages

def ctrl_job(a):
    name, pi, seed, mode = a
    T = TEMPLATE; pages = build_ctrl(WORDS[name], T, pi, seed, mode); H = hitmats(pages); st = [p["stratum"] for p in pages]
    r = {k: perm_test(H[k], st, seed) for k in H}; r["exact_quire"] = perm_test(H["exact"], [p["quire"] for p in pages], seed); return a, r

def vms_job(_):
    pages = vms_pages(); H = hitmats(pages); st = [p["stratum"] for p in pages]
    res = {k: perm_test(H[k], st) for k in H}; res["exact_quire"] = perm_test(H["exact"], [p["quire"] for p in pages])
    per = collections.defaultdict(list)
    for i, p in enumerate(pages): per[p["stratum"]].append((p["pid"], round(float(H["exact"][i, i]), 3), round(float(np.mean([H["exact"][i, j] for j in range(len(pages)) if st[j] == st[i] and j != i])), 3)))
    return res, dict(per), len(pages), sum(len(p["labels"]) for p in pages)

def init():
    global TEMPLATE, WORDS
    TEMPLATE = vms_pages(); WORDS = {c: ctrl_words(c) for c in CTRLS}
init()

if __name__ == "__main__":
    jobs = [(c, pi, s, "plant") for c in CTRLS for pi in PIS for s in range(SEEDS)] + [(c, 0.0, s, "neighbour") for c in CTRLS for s in range(SEEDS)]
    with ProcessPoolExecutor(2) as ex: CR = list(ex.map(ctrl_job, jobs, chunksize=4))
    summ = {}
    for (c, pi, s, mode), r in CR:
        d = summ.setdefault(c, {}).setdefault(f"{mode} pi={pi}", {"exact": [], "del1": [], "ostrip": [], "exact_quire": []})
        for k in r: d[k].append(r[k]["p"] < ALPHA)
    rate = {c: {cond: {k: float(np.mean(v)) for k, v in d.items()} for cond, d in summ.items()} for c, summ in [(c, summ[c]) for c in summ]}
    power_ok = {c: rate[c]["plant pi=0.3"]["exact"] >= 0.8 for c in CTRLS}
    fp_ok = {c: rate[c]["plant pi=0.0"]["exact"] <= 0.1 and rate[c]["neighbour pi=0.0"]["exact"] <= 0.1 for c in CTRLS}
    gate = sum(power_ok.values()) >= 2 and all(fp_ok.values())
    pistar = {c: next((pi for pi in PIS[1:] if rate[c][f"plant pi={pi}"]["exact"] >= 0.8), None) for c in CTRLS}
    out = dict(rates=rate, power_ok=power_ok, fp_ok=fp_ok, pi_star=pistar, gate=gate)
    print(json.dumps(out, indent=1), flush=True)
    if gate:
        res, per, npg, nlab = vms_job(0); out.update(vms=res, vms_pages=npg, vms_labels=nlab, vms_per_section=per)
        p = res["exact"]["p"]; out["call"] = "labels recur on own page" if p < ALPHA else "no own-page recurrence" if p >= 0.05 else "undecided"
        print(json.dumps({k: out[k] for k in ("vms", "call")}, indent=1))
    else: print("GATE FAILED: VMS not scored")
    json.dump(out, open(D / "out_label_own_page.json", "w"), indent=1, default=str)

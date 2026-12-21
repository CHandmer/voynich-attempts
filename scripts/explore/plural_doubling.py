"""Registered 2026-12-09 (NOTES): are VMS adjacent repeats a plural-by-doubling device?
Primary: adjacency identity index AI = IE(gap1)/IE(gap2), with junction-matched controls. Controls first (--controls), then --vms.
-> reports/plural_doubling_controls.json, reports/plural_doubling.json"""
import re, json, sys, random, collections, pathlib, unicodedata, math
import numpy as np
from scipy.stats import spearmanr
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB
import alpha_numerals as AN
R = RB.R
NPAIRS = 29000

def vms_units(w): return re.findall(r"qo|ch|sh|cth|ckh|cph|cfh|[a-z]", w) or [w[:1]]
def first_unit(w, vms): return vms_units(w)[0] if vms else w[:1]

def pages_to_lines(pages): return [ws for p in pages.values() for ws in p] if isinstance(pages, dict) else [ws for p in pages for ws in p]

def cut(tokens, rng, LL, LP):
    """tokens -> list of pages (list of lines) with line lengths / lines-per-page drawn from the VMS distributions"""
    pages, i = [], 0
    while i < len(tokens):
        page = []
        for _ in range(rng.choice(LP)):
            L = rng.choice(LL);
            if i >= len(tokens): break
            page.append(tokens[i:i + L]); i += L
        if page: pages.append(page)
    return pages

def trim(pages, n=NPAIRS):
    out, s = [], 0
    for p in pages:
        if s >= n: break
        out.append(p); s += sum(max(0, len(l) - 1) for l in p)
    return out

def words_of(text):
    t = "".join(" " if unicodedata.category(ch)[0] in "PSZ" or ch in "-‐‑–—_" else ch for ch in text.lower())
    return [w for w in t.split() if not w.isdigit()]

def index(pages, vms, gaps=(1, 2), minc=20, msize=20):
    lines = [l for p in pages for l in p]
    freq = collections.Counter(w for l in lines for w in l); N = sum(freq.values()); f = {w: c / N for w, c in freq.items()}
    byfirst = collections.defaultdict(list)
    for w, c in freq.items(): byfirst[first_unit(w, vms)].append(w)
    M = {}
    for w, c in freq.items():
        if c < minc: continue
        cand = [v for v in byfirst[first_unit(w, vms)] if v != w and 0.5 * c <= freq[v] <= 2 * c]
        cand.sort(key=lambda v: abs(math.log(freq[v] / c)))
        if len(cand) >= 3: M[w] = cand[:msize]
    keys = {}
    for w, vs in M.items():
        for g in gaps:
            for v in [w] + vs: keys[(g, w, v)] = len(keys)
    X = np.zeros((len(pages), len(keys)))
    for pi, p in enumerate(pages):
        for l in p:
            for g in gaps:
                for a, b in zip(l, l[g:]):
                    k = keys.get((g, a, b))
                    if k is not None: X[pi, k] += 1
    return dict(M=M, f=f, keys=keys, X=X, freq=freq, lines=lines)

def ie_from(counts, I, g):
    num = 0.0; den = 0.0; f = I["f"]; K = I["keys"]
    for w, vs in I["M"].items():
        num += counts[K[(g, w, w)]]
        den += f[w] * np.mean([counts[K[(g, w, v)]] / f[v] for v in vs])
    return num, den

def ai(counts, I):
    n1, d1 = ie_from(counts, I, 1); n2, d2 = ie_from(counts, I, 2)
    ie1 = n1 / d1 if d1 else float("nan"); ie2 = n2 / d2 if d2 else float("nan")
    return ie1, ie2, ie1 / ie2 if ie2 else float("nan")

def bootstrap(I, B=1000, seed=7):
    rng = np.random.default_rng(seed); P = I["X"].shape[0]; out = []
    for _ in range(B):
        wts = np.bincount(rng.integers(0, P, P), minlength=P).astype(float)
        out.append(ai(wts @ I["X"], I)[2])
    a = np.array([x for x in out if np.isfinite(x)])
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

def triples(lines):
    obs = 0; D3 = collections.Counter(); after = collections.Counter(); pair = collections.Counter()
    for l in lines:
        for i in range(len(l) - 1):
            after[l[i]] += 1
            if l[i] == l[i + 1]:
                pair[l[i]] += 1
                if i + 2 < len(l):
                    D3[l[i]] += 1; obs += l[i + 2] == l[i]
    exp = sum(D3[w] * pair[w] / after[w] for w in D3)
    return dict(observed=obs, expected_chaining=round(exp, 2), ratio=round(obs / exp, 2) if exp else None, usable=exp >= 5)

def split_half(pages, vms, reps=20, seed=3):
    rng = random.Random(seed); rhos = []
    for _ in range(reps):
        idx = list(range(len(pages))); rng.shuffle(idx); h = [[pages[i] for i in idx[:len(idx) // 2]], [pages[i] for i in idx[len(idx) // 2:]]]
        res = []
        for hp in h:
            I = index(hp, vms, minc=10); c = I["X"].sum(0); f = I["f"]; K = I["keys"]; d = {}
            for w, vs in I["M"].items():
                r = []
                for g in (1, 2):
                    e = f[w] * np.mean([c[K[(g, w, v)]] / f[v] for v in vs]); r.append(math.log((c[K[(g, w, w)]] + 0.5) / (e + 0.5)))
                d[w] = r[0] - r[1]
            res.append(d)
        common = [w for w in res[0] if w in res[1]]
        if len(common) > 10: rhos.append(spearmanr([res[0][w] for w in common], [res[1][w] for w in common])[0])
    return dict(mean_rho=round(float(np.mean(rhos)), 3) if rhos else None, n_splits=len(rhos))

def run(name, pages, vms, B=1000):
    I = index(pages, vms); c = I["X"].sum(0); ie1, ie2, a = ai(c, I); lo, hi = bootstrap(I, B)
    lines = [l for p in pages for l in p]; pairs = sum(len(l) - 1 for l in lines); reps = sum(a_ == b for l in lines for a_, b in zip(l, l[1:]))
    r = dict(pages=len(pages), pairs=pairs, repeat_rate=round(100 * reps / pairs, 3), words_used=len(I["M"]), IE1=round(ie1, 3), IE2=round(ie2, 3), AI=round(a, 3), CI=[round(lo, 3), round(hi, 3)],
             triples=triples(lines), split_half=split_half(pages, vms))
    print(f"{name:32} pairs {pairs} rep {r['repeat_rate']}% words {r['words_used']} IE1 {r['IE1']} IE2 {r['IE2']} AI {r['AI']} CI {r['CI']} triples {r['triples']} split {r['split_half']}", flush=True)
    return r

def vms_dist():
    pages = RB.load(R / "data/raw/ZL3b-n.txt")
    return [len(l) for p in pages.values() for l in p], [len(p) for p in pages.values()]

def controls():
    LL, LP = vms_dist(); rng = random.Random(11); out = {}
    ind = words_of(AN.bible("Indonesian"))
    out["positive: Indonesian (Genesis on)"] = run("positive: Indonesian (Genesis on)", trim(cut(ind[:60000], rng, LL, LP)), False)
    out["positive: Indonesian (from middle)"] = run("positive: Indonesian (from middle)", trim(cut(ind[len(ind) // 2:len(ind) // 2 + 60000], rng, LL, LP)), False)
    lat = words_of(open(R / "data/corpora/medieval/lat_med_herbal.txt", encoding="utf-8", errors="replace").read())[:60000]
    fr = collections.Counter(lat); ranked = [w for w, _ in fr.most_common()]; S = set(ranked[30:2000])
    def plant(q, seed=5):
        r = random.Random(seed); t = []
        for w in lat:
            t.append(w)
            if w in S and r.random() < q: t.append(w)
        return trim(cut(t, random.Random(seed + 1), LL, LP))
    lo, hi = 0.0, 0.2
    for _ in range(25):
        q = (lo + hi) / 2; P = plant(q); L = [l for p in P for l in p]
        rate = sum(a == b for l in L for a, b in zip(l, l[1:])) / sum(len(l) - 1 for l in L)
        lo, hi = (q, hi) if rate < 0.0088 else (lo, q)
    out["plant: Latin herbal, content words doubled"] = run("plant: Latin herbal doubled (q=%.4f)" % q, plant(q), False); out["plant: Latin herbal, content words doubled"]["q"] = q
    out["reference: Latin herbal, no plant"] = run("reference: Latin herbal, no plant", trim(cut(lat, random.Random(6), LL, LP)), False)
    vp = list(RB.load(R / "data/raw/ZL3b-n.txt").values()); r2 = random.Random(9)
    out["negative: VMS shuffled within lines"] = run("negative: VMS shuffled within lines", [[r2.sample(l, len(l)) for l in p] for p in vp], True)
    import info_ledger as IL
    for g in ("gen:Timm", "gen:Gemini"):
        try:
            P = [[ws for ws, _, _ in ls] for _, _, ls in IL.get(g)]
            out["negative: " + g] = run("negative: " + g, trim(P), True)
        except Exception as e:
            out["negative: " + g] = dict(error=repr(e)); print(g, "ERROR", e)
    pos = [out[k]["AI"] for k in out if k.startswith(("positive: Indonesian (Genesis", "plant"))]
    neg = [out[k]["AI"] for k in out if k.startswith("negative") and "AI" in out[k]]
    tau = math.sqrt(min(pos) * max(neg))
    gate = dict(positive_ok=out["positive: Indonesian (Genesis on)"]["CI"][0] > 1.5, plant_ok=out["plant: Latin herbal, content words doubled"]["CI"][0] > 1.5,
                negatives_ok=all(out[k]["CI"][1] < tau for k in out if k.startswith("negative") and "AI" in out[k]))
    out["tau"] = round(tau, 3); out["gate"] = gate
    print("tau", round(tau, 3), "gate", gate)
    json.dump(out, open(R / "reports/plural_doubling_controls.json", "w"), indent=1, default=float)

def vms():
    C = json.load(open(R / "reports/plural_doubling_controls.json")); tau = C["tau"]; out = dict(tau=tau, gate=C["gate"])
    for name, path in [("ZL", "data/raw/ZL3b-n.txt"), ("Takahashi", "data/raw/IT2a-n.txt")]:
        r = run("VMS " + name, list(RB.load(R / path).values()), True)
        r["verdict"] = "supported" if (r["AI"] >= tau and r["CI"][0] > 1) else "disfavoured" if r["CI"][1] < tau else "inconclusive"
        out[name] = r
    v = {out["ZL"]["verdict"], out["Takahashi"]["verdict"]}
    out["verdict"] = v.pop() if len(v) == 1 else "inconclusive (transcriptions disagree)"
    print("verdict", out["verdict"])
    json.dump(out, open(R / "reports/plural_doubling.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    controls() if "--controls" in sys.argv else vms()

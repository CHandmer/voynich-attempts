"""Crossed calibration: cipher vs copying procedure (Casey's go, 2026-12-02; registered NOTES before any plant or VMS feature was computed).
Mechanism (homophonic cipher with a sticky encoder | self-citation copier) x word shape (short ~5-6 glyphs | long ~10) x route to the shape
(native | re-spaced) x plaintext/lexicon (Latin Bible | Latin herbal for ciphers; two lexicon settings for copiers) x parameter draws.
DEV plants fit the classifier; SEALED plants (fresh seeds and draws) + external copiers (Timm port outputs, Gemini generator) are read ONCE
for the validity gate; the VMS is read only if the gate passes.

  python scripts/cc.py plants      build dev + sealed plants -> data/cc/*.json
  python scripts/cc.py features    features for dev, sealed, external (never VMS) -> data/cc/features.json
  python scripts/cc.py gate        one-shot validity gate -> data/cc/gate.json (refuses to rerun)
  python scripts/cc.py vms         only if gate passed: VMS ZL + Takahashi (+ A-only, B-only secondary) -> data/cc/vms.json
"""
import sys, json, math, random, re, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
D = R / "data/cc"; D.mkdir(exist_ok=True)
GL = "abcdefghijklmnopqrstuv"          # plant glyph symbols (plants.A); 20, 21 = u, v used as nulls by the cipher
SAMPLE = dict(dev=list(range(3)), sealed=[100, 101])   # parameter-draw seeds per cell

# ---------------------------------------------------------------- plaintexts and layout
def toks(path):
    return re.findall(r"[^\W\d_]+", open(R / "data/corpora" / path, encoding="utf-8").read().lower())[:35000]
def plaintext(name):
    if name == "bible":
        import info_ledger as IL; lat = IL.get("wrap:bible:Latin"); return [w for _, _, ls in lat for ws, _, _ in ls for w in ws]
    return toks("medieval/lat_med_herbal.txt")
def layout(words, seed):
    import genre_wordorder as GW; return [v for v in GW.wrap([words], seed).values()]   # pages -> lines -> words (VMS line/page lengths)

# ---------------------------------------------------------------- cipher
def cipher(pt, shape, route, rng):
    s = rng.uniform(0.5, 0.95); H = rng.randint(8, 14); nulls = rng.uniform(0.0, 0.08)
    words = pt
    if shape == "short" and route == "native":   # abbreviate: drop vowels after the first letter (medieval-style), then encipher
        words = [w[0] + re.sub("[aeiouy]", "", w[1:]) for w in pt]
    singles = [(g,) for g in range(20)]; pairs = [(a, b) for a in range(20) for b in range(20)]
    if shape == "long" and route == "respaced": pool = rng.sample(pairs, 60)          # long route 2: pair-only groups
    else: pool = rng.sample(singles, 8) + rng.sample(pairs, 52)
    rng.shuffle(pool); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words))
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(H): code[c] += [pool.pop() for _ in range(2)]
    last = {}
    def el(c):
        if c in last and rng.random() < s: return last[c]
        g = rng.choice(code[c]); last[c] = g; return g
    def enc(w):
        h, b = [], []
        for c in w:
            h += list(el(c)); b.append(len(h))
            if rng.random() < nulls: h.append(rng.choice([20, 21])); b.append(len(h))
        return "".join(GL[x] for x in h), b
    out = []
    for w in words:
        e, b = enc(w)
        if shape == "short" and route == "respaced" and len(e) >= 6:   # false space at the group boundary nearest the middle
            cut = min(b[:-1] or [len(e)], key=lambda x: abs(x - len(e) / 2)); out += [e[:cut], e[cut:]] if 0 < cut < len(e) else [e]
        else: out.append(e)
    # decodability check: the concatenated glyph stream parses back to the plaintext letters with the key (nulls dropped)
    inv = defaultdict(list)
    for c, gs in code.items():
        for g in gs: inv["".join(GL[x] for x in g)].append(c)
    st = "".join(out[:3000]); ok = parses(st, inv, "".join(words)[:len(st)])
    return out[:35000], dict(stickiness=s, homophone_letters=H, nulls=nulls, decodes=ok)
def parses(stream, inv, target):
    """greedy-free check: DP over the stream; True if some parse (groups + nulls u/v) yields a prefix of target of the right letters."""
    n = len(stream); reach = {0: 0}   # stream position -> plaintext position (first found)
    for i in range(n):
        if i not in reach: continue
        j = reach[i]
        if stream[i] in "uv": reach.setdefault(i + 1, j)
        for L in (1, 2):
            g = stream[i:i + L]
            if g in inv and j < len(target) and target[j] in inv[g]: reach.setdefault(i + L, j + 1)
    return max(reach) >= n - 2

# ---------------------------------------------------------------- copier (own generic self-citation generator)
def lexicon(mean_len, size, rng):
    T = np.array([[rng.random() ** 3 for _ in range(22)] for _ in range(23)]); T /= T.sum(1, keepdims=True)   # sparse random glyph chain; row 22 = start
    lex = set()
    while len(lex) < size:
        L = max(2, int(np.random.default_rng(rng.randrange(1 << 30)).poisson(mean_len))); p = 22; w = ""
        for _ in range(L): p = int(np.random.default_rng(rng.randrange(1 << 30)).choice(22, p=T[p])); w += GL[p]
        lex.add(w)
    return sorted(lex), T
def copier(shape, route, setting, rng, layout_words):
    pc = rng.uniform(0.3, 0.7); pp = rng.uniform(0.0, 0.6); ms = rng.uniform(0.05, 0.3); mi = rng.uniform(0.0, 0.1); back = rng.randint(1, 4)
    mean_len = {"short": 5, "long": 10}[shape]
    if route == "respaced": mean_len = {"short": 10, "long": 5}[shape]     # build the other shape, then split / join
    lex, T = lexicon(mean_len, 2000 if setting == "A" else 5000, rng); zipf = 1.0 if setting == "A" else 1.15
    wts = np.array([1 / (r + 1) ** zipf for r in range(len(lex))]); wts /= wts.sum(); nr = np.random.default_rng(rng.randrange(1 << 30))
    def mutate(w):
        out = []
        for ch in w:
            r = rng.random()
            if r < ms: out.append(GL[int(nr.choice(22, p=T[GL.index(out[-1]) if out else 22]))])
            elif r < ms + mi / 2: continue
            else: out.append(ch)
            if rng.random() < mi / 2: out.append(GL[int(nr.choice(22, p=T[GL.index(out[-1])]))])
        return "".join(out) or w
    pages = []
    for pg in layout_words:
        lines = []
        for ln in pg:
            new = []
            for wi in range(len(ln)):
                src = [l for l in lines[-back:]]
                if src and rng.random() < pc:
                    if rng.random() < pp:
                        cand = [l[wi] for l in src if wi < len(l)]
                        w = rng.choice(cand) if cand else rng.choice([x for l in src for x in l])
                    else: w = rng.choice([x for l in src for x in l])
                    w = mutate(w)
                else: w = lex[int(nr.choice(len(lex), p=wts))]
                new.append(w)
            lines.append(new)
        pages.append(lines)
    flat = [w for pg in pages for l in pg for w in l]
    if route == "respaced":
        if shape == "short": flat = [y for w in flat for y in ([w[:len(w) // 2], w[len(w) // 2:]] if len(w) >= 6 else [w])]
        else: flat = [flat[i] + (flat[i + 1] if i + 1 < len(flat) else "") for i in range(0, len(flat), 2)]
    return flat[:35000], dict(copy=pc, same_position=pp, sub=ms, indel=mi, back_lines=back)

# ---------------------------------------------------------------- plant set
CELLS = [(m, sh, ro, px) for m in ("cipher", "copier") for sh in ("short", "long") for ro in ("native", "respaced")
         for px in (("bible", "herbal") if m == "cipher" else ("A", "B"))]
def build():
    pt = {k: plaintext(k) for k in ("bible", "herbal")}
    for part, seeds in SAMPLE.items():
        out = []
        for ci, (m, sh, ro, px) in enumerate(CELLS):
            for sd in seeds:
                rng = random.Random(1000 * ci + sd)
                if m == "cipher": words, meta = cipher(pt[px], sh, ro, rng)
                else: words, meta = copier(sh, ro, px, rng, layout(pt["bible"] * (2 if (sh, ro) == ("long", "respaced") else 1), sd))
                pages = layout(words, sd + 7)
                out.append(dict(mech=m, shape=sh, route=ro, src=px, seed=sd, meta=meta, mean_len=float(np.mean([len(w) for w in words])), pages=pages))
                print(part, m, sh, ro, px, sd, "mean len %.2f" % out[-1]["mean_len"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in meta.items()}, flush=True)
        json.dump(out, open(D / f"plants_{part}.json", "w"))
def externals():
    ex = []
    for f in sorted((R / "data/timm_port").glob("*_35k.txt")):
        L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; ex.append(dict(mech="copier", name="Timm port " + f.stem, pages=[L[i:i + 29] for i in range(0, len(L), 29)]))
    import p3_ruler as P3; P3.setup()
    for sd in (42, 43, 44):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0, seed=sd)
        ex.append(dict(mech="copier", name=f"Gemini generator seed {sd}", pages=[[l for l in ls if l] for a, b, ls in sp]))
    return ex

# ---------------------------------------------------------------- features (frozen with this commit)
def red(a, b, cap):
    """edit distance, early exit above cap"""
    if abs(len(a) - len(b)) > cap: return cap + 1
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        if min(c) > cap: return cap + 1
        p = c
    return p[-1]
def features(pages, seed=0):
    """F1 positional source: log(obs/expected) share of near-copied words whose near-copy (relative edit distance <= 1/3, previous 3 lines)
         sits at the same word index, expected from the same words with indices shuffled within lines.
       F2 substitution concentration: normalised entropy of the unordered glyph pairs swapped in same-length, 1-substitution near-copy pairs.
       F3 exact vs near: log((exact repeats + 1) / (non-exact near-copies + 1)) within the previous 3 lines.
       F4 word-order: relative drop in next-word-type entropy (top-20 types) vs a within-page shuffle."""
    rng = random.Random(seed); same = exp = n_near = 0; sub = Counter(); ex = nr = 0
    for pg in pages:
        pg = [l for l in pg if l]
        for li in range(1, len(pg)):
            prev = pg[max(0, li - 3):li]
            for wi, w in enumerate(pg[li]):
                cap = max(1, len(w) // 3); hit_idx = set(); exact = False
                for l in prev:
                    for j, x in enumerate(l):
                        d = red(w, x, cap)
                        if d <= cap:
                            hit_idx.add(j); exact |= d == 0
                            if d == 1 and len(w) == len(x):
                                k = [(p, q) for p, q in zip(w, x) if p != q]
                                if len(k) == 1: sub[tuple(sorted(k[0]))] += 1
                if hit_idx:
                    n_near += 1; same += wi in hit_idx; exp += rng.randrange(len(pg[li])) in hit_idx
                    ex += exact; nr += not exact
    G = len({c for pg in pages for l in pg for w in l for c in w}); Hs = -sum(v / sum(sub.values()) * math.log2(v / sum(sub.values())) for v in sub.values()) if sub else 0.0
    F1 = math.log((same + 1) / (exp + 1)); F2 = Hs / math.log2(max(2, G * (G - 1) / 2)); F3 = math.log((ex + 1) / (nr + 1))
    toks_ = [w for pg in pages for l in pg for w in l]; top = {w for w, _ in Counter(toks_).most_common(20)}
    def cond_H(seq):
        c = Counter((a, b) for a, b in zip(seq, seq[1:]) if a in top and b in top); ca = Counter(a for a, b in c.elements())
        n = sum(c.values()); return -sum(v / n * math.log2(v / ca[a]) for (a, b), v in c.items()) if n else 0.0
    sh = []
    for pg in pages:
        t = [w for l in pg for w in l]; rng.shuffle(t); sh += t
    h0, h1 = cond_H(sh), cond_H(toks_); F4 = (h0 - h1) / h0 if h0 else 0.0
    return dict(F1=F1, F2=F2, F3=F3, F4=F4, near_share=n_near / max(1, len(toks_)), text_mean_len=float(np.mean([len(w) for w in toks_])))
FEATS = ["F1", "F2", "F3", "F4"]

def run_features():
    from multiprocessing import Pool
    items = []
    for part in SAMPLE:
        for p in json.load(open(D / f"plants_{part}.json")): items.append((part, {k: v for k, v in p.items() if k != "pages"}, p["pages"]))
    for e in externals(): items.append(("external", {k: v for k, v in e.items() if k != "pages"}, e["pages"]))
    with Pool(2) as pool: fs = pool.map(_f, [x[2] for x in items])
    out = [dict(part=a, **b, **f) for (a, b, _), f in zip(items, fs)]
    json.dump(out, open(D / "features.json", "w"), indent=1); print(len(out), "feature rows")
def _f(pages): return features(pages)

def fit(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.array([[r[k] for k in FEATS] for r in rows]); y = np.array([r["mech"] == "cipher" for r in rows])
    sc = StandardScaler().fit(X); m = LogisticRegression(C=1.0).fit(sc.transform(X), y); return sc, m
def predict(sc, m, rows): return m.predict_proba(sc.transform(np.array([[r[k] for k in FEATS] for r in rows])))[:, 1]
def gate():
    G = D / "gate.json"
    if G.exists() and "--force" not in sys.argv: print("gate already read once:", open(G).read()); return
    F = json.load(open(D / "features.json")); dev = [r for r in F if r["part"] == "dev"]; sea = [r for r in F if r["part"] == "sealed"]; ext = [r for r in F if r["part"] == "external"]
    acc = lambda sc, m, rs: float(np.mean([(p >= 0.5) == (r["mech"] == "cipher") for p, r in zip(predict(sc, m, rs), rs)])) if rs else None
    sc, m = fit(dev); res = dict(overall=acc(sc, m, sea))
    for a, b in (("long", "short"), ("short", "long")):
        s2, m2 = fit([r for r in dev if r["shape"] == a]); res[f"fit {a} -> sealed {b}"] = acc(s2, m2, [r for r in sea if r["shape"] == b])
    s3, m3 = fit([r for r in dev if not (r["mech"] == "cipher" and r["src"] == "herbal")]); res["fit no-herbal -> sealed herbal ciphers"] = acc(s3, m3, [r for r in sea if r["mech"] == "cipher" and r["src"] == "herbal"])
    for ro in ("native", "respaced"):
        s4, m4 = fit([r for r in dev if r["route"] != ro]); res[f"fit without {ro} -> sealed {ro}"] = acc(s4, m4, [r for r in sea if r["route"] == ro])
    res["externals as copier"] = acc(sc, m, ext); res["external probs"] = {r["name"]: float(p) for r, p in zip(ext, predict(sc, m, ext))}
    res["passed"] = bool(res["overall"] >= 0.9 and all(v >= 0.8 for k, v in res.items() if k.startswith("fit")) and res["externals as copier"] >= 0.8)
    res["coef"] = dict(zip(FEATS, m.coef_[0].tolist())); json.dump(res, open(G, "w"), indent=1); print(json.dumps(res, indent=1))
def vms():
    g = json.load(open(D / "gate.json"))
    if not g["passed"]: print("gate failed; the VMS is not read"); return
    import glm_controls3 as C3
    F = json.load(open(D / "features.json")); dev = [r for r in F if r["part"] == "dev"]; cal = [r for r in F if r["part"] in ("dev", "sealed", "external")]
    sc, m = fit(dev); X = sc.transform(np.array([[r[k] for k in FEATS] for r in cal])); Ci = np.linalg.pinv(np.cov(X.T)); mu = X.mean(0)
    dist = lambda x: float(np.sqrt((x - mu) @ Ci @ (x - mu))); thr = float(np.percentile([dist(x) for x in X], 99))
    out = dict(ood_threshold=thr)
    for name, path, sel in (("ZL", "ZL3b-n.txt", None), ("Takahashi", "IT2a-n.txt", None), ("ZL A only", "ZL3b-n.txt", "A"), ("ZL B only", "ZL3b-n.txt", "B")):
        pg = [[ws for ws, _, _ in ls] for k, s, ls in C3.pages(path, True) if sel is None or s.startswith(sel + "|")]
        f = features(pg); x = sc.transform(np.array([[f[k] for k in FEATS]]))[0]; p = float(m.predict_proba(x[None])[0, 1])
        out[name] = dict(features=f, p_cipher=p, mahalanobis=dist(x), in_range=dist(x) <= thr); print(name, json.dumps(out[name]), flush=True)
    a, b = out["ZL"], out["Takahashi"]
    out["verdict"] = ("out of range" if not (a["in_range"] and b["in_range"]) else "cipher-like" if min(a["p_cipher"], b["p_cipher"]) >= 0.8
                      else "copier-like" if max(a["p_cipher"], b["p_cipher"]) <= 0.2 else "undecided")
    print("verdict:", out["verdict"]); json.dump(out, open(D / "vms.json", "w"), indent=1)
if __name__ == "__main__":
    {"plants": build, "features": run_features, "gate": gate, "vms": vms}[sys.argv[1]]()

"""Registered 2026-12-05 (NOTES): Bacon biliteral search over binary VMS features. -> reports/biliteral.json"""
import sys, re, json, random, pathlib, numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
A24 = "abcdefghiklmnopqrstuwxyz"; A26 = "abcdefghijklmnopqrstuvwxyz"; IDX = {c: i for i, c in enumerate(A24)}
norm = lambda c: IDX.get({"j": "i", "v": "u"}.get(c, c))
# ---------- language models ----------
LM_SRC = {"lat": ["medieval/lat_med_herbal.txt", "genre/lat_apicius.txt", "genre/lat_celsus5.txt"], "ita": ["genre/ita_cucina.txt"],
          "gmh": ["medieval/gmh.txt", "genre/gmh_bgs.txt"], "enm": ["medieval/enm.txt", "genre/enm_cury.txt"], "fro": ["medieval/fro.txt", "genre/frm_menagier.txt"],
          "spa": ["medieval/spa_old.txt"], "ces": ["medieval/ces_old_prose.txt"], "cat": ["medieval/cat_med.txt", "genre/cat_coch.txt"],
          "oci": ["medieval/oci_old.txt"], "dum": ["medieval/dum.txt"], "por": ["medieval/por_old.txt"]}
def letters(t): return [i for i in (norm(c) for c in t.lower()) if i is not None]
LMS = {}
for lang, fs in LM_SRC.items():
    s = np.array([i for f in fs for i in letters(open(R / "data/corpora" / f, encoding="utf-8", errors="replace").read())])
    tri = np.full((24, 24, 24), 0.1); np.add.at(tri, (s[:-2], s[1:-1], s[2:]), 1); tri = np.log2(tri / tri.sum(2, keepdims=True))
    uni = np.bincount(s, minlength=24) + 0.1; uni = np.log2(uni / uni.sum()); LMS[lang] = (tri, uni)
# ---------- feature streams ----------
UNITS = re.compile(r"ckh|cth|cph|cfh|ch|sh|i+|e+|.")
words = []  # (word, page, lang)
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    for w in l.words:
        if "?" in w or "*" in w: continue
        words.append((w, l.page, l.props.get("L")))
def firstg(w):
    m = re.search(r"ckh|cth|k|t", w); return None if not m else m.group(0)
WF = {
 "w_irun": lambda w: (lambda r: None if not r else int(len(r[0]) >= 2))(re.findall(r"i+", w)),
 "w_k_t": lambda w: (lambda g: None if g not in ("k", "t") else int(g == "t"))(firstg(w)),
 "w_plain_bench": lambda w: (lambda g: None if g is None else int(g in ("ckh", "cth")))(firstg(w)),
 "w_ch_sh": lambda w: 0 if w.startswith("ch") else 1 if w.startswith("sh") else None,
 "w_q": lambda w: int(w.startswith("q")), "w_o": lambda w: int(w.startswith("o")), "w_d": lambda w: int(w.startswith("d")),
 "w_y_n": lambda w: 0 if w.endswith("y") else 1 if w.endswith("n") else None, "w_y": lambda w: int(w.endswith("y")),
 "w_dy_ey": lambda w: 0 if w.endswith("dy") else 1 if w.endswith("ey") else None,
 "w_erun": lambda w: (lambda r: None if not r else int(len(max(r, key=len)) >= 2))(re.findall(r"e+", w)),
 "w_a_o_lr": lambda w: (lambda m: None if not m else int(m.group(1) == "o"))(re.search(r"([ao])[lr]", w)),
 "w_len_par": lambda w: len(w) % 2, "w_len_45": lambda w: int(len(w) >= 5)}
GF = {"g_k_t": {"k": 0, "t": 1}, "g_p_f": {"p": 0, "f": 1}, "g_ch_sh": {"ch": 0, "sh": 1}, "g_a_o": {"a": 0, "o": 1}, "g_e_o": {"e": 0, "o": 1},
      "g_l_r": {"l": 0, "r": 1}, "g_e_ee": None, "g_i_ii": None}
def stream(feat, scope):
    bits, pages = [], []
    for w, pg, L in words:
        if scope != "all" and L != scope: continue
        if feat in WF:
            b = WF[feat](w)
            if b is not None: bits.append(b); pages.append(pg)
        else:
            for u in UNITS.findall(w):
                if feat == "g_e_ee": b = (int(len(u) >= 2) if u[0] == "e" else None)
                elif feat == "g_i_ii": b = (int(len(u) >= 2) if u[0] == "i" else None)
                else: b = GF[feat].get(u)
                if b is not None: bits.append(b); pages.append(pg)
    return np.array(bits, np.int8), np.array(pages)
FEATS = list(WF) + list(GF); SCOPES = ["all", "A", "B"]
# ---------- decode + score ----------
POW = np.array([16, 8, 4, 2, 1]); MAP26 = np.array([norm(c) for c in A26])
def decode(bits, off, rev, inv, alpha):
    b = bits[off:]; n = len(b) // 5; g = b[:n * 5].reshape(n, 5)
    if inv: g = 1 - g
    if rev: g = g[:, ::-1]
    v = g @ POW
    if alpha == 24: ok = v < 24; c = np.where(ok, v, 0)
    else: ok = v < 26; c = np.where(ok, MAP26[np.minimum(v, 25)], 0)
    return c, ok
def score(c, ok, win=300):
    best = (-99.0, None)
    for lang, (tri, uni) in LMS.items():
        g = np.where(ok, uni[c], -8.0); full = ok[2:] & ok[1:-1] & ok[:-2]  # v3: absolute log2 P (unigram where no full context)
        gg = tri[c[:-2], c[1:-1], c[2:]]; g[2:] = np.where(full, gg, g[2:])
        tot = g.mean() if len(g) else -99
        if len(g) > win:
            cs = np.concatenate([[0], np.cumsum(g)]); wm = ((cs[win:] - cs[:-win]) / win); i = int(wm.argmax()); m = float(wm[i])
        else: m, i = tot, 0
        s = max(m, tot)
        if s > best[0]: best = (float(s), (lang, i, float(tot), float(m)))
    return best
def search(streams, top=5):
    res = []
    for (feat, scope), bits in streams.items():
        if len(bits) < 50: continue
        for off in range(5):
            for rev in (0, 1):
                for inv in (0, 1):
                    for alpha in (24, 26):
                        c, ok = decode(bits, off, rev, inv, alpha); s, info = score(c, ok)
                        res.append((s, feat, scope, off, rev, inv, alpha, info))
    res.sort(key=lambda r: -r[0]); return res[:top], len(res)
def shuffled(streams_pages, rng):
    out = {}
    for k, (bits, pages) in streams_pages.items():
        b = bits.copy()
        for pg in np.unique(pages):
            idx = np.where(pages == pg)[0]; b[idx] = rng.permutation(b[idx])
        out[k] = b
    return out
def bacon_bits(text, off, rev, inv, rng):
    L = letters(text)
    bits = []
    for x in L:
        g = [(x >> (4 - j)) & 1 for j in range(5)]
        if rev: g = g[::-1]
        if inv: g = [1 - q for q in g]
        bits += g
    return np.array(bits, np.int8)
if __name__ == "__main__":
    SP = {(f, s): stream(f, s) for f in FEATS for s in SCOPES}
    print({k: len(v[0]) for k, v in SP.items() if k[1] == "all"})
    rng = np.random.default_rng(0)
    # null: max over full search on shuffled streams
    NN = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    null_max = []
    for i in range(NN):
        top, n = search(shuffled(SP, rng), top=1); null_max.append(top[0][0]); print("null", i, round(top[0][0], 3), top[0][1:7], flush=True)
    thr = max(null_max)
    # planted positives
    msg = open(R / "data/corpora/genre/lat_bened.txt", encoding="utf-8", errors="replace").read()[20000:24000]
    lt = "".join(A24[i] for i in letters(msg))[:300]
    plants = {}
    for name, feat, noise in (("irun_clean", "w_irun", 0.0), ("ao_noise05", "g_a_o", 0.05), ("len45_clean", "w_len_45", 0.0), ("kt_clean", "g_k_t", 0.0)):
        r = random.Random(name); off, rev, inv = r.randrange(5), r.randrange(2), r.randrange(2)
        st = {k: v[0].copy() for k, v in SP.items()}; b = st[(feat, "all")]
        pb = bacon_bits(lt, 0, rev, inv, r); start = r.randrange(0, len(b) - len(pb) - 10) // 5 * 5 + off
        if noise: flip = np.array([r.random() < noise for _ in pb]); pb = np.where(flip, 1 - pb, pb)
        b[start:start + len(pb)] = pb
        for sc in ("A", "B"): pass  # plant only in 'all' scope stream
        top, n = search(st, top=3); first = top[0]
        plants[name] = dict(score=first[0], top=[t[:7] for t in top], true=(off, rev, inv), ranked_first=first[1] == feat and first[2] == "all" and tuple(first[3:6]) == (off, rev, inv), above_null=first[0] > thr)
        print("PLANT", name, round(first[0], 3), first[1:7], "above null:", first[0] > thr, flush=True)
    gate = all(p["ranked_first"] and p["above_null"] for p in plants.values())
    top, n = search({k: v[0] for k, v in SP.items()}, top=10)
    real = [dict(score=t[0], feat=t[1], scope=t[2], off=t[3], rev=t[4], inv=t[5], alpha=t[6], info=t[7]) for t in top]
    verdict = "VOID (planted gate failed)" if not gate else ("CANDIDATE above null: inspect" if real[0]["score"] > thr else "no biliteral message on these features at this power")
    # decoded text of best real variant (for eye inspection)
    b0 = real[0]; c, ok = decode(SP[(b0["feat"], b0["scope"])][0], b0["off"], b0["rev"], b0["inv"], b0["alpha"])
    sample = "".join(A24[x] if o else "#" for x, o in zip(c[:300], ok[:300]))
    out = dict(n_variants=n, null_max=null_max, threshold=thr, plants=plants, gate=gate, real_top=real, best_sample=sample, verdict=verdict)
    json.dump(out, open(R / "reports/biliteral.json", "w"), indent=1, default=str)
    print("threshold", round(thr, 3), "real best", round(real[0]["score"], 3), real[0]["feat"], real[0]["scope"], real[0]["info"]); print(sample[:200]); print("VERDICT", verdict)

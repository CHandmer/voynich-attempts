"""Pre-registered (NOTES 2026-11-24): phonotactic survey. 103 WikiPron lexicons, each word in spelling and IPA; label-free adjacency features;
VMS under T0-T3 (+ A, B under T2), Timm and Gemini generators. -> data/out_phonotactics.json"""
import sys, json, pathlib, random, math, unicodedata, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from vowel_consonant import sukhotin, maxcut
WP = D / "dl_wikipron"; N = 3000
T1 = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
INV = {"T0": [], "T1": T1, "T2": T1 + ["iiin", "iin", "in", "iir", "ir", "eee", "ee"],
       "T3": T1 + ["aiiin", "aiin", "ain", "aiir", "air", "iiin", "iin", "in", "iir", "ir", "eee", "ee", "qo", "dy"]}
FAM = {**{k: "Indo-European" for k in "ang ast bel ben bul cat ces cym dan deu ell eng enm fao fas fra gla gle glg grc guj hbs hin hye isl ita lat lit ltz mar mkd nld nno nob pol por ron rsk rus san sga slk slv spa sqi swe tgk ukr urd yid asm".split()},
       **{k: "Afro-Asiatic" for k in "aii ajp ara egy heb mlt syc".split()}, **{k: "Turkic" for k in "aze klj tur".split()},
       **{k: "Austronesian" for k in "bcl ceb ind msa tgl".split()}, **{k: "Sino-Tibetan" for k in "bod cdo cjy cmn cpx gan hak hsn ltc mnp mya nan och wuu yue kix".split()},
       **{k: "Uralic" for k in "fin hun izh sme vot".split()}, **{k: "Dravidian" for k in "mal tam tel".split()}, **{k: "Austroasiatic" for k in "khm vie".split()},
       **{k: "Tai-Kadai" for k in "lao tha".split()}, **{k: "Constructed" for k in "epo ido".split()},
       "eus": "Basque", "kat": "Kartvelian", "jpn": "Japonic", "kor": "Koreanic", "mon": "Mongolic", "yor": "Atlantic-Congo", "ady": "Abkhaz-Adyghe"}
ALPHA = {"Latin", "Cyrillic", "Greek", "Armenian", "Georgian"}
DROP = set("ˈˌ.‿|‖")

def toks(w, units):
    out, i = [], 0
    while i < len(w):
        for u in units:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out

def features(words):
    """words: list of symbol tuples (types). Label-free adjacency features."""
    words = [w for w in words if len(w) >= 1]; rng = random.Random(1)
    syms = sorted({s for w in words for s in w}); ix = {s: i for i, s in enumerate(syms)}; n = len(syms)
    c1 = collections.Counter(s for w in words for s in w); tot = sum(c1.values())
    H1 = -sum(v / tot * math.log2(v / tot) for v in c1.values())
    seq = [("#",) + tuple(w) + ("#",) for w in words]
    big = collections.Counter((a, b) for w in seq for a, b in zip(w, w[1:])); prv = collections.Counter(a for w in seq for a in w[:-1])
    nb = sum(big.values()); h2 = -sum(v / nb * math.log2(v / prv[a]) for (a, b), v in big.items())
    inner = collections.Counter((a, b) for w in words for a, b in zip(w, w[1:]))
    sh = [tuple(rng.sample(list(w), len(w))) for w in words for _ in range(5)]
    inner_s = collections.Counter((a, b) for w in sh for a, b in zip(w, w[1:]))
    # fill: distinct attested bigrams / distinct bigrams in an equal-sized sample of within-word-shuffled bigrams (5 draws)
    real_n = sum(inner.values()); pool = [p for w in sh for p in zip(w, w[1:])]
    fl = [len(inner) / len(set(rng.sample(pool, real_n))) for _ in range(5)] if real_n and len(pool) >= real_n else [float("nan")]
    fill = float(np.mean(fl))
    dbl = sum(v for (a, b), v in inner.items() if a == b) / max(real_n, 1); dbl_s = sum(v for (a, b), v in inner_s.items() if a == b) / max(sum(inner_s.values()), 1)
    double = dbl / dbl_s if dbl_s > 0 else float("nan")
    M = np.zeros((n, n))
    for (a, b), v in inner.items(): M[ix[a], ix[b]] += v
    Ms = M + M.T; cut, _ = maxcut(Ms, syms, starts=50)
    Mss = np.zeros((n, n))
    for (a, b), v in inner_s.items(): Mss[ix[a], ix[b]] += v
    cut_s, _ = maxcut(Mss + Mss.T, syms, starts=20); alt = cut - cut_s
    V = sukhotin(Ms, syms)
    runs, ini, fin = [], [], []
    for w in words:
        cv = "".join("V" if s in V else "C" for s in w); rs = [len(r) for r in cv.split("V") if r]; runs += rs
        ini.append(len(cv) - len(cv.lstrip("C"))); fin.append(len(cv) - len(cv.rstrip("C")))
    c3 = float(np.mean([r >= 3 for r in runs])) if runs else 0.0
    def H(c): t = sum(c.values()); return -sum(v / t * math.log2(v / t) for v in c.values())
    asym = (H(collections.Counter(w[0] for w in words)) - H(collections.Counter(w[-1] for w in words))) / H1
    # block4: 4 classes by k-means on [P(next|x), P(prev|x)] profiles (boundary included)
    S = syms + ["#"]; jx = {s: i for i, s in enumerate(S)}; B = np.zeros((len(S), len(S)))
    for (a, b), v in big.items(): B[jx[a], jx[b]] += v
    prof = np.hstack([B / np.maximum(B.sum(1, keepdims=True), 1), B.T / np.maximum(B.sum(0)[:, None], 1)])[:-1]
    def mi(Bm): P = Bm / Bm.sum(); pa = P.sum(1, keepdims=True); pb = P.sum(0, keepdims=True); m = P > 0; return float((P[m] * np.log2(P[m] / (pa @ pb)[m])).sum())
    best = None
    for seed in range(10):
        r = np.random.default_rng(seed); C = prof[r.choice(len(prof), 4, replace=False)]
        for _ in range(50):
            lab = ((prof[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C = np.array([prof[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(4)])
        lab = np.append(lab, 4); Bc = np.zeros((5, 5)); np.add.at(Bc, (lab[:, None].repeat(len(S), 1), lab[None].repeat(len(S), 0)), B)
        v = mi(Bc); best = v if best is None or v > best else best
    block4 = best / mi(B)
    L = [len(w) for w in words]
    return dict(h2=h2, fill=fill, double=double, alt=alt, c3=c3, ini=float(np.mean(ini)), fin=float(np.mean(fin)), asym=asym, block4=block4,
                inv=2 ** H1, wlen=float(np.mean(L)), wsd=float(np.std(L)), nsym=n, nvowel=len(V))

def lexicon(f):
    rows = []
    for l in open(WP / "tsv" / f, encoding="utf-8"):
        p = l.rstrip("\n").split("\t")
        if len(p) < 2 or " " in p[0] or "-" in p[0]: continue
        ipa = tuple(s for s in p[1].split(" ") if s and s not in DROP)
        ipa = tuple("".join(ch for ch in s if ch not in DROP) for s in ipa); ipa = tuple(s for s in ipa if s)
        orth = tuple(ch for ch in unicodedata.normalize("NFC", p[0].lower()) if ch.isalpha() or unicodedata.category(ch).startswith("M"))
        if ipa and orth: rows.append((orth, ipa))
    rows = sorted(set(rows)); random.Random(0).shuffle(rows); return rows[:N]

def job_lang(row):
    f, n, name, script = row; iso = f[:3]; lx = lexicon(f)
    return dict(iso=iso, name=name, script=script.split(" / ")[0], family=FAM.get(iso, "?"), n=len(lx),
                ipa=features([b for a, b in lx]), orth=features([a for a, b in lx]))

def vms_types(pages, sel=None):
    ws = sorted({w for p, s, ls in pages if sel is None or s.startswith(sel + "|") for l in ls for w in l[0]}); random.Random(0).shuffle(ws); return ws[:N]
def job_vms(a):
    name, inv = a
    import info_ledger as IL
    if name.startswith("VMS"): pg = IL.get("VMS"); ws = vms_types(pg, None if name == "VMS" else name[-1])
    else: ws = vms_types(IL.get(name))
    U = sorted(INV[inv], key=len, reverse=True); return f"{name} {inv}", features([tuple(toks(w, U)) for w in ws])

if __name__ == "__main__":
    pick = [l.rstrip("\n").split("\t") for l in open(WP / "pick.txt")]
    jobs = [("VMS", t) for t in INV] + [("VMS A", "T2"), ("VMS B", "T2"), ("gen:Timm", "T2"), ("gen:Gemini", "T2")]
    with ProcessPoolExecutor(6) as ex:
        L = list(ex.map(job_lang, pick)); Vr = dict(ex.map(job_vms, jobs))
    json.dump(dict(langs=L, vms=Vr), open(D / "out_phonotactics_raw.json", "w"), indent=1); print("raw done", len(L), flush=True)

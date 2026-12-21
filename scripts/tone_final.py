"""Pre-registered (NOTES 2026-11-24): is the VMS word-final glyph tone-like? R = H(F|stem)/H(F), shuffle-adjusted.
-> data/out_tone_final.json. Run with python -I, 2 workers."""
import sys, json, re, math, random, pathlib, unicodedata, collections
from concurrent.futures import ProcessPoolExecutor
R_ = pathlib.Path(__file__).resolve().parents[1]; D = R_ / "data"
sys.path[:0] = ["-gemini/collab/gemini", str(R_ / "scripts"), str(R_)]
NT = 30000; MINS = 10; NNULL = 20
NONTONAL = ["Latin", "Italian", "Spanish", "German", "English", "Finnish", "Turkish", "Hungarian"]

def H(c):
    t = sum(c.values()); return -sum(v / t * math.log2(v / t) for v in c.values() if v)

def stat(units):
    """units: list of token unit-tuples (len >= 2 kept)."""
    toks = [tuple(u) for u in units if len(u) >= 2][:NT]
    sc = collections.Counter(t[:-1] for t in toks); keep = [t for t in toks if sc[t[:-1]] >= MINS]
    F = [t[-1] for t in keep]; S = [t[:-1] for t in keep]
    def cond(F):
        by = collections.defaultdict(collections.Counter)
        for s, f in zip(S, F): by[s][f] += 1
        n = len(F); return sum(sum(c.values()) / n * H(c) for c in by.values())
    hF = H(collections.Counter(F)); r = cond(F) / hF
    rng = random.Random(0); nulls = []
    for _ in range(NNULL):
        G = F[:]; rng.shuffle(G); nulls.append(cond(G) / hF)
    allf = collections.Counter(t[-1] for t in toks); anyp = collections.Counter(x for t in toks for x in t)
    excl = sum(v for f, v in allf.items() if v >= 0.9 * anyp[f]) / sum(allf.values())
    return dict(tokens=len(toks), used=len(keep), stems=sum(1 for s in sc if sc[s] >= MINS), R=r, R_null=sum(nulls) / NNULL,
                R_adj=r / (sum(nulls) / NNULL), effF=2 ** hF, excl=excl, top=collections.Counter(F).most_common(8))

# ---------------- sources
def bible(lang):
    import bible_families as BF
    out = []
    for v in BF.verses(BF.RAW / f"{lang}.xml"):
        out += [tuple(w) for w in BF.words(lang, v)]
        if len(out) > NT * 2: break
    return out
VT = {"̀": "f", "́": "s", "̉": "r", "̃": "x", "̣": "j"}
def telex(w):
    d = unicodedata.normalize("NFD", w); t = [VT[c] for c in d if c in VT]
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in VT)); return tuple(base) + tuple(t[:1])
def vietnamese():
    import bible_families as BF; out = []
    for v in BF.verses(BF.RAW / "Vietnamese.xml"):
        out += [telex(w) for w in "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in unicodedata.normalize("NFC", v.lower())).split()]
        if len(out) > NT * 2: break
    return out
def hmong():
    import tonal_stripped as TS
    return [tuple(w) for l in TS.hmong()["Hmong syllables (RPA)"][0] for w in l]
def canto():
    import pycantonese as pc
    U = [[t.jyutping for t in u.tokens if t.jyutping] for u in pc.hkcancor().utterances()]
    syl = [s for u in U for w in u for s in re.findall(r"[a-z]+\d", w)]
    return {"Cantonese syllables (Jyutping)": [tuple(s[:-1]) + (s[-1],) for s in syl],
            "[desc] Cantonese words (Jyutping)": [tuple(w) for u in U for w in u if re.fullmatch(r"([a-z]+\d)+", w)]}
def mandarin():
    import bible_families as BF
    from pypinyin import lazy_pinyin, Style
    S, W = [], []
    for v in BF.verses(BF.RAW / "Chinese-tok.xml"):
        for w in v.split():
            if re.fullmatch(r"[一-鿿]+", w):
                p = lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True); S += [tuple(x) for x in p]; W.append(tuple("".join(p)))
        if len(S) > NT * 2: break
    return {"Mandarin syllables (pinyin)": S, "[desc] Mandarin words (pinyin)": W}
def vms(name, inv):
    import info_ledger as IL
    from phonotactics import INV, toks
    U = sorted(INV[inv], key=len, reverse=True)
    if name.startswith("gen:"): pg = IL.get(name); sel = None
    else: pg = IL.get("VMS"); sel = None if name == "VMS" else name[-1]
    ws = [w for p, s, ls in pg if sel is None or s.startswith(sel + "|") for l in ls for w in l[0]]
    return [tuple(toks(w, U)) for w in ws]

def job(a):
    kind, x = a
    if kind == "bible": return {f"[N] {x}": stat(bible(x))}
    if kind == "planted":
        rng = random.Random(3); L = bible("Latin"); lt = "qxzkw"
        return {"[planted] Latin + random final": stat([t + (rng.choices(lt, [5, 3, 2, 1, 1])[0],) for t in L])}
    if kind == "viet": return {"[T] Vietnamese syllables (Telex final)": stat(vietnamese())}
    if kind == "hmong": return {"[T] Hmong syllables (RPA)": stat(hmong())}
    if kind == "canto": return {("[T] " + k if not k.startswith("[") else k): stat(v) for k, v in canto().items()}
    if kind == "mand": return {("[T] " + k if not k.startswith("[") else k): stat(v) for k, v in mandarin().items()}
    name, inv = x; return {f"{'[desc] ' if name.startswith('gen:') else ''}{name} {inv}": stat(vms(name, inv))}

if __name__ == "__main__":
    jobs = [("bible", l) for l in NONTONAL] + [("planted", 0), ("viet", 0), ("hmong", 0), ("canto", 0), ("mand", 0)]
    jobs += [("vms", (n, i)) for n in ("VMS", "VMS A", "VMS B") for i in ("T0", "T2")] + [("vms", (g, "T2")) for g in ("gen:Timm", "gen:Gemini")]
    res = {}
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(job, jobs):
            res.update(r)
            for k, v in r.items(): print(f"{k:45s} tok {v['tokens']:6d} used {v['used']:6d} R {v['R']:.3f} null {v['R_null']:.3f} adj {v['R_adj']:.3f} effF {v['effF']:.1f} excl {v['excl']:.2f} {v['top'][:5]}", flush=True)
    T = [v["R_adj"] for k, v in res.items() if k.startswith("[T]")]; N = [v["R_adj"] for k, v in res.items() if k.startswith("[N]")]
    lo, hi = min(T), max(N); calib = lo > hi; planted = res["[planted] Latin + random final"]["R_adj"] >= 0.9
    V = {k: v["R_adj"] for k, v in res.items() if k.startswith("VMS")}
    call = "void" if not (calib and planted) else "tone-like" if all(x >= lo for x in V.values()) else "not tone-like" if all(x <= hi for x in V.values()) else "undecided"
    gens = {k: v["R_adj"] for k, v in res.items() if "gen:" in k}
    if call == "tone-like" and all(x >= lo for x in gens.values()): call += " (no power: generators also tone-like)"
    out = dict(results=res, T_min=lo, N_max=hi, calibration=calib, planted_ok=planted, vms=V, generators=gens, call=call)
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1, default=str))
    json.dump(out, open(D / "out_tone_final.json", "w"), indent=1, ensure_ascii=False, default=str)

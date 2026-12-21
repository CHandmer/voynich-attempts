"""Pre-registered (NOTES 2026-11-23, Casey task 1): tonal languages with tones stripped vs the six key-invariant VMS statistics.
-> data/out_tonal_stripped.json"""
import sys, json, re, gzip, pathlib, unicodedata, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import invariant_recheck as IR, bible_families as BF
DL = pathlib.Path("data/corpora_dl")
NEED = IR.N + 2000
VTONE = {"̀", "́", "̃", "̉", "̣"}
def vi_strip(w): return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", w) if c not in VTONE))
def vi_ascii(w): return "".join(c for c in unicodedata.normalize("NFD", w.replace("đ", "d")) if unicodedata.category(c) != "Mn")
TH_T = set("่้๊๋"); LO_T = set("່້໊໋"); MY_T = set("့း")
def drop(w, S): return "".join(c for c in w if c not in S)
def take(items):
    out, n = [], 0
    for it in items:
        it = [w for w in it if w]
        if it: out.append(it); n += len(it)
        if n >= NEED: break
    return out
def verses(lang): return BF.verses(BF.RAW / f"{lang}.xml")
# ---------------------------------------------------------------- sources: name -> (tones kept items, tones stripped items)
def vietnamese():
    vw = lambda t: "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in unicodedata.normalize("NFC", t.lower())).split()
    V = take([vw(v) for v in verses("Vietnamese")])
    return {"Vietnamese syllables": (V, [[vi_strip(w) for w in l] for l in V]), "Vietnamese syllables (ASCII fold)": (V, [[vi_ascii(w) for w in l] for l in V])}
def thai():
    W = take([BF.words("Thai-tok", v) for v in verses("Thai-tok")])
    from pythainlp.tokenize import syllable_tokenize
    S = take([[s for s in syllable_tokenize(v) if re.fullmatch(r"[฀-๿]+", s)] for v in verses("Thai")])
    return {"Thai words": (W, [[drop(w, TH_T) for w in l] for l in W]), "Thai syllables": (S, [[drop(w, TH_T) for w in l] for l in S])}
def lao_lines():
    out = []
    with gzip.open(DL / "c4-lo.json.gz", "rt") as f:
        for row in f:
            for ln in json.loads(row)["text"].split("\n"):
                lao = sum("຀" <= c <= "໿" for c in ln); al = sum(c.isalpha() or unicodedata.category(c)[0] == "M" for c in ln)
                if al >= 20 and lao >= 0.9 * al: out.append(ln)
            if len(out) > 20000: break
    return out
def lao():
    import laonlp
    L = lao_lines(); keep = lambda s: re.fullmatch(r"[຀-໿]+", s)
    W = take([[w for w in laonlp.word_tokenize(l) if keep(w)] for l in L[:12000]]); S = take([[w for w in laonlp.syllable_tokenize(l) if keep(w)] for l in L[:8000]])
    return {"Lao words": (W, [[drop(w, LO_T) for w in l] for l in W]), "Lao syllables": (S, [[drop(w, LO_T) for w in l] for l in S])}
MYCONS = "က-အဣ-ဪဿ၌-၏"
def my_syll(text):
    text = re.sub(f"(?<![္])([{MYCONS}])(?![်္])", r" \1", text)
    return [s for s in (re.sub(r"[^က-႟]", "", x) for x in text.split()) if s]
def burmese():
    S = take([my_syll(v) for v in verses("Burmese")])
    return {"Burmese syllables": (S, [[drop(w, MY_T) for w in l] for l in S])}
RPA = re.compile(r"^[^aeiouw]*(ai|aw|au|ee|ia|oo|ua|a|e|i|o|u|w)[bjvsgmd]?$")
def hmong():
    out = []
    with gzip.open(DL / "c4-hmn.json.gz", "rt") as f:
        for row in f:
            for ln in json.loads(row)["text"].split("\n"):
                t = re.findall(r"[^\W\d_]+", ln.lower())
                if len(t) >= 6 and sum(bool(RPA.match(w)) for w in t) >= 0.95 * len(t) and sum(w in ("cov", "thiab", "rau", "ntawm", "yog", "hauv", "muaj", "los", "tau", "nws") for w in t) >= 1: out.append(t)
            if sum(map(len, out)) > 3 * NEED: break
    seen = set(); ded = []                       # web text repeats boilerplate; keep each line once
    for t in out:
        k = " ".join(t)
        if k not in seen: seen.add(k); ded.append(t)
    S = take(ded); strip = lambda w: w[:-1] if len(w) > 1 and w[-1] in "bjvsgmd" and w[-2] in "aeiouw" else w
    return {"Hmong syllables (RPA)": (S, [[strip(w) for w in l] for l in S])}
def cantonese():
    import pycantonese as pc
    U = [[t.jyutping for t in u.tokens if t.jyutping] for u in pc.hkcancor().utterances()]
    W = take(U); S = take([[s for w in u for s in re.findall(r"[a-z]+\d", w)] for u in U])
    st = lambda w: re.sub(r"\d", "", w)
    return {"Cantonese words (Jyutping)": (W, [[st(w) for w in l] for l in W]), "Cantonese syllables (Jyutping)": (S, [[st(w) for w in l] for l in S])}
def mandarin():
    from pypinyin import lazy_pinyin, Style
    V = verses("Chinese-tok"); W, S = [], []
    for v in V[:20000]:
        ws = [w for w in v.split() if re.fullmatch(r"[一-鿿]+", w)]
        W.append([" ".join(lazy_pinyin(w, style=Style.TONE3)).replace(" ", "") for w in ws]); S.append([s for w in ws for s in lazy_pinyin(w, style=Style.TONE3)])
    W, S = take(W), take(S); st = lambda w: re.sub(r"\d", "", w)
    return {"Mandarin words (pinyin)": (W, [[st(w) for w in l] for l in W]), "Mandarin syllables (pinyin)": (S, [[st(w) for w in l] for l in S])}
def latin(): L = take([BF.words("Latin", v) for v in verses("Latin")]); return {"[neg. control] Latin Bible": (L, L)}
SRCS = [vietnamese, thai, lao, burmese, hmong, cantonese, mandarin, latin]
def build(f): return f()
def score(st, ref, tol): return [k for k in INVU if abs(st[k] - ref[k]) <= tol[k]]
if __name__ == "__main__":
    RC = json.load(open(D / "out_invariant_recheck.json")); REF, TOL = RC["ref"], RC["tol"]
    with ProcessPoolExecutor(8) as ex: built = {}; [built.update(b) for b in ex.map(build, SRCS)]
    built = {k: (take(a), take(b)) if a is not b else (take(a),) * 2 for k, (a, b) in built.items()}   # take() drops tokens emptied by stripping
    jobs = []
    for name, (kept, strp) in built.items():
        jobs.append((name + " | tones stripped", "items", strp))
        if kept != strp: jobs.append((name + " | tones kept", "items", kept))
    import shuffle_c_variants as SV
    zl = battery_inv({f: [l for l, _ in ls] for f, ls in SV.pages.items()})
    from genre_wordorder import OWN
    jobs.append(("[layout control] VMS own lines re-wrapped", "items", [l for v in OWN.values() for l in v]))
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(IR.job, jobs))
    res = {"ref": REF, "tol": TOL, "controls": {}, "texts": {}}
    ok = score(zl, REF, TOL); res["controls"]["ZL transliteration"] = dict(stats=zl, inside=ok)
    print(f"{'text':58s} {'tok':>6s} {'types':>6s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU) + "  in")
    print(f"{'VMS reference':58s} {IR.N:6d} {'':6s} " + " ".join(f"{REF[k]:7.3f}" for k in INVU)); print(f"{'tolerance':58s} {'':6s} {'':6s} " + " ".join(f"{TOL[k]:7.3f}" for k in INVU))
    fm = lambda st, ok: " ".join((f"{st[k]:7.3f}" + ("" if k in ok else "*"))[:8].rjust(8) for k in INVU)
    print(f"{'[pos. control] ZL transliteration':58s} {'':6s} {'':6s} " + fm(zl, ok) + f"  {len(ok)}/6")
    typ = {n: len({w for l in (built[n.split(' | ')[0]][1] if 'stripped' in n else built[n.split(' | ')[0]][0]) for w in l}) for n, _, _ in jobs if n.split(' | ')[0] in built}
    for name, n, st in out:
        ok = score(st, REF, TOL); res["texts"][name] = dict(tokens=n, stats=st, inside=ok, match=len(ok) >= 5)
        print(f"{name[:58]:58s} {n:6d} {typ.get(name, 0):6d} " + fm(st, ok) + f"  {len(ok)}/6{'  MATCH' if len(ok) >= 5 else ''}", flush=True)
    for name, (kept, strp) in built.items(): res["texts"].setdefault(name + " | tones stripped", {})["sample"] = " ".join(strp[0][:12])
    json.dump(res, open(D / "out_tonal_stripped.json", "w"), indent=1, default=float, ensure_ascii=False)

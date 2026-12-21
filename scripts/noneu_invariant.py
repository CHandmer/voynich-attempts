"""Pre-registered (NOTES 2026-11-22): non-European texts (Sanskrit lexicons/Ayurveda/Veda/kavya, classical Chinese verse/medicine/alchemy,
Arabic, Persian, Greek, Hebrew, Yiddish) against the six word-identity statistics. -> data/out_noneu_invariant.json"""
import sys, json, re, gzip, pathlib, unicodedata
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI, genre_wordorder as GW
RAW = D / "corpora/nonEU/raw"; MED = D / "corpora/medieval"; CAP = 35000
def norm(tok): return "".join(c for c in unicodedata.normalize("NFC", tok.lower()) if unicodedata.category(c)[0] in "LM")
def gutenberg_body(t):
    if "*** START" in t: t = t.split("*** START", 1)[1].split("\n", 1)[1]
    if "*** END" in t: t = t.split("*** END", 1)[0]
    return t
def sanskrit_lines(path):
    t = path.read_text(encoding="utf-8", errors="ignore")
    if "# Text" in t: t = t.split("# Text", 1)[1]
    t = re.sub(r"##[^#]*##", "\n", t); t = re.sub(r"\(\d[\d.]*\)", "\n", t); t = re.sub(r"//?\s*[A-Za-z_]+[\d.,_]+", "\n", t); t = re.sub(r"\|\|?\s*RV_[\d,.]+", "\n", t)
    out = []
    for raw in t.splitlines():
        w = [x for x in (norm(y) for y in raw.split()) if x]
        if len(w) >= 3: out.append(w)
    return out
PUN = "，。、；：？！︰﹗「」『』（）《》〈〉“”‘’,.;:?!()·—…　"
CED = None
def cedict():
    global CED
    if CED is None:
        CED = set()
        for l in gzip.open(D / "corpora/zh/cedict.txt.gz", "rt", encoding="utf-8"):
            if l.startswith("#"): continue
            a, b = l.split(" ", 2)[:2]; CED.add(a); CED.add(b)
    return CED
def seg(s, mode):
    s = "".join(c for c in s if unicodedata.category(c)[0] == "L")
    if mode == "char": return list(s)
    V = cedict(); out, i = [], 0
    while i < len(s):
        for k in range(min(6, len(s) - i), 0, -1):
            if k == 1 or s[i:i + k] in V: out.append(s[i:i + k]); i += k; break
    return out
def chinese(path, mode, verse):
    t = gutenberg_body(path.read_text(encoding="utf-8", errors="ignore"))
    if verse:
        L = [seg(l, mode) for l in t.splitlines()]; return "lines", [l for l in L if len(l) >= 3]
    clauses = [seg(c, mode) for c in re.split("[" + re.escape(PUN) + r"\n]+", t)]
    return "items", [c for c in clauses if c]
def plain(path):
    t = path.read_text(encoding="utf-8", errors="ignore"); L = [[x for x in (norm(y) for y in l.split()) if x] for l in t.splitlines()]; L = [l for l in L if l]
    m = np.mean([len(l) for l in L])
    return ("lines", [l for l in L if len(l) >= 3]) if 3 <= m <= 15 else ("items", L)
def cap(kind, L):
    out, n = [], 0
    for l in L:
        out.append(l); n += len(l)
        if n >= CAP: break
    return kind, out, n
def job(a):
    name, kind, L = a; kind, L, n = cap(kind, L)
    rs = [battery(KI.paginate(L), seed=0)] if kind == "lines" else [battery(GW.wrap(L, s), seed=s) for s in range(3)]
    return name, kind, n, {k: float(np.nanmean([r[k] for r in rs])) for k in KI.INV}
def sources():
    S = []
    for f, nm in (("sa_amarasiMha-nAmaliGgAnuzAsana", "Sanskrit Amarakosa (synonym lexicon)"), ("sa_narahari-rAjanighaNTu", "Sanskrit Rajanighantu (plant lexicon)"),
                  ("sa_vAgbhaTa-aSTAGgahRdayasUtra", "Sanskrit Astangahrdaya (Ayurveda)"), ("sa_agniveza-carakasaMhitA-parts-comm", "Sanskrit Caraka (parts)"),
                  ("sa_Rgveda-edAufrecht", "Sanskrit Rgveda"), ("sa_kAlidAsa-kumArasaMbhava", "Sanskrit Kumarasambhava")):
        S.append((nm, "lines", sanskrit_lines(RAW / f"{f}.txt")))
    for n, nm, verse in ((52323, "Chinese Tang 300 poems", True), (26888, "Chinese Bencao beiyao", False), (24272, "Chinese Shanghan lun", False), (25696, "Chinese Baopuzi", False)):
        for mode in ("char", "cedict"): S.append((f"{nm} [{mode}]",) + chinese(RAW / f"pg{n}.txt", mode, verse))
    for c, nm in (("ara_cla", "Arabic Ibn Khaldun"), ("fas_cla", "Persian Saadi"), ("grc", "Greek Koine technical"), ("heb_med", "Hebrew medieval"), ("yid", "Yiddish")):
        S.append((nm,) + plain(MED / f"{c}.txt"))
    return S
if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(job, sources()))
    REF, TOL = KI.REF, KI.TOL; res = {}
    print(f"{'text':44s} {'kind':5s} {'tokens':>6s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in KI.INV) + "  in  3-part  S12range")
    print(f"{'VMS own OCR':57s} " + " ".join(f"{REF[k]:7.3f}" for k in KI.INV))
    for name, kind, n, st in sorted(out, key=lambda x: -sum(abs(x[3][k] - REF[k]) <= TOL[k] for k in KI.INV)):
        ok = [k for k in KI.INV if abs(st[k] - REF[k]) <= TOL[k]]; three = all(k in ok for k in ("S3_hapax", "S9_top50_mi", "S10_redup")); s12r = 1.04 <= st["S12_sameline_ratio"] <= 1.26
        res[name] = dict(kind=kind, tokens=n, stats=st, inside=ok, three_part=three, s12_in_range=s12r)
        print(f"{name[:44]:44s} {kind:5s} {n:6d} " + " ".join((f"{st[k]:7.3f}" + ('' if k in ok else '*'))[:8].rjust(8) for k in KI.INV) + f"  {len(ok)}/6  {'Y' if three else '-'}       {'Y' if s12r else '-'}")
    json.dump(res, open(D / "out_noneu_invariant.json", "w"), indent=1)

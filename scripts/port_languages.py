"""Pre-registered (NOTES 2026-11-24): port-language ranking. 8 statistics (XC, XW + six INVU) as written and under a by-ear transform,
gates G1 (cross-genre recovery), G2 (noise floor), G3 (eBible comparability). -> data/out_port_languages.json. python -I, 2 workers.
Usage: python -I scripts/port_languages.py [aswritten|byear|all]"""
import sys, json, re, csv, zipfile, random, pathlib, unicodedata, collections, itertools, glob
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from heldout_pairs_v2 import excess, wrapped
from heldout_pairs import inv
import bible_families as BF, variant_spelling as VS
N = 35000; OUT = D / "out_port_languages.json"; DL = D / "downloads"
KEYS = ["XC", "XW", "S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11u", "S12u"]
MARKS = {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "THAANA", "MYANMAR"}
NOSPACE = {"TIBETAN", "KHMER", "LAO", "THAI", "CJK", "HIRAGANA", "KATAKANA"}
GRID = list(itertools.product((.1, .2, .35, .5), (2, 3), (0, .05, .1), (0, .3)))
WIKINAME = dict(si="Sinhala", ka="Georgian", xmf="Mingrelian", lzz="Laz", ab="Abkhaz", ady="Adyghe (Circassian)", kbd="Kabardian (Circassian)", os="Ossetian (Alan)",
                ce="Chechen", crh="Crimean Tatar (Kipchak)", tt="Volga Tatar", kk="Kazakh (Kipchak)", uz="Uzbek (Chagatai)", mn="Mongolian", ms="Malay", jv="Javanese",
                su="Sundanese", ace="Acehnese", min="Minangkabau", ban="Balinese", mt="Maltese", sc="Sardinian", gom="Konkani", tcy="Tulu", sd="Sindhi", ps="Pashto",
                ti="Tigrinya", dv="Dhivehi", bh="Bhojpuri", sat="Santali", sa="Sanskrit", pi="Pali", lad="Ladino (Judaeo-Spanish)", ckb="Kurdish (Sorani)", ku="Kurdish (Kurmanji)",
                kab="Kabyle", wo="Wolof", so="Somali", mi="Maori", ta="Tamil", tr="Turkish", ar="Arabic", ml="Malayalam", hi="Hindi")
G1 = [("med:ara_cla", "Arabic"), ("med:dum", "Dutch"), ("med:enm", "English"), ("genre:eng_simples", "English"), ("med:fas_cla", "Farsi"), ("med:fin", "Finnish"),
      ("med:fro", "French"), ("genre:frm_menagier", "French"), ("med:gmh", "German"), ("med:grc", "Greek"), ("med:heb_med", "Hebrew"), ("med:lat_med_herbal", "Latin"),
      ("med:por_old", "Portuguese"), ("med:spa_old", "Spanish"), ("med:ces_old", "Czech"), ("verse:Dante", "Italian")]
G3 = {"mal": "Malayalam", "tel2017": "Telugu", "hin2017": "Hindi", "swhulb": "Swahili-NT", "som": "Somali", "amh": "Amharic", "kanokcv": "Kannada", "npiulb": "Nepali", "myajvb": "Burmese"}
G2_TRANS = [("Swahili-NT", "eb:swhulb", "eb:swhonen"), ("Arabic", "eb:arb-vd", "eb:arbnav"), ("eb:mal", "eb:mal2015"), ("eb:ben2006", "eb:benirv")]
G2_SPLIT = ["Latin", "English", "German", "Turkish", "Hindi", "Arabic", "Swahili-NT", "Malayalam", "Indonesian", "Russian"]
def script_of(text):
    c = collections.Counter()
    for ch in text[:200000]:
        if unicodedata.category(ch)[0] == "L":
            n = unicodedata.name(ch, "X").split()[0]; c["CJK" if n.startswith("CJK") else n] += 1
    return c.most_common(1)[0][0] if c else "?"
APO = BF.APO
def tok(text, scr):
    text = APO.sub("ʼ", text)
    if scr in MARKS:   # ZWJ/ZWNJ sit inside Indic words (chillu forms); delete rather than split (labelled refinement of the roster rule)
        t = unicodedata.normalize("NFC", text.lower()).replace("\u200c", "").replace("\u200d", ""); return "".join(ch if unicodedata.category(ch)[0] in "LM" else " " for ch in t).split()
    return BF.M.norm_words(text)
def ebible(tid):
    z = zipfile.ZipFile(DL / f"ebible_{tid}/t.zip"); fs = sorted(f for f in z.namelist() if f.endswith("_read.txt") and "_000_000_000" not in f)
    k = next((i for i, f in enumerate(fs) if "_MAT_" in f), 0); fs = fs[k:] + fs[:k]; lines = []
    for f in fs:
        ls = z.read(f).decode("utf-8", "replace").lstrip("﻿").splitlines()[2:]; lines += [l for l in ls if l.strip()]
        if len(lines) > 12000: break
    txt = "\n".join(lines); scr = script_of(txt); return tok(txt, scr), scr
def wiki(code):
    txt = open(DL / f"wiki_{code}/text.txt", encoding="utf-8").read(); scr = script_of(txt); return tok(txt, scr), scr
def roster(lang):
    ws = []
    for v in BF.verses(BF.RAW / f"{lang}.xml"):
        ws += BF.words(lang, v)
        if len(ws) > 2 * N + 5000: break
    return ws, script_of(" ".join(ws[:20000]))
def medieval(name):
    if name.startswith("verse:"):
        import verse_lines as VL
        p = next(v for k, v in VL.SRC.items() if k.startswith(name[6:])); return [w for l in VL.lines_of(p, 200000) for w in BF.M.norm_words(" ".join(l) if isinstance(l, list) else l)], "LATIN"
    from ivtff_parser import load_comparison_corpora
    return list(load_comparison_corpora(min_tokens=20000)[name][1]), "LATIN"
def load(key):
    kind, name = key.split(":", 1) if ":" in key and key.split(":", 1)[0] in ("eb", "wiki", "med", "genre", "verse") else ("bible", key)
    if kind == "eb": return ebible(name)
    if kind == "wiki": return wiki(name)
    if kind in ("med", "genre", "verse"): return medieval(key)
    return roster(name)
def stats_pages(pages):
    r = excess(pages); r.update(inv(pages)); return {k: float(r[k]) for k in KEYS}
def stats(words, start=0): return stats_pages(wrapped(words[start:start + N], N))
def byear(words, P, seed, start):
    v, lam, r, rho = P; z = 3; rng = random.Random(seed); src = words[start:start + N]; W = VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; out = []
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        out.append(rng.choice(W(w)) if rng.random() < v else w)
    return stats_pages(wrapped(out[:N], N))
REF = TOL = None
def setref():
    global REF, TOL
    V2 = json.load(open(D / "out_heldout_pairs_v2.json")); V = next(r for r in V2["rows"] if r["name"] == "VMS ZL"); IT = json.load(open(D / "out_invariant_recheck.json"))
    P3 = json.load(open(D / "out_p3_ruler_v2.json"))["full"]; REF = {"XC": V["XC"], "XW": V["XW"], **{k: P3[k] for k in KEYS[2:]}}; TOL = {**V2["tol"], **{k: IT["tol"][k] for k in KEYS[2:]}}
setref()
def fitscore(st): return sum(min(abs(st[k] - REF[k]) / TOL[k], 5) for k in KEYS)
def inside(st): return [k for k in KEYS if abs(st[k] - REF[k]) <= TOL[k]]
def job_aw(key):
    try: ws, scr = load(key)
    except Exception as e: return key, dict(error=repr(e)[:200])
    base = dict(words=len(ws), script=scr)
    if scr in NOSPACE: return key, dict(base, unscorable="no word spaces")
    if len(ws) < 20000: return key, dict(base, unscorable="short")
    out = dict(base, aw=stats(ws))
    if len(ws) >= 2 * N: out["aw2"] = stats(ws, N)
    return key, out
def job_be(key):
    ws, scr = load(key)
    if len(ws) < 2 * N or scr in NOSPACE: return key, None
    tr = [(P, byear(ws, P, 0, 0)) for P in GRID]; P, st = min(tr, key=lambda x: fitscore(x[1]))
    H = [byear(ws, P, s, N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in KEYS}
    return key, dict(best=P, train=st, train_in=inside(st), held=held, held_in=inside(held))
def controls():
    from ivtff_parser import RAW_DIR, parse_ivtff
    import genre_wordorder as GW, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    P = lambda fs: [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in fs]
    rows = {"VMS ZL": P(ZL), "VMS own OCR": [GW.OWN[k] for k in sorted(GW.OWN)], "VMS Currier A": P([f for f in ZL if f.meta.get("L") == "A"]), "VMS Currier B": P([f for f in ZL if f.meta.get("L") == "B"])}
    P3.setup()
    for nm, kw in (("Gemini generator (defaults)", {}), ("Gemini generator (best held-out setting)", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); rows[nm] = [ls for _, _, ls in sp]
    timm = [l.split() for l in open(D / "ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    rows["Timm & Schinner shipped"] = [timm[i:i + 29] for i in range(0, len(timm), 29)]
    return {k: stats_pages(v) for k, v in rows.items()}
def keys_all():
    ros = sorted(pathlib.Path(f).stem for f in glob.glob(str(BF.RAW / "*.xml")))
    eb = sorted(p.name[7:] for p in DL.glob("ebible_*") if (p / "t.zip").exists() and p.name != "ebible_index")
    wk = sorted(p.name[5:] for p in DL.glob("wiki_*") if (p / "text.txt").exists() and (p / "text.txt").stat().st_size > 1000)
    med = sorted({k for k, _ in G1} | {"med:cat_med", "med:non", "med:oci_old", "med:yid", "med:heb_med_pd", "genre:cat_coch"})
    return ros, ["eb:" + e for e in eb], ["wiki:" + w for w in wk], med
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "aswritten"
    ros, eb, wk, med = keys_all(); allk = ros + eb + wk + med
    res = json.load(open(OUT)) if OUT.exists() else {}
    if mode in ("aswritten", "all"):
        with ProcessPoolExecutor(2) as ex: AW = dict(ex.map(job_aw, allk))
        res["rows"] = AW; res["controls"] = controls(); res["ref"] = REF; res["tol"] = TOL
        rs = [AW[k]["aw"] for k in ros if "aw" in AW.get(k, {})]
        res["s"] = {k: float(1.4826 * np.median(np.abs(np.array([r[k] for r in rs]) - np.median([r[k] for r in rs])))) for k in KEYS}
        json.dump(res, open(OUT, "w"), indent=1, default=float); print("as-written rows", len(AW), flush=True)
    if mode in ("byear", "all"):
        todo = [k for k in allk if "aw2" in res["rows"].get(k, {})]
        with ProcessPoolExecutor(2) as ex:
            BE = {}
            for k, v in ex.map(job_be, todo):
                BE[k] = v; print(k, None if v is None else (v["best"], len(v["held_in"])), flush=True)
        res["byear"] = BE; json.dump(res, open(OUT, "w"), indent=1, default=float)

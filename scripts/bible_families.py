"""Pre-registered 2026-11-20 (NOTES.md): the VMS against ~100 languages from the parallel Bible corpus, grouped by family.
Every file from Matthew 1:1, first N=15k words, script-class normalisation, estimability check (h2 at 15k vs whole file),
calibration spread from languages also in the earlier 24 corpora. -> data/out_bible_families.json"""
import sys, json, pathlib, re, unicodedata, glob
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M
N = 15000; RAW = D / "corpora/bible/raw"
DROP = {"Gaelic-PART", "Tuareg-PART", "English-WEB", "K'iche'-NT-SIL", "Chinese", "Japanese", "Thai", "Vietnamese-tok"}
KEEP_MARKS = {"Hindi", "Marathi", "Nepali", "Gujarati-NT", "Kannada", "Malayalam", "Telugu", "Thai-tok", "Burmese"}
SYLLABIC = {"Amharic", "Cherokee-NT", "Ojibwa-NT", "Japanese-tok", "Chinese-tok"}
FAM = {
 "Indo-European": "Afrikaans Albanian Armenian-PART Bulgarian Croatian Czech Danish Dutch English Farsi French German Greek Gujarati-NT Hindi Icelandic Italian Latin Latvian-NT Lithuanian Manx-PART Marathi Nepali Norwegian Polish Portuguese Romani-NT Romanian Russian Serbian Slovak Slovene Spanish Swedish Ukranian-NT",
 "Uralic": "Estonian-PART Finnish Hungarian",
 "Afro-Asiatic: Semitic": "Amharic Arabic Hebrew Syriac-NT", "Afro-Asiatic: Berber": "Kabyle-NT Tachelhit-NT", "Afro-Asiatic: Cushitic": "Somali",
 "Afro-Asiatic: Omotic": "Wolaytta-NT", "Afro-Asiatic: Egyptian": "Coptic-NT",
 "Turkic": "Turkish", "Basque (isolate)": "Basque-NT", "Dravidian": "Kannada Malayalam Telugu", "Sino-Tibetan": "Chinese-tok Burmese Paite",
 "Japonic": "Japanese-tok", "Koreanic": "Korean", "Kra-Dai": "Thai-tok", "Austroasiatic": "Vietnamese",
 "Austronesian": "Cebuano Chamorro-PART Indonesian Malagasy Maori Tagalog Uma-NT",
 "Atlantic-Congo": "Ewe-NT Lukpa-NT Shona Swahili-NT Wolof-NT Xhosa Zulu-NT", "Nilotic": "Dinka-NT", "Songhay": "Zarma",
 "Mayan": "Cakchiquel-NT Jakalteko-NT K'iche'-NT Mam-NT Q'eqchi' Uspanteco-NT", "Uto-Aztecan": "Nahuatl-NT", "Otomanguean": "Amuzgo-NT Chinantec-NT",
 "Chibchan": "Cabecar-NT", "Quechuan": "Quichua-NT", "Arawakan": "Ashaninka-NT", "Chicham": "Achuar-NT Aguaruna-NT Shuar-NT", "Tucanoan": "Barasana-NT",
 "Cariban": "Akawaio-NT", "Iroquoian": "Cherokee-NT", "Algic": "Ojibwa-NT Potawatomi-PART", "Camsá (isolate)": "Camsa-NT",
 "North Halmaheran": "Galela-NT", "Creole": "Creole Aukan-NT", "Constructed": "Esperanto"}
FAMOF = {l: f for f, ls in FAM.items() for l in ls.split()}
CAL = {"Latin": "Latin (Descartes+Pliny)", "German": "German (Faust)", "Spanish": "Spanish (Quijote)", "Italian": "Italian (Dante)", "English": "English (KJV)",
       "Finnish": "fin", "Hebrew": "heb_med_pd", "Arabic": "ara_cla", "Farsi": "fas_cla", "Greek": "grc", "Czech": "ces_old", "Nahuatl-NT": "nah",
       "Dutch": "dum", "Portuguese": "por_old", "French": "fro"}
APO = re.compile(r"(?<=[^\W\d_])['’ʼʻ](?=[^\W\d_])")
def words(lang, text):
    text = APO.sub("ʼ", text)   # internal apostrophe -> one letter symbol (U+02BC is a letter)
    if lang in KEEP_MARKS:
        t = unicodedata.normalize("NFC", text.lower()); return "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in t).split()
    return M.norm_words(text)
def verses(f):
    root = ET.parse(f).getroot(); segs = [(s.get("id") or "", (s.text or "").strip()) for s in root.iter("seg")]
    k = next(i for i, (sid, _) in enumerate(segs) if sid.startswith("b.MAT.")); return [t for _, t in segs[k:]]
def run(lang):
    vs = verses(RAW / f"{lang}.xml"); txt = "\n".join(vs)
    if lang == "Chinese-tok":
        from pypinyin import lazy_pinyin, Style
        out = {}
        w_native = [w for w in txt.split() if re.fullmatch(r"[一-鿿]+", w)]
        w_py = ["".join(lazy_pinyin(w, style=Style.NORMAL)) for w in w_native]
        for tag, ws in (("Chinese-tok", w_native), ("Chinese (pinyin, toneless)", w_py)): out[tag] = one(tag, ws)
        return out
    if lang in ("Japanese-tok", "Thai-tok"):
        ws = [w for w in words(lang, txt)]
    else: ws = words(lang, txt)
    return {lang: one(lang, ws)}
def one(lang, ws):
    r = M.stats(ws[:N]); full = ws[: 200000]
    import collections
    s = " ".join(full); c1 = collections.Counter(s); c2 = collections.Counter(zip(s, s[1:])); h2f = M.H(c2) - M.H(c1)
    r.update(available=len(ws), h2_full=h2f, estimable=abs(h2f - r["h2"]) <= 0.084 and len(ws) >= N, family=FAMOF.get(lang.split(" (")[0], "Sino-Tibetan"),
             sample=" ".join(ws[:12]))
    return r
if __name__ == "__main__":
    langs = sorted(pathlib.Path(f).stem for f in glob.glob(str(RAW / "*.xml")) if pathlib.Path(f).stem not in DROP)
    miss = [l for l in langs if l not in FAMOF]; assert not miss, miss
    res = {}
    with ProcessPoolExecutor(24) as ex:
        for out in ex.map(run, langs): res.update(out)
    V = M.vms_words("own"); vms = M.stats(V[:N])
    old = M.corpora(N); oldk = {}
    for k in old: oldk[k] = k; oldk[k.split("(")[-1].rstrip(")")] = k
    cal = {}
    for b, o in CAL.items():
        ok = oldk.get(o)
        if ok is None: ok = o; old[o] = M.norm_words(open(D / "corpora/medieval" / f"{o}.txt", encoding="utf-8").read())   # nah: not in the manifest
        ro = M.stats(old[ok][:N])
        cal[b] = dict(old=ok, dh2=res[b]["h2"] - ro["h2"], ddens=res[b]["density"] - ro["density"], h2_old=ro["h2"], dens_old=ro["density"])
    sp_h2 = max(abs(c["dh2"]) for c in cal.values()); sp_d = max(abs(c["ddens"]) for c in cal.values())
    th_out = max(0.25, sp_h2); tol_h2 = max(0.084, sp_h2); tol_d = max(0.036, sp_d)
    for l, r in res.items():
        r["dh2"] = r["h2"] - vms["h2"]; r["ddens"] = r["density"] - vms["density"]
        r["verdict"] = ("not estimable" if not r["estimable"] else "VMS-like" if abs(r["dh2"]) <= tol_h2 and abs(r["ddens"]) <= tol_d
                        else "outside on h2" if r["dh2"] > th_out else "inside h2 threshold, misses density" if abs(r["ddens"]) > tol_d else "near")
    json.dump(dict(N=N, vms=vms, cal=cal, spread_h2=sp_h2, spread_dens=sp_d, th_out=th_out, tol_h2=tol_h2, tol_dens=tol_d, langs=res), open(D / "out_bible_families.json", "w"), indent=1)
    print(f"VMS h2 {vms['h2']:.2f} dens {vms['density']:.2f} | spread h2 {sp_h2:.2f} dens {sp_d:.2f} | thresholds out>{th_out:.2f} tol_h2 {tol_h2:.2f} tol_d {tol_d:.2f}")
    for b, c in cal.items(): print(f"  cal {b:12s} vs {c['old']:30s} dh2 {c['dh2']:+.2f} ddens {c['ddens']:+.2f}")
    for l, r in sorted(res.items(), key=lambda x: x[1]["h2"]):
        print(f"{l:28s} {r['family'][:22]:22s} h2 {r['h2']:.2f} (full {r['h2_full']:.2f}) h2/h1 {r['h2_over_h1']:.2f} dens {r['density']:.2f} hapax {r['hapax']:.2f} "
              f"wl {r['wlen']:.1f}±{r['wlen_sd']:.1f} redup {r['redup']:.4f} alph {r['alphabet']:3d}  {r['verdict']}")

"""langbank v1 catalogue: every text -> iso3, name, family (Glottolog), macroarea, period, layer, genre, script class, token count, tier.
Inputs: manifests (ebible, wiki, ud) + existing corpora (100-language Bible, medieval, genre, Gutenberg, Sanskrit). -> data/langbank/catalog.jsonl
Text normalisation for counting/scoring = multilang_stats.norm_words (NFKD lower, diacritics stripped, letter runs)."""
import sys, re, csv, json, glob, pathlib, unicodedata
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts/langbank"))
import multilang_stats as M
from tok import words as lb_words
iso = {r["Id"]: r for r in csv.DictReader(open(LB / "_meta/iso-639-3.tab", encoding="utf-8"), delimiter="\t")}
p1 = {r["Part1"]: r["Id"] for r in iso.values() if r["Part1"]}
byname = {}
for r in iso.values(): byname.setdefault(r["Ref_Name"].lower(), r["Id"])
G = list(csv.DictReader(open(LB / "_meta/glottolog_languages.csv", encoding="utf-8")))
fam_name = {r["ID"]: r["Name"] for r in G if r["Level"] == "family"}
gl = {}
for r in G:
    if r["ISO639P3code"]: gl[r["ISO639P3code"]] = dict(family=fam_name.get(r["Family_ID"], r["Name"] if r["Is_Isolate"] == "true" or not r["Family_ID"] else "?"),
                                                     macroarea=r["Macroarea"], glottocode=r["Glottocode"])
WIKI_SPECIAL = {"bat_smg": "sgs", "roa_rup": "rup", "roa_tara": "nap", "zh_yue": "yue", "zh_min_nan": "nan", "zh_classical": "lzh", "be_x_old": "bel",
                "fiu_vro": "vro", "nds_nl": "nds", "cbk_zam": "cbk", "map_bms": "jav", "als": "gsw", "nah": "nci", "no": "nob", "sh": "hbs", "mo": "ron", "simple": "eng",
                "nrm": "nrf", "lzh": "lzh", "ksh": "ksh", "bh": "bho", "eml": "egl", "et": "ekk", "lv": "lvs", "ms": "zsm", "sq": "als", "fa": "pes", "ar": "arb",
                "zh": "cmn", "sw": "swh", "uz": "uzn", "mn": "khk", "az": "azj", "ne": "npi", "or": "ory", "ku": "kmr", "ps": "pbu", "qu": "quy", "yi": "ydd",
                "ff": "fuc", "om": "gaz", "mg": "plt", "lah": "pnb", "kv": "kpv", "mhr": "mhr", "gn": "gug", "ay": "ayr", "kr": "kau", "iu": "ike", "cr": "crk"}
CONSTRUCTED = {"epo", "ina", "ido", "vol", "lfn", "nov", "jbo", "ile", "avk", "isv", "tok", "tlh", "qya"}
def wiki_iso(w):
    c = re.sub(r"(wiki|wikisource)$", "", w)
    if c in WIKI_SPECIAL: return WIKI_SPECIAL[c]
    if c in p1: return p1[c]
    if c in iso: return c
    return None
UD_ISO = {"Old East Slavic": "orv", "Old Church Slavonic": "chu", "Gothic": "got", "Old French": "fro", "Middle French": "frm", "Old Occitan": "pro",
          "Old English": "ang", "Old Saxon": "osx", "Old Irish": "sga", "Middle Irish": "mga", "Old Georgian": "oge", "Classical Armenian": "xcl",
          "Middle Armenian": "axm", "Ottoman Turkish": "ota", "Classical Chinese": "lzh", "Old Japanese": "ojp", "Ancient Hebrew": "hbo", "Ancient Greek": "grc",
          "Coptic": "cop", "Akkadian": "akk", "Hittite": "hit", "Pali": "pli", "Avestan": "ave", "Umbrian": "xum", "Sanskrit": "san", "Swedish": "swe",
          "Italian": "ita", "Icelandic": "isl", "Faroese": "fao", "Hebrew": "heb", "Gheg": "aln", "Pomak": "bul", "Greek": "ell", "Sicilian": "scn", "Ligurian": "lij",
          "Neapolitan": "nap", "Sardinian": "srd", "Corsican": "cos", "Low Saxon": "nds", "Bavarian": "bar", "Luxembourgish": "ltz", "Frisian": "fry",
          "Frisian Dutch": "fry", "Manx": "glv", "Scottish Gaelic": "gla", "Breton": "bre", "Yiddish": "ydd", "North Sami": "sme", "Skolt Sami": "sms",
          "Karelian": "krl", "Livvi": "olo", "Veps": "vep", "Erzya": "myv", "Moksha": "mdf", "Komi Zyrian": "kpv", "Komi Permyak": "koi", "Komi": "kpv",
          "Abaza": "abq", "Abkhaz": "abk", "Chechen": "che", "Zazaki": "diq", "Latgalian": "ltg", "Occitan": "oci", "Upper Sorbian": "hsb", "Maltese": "mlt",
          "Tatar": "tat", "Yakut": "sah", "Kyrgyz": "kir", "Uyghur": "uig", "Georgian": "kat", "Armenian": "hye", "Western Armenian": "hyw",
          "Central Romani": "rmc", "Galician": "glg", "Guarani": "gug", "Romanian": "ron", "Latin": "lat", "Western Sierra Puebla Nahuatl": "nhi",
          "Classical Nahuatl": "nci", "Vedic": "san", "Old Turkish": "otk", "Old Swedish": "swe", "Old Italian": "ita", "Mbya Guarani": "gun"}
UD_PERIOD_HIST = re.compile(r"Old|Middle|Classical|Ancient|Ottoman|Gothic|Church|Coptic|Akkadian|Hittite|Pali|Avestan|Umbrian|Vedic|PostRab|IcePaHC|FarPaHC|Birchbark|Ruthenian|EModSar|Latin")
BIB_FIX = {"Farsi": "pes", "Ukranian": "ukr", "Q'eqchi'": "kek", "Cakchiquel": "cak", "Jakalteko": "jac", "K'iche'": "quc", "Uspanteco": "usp", "Nahuatl": "nhg",
           "Amuzgo": "amu", "Chinantec": "chz", "Cabecar": "cjp", "Quichua": "qvi", "Ashaninka": "cni", "Achuar": "acu", "Aguaruna": "agr", "Shuar": "jiv",
           "Barasana": "bsn", "Akawaio": "ake", "Cherokee": "chr", "Ojibwa": "ojb", "Potawatomi": "pot", "Camsa": "kbh", "Galela": "gbi", "Creole": "hat",
           "Aukan": "djk", "Lukpa": "dop", "Swahili": "swh", "Dinka": "dik", "Zarma": "dje", "Kabyle": "kab", "Tachelhit": "shi", "Wolaytta": "wal",
           "Syriac": "syc", "Basque": "eus", "Paite": "pck", "Uma": "ppk", "Chamorro": "cha", "Malagasy": "plt", "Maori": "mri", "Latvian": "lvs",
           "Estonian": "ekk", "Albanian": "als", "Greek": "ell", "Arabic": "arb", "Nepali": "npi", "Romani": "rmy", "Mam": "mam", "Chinese": "cmn",
           "Japanese": "jpn", "Thai": "tha", "Vietnamese": "vie", "Wolof": "wol", "Ewe": "ewe", "Gujarati": "guj", "Croatian": "hrv", "Serbian": "srp",
           "Slovene": "slv", "Manx": "glv", "Somali": "som", "Coptic": "cop", "Burmese": "mya", "Malayalam": "mal", "Esperanto": "epo", "Xhosa": "xho",
           "Zulu": "zul", "Shona": "sna", "Hebrew": "heb", "Armenian": "hye", "Persian": "pes", "Icelandic": "isl", "Indonesian": "ind"}
OLD = {"heb_med": "heb", "heb_med_pd": "heb", "yid": "ydd", "oci_old": "pro", "fro": "fro", "gmh": "gmh", "enm": "enm", "cat_med": "cat", "ces_old": "ces",
       "ces_old_prose": "ces", "ara_cla": "arb", "grc": "grc", "non": "non", "lat_med_herbal": "lat", "spa_old": "osp", "por_old": "por", "fin": "fin",
       "dum": "dum", "fas_cla": "pes", "enm_cury": "enm", "enm_ancient": "enm", "frm_viandier": "frm", "frm_menagier": "frm", "ita_cucina": "ita",
       "lat_apicius": "lat", "gmh_bgs": "gmh", "cat_coch": "cat", "ang_lacnunga": "ang", "lat_celsus5": "lat", "eng_simples": "eng", "enm_henslow": "enm",
       "eng_plague": "eng", "ang_aelfric_gloss": "ang", "lat_earle_plants": "lat", "lat_litany": "lat", "lat_bened": "lat"}
GUT = {"pg1012": ("ita", "verse", "Dante, Commedia"), "pg2000": ("spa", "literary", "Cervantes, Quijote"), "pg2229": ("deu", "verse", "Goethe, Faust"),
       "pg23306": ("lat", "literary", "Descartes, Meditationes"), "pg10": ("eng", "bible", "KJV"), "pg25261": ("eng", "literary", "History of the English People"),
       "pg10661": ("eng", "literary", "Epictetus (tr.)"), "pg18269": ("eng", "literary", "Pascal (tr.)"), "pg21765": ("eng", "verse", "Ovid (tr.)"),
       "pg8700": ("eng", "technical", "Haeckel (tr.)"), "pg32880": ("eng", "literary", "novel")}
SCRIPT_CLASS = {"LATIN": "alphabet", "CYRILLIC": "alphabet", "GREEK": "alphabet", "ARMENIAN": "alphabet", "GEORGIAN": "alphabet", "COPTIC": "alphabet",
                "GOTHIC": "alphabet", "RUNIC": "alphabet", "OGHAM": "alphabet", "MONGOLIAN": "alphabet", "HANGUL": "alphabet", "TIFINAGH": "alphabet",
                "NKO": "alphabet", "OL": "alphabet", "ARABIC": "abjad", "HEBREW": "abjad", "SYRIAC": "abjad", "THAANA": "abjad", "SAMARITAN": "abjad",
                "CJK": "logographic", "HIRAGANA": "syllabary", "KATAKANA": "syllabary", "CHEROKEE": "syllabary", "CANADIAN": "syllabary", "YI": "syllabary", "VAI": "syllabary"}
UNSEG = {"CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR", "TAI", "YI", "TIBETAN"}
def script_of(words):
    c = Counter()
    for w in words[:3000]:
        for ch in w[:6]:
            try: c[unicodedata.name(ch).split()[0]] += 1
            except ValueError: pass
    s = c.most_common(1)[0][0] if c else "?"
    return s, SCRIPT_CLASS.get(s, "abugida")
def entry(path, **kw):
    t = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
    if kw.get("gutenberg"): t = M.strip_gutenberg(t)
    ws = lb_words(t); n = len(ws)
    if n == 0: return None
    scr, cls = script_of(ws)
    # scripts written without word spaces (or with phrase-level spaces) are unsegmented unless pre-tokenised (bible100 "-tok"); backstop: mean token > 12 letters
    seg = (scr not in UNSEG or kw["id"].endswith("-tok")) and sum(len(w) for w in ws[:20000]) / len(ws[:20000]) <= 12
    i3 = kw.get("iso3"); g = gl.get(i3, {}); r = iso.get(i3, {})
    e = dict(id=kw["id"], path=str(pathlib.Path(path).relative_to(R)), iso3=i3, name=kw.get("name") or r.get("Ref_Name"), family=g.get("family", "?"),
             macroarea=g.get("macroarea", "?"), period=kw.get("period", "modern"), layer=kw["layer"], genre=kw["genre"], source=kw["source"],
             script=scr, script_class=cls, segmented=bool(seg), tokens=n, constructed=i3 in CONSTRUCTED,
             tier="full" if n >= 34863 else "short" if n >= 5000 else "listed")
    return e
def main():
    out = []
    def add(e):
        if e: out.append(e)
    for l in open(LB / "_meta/manifest_ebible.jsonl"):
        m = json.loads(l); add(entry(LB / f"text/ebible/{m['lang']}.txt", id=f"ebible:{m['lang']}", iso3=m["lang"], name=m["name"], layer="parallel", genre="bible", source="ebible"))
    for l in open(LB / "_meta/manifest_wiki.jsonl"):
        m = json.loads(l)
        if "error" in m or not m.get("words"): continue
        i3 = wiki_iso(m["wiki"]); add(entry(LB / f"text/wiki/{m['wiki']}.txt", id=f"{m['source']}:{m['wiki']}", iso3=i3, layer="native", genre=m["genre"], source=m["source"]))
    for l in open(LB / "_meta/manifest_ud.jsonl"):
        m = json.loads(l); nm = m["lang_name"]
        i3 = UD_ISO.get(nm) or byname.get(nm.lower())
        add(entry(LB / f"text/ud/{m['repo']}.txt", id=f"ud:{m['repo']}", iso3=i3, name=nm, period="historical" if UD_PERIOD_HIST.search(m["repo"]) else "modern",
                  layer="native", genre="treebank", source="ud"))
    import bible_families as B
    for f in sorted(glob.glob(str(B.RAW / "*.xml"))):
        stem = pathlib.Path(f).stem
        if stem in B.DROP and not stem.endswith("-tok"): continue
        base = re.sub(r"-(NT|PART|tok|WEB|SIL)$", "", re.sub(r"-NT-SIL$", "", stem))
        i3 = BIB_FIX.get(base) or byname.get(base.lower())
        try: ws = B.words(stem, "\n".join(B.verses(f)))
        except Exception: continue
        tmp = LB / f"text/bible100/{stem}.txt"; tmp.parent.mkdir(parents=True, exist_ok=True); tmp.write_text(" ".join(ws), encoding="utf-8")
        add(entry(tmp, id=f"bible100:{stem}", iso3=i3, layer="parallel", genre="bible", source="bible100"))
    for k in ("medieval", "genre"):
        for e in json.load(open(R / f"data/corpora/{k}/manifest.json")):
            add(entry(R / f"data/corpora/{k}/{e['code']}.txt", id=f"{k}:{e['code']}", iso3=OLD.get(e["code"]), name=e["language"],
                      period="historical" if k == "genre" or e["code"] not in ("fin",) else "modern", layer="native", genre=e.get("genre", "literary"), source=k))
    for stem, (i3, gen, title) in GUT.items():
        add(entry(R / f"data/corpora/{stem}.txt", id=f"gutenberg:{stem}", iso3=i3, name=title, layer="native", genre=gen, source="gutenberg", gutenberg=True,
                  period="modern" if stem not in ("pg1012", "pg23306") else "historical"))
    for f in sorted(glob.glob(str(R / "data/corpora/nonEU/raw/sa_*.txt"))):
        add(entry(f, id=f"gretil:{pathlib.Path(f).stem}", iso3="san", layer="native", genre="literary", source="gretil", period="historical"))
    for mf in sorted(glob.glob(str(LB / "_meta/manifest_extra*.jsonl"))):   # v1.1 extension (2026-12-20): fetched gap and c.1400 sources
        for l in open(mf):
            m = json.loads(l)
            if m.get("words", 0) < 1000: continue
            fp = pathlib.Path(m["file"]); fp = fp if fp.is_absolute() else LB / "text/extra" / fp.name
            add(entry(fp, id=m["id"], iso3=m["iso3"], name=m.get("language"), period=m.get("period", "historical"), layer="native",
                      genre=m.get("genre", "other"), source="extra_c1400" if "c1400" in m["id"] else "extra_gap"))
    with open(LB / "catalog.jsonl", "w") as fh:
        for e in out: fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    C = Counter((e["tier"]) for e in out); print(len(out), "texts", dict(C))
    print("languages (iso3):", len({e["iso3"] for e in out if e["iso3"]}), "| full-tier languages:", len({e["iso3"] for e in out if e["iso3"] and e["tier"] == "full"}))
    print("unresolved iso:", [e["id"] for e in out if not e["iso3"]][:40])
    print("unsegmented:", [e["id"] for e in out if not e["segmented"]][:40])
if __name__ == "__main__": main()

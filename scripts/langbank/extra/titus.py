"""TITUS HTML (crawled by crawl_next.py into raw/extra/titus/{work}/) -> running text.
TITUS marks every text run with <span id=LANGflagsSIZE> (e.g. baap16 = Old Prussian, oend = Early New High German,
ndf = German footnote, weas = Old Saxon). We keep only spans whose language code is the target and whose flags are
empty or 'x' (unlinked continuation); footnote ('f...'), glossary/index ('h','c') runs are dropped, as are all other
languages (German translations, Latin, notes). Structure markers (h1..h6: Book/Chapter/Verse/Line, with NAME anchors)
start a new output line; page numbers and headings are not in target spans. '=' line-break hyphens re-joined,
<sup> removed, editorial brackets removed (letters kept), lone '-' caesura marks removed.
usage: titus.py inspect WORK   |   titus.py build"""
import sys, pathlib, re, html, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, emit, cap_units

T = rawdir("titus")
CHUNK = re.compile(r"<span id=([A-Za-z]+?)(\d*)>", re.I)
NAME = re.compile(r'NAME="([^"]+)"', re.I)


def pages(work):
    fs = sorted((T / work).glob("*.htm"))
    return [f.read_bytes().decode("utf-8", errors="replace") for f in fs]


def split_class(cls):
    """'baapx' -> ('baap','x'); 'ndf' -> ('nd','f'); 'weas' -> ('weas','')"""
    return cls


def runs(work):
    """yield ('mark', name) or ('text', cls, text) in document order"""
    for h in pages(work):
        body = h.split("<BODY", 1)[-1] if "<BODY" in h else h
        body = body.split("This text is part of the", 1)[0]
        parts = CHUNK.split(body)
        # parts: [pre, cls, size, content, cls, size, content, ...]
        for i in range(1, len(parts) - 2, 3):
            cls, content = parts[i].lower(), parts[i + 2]
            content = content.split("</span>", 1)[0] if cls.startswith("h") else content
            if re.fullmatch(r"h\d", cls) or re.fullmatch(r"h", cls):
                m = NAME.search(content)
                yield ("mark", m.group(1) if m else "")
                continue
            c = re.sub(r"<sup>.*?</sup>", "", content, flags=re.S | re.I)
            c = re.sub(r"<!--.*?-->|<![^>]*>", "", c, flags=re.S)
            c = re.sub(r"<[^>]+>", "", c)
            c = html.unescape(c).replace("\xa0", " ")
            yield ("text", cls, c)


def classes_of(work):
    return {r[1] for r in runs(work) if r[0] == "text"}


def inspect(work):
    cnt, ex = collections.Counter(), {}
    marks = collections.Counter()
    for r in runs(work):
        if r[0] == "mark":
            marks[re.sub(r"[_.]?\d+$", "", r[1])[:40]] += 1
        else:
            cnt[r[1]] += len(r[2].split()); ex.setdefault(r[1], []).append(r[2].strip())
    for c, n in cnt.most_common():
        print(f"{c:10s} {n:7d} | {' / '.join(x for x in ex[c][:6] if x)[:200]}")
    print("marks:", list(marks.items())[:15], len(marks))


def extract(work, keep, skip_sections=None, line_level=None):
    """keep: set of exact span classes to keep. Returns list of (section, line) where section = NAME anchor."""
    out, cur, sec = [], [], ""
    for r in runs(work):
        if r[0] == "mark":
            if cur:
                out.append((sec, "".join(cur)))
                cur = []
            if r[1]:
                sec = r[1]
            continue
        if r[1] in keep and not (skip_sections and re.search(skip_sections, sec)):
            cur.append(r[2])
    if cur:
        out.append((sec, "".join(cur)))
    lines = []
    for sec, t in out:
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            lines.append((sec, t))
    # re-join '=' hyphenation across lines
    j = []
    for sec, t in lines:
        if j and (j[-1][1].endswith("=") or re.search(r"\w-$", j[-1][1])):
            j[-1] = (j[-1][0], j[-1][1][:-1] + t)
        else:
            j.append((sec, t))
    res = []
    for sec, t in j:
        t = t.replace("=", "")
        t = re.sub(r"(?<!\w)-(?!\w)", " ", t)          # lone dashes / caesura marks
        t = re.sub(r"(?<!\S)[/\\|]+(?!\S)", " ", t)    # virgulae (print punctuation) as separate tokens
        t = re.sub(r"[\[\]⟨⟩{}]", "", t)
        t = re.sub(r"\(\s*\)", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if re.search(r"\w", t):
            res.append((sec, t))
    return res


TITUS_LIC = "TITUS copyright notice: no republication without permission (research use)"
WORKS = {
    # id: (iso3, slug, language, work title, [crawl dirs], keep classes, skip-section regex, genre, url, notes)
    "prg": ("prg", "titus", "Old Prussian", "TITUS Old Prussian corpus (Catechisms I-III, fragments), after Mazilis",
            ["apreu"], {"baap", "baapx"}, r"Gloss\.", "religious",
            "https://titus.uni-frankfurt.de/texte/etcs/balt/apreuss/apreuss/apreu.htm",
            "Catechisms I, II, III (Enchiridion) and fragments; Elbing and Grunau vocabularies (word lists) excluded. Kept only "
            "Old Prussian runs (class baap/baapx); dropped the parallel transcriptions of fragments (baapc/baaph, ~440 words), Old Prussian footnote variants (baapf), the German titles/prefaces (Early NHG), the editor's German notes and "
            "footnotes, glossary/index runs. One line per printed line. Marginal Bible references removed. Translationese from German; single-word German rubric fragments may remain."),
    "osx": ("osx", "titus-heliand", "Old Saxon", "Heliand (TITUS, after Behaghel/Taeger)", ["heliand"], {"weas", "weasx"},
            None, "verse", "https://titus.uni-frankfurt.de/texte/etcs/germ/asachs/heliand/helia.htm",
            "Main text only (MS-variant files heliandl/p/s/v not used). One line per alliterative long line; lacuna dots, "
            "caesura spacing and editorial brackets removed (supplied words kept)."),
    "goh_otfrid": ("goh", "titus-otfrid", "Old High German", "Otfrid von Weissenburg, Evangelienbuch (TITUS)", ["otfrid"],
                   {"weadv", "weadvx"}, None, "verse", "https://titus.uni-frankfurt.de/texte/etcs/germ/ahd/otfrid/otfri.htm",
                   "OHG verse only: dropped the Latin dedications/chapter headings (Ad Liutbertum etc.), English MS notes, "
                   "book numbers. One line per long line; caesura marks removed. Accents as in the edition."),
    "goh_tatian": ("goh", "titus-tatian", "Old High German", "OHG Tatian (Codex Sangallensis 56), TITUS after Sievers 1892",
                   ["tatian"], {"wead", "weadx"}, None, "bible", "https://titus.uni-frankfurt.de/texte/etcs/germ/ahd/tatian/tatia.htm",
                   "OHG column only: the parallel Latin text (class wela) and the editor's front matter dropped. One line per "
                   "verse unit. Close interlinear-style translation of the Latin."),
    "sva": ("sva", "titus-svan", "Svan", "Svan Prose Texts I-IV (Svanuri prozauli teksṭebi; Upper Bal, Lower Bal, Lentekh, Lashkh; "
            "vol. IV truncated at cap), TITUS/ARMAZI", ["spto1", "spto2", "spto3", "spto4"], "SVAN", None, "folk",
            "https://titus.uni-frankfurt.de/texte/etca/cauc/svan/spto1/spto1.htm",
            "Folk narratives recorded in the 20th c., Georgian-script phonetic transcription with diacritics (macron, "
            "umlaut, circumflex as combining marks) as in TITUS. Dropped numbered story titles, paragraph numbers, narrator/place notes (mxng), "
            "Russian dates, editorial front matter. Unnumbered titles (e.g. village-name headings in vol. II) remain. One line per printed line, hyphenation re-joined."),
}


def build(keys):
    for k in keys:
        iso, slug, lang, work, dirs, keep, skip, genre, url, notes = WORKS[k]
        units = []
        dirs = [d for d in dirs if (T / d).exists()]
        if keep == "SVAN":   # Svan runs: classes 'emsv*' (dialect-specific); drop Russian dates (slru), place notes (mxng)
            keep = {c for d in dirs for c in classes_of(d) if c.startswith("emsv")}
        for d in dirs:
            res = extract(d, keep, skip)
            if k == "sva":   # numbered story titles ('1. ...', <=6 words) dropped; numbers of numbered paragraphs stripped
                res = [(sc, t) for sc, t in res if not (re.match(r"^\d+[.)]\s", t) and len(t.split()) <= 7)]
                res = [(sc, re.sub(r"^\d+[.)]\s*", "", t)) for sc, t in res]
            units.append((d, "\n".join(t for _, t in res)))
        text, used = cap_units(units)
        text = re.sub(r"(?<=\w)\\(?=\w)", "", text)          # '\' inside a word = line-break split
        text = text.replace("\\", " ")
        text = re.sub(r"(?:\b[IV]+\.\s*)?\b[A-Z][a-zſ]{1,10}\.\s*\d+\.?", " ", text)   # marginal Bible refs (Roma. 13.)
        text = re.sub(r"(?<!\w)\d+[,.]?(?!\w)", " ", text)                       # stray verse/chapter numbers
        text = re.sub(r"\.{2,}|…", " ", text)
        text = re.sub(r"[ \t]*\*[ \t]*", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        G = set("der die das vnd und mit denn dem den ist nicht auff zu von vom ein eine sich wie wird sol soll er es "
                "jm im auch ſich jſt iſt nit kindt wort".split())
        keep_l, nde = [], 0
        for l in text.splitlines():
            w = re.findall(r"\w+", l.lower()); kk = sum(x in G for x in w)
            if k == "prg" and w and kk >= 2 and kk / len(w) >= 0.2:
                nde += len(w); continue                      # German rubrics mis-tagged as Old Prussian
            l = re.sub(r"^[\s,.;:]+", "", l)          # punctuation left at line start by removed lacuna dots
            if re.search(r"\w", l): keep_l.append(l.strip())
        text = "\n".join(keep_l) + "\n"
        if nde: notes = notes + f" Dropped {nde} words of German rubric lines tagged as Old Prussian in TITUS."
        emit(iso, slug, lang, work, "modern" if k == "sva" else "historical", genre, url, TITUS_LIC, True,
             notes + f" Parts: {', '.join(used)}. Kept span classes {sorted(keep)}; all other languages/notes dropped.", text)


# ---- Notker Labeo (Mischprosa): Latin words inside the OHG runs are not tagged, so filter lexically ----
ACC = re.compile(r"[áéíóúâêîôûàèìòùÁÉÍÓÚÂÊÎÔÛ]")
LAT_END = re.compile(r"(?:orum|arum|ibus|tionem|tiones|tionis|tio|ntur|untur|itur|atur|etur|amus|emus|imus|atis|itis|"
                     r"ationem|mentum|menta|tatem|tatis|tas|ium|ius|ens|entes|entis|ante|ente|bat|bant|erunt|isse|que|um|us|am|ae|ę|i|es)$")
LAT_FUNC = set("et est sunt non qui quae quod quam cum sed autem enim ergo quia ut ad ab ex de per pro sub super inter "
               "propter ob sine id hoc haec hic ille illa illud ipse ipsa ipsum eius eorum eis eum eam meus mea meum tuus "
               "tua tuum suus sua suum nos vos nobis vobis nostra vestra ego tu mihi tibi sibi se te me deus dei deo deum "
               "domine dominus domini domino dominum christus christi idest scilicet sicut nisi vel aut atque nec neque "
               "omnis omnes omnia qui quis quid ubi unde iam tunc nunc semper esse erat erit fuit".split())
OHG_AMBIG = {"in", "so", "unde", "vnde", "der", "daz", "ze", "fone", "mit", "er", "des", "dir", "mir", "sin", "ist", "ana",
             "an", "die", "sol", "is", "be", "s", "a", "iz", "sint", "ter", "sie", "si", "uber", "alde", "aber", "nube", "uuanda",
             "vuanda", "chit", "chad", "cham", "chint", "man", "mag", "sih", "dih", "mih", "ih", "du", "uns"}


import unicodedata as _ud


def _deacc(w):
    return "".join(c for c in _ud.normalize("NFD", w) if not _ud.combining(c) or c == "\u0328")


def latin_lexicon(notker_works=()):
    """Latin forms: TITUS Latin-tagged runs ('wela*') of Tatian/Otfrid (Vulgate etc.) and of the Notker works, minus every
    form attested in OHG: Tatian/Otfrid OHG runs, and the de-accented forms of accented words in Notker's OHG runs
    (Notker accents nearly every German word, never Latin)."""
    lat, ohg = set(), set()
    for w in ("tatian", "otfrid") + tuple(notker_works):
        if not (T / w).exists(): continue
        for r in runs(w):
            if r[0] != "text": continue
            toks = [x.lower() for x in re.findall(r"[^\W\d_]+", r[2])]
            if r[1].startswith("wela"): lat.update(toks)
            elif r[1].startswith("wead"):
                if w in ("tatian", "otfrid"): ohg.update(_deacc(t) for t in toks)
                else: ohg.update(_deacc(t) for t in toks if ACC.search(t))
    return ((lat - ohg) | LAT_FUNC) - OHG_AMBIG, ohg


DROPLOG = collections.Counter()


def notker_filter(lines, LEX):
    """mark tokens Latin (lexicon/function word, or unaccented with a Latin ending), extend to unaccented unknown tokens
    sandwiched between Latin ones, drop them. Returns (lines, dropped, residue_estimate)."""
    out, dropped, kept_tokens = [], 0, 0
    for l in lines:
        toks = l.split()
        core = [re.sub(r"[^\w]", "", t).lower() for t in toks]
        LX, OHG = LEX
        lat = [bool(c) and not ACC.search(t) and c not in OHG_AMBIG and (c in LX or (c not in OHG and (
               "ę" in c or (len(c) > 3 and LAT_END.search(c) is not None))))
               for t, c in zip(toks, core)]
        for i in range(1, len(toks) - 1):
            if not lat[i] and lat[i - 1] and lat[i + 1] and not ACC.search(toks[i]) and core[i] not in OHG_AMBIG:
                lat[i] = True
        keep = [t for t, x in zip(toks, lat) if not x]
        DROPLOG.update(c for c, x in zip(core, lat) if x)
        dropped += len(toks) - len(keep); kept_tokens += len(keep)
        s = re.sub(r"\s+([.,;:?!])", r"\1", " ".join(keep))
        s = re.sub(r"^[\s.,;:?!]+|(?<=[.,;:?!])(?:\s*[.,;:?!])+", "", s).strip()
        if re.search(r"\w", s): out.append(s)
    return out, dropped, kept_tokens



NOTKER = [("notkerps", "Psalter"), ("notkbcon", "Boethius, De consolatione"), ("notkmcap", "Martianus Capella"),
          ("notkbcat", "Boethius, Categories"), ("notkbint", "Boethius, De interpretatione")]


def notker(_args):
    works = [w for w, _ in NOTKER if (T / w).exists()]
    LEX = latin_lexicon(tuple(works))
    units, stats = [], {}
    DROPLOG.clear()
    for w, title in NOTKER:
        if w not in works: continue
        keep = {c for c in classes_of(w) if c.startswith("wead")}
        lines = [x for _, x in extract(w, keep)]
        out, d, k = notker_filter(lines, LEX)
        t = "\n".join(out)
        t = re.sub(r"(?<=\w)\\(?=\w)", "", t).replace("\\", " ")
        t = t.replace("_", "").replace("/", " ")          # '_' = MS writes clitic + word together; '/' alternatives
        t = re.sub(r"(?<!\w)\d+[,.]?(?!\w)", " ", t)
        t = "\n".join(re.sub(r"[ \t]+", " ", l).strip() for l in t.splitlines() if re.search(r"\w", l))
        units.append((f"{w} ({title})", t)); stats[w] = (d, k)
    text, used = cap_units(units)
    emit("goh", "titus-notker", "Old High German (Late, Alemannic)",
         "Notker Labeo: " + "; ".join(t for w, t in NOTKER if w in works) + " (TITUS)", "historical", "religious",
         "https://titus.uni-frankfurt.de/texte/etcs/germ/ahd/notkerps/notke.htm", TITUS_LIC, True,
         f"Parts: {', '.join(used)}. Kept OHG-tagged runs (wead*); dropped the Latin lemma text (wela*) and MS notes. Notker's "
         f"Mischprosa embeds untagged Latin words/phrases in the German, removed by a lexical filter (Latin forms from TITUS "
         f"Latin runs minus all forms attested in OHG, plus unaccented words with Latin endings or e-caudata, and unaccented "
         f"words sandwiched between Latin ones): dropped/kept tokens per work {stats}. Residue: isolated Latin glosses "
         f"(e.g. 'arietes', 'humana natura', 'dauidis', names) remain: measured lower bound 0.5% of tokens (unaccented, "
         f"non-OHG words with Latin endings), true residue probably 1-2%; a few OHG forms (dis, mundes, zuei, taz) are lost. "
         f"Removing words leaves some sentences gapped. One line per TITUS text line, line-break splits ('\\\\') joined, '_' clitic joins written together as in the MS, '/' removed.",
         text)


if __name__ == "__main__":
    if sys.argv[1] == "inspect":
        inspect(sys.argv[2])
    elif sys.argv[1] == "build":
        build(sys.argv[2:])
    elif sys.argv[1] == "notker":
        notker(sys.argv[2:])

"""SKVR vol. III (Inkeri / West Ingria) from github sks190/SKVR (skvr_03_1..3.xml, CC BY 4.0, SKS) -> izh_skvr3.txt.
Ingrian (Izhorian) filter by place attribute: keep parishes Soikkola and Narvusi (Izhorian areas); drop Kattila (Votic),
Novasolkka, unspecified 'Lansi-Inkeri', and the Finnish islands Lavansaari/Seiskari. Kept: <V> verse lines (one per line);
dropped: META, REFS (footnotes), <L> collector/editor notes (Finnish), <CPT> captions, verse numbers printed every 5th line,
footnote refs #n, '*' marks, 'j.n.e.' / '- - -' ellipses, editorial brackets (letters kept)."""
import sys, pathlib, re, unicodedata, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units
from lxml import etree

D = rawdir("skvr")
RAWB = "https://raw.githubusercontent.com/sks190/SKVR/main/"
places = {}
for l in fetch(RAWB + "places.csv", D / "places.csv").read_text(encoding="utf-8").splitlines():
    p = l.split("\t")
    if len(p) >= 4: places[p[0]] = p[3]
KEEP = {"Soikkola", "Narvusi"}
P = etree.XMLParser(load_dtd=False, resolve_entities=False, no_network=True, recover=True, huge_tree=True)
units, dropped, kept = [], collections.Counter(), collections.Counter()
for vol in ("skvr_03_1.xml", "skvr_03_2.xml", "skvr_03_3.xml"):
    root = etree.parse(str(fetch(RAWB + vol, D / vol)), P).getroot()
    for it in root.iter("ITEM"):
        par = places.get(it.get("p"), "?")
        if par not in KEEP:
            dropped[par] += 1; continue
        kept[par] += 1
        lines = []
        tx = it.find("TEXT")
        if tx is None: continue
        for i, v in enumerate(tx.findall("V"), 1):
            t = "".join(v.itertext())
            m = re.match(r"^\s*(\d+)\s?", t)     # printed verse numbers (every 5th line; index may drift a little)
            if m and int(m.group(1)) % 5 == 0 and abs(int(m.group(1)) - i) <= 3:
                t = t[m.end():]
            t = re.sub(r"#\d+", "", t)
            t = t.replace("*", "")
            t = re.sub(r"\bj\.\s?n\.\s?e\.?|(?:-\s*){2,}", " ", t)
            t = re.sub(r"\(\s*[?!]+\s*\)", "", t)           # editorial (?) (!)
            t = re.sub(r"[\[\]]", "", t)
            t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", t)).strip()
            if re.search(r"\w", t): lines.append(t)
        if lines: units.append((it.get("nro"), "\n".join(lines)))
text, used = cap_units(units)
emit("izh", "skvr3", "Ingrian (Izhorian)", "SKVR vol. III (Inkeri), runosongs from Soikkola and Narvusi parishes",
     "modern", "folk", "https://github.com/sks190/SKVR", "CC BY 4.0 (Finnish Literature Society SKS)", False,
     f"Songs collected 1853-1930s ({len(used)} poems kept: {dict(kept)}). Dropped by place: {dict(dropped)} "
     "(Kattila = Votic, Lavansaari/Seiskari = Finnish islands). One verse line per line; dropped metadata, footnotes, "
     "Finnish collector notes (<L>), captions, verse numbers, footnote refs, asterisks; brackets removed (letters kept). "
     "Caveat: informant ethnicity is not marked; Ingrian-Finnish or Votic singers within these parishes cannot be "
     "excluded. Dialect transcription. Numerals inside verse lines (e.g. 'Piti 5 vitjat') are the collector's own "
     "shorthand and were kept.", text)

"""ReF (Referenzkorpus Frühneuhochdeutsch v1.0.2, CorA-XML, ReF.MLU + ReF.RUB) -> c1400_gmh_ref_*.txt.
Layer: diplomatic tokens (tok_dipl/@utf = MS word division and spelling, incl. ſ, superscripts, abbreviation marks);
dipl parts of one token split by a line break are rejoined; ZWJ ligature marks removed. Dropped: tokens inside <lat>
(Latin) and <title> (heading) shift-tag ranges, transcriber comments. Output: one line per manuscript/print line.
Pools by dialect area (texts dated 1350-1500 by ReF 'time' field 14,2-15,2), medical/magical/herbal texts separately.
ReF.UP (TigerXML) not used: its texts duplicate MLU/RUB ones or are post-1500."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import RAW, emit
from lxml import etree

D = RAW / "ref" / "x" / "ReF-v1.0.2"
URL = "https://zenodo.org/records/5793616"
LIC = "CC BY-SA 4.0 (ReF README; Zenodo record lists CC BY 4.0)"


def find(sig):
    for sub in ("ref-mlu", "ref-rub"):
        p = D / sub / f"{sig}.xml"
        if p.exists():
            return p
    raise FileNotFoundError(sig)


def expand(rng, order, idx):
    a, _, b = rng.partition("..")
    b = b or a
    return order[idx[a]: idx[b] + 1]


def read(sig):
    root = etree.parse(str(find(sig)), etree.XMLParser(huge_tree=True)).getroot()
    hdr = root.findtext("header") or ""
    meta = dict(re.findall(r"^([\w-]+): *(.*)$", hdr, re.M))
    toks = root.findall("token")
    tid_order = [t.get("id") for t in toks]
    tidx = {t: i for i, t in enumerate(tid_order)}
    drop = set()
    st = root.find("shifttags")
    if st is not None:
        for el in st:
            if el.tag in ("lat", "title"):
                drop.update(expand(el.get("range"), tid_order, tidx))
    dorder = [d.get("id") for t in toks for d in t.findall("tok_dipl")]
    didx = {d: i for i, d in enumerate(dorder)}
    line_of = {}
    li = 0
    for ln in root.iter("line"):
        li += 1
        for d in expand(ln.get("range"), dorder, didx):
            line_of[d] = li
    lines = {}
    ndrop = 0
    for t in toks:
        if t.get("id") in drop:
            ndrop += 1; continue
        parts = [(d.get("id"), (d.get("utf") or "").replace("‍", "").replace("‌", "")) for d in t.findall("tok_dipl")]
        words, cur, curline = [], "", None
        for did, u in parts:
            l = line_of.get(did, 0)
            if cur and l == curline:
                words.append(cur); cur = u
            else:
                cur = (re.sub(r"[=\-⸗¬]$", "", cur) + u) if cur else u
            if curline is None:
                curline = l
            curline = l if not cur or l == curline else curline
        if cur:
            words.append(cur)
        first = line_of.get(parts[0][0], 0) if parts else 0
        lines.setdefault(first, []).extend(w for w in words if w)
    text = "\n".join(" ".join(ws) for k, ws in sorted(lines.items()) if ws)
    return text, meta, ndrop


POOLS = [  # slug, sigles, language, work, genre
    ("ref_bavarian", ["F002", "F004", "F005", "F007", "F008", "F010", "F011", "F025", "F027", "F029"],
     "Early New High German, Bavarian (North/Central Bavarian: Regensburg, Munich, Landshut)",
     "ReF Bavarian pool: Runtingerbuch, Gebetbuch J. v. Neumarkt, Sendbrief, Algorismus Ratisbonensis, Tafeln christlicher Weisheit, Fialen Gerechtigkeit, Geometria deutsch, Füetrer Bayerische Chronik, Lanntzilet, Practica 1496", "other"),
    ("ref_austrian", ["F019", "F021", "F022", "F024", "F028", "F040", "F045", "F046", "F048"],
     "Early New High German, Austrian (Vienna/Lower Austria; Tyrol)",
     "ReF Austrian pool: Rationale divinorum officiorum, Gedichte (ÖNB 2901), Kottannerin Denkwürdigkeiten, Märterbuch Klosterneuburg, Begencknus 1493, Rudolf IV Tyrol charters, Oswald von Wolkenstein, Hystoria Troyana, Passion Sterzing", "religious"),
    ("ref_alemannic", ["F064", "F065", "F067", "F069", "F070", "F071", "F074", "F088", "F089", "F091", "F092", "F094", "F096", "F099"],
     "Early New High German, Alemannic (Upper Rhine/Alsace + High Alemannic/Swiss)",
     "ReF Alemannic pool: Gottesfreund im Oberland, Seuse Büchlein der ewigen Weisheit, De Nabuchodonosor, Wittenwiler Ring, Richental Konzilschronik, Pauli Predigten, Goldene Bulle, Naturlehre Mainau, Passionstraktat, Evangelienbuch 1402, Appenwiler Chronik, Edlibach Chronik, Berner Weltgerichtsspiel, Narrenschiff", "religious"),
    ("ref_swabian", ["F112", "F113", "F115", "F118", "F121", "F123", "F131", "F133", "F138", "F139"],
     "Early New High German, Swabian (incl. Augsburg/East Swabian)",
     "ReF Swabian pool (medical/magic texts excluded): Altväter, Rotes Buch Ulm 1376, Fuchsfalle, Facetien, Eunuchus, Der nüwen liebe buoch, Buch von Troja 1392, Reformatio Sigismundi, Augsburger Passionsspiel, Buch vom Leben der Heiligen", "religious"),
    ("ref_ecg", ["F240", "F241", "F243", "F245", "F246", "F248", "F249", "F260", "F262", "F264", "F268", "F270", "F280", "F281", "F283", "F286"],
     "Early New High German, East Central German (Thuringian, Upper Saxon, Silesian)",
     "ReF East Central German pool: Thüringer Spiele, Eisenacher/Thüringische Chronik, Erfurter Moralität, Elisabethleben, Erfurter Verträge, Graf Soffay, Zwickauer Rechtsbuch, Dresden Stadtbuch, Leipziger Äsop, Sermon und Historia, Doctrinale altum, Psalmen Trebnitz, Landregister Sorau, Liegnitzer Stadtrechtsbuch, Hedwigslegende", "chronicle"),
    ("ref_eastfranconian", ["F304", "F306", "F308", "F309", "F310", "F312", "F313", "F315"],
     "Early New High German, East Franconian (Nuremberg, Bamberg)",
     "ReF East Franconian pool: Buch von den sechs Namen des Fronleichnams, Buch der sieben Grade, Laiendoktrinal, Lobspruch auf Nürnberg, St. Anselmi Fragen, Meisterlieder, Bamberg Heiltum 1493, Hans Folz Reimpaarsprüche", "religious"),
    ("ref_iatromath_hausbuch", ["F116"], "Early New High German, Swabian", "Iatromathematisches Hausbuch (Heinrich Stegmüller, Buchau 1443), ReF F116", "medical"),
    ("ref_hartlieb_verbotene_kunst", ["F137"], "Early New High German, East Swabian (Augsburg)", "Johannes Hartlieb, Buch aller verbotenen Kunst (c.1456; MS 1465), ReF F137", "other"),
    ("ref_ulmer_wundarznei", ["F120"], "Early New High German, Swabian (Ulm)", "Ulmer Wundarznei (4th quarter 15th c.), ReF F120", "medical"),
    ("ref_wundarznei_silesian", ["F292"], "Early New High German, Silesian", "Wundarznei (Silesian MS 1495-1505), ReF F292", "medical"),
    ("ref_brunschwig_cirurgia", ["F073"], "Early New High German, Upper Rhine (Strasbourg print)", "Hieronymus Brunschwig, Das Buch der Cirurgia (1497), ReF F073 (excerpt)", "medical"),
    ("ref_megenberg_buch_natur", ["F001"], "Early New High German, Central Bavarian", "Konrad von Megenberg, Buch der Natur (MS cgm 38?, c.1350-75), ReF F001 diplomatic excerpt", "herbal"),
    ("ref_hortus_sanitatis", ["F205"], "Early New High German, Hessian (Mainz print)", "Hortus sanitatis / Gart der Gesundheit tradition (1485), ReF F205", "herbal"),
    ("ref_mondwahrsage", ["F219"], "Early New High German, South Rhine Franconian", "Mondwahrsagetext / Mondbuch (c.1400-1420), ReF F219", "astro"),
]

if __name__ == "__main__":
    want = sys.argv[1:]
    for slug, sigs, lang, work, genre in POOLS:
        if want and slug not in want:
            continue
        parts, dates, nd = [], [], 0
        for s in sigs:
            t, m, n = read(s)
            parts.append(t); nd += n
            dates.append(f"{s}:{m.get('date', '?')[:30]}")
        date = "; ".join(dates) if len(sigs) <= 3 else "1350-1500 (ReF time 14,2-15,2; " + ", ".join(dates)[:400] + ")"
        notes = (f"ReF diplomatic layer (tok_dipl utf): MS spelling and word division, ſ, superscript vowels and abbreviation marks kept; "
                 f"{nd} tokens in Latin/title shift-tag ranges dropped; transcriber comments dropped; one line per MS line. Texts: {', '.join(sigs)}.")
        emit("gmh", slug, lang, work, date, genre, URL, LIC, False, notes, "\n".join(parts))

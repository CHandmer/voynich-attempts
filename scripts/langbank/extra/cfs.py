"""Centro di Studi Filologici Sardi PDFs (text layer) -> Sardinian files.
pdftotext -bbox-layout; keep only words at body-text font height (drops running heads, page numbers, footnote/apparatus
blocks in Italian, superscript sentence/footnote markers). Then per-source cleaning: headings (Capitulu/Cap./title),
verse numbers, section numbers, folio marks [c. 8r], '||', editorial brackets (letters kept), hyphenation re-joined.
Latin documents in the condaghi are dropped by an article-ratio test (Sardinian su/sa/sos/sas/is... vs none in Latin).
usage: cfs.py [debug NAME]"""
import sys, pathlib, re, subprocess, collections, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units
from lxml import etree

D = rawdir("cfs")
BASE = "https://www.filologiasarda.eu/"
URLS = {
    "bonarcado": BASE + "pubblicazioni/pdf/cfsvirdis/bonarcado_edizione.pdf",
    "vangelo": BASE + "pubblicazioni/pdf/cfsvangeli/03vangelo.pdf",
    "condaxi": BASE + "pubblicazioni/pdf/Condaxi_Cabrevadu/04_Condaxi_Cabrevadu.pdf",
    "sassarese": BASE + "files/documenti/pubblicazioni_pdf/cfssanmatteo/02edizione.pdf",
    "savitta": BASE + "pubblicazioni/pdf/cfsmanca/03edizione.pdf",
}
ART = set("su sa sos sas is dessu dessa dessos dessas assu assa assos assas dae dai ki ke ka cun issu issa custu custa "
          "de su sa".split())
LAT = set("omnibus nostris ipsorum vel quod quam hoc nos eius ecclesie gratia filiis enim atque nobis vobis autem ut sive sicut "
          "nostro nostre nostrum vestris predicti predicte predictum dicti dicte dictum ac que ab sub item ipsius eorum earum "
          "quibus quorum eiusdem etiam nec sed ita tam quoque huius illius sint esse fuit erat habet dedit".split())


def pages(pdf, first=1, last=None, tol=0.6, body=None):
    out = D / (pdf.stem + ".bbox.html")
    if not out.exists():
        subprocess.run(["pdftotext", "-bbox-layout", str(pdf), str(out)], check=True)
    root = etree.parse(str(out), etree.HTMLParser(encoding="utf-8")).getroot()
    pgs = root.xpath("//*[local-name()='page']")
    allh = collections.Counter()
    for pg in pgs:
        for w in pg.xpath(".//*[local-name()='word']"):
            allh[round(float(w.get("ymax")) - float(w.get("ymin")), 1)] += 1
    body = body or allh.most_common(1)[0][0]
    res = []
    for i, pg in enumerate(pgs, 1):
        if i < first or (last and i > last):
            continue
        lines = []
        for ln in pg.xpath(".//*[local-name()='line']"):
            ws = [w for w in ln.xpath(".//*[local-name()='word']")
                  if abs(float(w.get("ymax")) - float(w.get("ymin")) - body) <= tol]
            t = " ".join(html.unescape("".join(w.itertext())) for w in ws).strip()
            if t:
                lines.append(t)
        res.append((i, lines))
    return res, body


def join_lines(lines):
    """join hyphenated line breaks; return single string"""
    s = ""
    for ln in lines:
        if s.endswith("-") and ln[:1].isalpha() and ln[:1].islower():
            s = s[:-1] + ln
        else:
            s = (s + " " + ln) if s else ln
    return s


def clean_common(t):
    t = re.sub(r"\[c\.\s*\d+\s*[rv]?\s*\]", " ", t)       # folio marks
    t = t.replace("||", " ").replace("|", " ")
    t = re.sub(r"[\[\]⟨⟩<>]", "", t)                      # editorial brackets: keep letters
    return re.sub(r"\s+", " ", t).strip()


def verses(pg_lines, head_re):
    """gospel pages -> list of verse strings (numbers removed, headings dropped)"""
    units, cur = [], []
    for _, lines in pg_lines:
        for ln in lines:
            if re.match(head_re, ln):
                if cur: units.append(cur); cur = []
                continue
            m = re.match(r"^(\d+)\s+(.*)$", ln)
            if m:
                if cur: units.append(cur)
                cur = [m.group(2)]
            else:
                cur.append(ln)
    if cur: units.append(cur)
    return [clean_common(join_lines(u)) for u in units]


ITAL = re.compile(r"^(Sul margine|Segue |Nel ms\.|Il documento|L[’']intero testo)")


def schede(pg_lines):
    """condaghe pages -> list of (number, text) records; a record starts at a line that is only a number.
    Editorial Italian lines are dropped; from a 'Sul margine ...:' label to the end of the record (marginalia) is dropped."""
    units, cur, num, inmarg = [], [], None, False
    for _, lines in pg_lines:
        for ln in lines:
            if re.fullmatch(r"\d{1,3}\s*", ln):
                if cur: units.append((num, cur))
                cur, num, inmarg = [], ln.strip(), False; continue
            if ln.startswith("Sul margine"):
                inmarg = True
            if inmarg or ITAL.match(ln):
                continue
            ln = re.sub(r"\(È assente la datazione\)\s*", "", ln)
            cur.append(ln)
    if cur: units.append((num, cur))
    out = []
    for n, u in units:
        t = clean_common(join_lines(u))
        t = re.sub(r"^è cancellato da linee.*?lettura\.\s*", "", t)
        t = re.sub(r"†[^†]*†|_{2,}|…", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if n is not None and t:
            out.append((n, t))
    return out


SPAN = set("el los las del y en por esta este ciudad año dejado sobre fue junto reales notado anotado otro dicho dicha "
           "segun ambos le muy comunidad convento pension cada uno qual herederos quitado".split())


def drop_spanish(t):
    """remove spans of later Spanish notes: tokens covered by an 8-token window with >= 3 Spanish markers"""
    toks = t.split()
    low = [re.sub(r"\W", "", x.lower()) for x in toks]
    mark = [False] * len(toks)
    for i in range(len(toks)):
        win = low[i:i + 8]
        if sum(x in SPAN for x in win) >= 3:
            for j in range(i, min(i + 8, len(toks))): mark[j] = True
    # bridge short gaps
    idx = [i for i, m in enumerate(mark) if m]
    for a, b in zip(idx, idx[1:]):
        if b - a <= 6:
            for j in range(a, b): mark[j] = True
    return " ".join(x for x, m in zip(toks, mark) if not m), sum(mark)


def sard_ratio(t):
    w = re.findall(r"[a-zà-ÿ]+", t.lower())
    if not w: return 0, 0
    lat = sum(x in LAT or re.search(r"(orum|arum|ibus)$", x) is not None for x in w)
    return sum(x in ART for x in w) / len(w), lat / len(w)


def get(name):
    fn = "cfsmanca_03edizione.pdf" if name == "savitta" else URLS[name].rsplit("/", 1)[1]
    return fetch(URLS[name], D / fn, delay=2)


def savitta():
    pg, body = pages(get("savitta"), first=3, tol=0.06, body=9.7)   # body 9.7; Latin quotations are set at 9.8 -> dropped
    lines = []
    for _, ls in pg:
        for l in ls:
            l = re.sub(r"^\d+\.\s*", "", l)                 # verse numbers every 5 lines
            l = re.sub(r"[‹›\[\]]", "", l)
            l = re.sub(r"«\s*»", " ", l)
            l = re.sub(r"(?<!\S)[«»]+[.,;:]?(?!\S)", " ", l)      # quote marks orphaned by the dropped Latin
            l = re.sub(r"^[MDCLXVI]+\.?$", "", l.strip())          # colophon date (MDLVII)
            l = re.sub(r"\s+", " ", l).strip()
            if re.search(r"\w", l): lines.append(l)
    text, used = cap_units([("savitta", "\n".join(lines))])
    emit("src", "savitta", "Sardinian (Logudorese, early modern)",
         "Sa Vitta et sa Morte, et Passione de sanctu Gavinu, Prothu et Januariu (A. Cano), ed. D. Manca (CFS 2002)",
         "historical", "verse", URLS["savitta"],
         "free PDF from CFS (edition copyright; 15th/16th-c. text public domain); no reuse licence stated", True,
         "The it.wikisource page (catalogue URL) holds only a ~130-word excerpt, so the full CFS edition PDF (03edizione.pdf, "
         "linked from the CFS book page) was used. Kept body-size text: dropped running heads, page numbers, the Italian "
         "critical apparatus and the Italian prose translation (smaller font), the Latin quotations (set in a distinct "
         "font size), verse numbers, editorial angle brackets (letters kept). One verse line per line.", text)


def build(debug=None):
    # --- Gospel of Matthew, Logudorese (even pages) / Cagliaritano (odd pages), from p.4
    pg, body = pages(get("vangelo"), first=4)
    head = r"^(Su sa\w* Evangeliu|Capitulu\s+[IVXLC]+|Cap\.\s*[IVXLC]+)"
    logu = verses([p for p in pg if p[0] % 2 == 0], head)
    cagl = verses([p for p in pg if p[0] % 2 == 1], head)
    if debug == "vangelo":
        print(body, len(logu), len(cagl)); print("\n".join(logu[:5] + ["..."] + logu[-3:] + ["===="] + cagl[:5] + cagl[-3:])); return
    # --- Sassarese, gospel from p.27
    pg, body = pages(get("sassarese"), first=27)
    sass = verses(pg, r"^(Lu santu Ebagneliu|Cap\.\s*[IVXLC]+)")
    if debug == "sassarese":
        print(body, len(sass)); print("\n".join(sass[:5] + ["..."] + sass[-3:])); return
    # --- Bonarcado
    pg, body = pages(get("bonarcado"), first=3)
    bon = schede(pg)
    # --- Condaxi
    pg2, body2 = pages(get("condaxi"))
    con = schede(pg2)
    if debug in ("bonarcado", "condaxi"):
        for n, t in (bon if debug == "bonarcado" else con):
            a, l = sard_ratio(t)
            print(f"{n} art={a:.3f} lat={l:.3f} w={len(t.split())} | {t[:150]}")
        return
    if debug: return
    rep = []
    def keep_sard(recs):
        k, d = [], []
        for n, t in recs:
            a, l = sard_ratio(t)
            (k if a >= l else d).append((n, t))
        return k, d
    bon_k, bon_d = keep_sard(bon)
    con_k, con_d = keep_sard(con)
    nsp = 0
    for i, (n, t) in enumerate(con_k):
        t2, k = drop_spanish(t); nsp += k; con_k[i] = (n, t2)
    text, used = cap_units([("Matteo-logudorese", "\n".join(logu))])
    emit("src", "spano-matteo", "Sardinian (Logudorese)", "Gospel of Matthew in Logudorese (G. Spano, London 1858), ed. CFS 2004/05",
         "modern", "bible", URLS["vangelo"], "free PDF from CFS (edition copyright; 1858 text public domain); no reuse licence stated", True,
         "Even pages of 03vangelo.pdf (facing Cagliaritano on odd pages). Kept body-size text only: dropped running heads, "
         "page numbers, Italian footnotes and their superscript markers, chapter headings, verse numbers; hyphenation re-joined. "
         "One line per verse.", text)
    text, used = cap_units([("Matteo-cagliaritano", "\n".join(cagl))])
    emit("sro", "abis-matteo", "Sardinian (Campidanese / Cagliaritano)", "Gospel of Matthew in Cagliaritano (F. Abis, London 1860), ed. CFS 2004/05",
         "modern", "bible", URLS["vangelo"], "free PDF from CFS (edition copyright; 1860 text public domain); no reuse licence stated", True,
         "Odd pages of 03vangelo.pdf (facing the Logudorese). Same stripping as src_spano-matteo: running heads, page numbers, "
         "Italian footnotes ([... nel testo] notes) and markers, chapter headings, verse numbers. One line per verse.", text)
    text, used = cap_units([("Matteo-sassarese", "\n".join(sass))])
    emit("sdc", "spano-matteo", "Sassarese", "Il Vangelo di San Matteo voltato in sassarese (G. Spano 1866), ed. G. Lupinu, CFS 2007",
         "modern", "bible", URLS["sassarese"], "free PDF from CFS (edition copyright; 1866 text public domain); no reuse licence stated", True,
         "Pages 27-89 only: Bonaparte's Italian pronunciation essay (pp. 3-25) dropped. Dropped running heads, page numbers, "
         "Italian footnotes and markers, chapter headings, verse numbers; hyphenation re-joined. One line per verse.", text)
    text, used = cap_units([(n, t) for n, t in bon_k])
    emit("src", "bonarcado", "Sardinian (Logudorese/Arborean, medieval)", "Il Condaghe di Santa Maria di Bonarcado, ed. M. Virdis (CFS/CUEC 2002)",
         "historical", "admin", URLS["bonarcado"], "free PDF from CFS (edition copyright; medieval text public domain); no reuse licence stated", True,
         f"One line per scheda ({len(bon_k)} kept). Dropped the Italian critical apparatus (smaller font), running heads, scheda and "
         f"sentence numbers, folio marks, '||'; editorial brackets removed (restored letters kept). {len(bon_d)} schede judged Latin "
         f"(Sardinian article ratio < 0.04) dropped: {', '.join(str(n) for n, _ in bon_d)}. Latin formulae inside Sardinian "
         f"schede (In nomine Domini, Testes, etc.) remain.", text)
    text, used = cap_units([(n, t) for n, t in con_k])
    emit("sro", "condaxi", "Sardinian (Campidanese)", "Condaxi Cabrevadu, ed. P. Serra (CFS)",
         "historical", "admin", URLS["condaxi"], "free PDF from CFS (edition copyright; 16th-c. text public domain); no reuse licence stated", True,
         f"One line per record ({len(con_k)} kept). Dropped apparatus/notes (smaller font), running heads, record numbers, folio "
         f"marks, marginalia (from 'Sul margine ...:' labels to record end; Sardinian/Spanish notes), Italian editorial remarks, "
         f"{nsp} tokens of later Spanish notes (window heuristic); {len(con_d)} records judged Latin (article-ratio test) dropped: {', '.join(str(n) for n, _ in con_d)}. "
         f"Latin formulae inside Campidanese records remain.", text)


if __name__ == "__main__":
    if sys.argv[1:] == ["savitta"]:
        savitta(); sys.exit()
    build(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "debug" else None)

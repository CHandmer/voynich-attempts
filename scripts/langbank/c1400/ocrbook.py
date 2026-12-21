"""Build running text from archive.org djvu.xml OCR with layout cleanup (see djvu_layout.py).
build(): selects page ranges, keeps body-size lines (drops small type = footnotes/apparatus, big = headings, running headers),
optional centred-line (editorial title) removal, strips margin/line numbers and note markers, joins hyphenation,
merges lines into paragraphs by right-margin fill (prose) or keeps lines (verse), filters Latin lines."""
import sys, pathlib, re, pickle, statistics
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from djvu_layout import load_pages, classify
from c1400common import RAW, is_latin, strip_latin_sentences, join_hyphens

CACHE = RAW / "archive" / "_cache"


def pages_for(ident):
    CACHE.mkdir(exist_ok=True)
    pk = CACHE / f"{ident}.pkl"
    if pk.exists():
        return pickle.loads(pk.read_bytes())
    pages = load_pages(RAW / "archive" / f"{ident}_djvu.xml")
    bh = classify(pages)
    pk.write_bytes(pickle.dumps((pages, bh)))
    return pages, bh


NUM_TOKEN = re.compile(r"^[\(\[]?[\d*†‡§]+[\)\].,:;]?$|^[\d]+[a-z]?\)$|^\*\)$")
ROMAN_TOKEN = re.compile(r"^\.?[ivxlcdmIVXLCDM]{2,}\.$")
JUNK_CHARS = re.compile(r"[\^®©™¬■□▪•►◄|«»„“”\"_~<>{}\\*\[\]]|(?<=\w)[¹²³⁴⁵⁶⁷⁸⁹⁰\d]+")


def clean_line(t, strip_roman=True):
    t = JUNK_CHARS.sub("", t)
    t = re.sub(r"(?<![\w])[\d%]+(?=[^\W\d_])", "", t)        # margin numbers glued to word starts
    t = re.sub(r"(?<![\w])[‘'’‚]+(?=\d)", "", t)
    toks = [w for w in t.split() if not NUM_TOKEN.match(w) and not (strip_roman and ROMAN_TOKEN.match(w))]
    t = " ".join(toks)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t.strip()


def build(ident, ranges, *, subs=(), prose=True, drop_centred=False, latin=True, keep_small=False, line_filter=None,
          min_conf=0, drop_line_re=None, strip_roman=True, latin_exclude=frozenset(), verbose=False):
    pages, bh = pages_for(ident)
    stats = dict(pages=0, body=0, small=0, header=0, big=0, centred=0, latin=0, filtered=0)
    out = []
    for a, b in ranges:
        for i in range(a, min(b, len(pages))):
            p = pages[i]
            L = [l for l in p["lines"]]
            if not L:
                continue
            stats["pages"] += 1
            body = [l for l in L if l.get("cls") == "body" or (keep_small and l.get("cls") == "small")]
            for c in ("small", "header", "big"):
                stats[c] += sum(l.get("cls") == c for l in L)
            if not body:
                continue
            xs0 = statistics.median(l["x0"] for l in body); xs1 = statistics.median(l["x1"] for l in body)
            wid = max(1, xs1 - xs0)
            plines = []
            for l in body:
                if drop_centred and l["x0"] > xs0 + 0.08 * wid and l["x1"] < xs1 - 0.08 * wid and len(l["words"]) <= 12:
                    stats["centred"] += 1; continue
                if min_conf and l["conf"] < min_conf:
                    stats["filtered"] += 1; continue
                t = clean_line(l["text"], strip_roman)
                for a_, b_ in subs:
                    t = re.sub(a_, b_, t).strip()
                if re.search(r"(?i)digiti[sz]ed by|google", t) or (drop_line_re and re.search(drop_line_re, t)):
                    stats["filtered"] += 1; continue
                if line_filter and not line_filter(t):
                    stats["filtered"] += 1; continue
                if not t:
                    continue
                full = l["x1"] >= xs1 - 0.06 * wid
                plines.append((t, full))
            stats["body"] += len(plines)
            # hyphen join + paragraphing
            texts = join_hyphens([t for t, f in plines], marks=("-", "¬", "=", "⸗"))
            if prose:
                para, cur = [], []
                fulls = [f for t, f in plines]
                # join_hyphens may merge lines; align fullness approximately by recomputing on merged text
                k = 0
                for t in texts:
                    cur.append(t)
                    f = fulls[min(k, len(fulls) - 1)]
                    k += 1 + 0
                    if not f:
                        para.append(" ".join(cur)); cur = []
                if cur:
                    para.append(" ".join(cur))
                texts = para
            out.extend(texts)
            out.append("")
    # cross-page hyphen join and Latin filter
    lines = join_hyphens(out, marks=("-", "¬", "=", "⸗"))
    res = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if latin:
            if is_latin(ln, 0.5, 3, latin_exclude):
                stats["latin"] += 1; continue
            if prose and len(ln.split()) > 15:
                ln, nd = strip_latin_sentences(ln, 0.5, 4, latin_exclude)
                stats["latin"] += nd
        if ln:
            res.append(ln)
    return "\n".join(res), stats, bh


def show(ident, i, cls=None, n=60):
    pages, bh = pages_for(ident)
    for l in pages[i]["lines"]:
        if cls is None or l.get("cls") in cls:
            print(f"{l.get('cls','?'):6s} h{l['h']:3.0f} x{l['x0']:4d}-{l['x1']:4d} {l['text'][:n]}")


if __name__ == "__main__":
    ident = sys.argv[1]
    for a in sys.argv[2:]:
        print("--- page", a)
        show(ident, int(a), n=100)


MODERN_DE = set("""daß dass wurde wurden hatte hatten welche welcher welches welchen dieſe dieſer dieſes dieſen diese dieser dieses
jahre jahren chronik chroniken stadt ſtadt handſchrift handschrift hſ vgl bl anm worden ſeine ſeiner ſeinen seine seiner
herzog herzogs über ihre ihrer ihren ihnen rath rathes bürger bürgerſchaft ſchon schon zwiſchen zwischen jedoch nämlich
ſowie sowie gegen weiter ebenſo deſſen dessen derſelben erſt erſten zeit jahrhunderts jahrhundert verfaſſer abſchrift
bericht berichtet nachricht nachrichten urkunde urkunden ſtädte städte
ſondern sondern heutige heutigen weiſe beiden beide wird wieder dagegen daher zwar ihm ihn ihr ihrem eine einer eines einem
ſteht steht edition ausgabe notiz zahlung erfolgte unſre unsere unſere richtig nämlich wohl ſeien seien ſei sei hätten wäre
wären könnte konnte ſollte sollte mußte muſste muſste welcher bekannt geſchichte geschichte text texte ſtelle stelle ſtellen
hand hſſ cod codex vorlage vorliegende ſpäter später früher früheren erwähnt erwähnten genannt genannten ſiehe siehe
lies ſtatt ebenda ibid unten oben ſeite note anmerkung erzählt erzählung""".split())


def modern_share(text, markers=MODERN_DE):
    toks = [t.lower() for t in re.findall(r"[^\W\d_]+", text)]
    return (sum(t in markers for t in toks) / len(toks)) if toks else 0.0, len(toks)


def page_scores(ident, markers=MODERN_DE):
    pages, bh = pages_for(ident)
    res = []
    for i, p in enumerate(pages):
        t = " ".join(l["text"] for l in p["lines"] if l.get("cls") == "body")
        res.append((i,) + modern_share(t, markers))
    return res

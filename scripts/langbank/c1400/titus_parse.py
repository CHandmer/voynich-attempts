"""Parse crawled TITUS pages (raw/c1400/titus/{key}/NNNN.htm) -> c1400_{iso3}_{slug}.txt.
TITUS marks each text run with <span id={langcode}{flags}{size}>. We keep only spans whose class starts with the text's
target-language code(s) at body size (16), and drop structure markers (h1-h9: chapter/page/folio/line numbers), notes (n*),
other-language spans (e.g. wela = Latin, weit = Italian, German glosses), headings (size 22) and the TITUS boilerplate.
Line-end hyphens are joined; prose lines are merged into paragraphs (blank line in TITUS = paragraph break)."""
import sys, pathlib, re, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import RAW, emit, join_hyphens, paragraphs

TOK = re.compile(r"<(/?)([a-zA-Z!][^\s>]*)([^>]*)>|([^<]+)", re.S)
LIC = "TITUS (Frankfurt): free for research; no republication without permission of the copyright holder"


def parse_page(s, keep, sizes=("16",), exclude=()):
    stack, buf = [], []
    for m in TOK.finditer(s):
        close, tag, attrs, text = m.groups()
        if text is not None:
            if stack:
                cls = stack[-1]
                base = cls.rstrip("0123456789")
                size = cls[len(base):]
                if any(cls.startswith(k) for k in keep) and size in sizes and not any(cls.startswith(e) for e in exclude):
                    buf.append(text.replace("\r", "").replace("\n", " "))
            continue
        t = tag.lower()
        if t == "span":
            if close:
                if stack:
                    stack.pop()
            else:
                mm = re.search(r"id=\"?([A-Za-z0-9]+)", attrs)
                stack.append(mm.group(1) if mm else "")
        elif t == "br" and not close:
            buf.append("\n")
    return html.unescape("".join(buf))


def parse_text(key, keep, sizes=("16",), exclude=(), prose=True, maxpage=None):
    d = RAW / "titus" / key
    pages = sorted(p for p in d.glob("[0-9]*.htm"))
    if maxpage:
        pages = pages[:maxpage]
    raw = "\n".join(parse_page(p.read_text(encoding="utf-8", errors="replace"), keep, sizes, exclude) for p in pages)
    lines = [re.sub(r"\s+", " ", l).strip() for l in raw.split("\n")]
    # collapse runs of blank lines to one blank (paragraph break)
    out, blank = [], False
    for l in lines:
        if l:
            out.append(l); blank = False
        elif not blank:
            out.append(""); blank = True
    lines = join_hyphens(out, marks=("-", "="))
    def post(l):
        l = re.sub(r"(?<![\w])[\(\[]?\d+[\)\]\.,:;]*(?![\w])", " ", l)          # verse/chapter/reference numbers
        l = re.sub(r"[<>{}\\_]", "", l)
        return re.sub(r"\s+", " ", l).strip()
    lines = [post(l) if l else l for l in lines]
    # drop syllable drills (e.g. primer 'Ba be bi bo bu') and empty marker lines
    lines = [l for l in lines if not l or (re.search(r"[^\W\d_]{3,}", l) and
             sum(len(w.strip(".,")) <= 2 for w in l.split()) < 0.8 * len(l.split()))]
    if prose:
        lines = paragraphs(lines)
    else:
        lines = [l for l in lines if l]
    return "\n".join(lines), len(pages)


if __name__ == "__main__":
    key, *keep = sys.argv[1:]
    t, n = parse_text(key, keep)
    print(n, len(t.split()))
    print(t[:1500])

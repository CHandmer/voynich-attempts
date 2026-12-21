"""Layout-aware reading of archive.org *_djvu.xml OCR: per page, lines with bounding boxes and word heights.
classify(): body vs small-type (footnotes/apparatus) vs running header vs margin numbers, using the book's modal x-height."""
import re, statistics, collections
from lxml import etree


def load_pages(path):
    pages = []
    for ev, obj in etree.iterparse(str(path), tag="OBJECT", huge_tree=True):
        W = int(obj.get("width") or 0); H = int(obj.get("height") or 0)
        lines = []
        for ln in obj.iter("LINE"):
            ws = []
            for w in ln.iter("WORD"):
                c = w.get("coords")
                if not c or w.text is None:
                    continue
                x0, y1, x1, y0 = (int(v) for v in c.split(",")[:4])
                ws.append((x0, y0, x1, y1, w.text, int(w.get("x-confidence") or 0)))
            if not ws:
                continue
            hs = [y1 - y0 for x0, y0, x1, y1, t, cf in ws if any(ch.isalpha() for ch in t)]
            lines.append(dict(x0=min(w[0] for w in ws), y0=min(w[1] for w in ws), x1=max(w[2] for w in ws),
                              y1=max(w[3] for w in ws), h=statistics.median(hs) if hs else 0,
                              words=ws, text=" ".join(w[4] for w in ws),
                              conf=statistics.mean(w[5] for w in ws)))
        pages.append(dict(W=W, H=H, lines=lines))
        obj.clear()
    return pages


def body_height(pages):
    c = collections.Counter()
    for p in pages:
        for l in p["lines"]:
            if l["h"] and len(l["words"]) >= 4:
                c[round(l["h"] / 2) * 2] += len(l["words"])
    return c.most_common(1)[0][0] if c else 0


def classify(pages, small=0.85, big=1.35, header_frac=0.09):
    """Adds l['cls'] in {body, small, big, header, junk}. Body height estimated per page (upper half of the text block),
    falling back to the book's modal height; a run of >=2 consecutive wide small lines in the lower 70% of the page starts
    the footnote/apparatus zone: everything below is 'small'."""
    bk = body_height(pages)
    for p in pages:
        L = sorted(p["lines"], key=lambda l: l["y0"])
        if not L:
            continue
        top = L[0]["y0"]; bot = max(l["y1"] for l in L)
        span = max(1, bot - top)
        upper = [l["h"] for l in L if (l["y0"] - top) < 0.5 * span and len(l["words"]) >= 4 and l["h"]]
        bh = statistics.median(upper) if len(upper) >= 4 else bk
        if bk and not (0.75 * bk <= bh <= 1.3 * bk):
            bh = bk
        x0s = [l["x0"] for l in L if len(l["words"]) >= 4]; x1s = [l["x1"] for l in L if len(l["words"]) >= 4]
        width = (statistics.median(x1s) - statistics.median(x0s)) if x0s else 1
        for i, l in enumerate(L):
            r = l["h"] / bh if bh else 1
            if not any(ch.isalpha() for ch in l["text"]):
                l["cls"] = "junk"
            elif i == 0 and (l["y0"] - top) < header_frac * span and (re.search(r"\d", l["text"]) or len(l["words"]) <= 6):
                l["cls"] = "header"
            elif r < small:
                l["cls"] = "small"
            elif r > big:
                l["cls"] = "big"
            else:
                l["cls"] = "body"
        wide = lambda l: (l["x1"] - l["x0"]) > 0.6 * width
        for i in range(len(L) - 1):
            a, b = L[i], L[i + 1]
            if (a["y0"] - top) > 0.3 * span and a["cls"] == "small" and b["cls"] == "small" and wide(a) and wide(b):
                for l in L[i:]:
                    if l["cls"] in ("body", "big"):
                        l["cls"] = "small"
                break
        p["lines"] = L
    return bk


def page_summary(pages, n=70):
    for i, p in enumerate(pages):
        c = collections.Counter(l.get("cls") for l in p["lines"])
        body = " | ".join(l["text"] for l in p["lines"] if l.get("cls") == "body")
        print(f"{i:4d} b{c['body']:3d} s{c['small']:3d} h{c['header']} {body[:n]}")

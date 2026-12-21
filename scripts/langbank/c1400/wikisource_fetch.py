"""Fetch raw wikitext of Wikisource pages and their subpages (polite, sequential) into raw/c1400/wikisource/{key}/."""
import sys, pathlib, re, urllib.parse, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch

PAGES = {
    "bonvesin": ("it", ["Libro delle Tre Scritture", "De agricola desperato", "De le false scuxe ke fano li homini",
                        "De quinquaginta curialitatibus ad mensam", "De quindecim miraculis que debent apparere ante diem judicii",
                        "De Sathana cum Virgine", "Disputatio musce cum formica", "Disputatio rosae cum Viola",
                        "Rationes quare Virgo tenetur diligere peccatores", "Vita Beati Alexii", "Vulgare de passione Sancti Iob"]),
    "morea": ("el", ["Χρονικόν του Μορέως"]),
    "machairas": ("el", ["Κρόνακα"]),
    "erotokritos": ("el", ["Ερωτόκριτος"]),
    "korkut": ("tr", ["Kitâb-ı Dedem Korkut Alâ Lisan-ı Tâife-i Oğuzân"]),
}


def raw_url(lang, title):
    return f"https://{lang}.wikisource.org/w/index.php?title={urllib.parse.quote(title.replace(' ', '_'))}&action=raw"


def subpages(title, txt):
    subs = []
    for m in re.finditer(r"\{\{Testo\|(/[^}|]+)|\[\[(/[^\]|]+)|\[\[(" + re.escape(title) + r"/[^\]|]+)", txt):
        s = m.group(1) or m.group(2) or m.group(3)
        s = s.rstrip("/")
        full = title + s if s.startswith("/") else s
        if full not in subs:
            subs.append(full)
    return subs


def get(lang, title, d, depth=0, seen=None):
    seen = seen if seen is not None else []
    if title in seen or depth > 2:
        return seen
    seen.append(title)
    fn = d / (re.sub(r"[^\w]+", "_", title)[:120] + ".wiki")
    p = fetch(raw_url(lang, title), fn, delay=1.0)
    txt = p.read_text(encoding="utf-8")
    for s in subpages(title, txt):
        get(lang, s, d, depth + 1, seen)
    return seen


if __name__ == "__main__":
    for key in sys.argv[1:] or PAGES:
        lang, titles = PAGES[key]
        d = rawdir(f"wikisource/{key}")
        order = []
        for t in titles:
            order += [x for x in get(lang, t, d) if x not in order]
        (d / "_order.json").write_text(json.dumps(order, ensure_ascii=False, indent=0))
        print("FETCHED", key, len(order), "pages")

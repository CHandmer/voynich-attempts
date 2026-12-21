"""eBible rmylovari (Lovari Romani, Cyrillic, OT portions: Genesis, Ruth, Jonah) -> rmy_ebible-lovari.txt.
readaloud zip (verse numbers, footnotes, introductions already stripped by eBible); per chapter file the first two lines
(book title, chapter number) are dropped, as in fetch_ebible.py."""
import sys, pathlib, re, zipfile, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units

D = rawdir("ebible_rmylovari")
url = "https://ebible.org/Scriptures/rmylovari_readaloud.zip"
z = zipfile.ZipFile(fetch(url, D / "rmylovari_readaloud.zip"))
names = sorted(n for n in z.namelist() if re.search(r"_(\d{3})_([A-Z0-9]{3})_(\d+)_read\.txt$", n) and "_000_000_" not in n)
units = []
for n in names:
    L = z.read(n).decode("utf-8", errors="replace").lstrip("﻿").splitlines()
    units.append((re.search(r"_\d{3}_([A-Z0-9]{3}_\d+)_", n).group(1), "\n".join(x for x in L[2:] if x.strip())))
cop = re.sub(r"<[^>]+>", " ", z.read("copr.htm").decode("utf-8", errors="replace"))
cop = re.sub(r"\s+", " ", html.unescape(cop)).strip()
print(cop[:400])
text, used = cap_units(units)
emit("rmy", "ebible-lovari", "Romani (Lovari)", "eBible rmylovari: Bible portions in Lovari Romani (Genesis, Ruth, Jonah; Cyrillic)",
     "modern", "bible", "https://ebible.org/details.php?id=rmylovari",
     "CC BY-SA 4.0 (eBible: Copyright 2021 Pioneer Bible Translators and Bible Translators of Ukraine)", False,
     f"eBible readaloud text (no verse numbers/footnotes); book title and chapter number lines dropped. {len(used)} chapters. "
     "Not a duplicate of the bank's ebible rmy file (that one is rmyChergash, Latin script, NT).", text)

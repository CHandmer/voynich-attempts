"""KSCTC (Kola Saami Christian Text Corpus, github langdoc/KSCTC, public CC BY part) -> sjd_ksctc.txt.
Kildin Saami. Takes the original-orthography tier orth(orig)@* (1878 Gospel of Matthew 1-22, translated by
Pahkomov (PAP1821m), plus Sjogren's 1828 Lord's Prayer). Skipped: Title/Titlepage/Imprint sessions, Genetz 1879/1891
re-editions of the same Matthew chapters (duplicates), 2022/2010 title-only sessions. Verse refs and Russian tiers dropped.
One line per annotation (approx. verse)."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, emit, cap_units
from lxml import etree

D = rawdir("ksctc") / "KSCTC"
P = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
files = [f for f in sorted(D.glob("sjd*.eaf"))
         if not re.search(r"(Title|Imprint|genetz|sjogren)", f.name)]
units = []
for f in files:
    root = etree.parse(str(f), P).getroot()
    tiers = [t for t in root.iter("TIER") if t.get("TIER_ID", "").startswith("orth(orig")]
    if not tiers:
        print("no orig tier", f.name); continue
    t = tiers[0]
    # order by time slot of the parent alignable annotation when available
    ts = {s.get("TIME_SLOT_ID"): int(s.get("TIME_VALUE") or 0) for s in root.iter("TIME_SLOT")}
    align = {}
    for a in root.iter("ALIGNABLE_ANNOTATION"):
        align[a.get("ANNOTATION_ID")] = ts.get(a.get("TIME_SLOT_REF1"), 0)
    rows = []
    for i, ann in enumerate(t.iter("ALIGNABLE_ANNOTATION", "REF_ANNOTATION")):
        v = ann.findtext("ANNOTATION_VALUE") or ""
        key = align.get(ann.get("ANNOTATION_ID"), align.get(ann.get("ANNOTATION_REF"), 0))
        rows.append((key, i, v.strip()))
    rows.sort()
    units.append((f.stem, "\n".join(r[2] for r in rows if r[2])))
    print(f.name, t.get("TIER_ID"), len(rows))
text, used = cap_units(units)
emit("sjd", "ksctc", "Kildin Sami", "KSCTC: Gospel of Matthew 1-22 (1878, Pahkomov/Genetz), original orthography",
     "modern", "bible", "https://github.com/langdoc/KSCTC", "CC BY 4.0", False,
     "ELAN orth(orig) tier (original 19th-c. Cyrillic orthography, not the normalised 'orth' tier). Dropped refs, Russian "
     "tiers, title/imprint sessions; Genetz 1879a/b and 1891a sessions skipped as duplicates of the same Matthew chapters; Sjogren 1828 Lord's Prayer (Latin script) skipped to keep the file single-script. "
     f"Sessions: {', '.join(used)}. Period: 1878 text (19th c., labelled modern since >= 1800).", text)

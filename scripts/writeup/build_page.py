"""Public write-up draft (Casey 2026-12-20): merge the experiment inventory, apply the method ontology, compute the
method x language matrix, and render site/public/voynich/index.html from scripts/writeup/template.html.
Inputs: reports/tried_inventory.json (306 rows to 11-27) + scratchpad-built tags/rows copied to reports/writeup/ (old_tags, c1-c4, collab),
site/public/voynich/data/charts.json (chart_data.py), scripts/writeup/prose.json. Outputs: reports/writeup/inventory.json, coverage.json, index.html."""
import json, re, pathlib, datetime, html
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[2]; W = R / "reports/writeup"; OUT = R / "site/public/voynich"
STATUS = ["positive", "partial", "negative", "inconclusive", "void", "descriptive", "built"]
STL = dict(positive="Positive", partial="Partial", negative="Negative", inconclusive="Inconclusive", void="Void (test failed)", descriptive="Measurement", built="Tool or data")
BY = dict(claude="Claude (lead)", gpt="GPT", gemini="Gemini", joint="Joint")

# ---------- ontology ----------
GROUPS = {"A": "Plain writing: a natural language, no cipher", "B": "Cipher or code on a natural language", "C": "Invented language",
          "D": "No message: generated or improvised text", "E": "Text and pictures", "F": "What the text itself is like"}
# grades: 11-29 review, with dated changes after it
GR = [("excluded", "Excluded"), ("disfavoured", "Disfavoured"), ("param", "Refuted as tried"), ("underpowered", "Not found, underpowered"),
      ("untested", "Not tested"), ("supported", "Supported")]
LEAF = {}
def leaf(id, g, name, grade, period="", note=""): LEAF[id] = dict(id=id, group=g, name=name, grade=grade, period=period, note=note)
leaf("A1", "A", "Alphabetic spelling of a European language", "excluded", "standard c.1400")
leaf("A1b", "A", "Alphabetic spelling of another known language", "disfavoured", "")
leaf("A2", "A", "Syllabic or monosyllabic writing", "disfavoured", "no European syllabary in 1400")
leaf("A3", "A", "Phonetic 'by-ear' spelling with fillers", "disfavoured", "common for vernaculars")
leaf("A4", "A", "Verse: lines are verse lines", "disfavoured", "")
leaf("A5", "A", "A language missing from our corpora", "disfavoured", "",
     "Untested at 11-29; the 12-19/20 language bank (1,292 languages, incl. Georgian, Ossetian, Circassian, Kumyk, Karaim, Old Prussian) found nothing close.")
leaf("A6", "A", "Glyphs behave like sounds (vowel/consonant alternation)", "underpowered", "")
leaf("A7", "A", "Shorthand or scribal note system (Tironian notes, notae)", "untested", "Tironian notes survive in 1400 MSS",
     "Not tested directly; the abbreviation tests (B7) cover truncation codes, not a period sign table.")
leaf("B1", "B", "Simple letter substitution, Latin-script languages", "excluded", "Italian chanceries, 1300s")
leaf("B1b", "B", "Simple letter substitution, any other language", "disfavoured", "")
leaf("B2", "B", "Key-varying cipher (Vigenère, Alberti disk, rotor)", "excluded", "Alberti 1467: after the vellum")
leaf("B3", "B", "Homophonic cipher", "disfavoured", "Mantua key of 1401")
leaf("B4", "B", "Verbose cipher: each letter becomes a group of glyphs", "disfavoured", "feasible (Naibbe, 2025)",
     "Refuted as parametrised at 11-29; disfavoured within scope from 12-04 (Gemini's frozen solver, 24 cipher plants).")
leaf("B5", "B", "Nomenclator, codebook or slot-table code", "underpowered", "Italian nomenclators from c.1380")
leaf("B6", "B", "Whole-word code (one Voynich word = one plaintext word)", "disfavoured", "")
leaf("B7", "B", "Abbreviation or truncation code", "param", "abbreviation is everywhere c.1400")
leaf("B8", "B", "Word spaces placed by the cipher", "param", "")
leaf("B9", "B", "Per-page or position keys", "disfavoured", "")
leaf("B10", "B", "Numbers: enciphered tables or numerals in the text", "disfavoured", "astronomical tables common")
leaf("B11", "B", "Words or lines written backwards", "disfavoured", "")
leaf("B12", "B", "Steganography: message in a few features, rest filler", "param", "Trithemius c.1499; Bacon 1605")
leaf("B13", "B", "Anagrammed words or dropped vowels", "param", "")
leaf("B14", "B", "Transposition cipher", "untested", "rare in medieval Europe",
     "Letter transposition is untested. Only phrase-level word reordering was tried (12-13), and failed.")
leaf("C1", "C", "Philosophical language (category built into the word)", "disfavoured", "Wilkins 1668: anachronistic")
leaf("C2", "C", "Invented vocabulary inside a real grammar (Lingua Ignota, cant)", "untested", "Hildegard, 1100s",
     "Statistically this is a whole-word code (B6); see that row.")
leaf("D1", "D", "Table-and-grille (Rugg)", "param", "Cardan grille 1550")
leaf("D2", "D", "Self-citation, copy-and-modify (Timm & Schinner)", "disfavoured", "modern proposal")
leaf("D3", "D", "Other fitted generators (Gemini's and others)", "param", "")
leaf("D4", "D", "Some meaningless procedure (the family)", "underpowered", "")
leaf("D5", "D", "Glossolalia or fluent improvisation", "untested", "",
     "No human improviser tested. Proxies only: a small head-held rule set (12-06) and an LLM improvising Voynich-like text (12-19) both missed.")
leaf("E1", "E", "Text or labels name the plant drawn", "disfavoured", "", "Disfavoured for exact shared names from 12-04; open otherwise.")
leaf("E2", "E", "Zodiac labels name signs, months, stars", "disfavoured", "")
leaf("E3", "E", "The astronomical drawings record a real sky", "excluded", "")
leaf("E4", "E", "Pages carry topics", "underpowered", "")
leaf("E5", "E", "Labels meaningful, body text filler (or reverse)", "underpowered", "", "Labels recurring in their page's text: inconclusive; GPT's label-pair test fell short of its bar (12-20).")
leaf("F1", "F", "Two systems (Currier A and B) tied to scribes", "supported", "")
leaf("F2", "F", "Lines are real units with marked starts and ends", "supported", "")
leaf("F3", "F", "Word order: weak, adjacency-only coupling", "supported", "")
leaf("F4", "F", "The letter anomaly comes from how words are built", "supported", "")
leaf("F5", "F", "The transcription (EVA, Takahashi, own OCR) is good enough", "supported", "")
leaf("F6", "F", "Codicology: page order, copying slips", "disfavoured", "")
leaf("F7", "F", "The text's predictability, explained by named rules", "supported", "",
     "At checkpoint 6 (12-14) the named rules trail the strongest transformer ensemble by 0.11 bits/word: 91% of the gap named.")
NEWMAP = {"NEW:named-model remainder": "F7", "NEW:entropy named by inspectable rules": "F7", "NEW:numerals or counts written in the text": "B10",
          "NEW:text composed on the page vs copied from an exemplar": "F6", "NEW:close reading of repeated passages": "B6", "NEW:transcription disputes read from ink": "F5",
          "NEW:marginal sign columns": "F6", "NEW:compression of the text": "F4", "NEW:composed on the page or copied": "F6", "NEW:paragraph-initial gallows": "F2",
          "NEW:drawing interruptions": "F2", "NEW:layout of labels": "E5", "NEW:marginalia": "F6", "NEW:pictured counts in text": "E1", "NEW:Rosettes as map": "E2",
          "NEW:visual copying from ink": "F6", "NEW:glossary layout": "B6", "NEW:glossary cross-references": "B6", "NEW:paragraph structure": "F2",
          "NEW:bilingual paragraphs": "B6", "NEW:genealogy or list structure": "F2", "NEW:scribal slips": "F6", "NEW:marginal marks": "F6", "NEW:recipe-star inventory": "E4"}
COLS = [("latin", "Latin"), ("italian", "Italian"), ("romance_other", "Other Romance"), ("german", "German, Dutch"), ("english", "English"),
        ("norse_celtic", "Norse, Celtic"), ("slavic", "Slavic"), ("uralic", "Hungarian, Finnish"), ("baltic_albanian_armenian", "Baltic, Albanian, Armenian"),
        ("greek", "Greek"), ("semitic", "Hebrew, Arabic, Syriac"), ("iranian_caucasian", "Persian, Caucasus"), ("turkic_mongolic", "Turkic, Mongolic"),
        ("indic", "Sanskrit, Indic"), ("east_asian", "Chinese, Tibetan"), ("se_asian", "SE Asian"), ("americas", "Americas"),
        ("africa_pacific", "Africa, Pacific"), ("constructed", "Constructed"), ("synthetic", "LLM-made languages")]
NATURAL = [c for c, _ in COLS if c not in ("constructed", "synthetic")]

# ---------- inventory ----------
def jl(p): return [json.loads(l) for l in open(p)] if p.exists() else []
old = json.load(open(R / "reports/tried_inventory.json")); tags = {t["i"]: t for t in jl(W / "old_tags.jsonl")}
inv = []
for i, r in enumerate(old):
    t = tags.get(i, {}); inv.append(dict(r, language_scope=t.get("language_scope", []), by=t.get("by", "claude"), audited=t.get("audited", False),
                                         leaves=t.get("leaves", []), later=t.get("note", ""), part="to 11-27"))
for c in ("c1", "c2", "c3", "c4"):
    for r in jl(W / f"{c}.jsonl"): inv.append(dict(r, part=c))
collab = jl(W / "collab.jsonl")
for r in collab: inv.append(dict(r, part="collab"))
for r in inv:
    if r["part"] != "collab" and r.get("by") in ("gpt", "gemini"): r["audit_of"] = r["by"]; r["by"] = "claude"; r["audited"] = True
    if "beginnings and endings" in r.get("title", "") and "B14" in r.get("leaves", []): r["leaves"] = [x for x in r["leaves"] if x != "B14"]
    r["trusted"] = r.get("by", "claude") == "claude" or bool(r.get("audited"))
    r["leaves"] = sorted({NEWMAP.get(x, x) for x in r.get("leaves", []) if NEWMAP.get(x, x) in LEAF})
    if r.get("status") not in STATUS: r["status"] = "inconclusive"
    r["by"] = r.get("by") or "claude"
inv.sort(key=lambda r: (r["date"], r.get("title", "")))
for k, r in enumerate(inv): r["k"] = k

# ---------- matrix ----------
def cols_of(r):
    s = set(r.get("language_scope", []))
    if "bank" in s and not r.get("language_note"): s |= set(NATURAL) | {"constructed"}   # GPT's 'bank' = its own ~146-edition corpus: named groups only
    return s
rows = []
for lid, L in LEAF.items():
    if L["group"] not in "ABCD": continue
    ex = [r for r in inv if lid in r["leaves"]]; anyx = [r["k"] for r in ex if "any" in r.get("language_scope", [])]
    cells = []
    for c, _ in COLS:
        e = sorted({r["k"] for r in ex if c in cols_of(r)} | set(anyx))
        tr = [k for k in e if inv[k]["trusted"]]   # unaudited collaborator rows count in the tooltip but do not shade the cell
        g = "untested" if not e else "una" if not tr else "q1" if len(tr) == 1 else "q2" if len(tr) <= 4 else "q3" if len(tr) <= 14 else "q4"
        cells.append(dict(g=g, n=len(e), ex=e[::-1], any=bool(anyx)))
    rows.append(dict(id=lid, name=L["name"], group=L["group"], grade=L["grade"], period=L["period"], note=L["note"], n=len(ex), cells=cells,
                     nolang=len([r for r in ex if not (cols_of(r) & {c for c, _ in COLS}) and "any" not in r.get("language_scope", [])])))
panel = []
for lid, L in LEAF.items():
    ex = [r for r in inv if lid in r["leaves"]]
    panel.append(dict(id=lid, group=L["group"], name=L["name"], grade=L["grade"], period=L["period"], note=L["note"], n=len(ex),
                      st={s: sum(r["status"] == s for r in ex) for s in STATUS}, ex=[r["k"] for r in ex][::-1]))

# ---------- coverage check: every NOTES heading after the old inventory maps to a row or a skip reason ----------
cov = dict(headings=0, mapped=0, skipped=Counter(), missing=[])
for c in ("c1", "c2", "c3", "c4"):
    p = W / f"{c}_headings.tsv"
    for l in (open(p) if p.exists() else []):
        f = l.rstrip("\n").split("\t")
        if len(f) < 3: continue
        cov["headings"] += 1
        if f[2].startswith("SKIP"): cov["skipped"][f[2].split(":")[1] if ":" in f[2] else "other"] += 1
        elif f[2].strip(): cov["mapped"] += 1
        else: cov["missing"].append(f[0])
cov["skipped"] = dict(cov["skipped"])

# ---------- families scorecard ----------
FAM = [("A", "Plain natural language"), ("B", "Cipher or code"), ("C", "Invented language"), ("D", "Generated or improvised"),
       ("E", "Text and pictures"), ("F", "Structure of the text")]
fams = []
for g, lab in FAM:
    ex = {r["k"] for r in inv for x in r["leaves"] if LEAF[x]["group"] == g}
    fams.append(dict(label=lab, c=dict(Counter(inv[k]["status"] for k in ex))))
noleaf = [r for r in inv if not r["leaves"]]
if noleaf: fams.append(dict(label="Tools, data, audits (no hypothesis)", c=dict(Counter(r["status"] for r in noleaf))))

# ---------- assemble ----------
C = json.load(open(OUT / "data/charts.json")); P = json.load(open(R / "scripts/writeup/prose.json"))
st = Counter(r["status"] for r in inv); reg = sum(bool(r.get("registered")) or r["status"] in ("void",) for r in inv)
regx = sum(bool(r.get("registered")) for r in inv if r["part"] in ("c1", "c2", "c3", "c4")) + 188   # 11-29 review counted 188 registered tests in the first 306
d0 = min(r["date"] for r in inv); d1 = max(r["date"] for r in inv)
lead = [r for r in inv if r["part"] != "collab"]; stl = Counter(r["status"] for r in lead)
REPO = "https://github.com/CHandmer/voynich-attempts"   # intended public export repo (not yet created; Casey's go)
nums = dict(NEGL=stl["negative"], VOIDL=stl["void"] + stl["inconclusive"], NL=sum(r["part"] != "collab" for r in inv), NC=len(collab), N=f"{len(inv):,}", REG=regx, NEG=st["negative"], POS=st["positive"], PART=st["partial"], VOID=st["void"] + st["inconclusive"],
            LANG=f"{1257:,}", TEXTS=f"{1714:,}", DAYS=(datetime.date.fromisoformat(d1) - datetime.date.fromisoformat(d0)).days + 1,
            NGPT=sum(r["by"] == "gpt" for r in inv), NGEM=sum(r["by"] == "gemini" for r in inv), NAUD=sum(bool(r.get("audit_of")) for r in inv), LEAVES=len(LEAF),
            UNT=sum(1 for L in LEAF.values() if L["grade"] == "untested"), REPO=REPO, REPOS=REPO.replace("https://", ""))
nums["CENSUS_UPD"] = "3 December"   # census.json updated 2026-12-03
def fill(s): return re.sub(r"\{([A-Z]\w*)\}", lambda m: str(nums.get(m.group(1), m.group(0))), s)
MSS = {}   # words per section counted on ZL3b (derived counts only; the page does not ship ZL text)
for _p in json.load(open(R / "site/data/pages.json")):
    for _f, _ls in (_p.get("zl") or {}).items():
        m = MSS.setdefault(_p.get("section", ""), dict(f=0, w=0)); m["f"] += 1
        m["w"] += sum(1 for _l in _ls for _w in re.split(r"[.,\s]+", re.sub(r"<[^>]*>|\[([^:\]]*)[^\]]*\]", lambda q: q.group(1) or ".", _l[2])) if re.fullmatch(r"[a-z?]+", _w))
# compact census grid for the Overview (Casey 12-21: fold the Census into the front page). Plain labels written for this page;
# the full pattern text, effect and cell values go in the tooltips. Rows marked SUPERSEDED are left out.
CLBL = {"G1": "Letters predict the next letter inside a word", "G2": "A letter depends on its place in the word", "W1": "A word repeated immediately", "W2": "Neighbouring words differ by one letter", "W3": "A word's last letter predicts the next word's first", "W4": "Word length follows the previous word's", "W5": "Same word twice in a line", "W6": "Prefix length follows the previous word's", "W7": "Core length follows the previous word's", "W8": "Suffix length follows the previous word's", "W9": "Previous word predicts this word's ending", "W9b": "Same, leaving out identical neighbours", "L1": "First letters depend on place in the line", "L3": "A line's first word differs in length", "L2": "Last letters depend on place in the line", "L4": "A line's last word differs in length", "L5": "A line's word count is tied to its word length", "L6": "A line's end predicts the next line's start", "P1": "Paragraph first lines start with different letters", "P2": "Paragraph first words start with different letters", "P3": "Same, among line-first words only", "Pg1": "Words recur on the same page", "Pg2": "Consecutive pages share vocabulary", "S1": "Pages share vocabulary with their section", "B-hand3": "Pages share vocabulary with the same scribe's pages", "B-lang3": "Pages share vocabulary with same-dialect pages", "B-quire3": "Pages share vocabulary with their quire", "F2": "Facing pages share vocabulary", "Lb1": "Labels reappear in their page's text", "Lb2": "Labels differ in length from text words", "D1": "Words change length around drawings", "D2": "Words change length in narrow lines"}
CCOLS = [["Bible", "Bible prose", "lang"], ["Verse", "Verse", "lang"], ["Timm", "Timm & Schinner", "gen"], ["Davoid", "dice: avoid repeats", "gen"], ["Dpersev", "dice: persevere", "gen"], ["Ddrift", "dice: drift", "gen"], ["D2tab", "dice: two tables", "gen"], ["DMark", "dice: affix chain (fitted)", "gen"], ["DEdge", "dice: edge chain (fitted)", "gen"], ["D0", "dice: ideal", "gen"], ["Grille", "grille: random table", "gen"], ["GrilleS", "grille: small table", "gen"], ["GrilleL", "grille: large table", "gen"]]
_C = json.load(open(R / "site/data/census.json")); _cg = []
for _r in _C["rows"]:
    if _r["verdict"].startswith("SUPERSEDED"): continue
    if "cmp" in _r:
        cells = {}
        for k, v in _r["cmp"].items():
            m = re.match(r"(\d+)/(\d+)", v); cells[k] = [int(m.group(1)), int(m.group(2)), "✓" in v, v] if m else [0, 0, False, v]
        _cg.append(dict(id=_r["id"], label=CLBL[_r["id"]], pattern=_r["pattern"], level=_r["level"], vms=_r["vms"], verdict=_r["verdict"], shown=_r["verdict"].startswith("shown"), cells=cells))
CENSUS = dict(updated=_C["updated"], cols=CCOLS, rows=_cg,
              extra=[dict(id=r["id"], pattern=r["pattern"], level=r["level"], verdict=r["verdict"], vms=r["vms"]) for r in _C["rows"] if "cmp" not in r and not r["verdict"].startswith("SUPERSEDED")])
D = dict(census=CENSUS, lede=fill(P["lede"]), tiles=[[fill(a), fill(b)] for a, b in P["tiles"]], status_order=STATUS, status_labels=STL, by_labels=BY,
         theme_short={"Generators and meaningless-text hypotheses": "Generators, meaningless text", "Labels, drawings and astronomy": "Labels, drawings, astronomy"}, themes=sorted({r["theme"] for r in inv}, key=lambda t: -sum(r["theme"] == t for r in inv)),
         inventory=[dict(k=r["k"], date=r["date"], theme=r["theme"], title=r["title"], method=r.get("method", ""), outcome=r.get("outcome", "") + (f" [Later: {r['later']}]" if r.get("later") else ""),
                         status=r["status"], by=r["by"], aud=bool(r.get("audited")), reg=bool(r.get("registered"))) for r in inv],
         date_min=d0, date_max=d1, grades=[dict(key=k, label=l) for k, l in GR],
         cellkeys=[dict(key="q1", label="1 experiment"), dict(key="q2", label="2-4"), dict(key="q3", label="5-14"), dict(key="q4", label="15 or more"),
                   dict(key="una", label="only unaudited GPT/Gemini work"), dict(key="untested", label="nothing run")],
         matrix=dict(cols=[dict(key=c, label=l) for c, l in COLS], rows=rows, groups=GROUPS), panel=panel, families=fams, charts=C,
         fam_top=[f for f, _ in Counter(p["fam"] for p in C["points"]).most_common(3)],
         imit_show=["Naibbe cipher (Greshko 2025)", "LLM improvising 'Voynichese'", "Table-and-grille (Rugg-style)"],
         imit_short={"Naibbe cipher (Greshko 2025)": "Naibbe cipher", "LLM improvising 'Voynichese'": "LLM fake", "Table-and-grille (Rugg-style)": "Grille"},
         imit_dy={"LLM improvising 'Voynichese'": 4, "Naibbe cipher (Greshko 2025)": 18},
         z_show=[["R2", "Word pairs read both ways", "Pairs like 'a b' also appear as 'b a' far more than in any language."],
                 ["h2_over_h1", "Next letter predictability", "Given one letter, the next is much easier to guess than in real languages."],
                 ["redup", "Same word twice in a row", "Doubled words such as 'qokedy qokedy' are common."],
                 ["density", "Near-identical words", "Many words differ from another word by one letter."],
                 ["h2", "Next-letter entropy", "About 1 bit per character lower than European languages."],
                 ["h3", "Two-letter context", ""], ["top10", "Share of top 10 words", ""], ["hapax", "Once-only words", ""], ["wlen", "Word length", "Ordinary."], ["zipf", "Zipf slope", "Ordinary."]],
         ent_labels=P["ent_labels"], ent_notes=P["ent_notes"], nums=nums, coverage=cov, gallery=P["gallery"], glyphs=P["glyphs"], ms_sections=MSS, approaches=P["approaches"], approaches_intro=P["approaches_intro"])
for k in ("cap_time", "cap_matrix", "cap_h2", "cap_nn", "cap_z", "cap_ent", "cap_fam", "cap_sec", "footer"): D[k] = fill(P[k])
json.dump(dict(n=len(D["inventory"]), fields=dict(status=STL, by=BY), rows=D["inventory"]), open(OUT / "data/inventory.json", "w"), ensure_ascii=False)
json.dump({k: dict(name=v["name"], grade=v["grade"]) for k, v in LEAF.items()}, open(OUT / "data/leaves.json", "w"), ensure_ascii=False)
W.mkdir(parents=True, exist_ok=True)
json.dump(dict(n=len(inv), rows=inv), open(W / "inventory.json", "w"), indent=0, ensure_ascii=False)
json.dump(dict(coverage=cov, nums=nums, collab_rows=len(collab), status=dict(st)), open(W / "coverage.json", "w"), indent=1)
t = fill((R / "scripts/writeup/template.html").read_text())
t = t.replace("/*DATA*/null", json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
for k, v in P["sections"].items(): t = t.replace(f"<!--PROSE:{k}-->", fill(v))
(OUT / "summary.html").write_text(t)   # the public dashboard shell (build_public_site.py) is index.html and embeds this page
(R / "site/public/blog/voynich-post.html").write_text(fill((R / "scripts/writeup/blog_template.html").read_text()))
# email (Casey 12-21: "the first few paragraphs in the email sent out"): title, the post's first three paragraphs, then a link to the page
_bp = re.findall(r"<p>.*?</p>", (R / "site/public/blog/voynich-post.html").read_text(), re.S)
(R / "site/public/blog/voynich-email.html").write_text(
    '<!-- Newsletter email for the Voynich entry (Casey 2026-12-21). Subject: "The Voynich Manuscript: What we tried so far" -->\n<h1>The Voynich Manuscript: What we tried so far</h1>\n'
    + "\n\n".join(_bp[:3]) + '\n\n<p><a href="https://science.caseyhandmer.com/voynich/">The full write-up, with the manuscript, every experiment and tools to test the text yourself: science.caseyhandmer.com/voynich</a>.</p>\n')
(R / "site/public/HANDOFF.md").write_text(fill((R / "scripts/writeup/handoff_template.md").read_text()))
print(json.dumps(dict(nums=nums, coverage=cov, size_kb=len(t) // 1024), indent=0))

"""Grammar tab (Casey 2026-12-14: "Write an update on the dashboard covering Voynich grammar with a list of all the learned rules").
Inputs: reports/grammar_rules.json (grammar_rules.py), reports/grammar_ablation.json (grammar_fit.py). Output: site/data/grammar.json.
Findings outside the model: curated from NOTES (heading line numbers given), each with its status as NOTES states it."""
import json, pathlib, datetime
R = pathlib.Path(__file__).resolve().parents[1]
RU = json.load(open(R / "reports/grammar_rules.json")); AB = json.load(open(R / "reports/grammar_ablation.json"))
CP6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
U = {  # unit id -> (label, how it works, CP6 groups)
 "NG": ("Which glyph comes next, given the last 1–4 glyphs of the word", "A weight for every pairing of the preceding one to four glyphs with the next glyph, including 'the word ends'. This is the core of word structure.", ["NG"]),
 "IDX": ("Position in the word × the previous glyph", "The same glyph pair behaves differently as the second glyph of a word than as the sixth.", ["IDX"]),
 "XW": ("Previous word's ending → this word's start", "For this word's first three glyphs: the last one or two glyphs of the previous word, or 'start of line'.", ["XW"]),
 "XW3": ("Previous word's last three glyphs", "As above, with a longer view of the previous word's ending.", ["XW3"]),
 "XP": ("Previous word's first glyph", "For this word's first two glyphs: how the previous word began.", ["XP"]),
 "XWD": ("Previous word's ending, separately in Currier A and B", "The ending-to-start link, allowed to differ between the two spelling systems.", ["XWD"]),
 "XG": ("Which glyphs the previous word contains", "For this word's second to fifth glyphs: whether the previous word contained d, s, k, t, e, y, o, n, l, r, a, c or h anywhere.", ["XG"]),
 "XWA": ("Previous word's ending, later in this word", "From this word's fourth glyph on: the previous word's last two glyphs.", ["XWA"]),
 "XS": ("Glyph-by-glyph echo of the previous word", "The previous word's glyph at the same position, and whether this word so far copies the previous word's start.", ["XS"]),
 "XB": ("Which words follow which", "Counts of word pairs on the training pages (each training page's counts exclude itself): how often a word starting with the current glyphs followed the previous word.", ["XB"]),
 "LENP": ("Neighbouring words' lengths", "The previous word's length against this word's length so far.", ["LENP"]),
 "LP": ("Position in the line, and paragraph-first lines", "Word number in the line (1, 2, 3, 4+), whether the line opens a paragraph, and word start vs inside the word.", ["LP"]),
 "LEN": ("Distance along the line", "Characters written so far on the line, in steps of five. It governs where words and lines end.", ["LEN"]),
 "LEN2": ("Distance along the line × the previous glyph", "Characters so far, in steps of ten, against the previous glyph.", ["LEN2"]),
 "LW": ("This page's right margin", "How far the line has run compared with the previous line on the same page, and with the longest line so far on the page.", ["LW", "LWM"]),
 "DIA": ("Currier A/B × the previous glyph", "Each glyph pair weighted separately in A text, B text and unlabelled text.", ["DIA"]),
 "DIA2": ("Currier A/B × the previous two glyphs", "As above, with a two-glyph view.", ["DIA2"]),
 "PC": ("Words already used on this page", "Counts of earlier words on this page that match the word so far. The model learns how far to trust them at each position in the word.", ["PC"]),
 "RC": ("Words in the previous three lines", "The same, counted over the previous three lines only.", ["RC"]),
 "LC": ("Words already on this line", "The same, counted over this line only.", ["LC"]),
 "PU": ("This page's glyph and glyph-pair mix so far", "How often each glyph, and each glyph after the current one, has occurred so far on the page.", ["PU1", "PU2"]),
 "PUL": ("This line's glyph mix so far", "The same, over this line only.", ["PUL1", "PUL2"]),
 "PU3": ("This page's and line's glyph-triple mix", "How often each glyph has followed the current two glyphs, so far on the page and on the line.", ["PU3", "PUL3"]),
}
F = [  # family id, title, plain words, units
 ("inside", "Inside a word: glyph order", "Most of the structure. Each glyph strongly constrains the next one: q is followed by o, i-runs end in n or r, e and h never end a word, and y usually does.", ["NG", "IDX"]),
 ("prevword", "Word to word: the previous word shapes the next", "A word's first glyphs depend on how the previous word ended and began. The best-known case is that after a word ending in -y the next word tends to start with q.", ["XW", "XW3", "XP", "XWD", "XG", "XWA", "XS", "XB", "LENP"]),
 ("line", "The line: position, length and the right margin", "Line starts and paragraph starts have their own glyphs (p and f gallows open paragraphs; y-, s-, d- open lines). Lines end where this page's earlier lines ended.", ["LP", "LEN", "LEN2", "LW"]),
 ("dialect", "Currier A and B: two spelling systems", "The same glyph pairs are weighted differently in A and B text. For example, B writes -edy where A has -eo- and -ol.", ["DIA", "DIA2"]),
 ("memory", "Page and line memory: what was written nearby recurs", "Words and glyph patterns already used on the same page or line are more likely again. These are counts, not fixed tables, so the rule is the trust the model gives them, not a list of words.", ["PC", "RC", "LC", "PU", "PUL", "PU3"]),
]
assert sorted(g for u in U.values() for g in u[2]) == sorted(CP6), "every CP6 group must map to exactly one unit"
assert sorted(u for f in F for u in f[3]) == sorted(U), "every unit must sit in exactly one family"
ab = lambda k: (AB.get(k) or {})
fam = []
for fid, title, plain, units in F:
    us = []
    for u in units:
        a = ab(f"unit:{u}"); us.append(dict(id=u, label=U[u][0], how=U[u][1], loss=a.get("loss"), ci95=a.get("ci95"), rules=RU.get(u, [])))
    a = ab(f"family:{fid}"); fam.append(dict(id=fid, title=title, plain=plain, loss=a.get("loss"), ci95=a.get("ci95"), units=us))
nrules = sum(len(u["rules"]) for f in fam for u in f["units"]); nhold = sum(r["holds"] for f in fam for u in f["units"] for r in u["rules"])
S = lambda t, st, d, L: dict(text=t, status=st, date=d, ref=(f"NOTES.md heading at line {L}" if L else "NOTES.md, 2026-12-14 line-onset entries"))
FINDINGS = [
 ("Glyphs and word structure", [
  S("Hard rules. q is followed only by o; two gallows never stand together; n comes only after i or a; a gallows never stands directly before r, l or n.", "descriptive", "2026-11-19", 2228),
  S("Strong habits rather than prohibitions. After a glyph, about 4.4 successors cover 90% of cases (7.9–13 in European languages); the single most likely successor is right 53% of the time (26–35%). Absolute prohibitions are no more common than in languages.", "descriptive", "2026-11-19", 2211),
  S("Low next-glyph uncertainty is real, not an artefact of how EVA splits glyphs: 2.15–2.62 bits depending on the glyph inventory, against at least 3.04 in European texts. B is below A.", "descriptive", "2026-11-17", 110),
  S("Word slots: only 24% of possible prefix × core × suffix combinations occur. A gallows almost never takes -dy or -in directly (kdy 7 vs kedy/keedy 1,203).", "descriptive", "2026-11-21", 2752),
  S("A word's beginning and ending are nearly independent (excess information 0.26 bits vs 0.92–1.43 in natural texts).", "descriptive (the second part of that test was void)", "2026-11-22", 4981),
  S("Endings depend on the preceding one or two glyphs, not on stem paradigms.", "registered criterion met; the negative is post hoc", "2026-12-13", 16449),
  S("i-runs are mostly a two-way choice (ii 4,051, i 2,373, iii 171) and show no counting behaviour.", "registered result mixed/undetermined", "2026-12-05", 13311),
  S("p and f are display glyphs: p is 84.7 per 1,000 glyphs in paragraph-first words, 29.2 in the rest of paragraph-first lines, 2.2 in the body. Whether they are capitals of other glyphs is untested (that test was void).", "descriptive", "2026-12-05", 13225),
 ]),
 ("Word to word", [
  S("The previous word's last glyphs predict the next word's first glyphs: worth about 0.23 bits per word, roughly twice Latin and Middle Dutch (that 2× did not pass one robustness check). It is stronger in B than A, and it is not unique among languages (Tagalog is similar).", "measured; 'distinctive' failed as registered", "2026-11-24", 8241),
  S("qo- vs o- is a junction choice set by the left: qo- is favoured after -y, -d and line starts, and disfavoured after -n, -r, -s and drawings.", "registered: left-conditioned, but not more than other alternations", "2026-12-14", 16716),
  S("A glyph added at the start of a word is chosen to suit the previous word (start-edge adaptation).", "registered: confirmed at the start only; the end-side version is withdrawn", "2026-12-14", 16908),
  S("Words one glyph apart share neighbours beyond matched controls. ch/sh at the start and k/t inside behave like page-level choices; d-insertion and o/y at the start depend on context.", "registered: confirmed", "2026-12-14", 16834),
  S("A word ending in -y prefers a successor ending in -n (edy→iin, eey→ain), about 0.02 bits per pair, adjacent words only.", "post hoc repair after a withdrawn test", "2026-12-13", 16471),
  S("Neighbouring words couple in shape (length, prefix length) but only when adjacent. About 75% of the length coupling is carried by the junction glyphs.", "registered lag-2 check: adjacent only", "2026-12-06", 13684),
  S("Word order transfers poorly between pages: 2.3–3.7× less transferable pair information than any natural text tested.", "registered prediction held", "2026-11-23", 6432),
  S("Adjacent exact repeats (daiin daiin) occur at chance rate (0.88%, observed/expected 0.99), where natural texts avoid them. A doubling-for-plural reading is disfavoured.", "descriptive; doubling registered as disfavoured", "2026-12-09", 14432),
  S("ch/sh and k/t choices persist from the previous word (in A, P(t) is 0.56 after t vs 0.34 after k).", "descriptive", "2026-12-14", 17308),
 ]),
 ("Lines and paragraphs", [
  S("Line starts are marked: y-, t-, d- and (in B) p- are enriched in the first word of a continuation line; ch-/sh-, k- and a- are depleted. Starts are more marked than in any verse text tested; ends less.", "registered (the start-only version)", "2026-11-23", 7328),
  S("Drawing gaps restart the line-start marking (y-, s-, d- after a gap as at a line start). But t-, -m and -g occur only at real margins (t- 0 of 594 after gaps).", "registered: gap-starts are marked like line-starts", "2026-12-13", 16583),
  S("q- is avoided right after a drawing (qo- 3.5% vs 13.2% elsewhere), and part of the deficit reappears as o-.", "descriptive, post hoc", "2026-12-14", 16643),
  S("Line ends: -m (6–32×) and -g (20–33×) are line-final glyphs. The first word of a line is longer and the last word shorter.", "descriptive", "2026-11-23", 6907),
  S("Each page has its own right margin. Where earlier lines on the same page ended predicts where this line ends (+0.123 bits per word); lines from other pages, even of the same section, do not.", "registered: page-specific (in checkpoint 6)", "2026-12-14", 17145),
  S("A line does not open like the line above. A continuation line's first glyph matches the first glyph of the line directly above only about half as often as chance on the same page (ratio 0.54 on untouched test pages, p = 0.0005; Takahashi 0.51, Glen Claston 0.50, our own OCR 0.79). It holds in every section and in both Currier languages, and only for the first word. A tendency to return to the opening from two lines up is seen on most data but not confirmed on test. Post hoc anatomy (training pages): it is carried mostly by q- and o- (an o- line is followed by another o- line at 0.18 of chance, a q- line by another q- line at 0.26), and o-, d- and s- lines tend to be followed by q- lines (1.6–1.9×).", "registered: confirmed, transcription-robust (new 2026-12-14)", "2026-12-14", 0),
  S("After a drawing splits the lines, the right-hand text keeps its own column: each segment after the drawing avoids opening like the segment directly above it (0.71 of chance, p = 0.0005, ZL and Takahashi alike), and ignores how its own row began on the left. Too rare to help the model (round 26 null).", "exploratory, train pages", "2026-12-16", 17742),
  S("Ring texts close like lines (-m/-g on 9.5% of ring-final words vs 1.9% inside) but do not open like them, and consecutive rings do not avoid each other's opening. 71% of rings start with an o-word, like zodiac labels (68%), against 15% of paragraph lines; ZL chooses the start points, so this is unconfirmed.", "registered (R1-R3); o-start post hoc", "2026-12-16", 17776),
  S("Paragraphs: 88% of first lines start with a gallows (22% of last lines). Last lines are short (5.9 vs 8.9 words).", "descriptive", "2026-11-19", 2200),
  S("Lines have position-specific vocabularies (shedy, chedy, qokeedy early; daiin, ar, dar late). It is a vocabulary shift, not a running re-spelling.", "registered", "2026-11-22", 3892),
 ]),
 ("Pages, sections and dialects", [
  S("Hand 2 writes a different word stock on bathing pages than on its herbal-B pages, in whole words, stems and endings (each about 6x the page-shuffle divergence): qokain 160 vs 3, qol 104 vs 1, sol 37 vs 0 on bathing pages; ar 54 vs 16 and aiin 60 vs 35 on herbal pages. The -ol/-ain family is a bathing-page habit, not a hand-2 habit (herbal-B pages are also earlier, so section and time are confounded).", "descriptive", "2026-12-16", 17800),
  S("Currier A/B is an ending re-weighting across shared stems. B moves from -ol/-or toward -edy/-eedy/-dy. On herbal pages -edy is 0.509 of B endings vs 0.000 in A.", "registered: convention-like", "2026-11-18", 1866),
  S("A/B is a gradient, not two boxes. Leave-one-page-out classification gets 194 of 197 pages; the zodiac leans B.", "descriptive (corrected)", "2026-12-04", 12925),
  S("Each page (and, about half of it, each section/scribe stratum) has its own local glyph mix, carried by d, e and a rates (od, ke, ed). It is not found in six natural texts; a copying generator and a sticky homophonic cipher reproduce it.", "measured in checkpoint 4; 'each page its own climate' overstated", "2026-12-02", 11063),
 ]),
]
D = dict(
 title="Voynich grammar: the rules the named model has learned", updated=str(datetime.date.today()),
 intro=[
  "This page lists every rule family in <b>checkpoint 6</b>, the named model on the Entropy scoreboard, with the strongest individual rules read out of its fitted weights. Casey accepted checkpoint 6 as the result of the remainder attack on 2026-12-14.",
  "Checkpoint 6 predicts the text at 10.46 bits per word on held-out test pages. That beats a single transformer (10.53) and is 0.11 behind an ensemble of four (10.35). So these rules capture nearly everything a black box of that size learns from the 24,371 training words.",
  f"Each concrete rule is stated as a count you can check: how often the glyph follows in that context on the training pages, against the rate expected from a simpler context (the same glyph position and previous glyph; for glyph sequences, the context one glyph shorter). The <b>held-out ratio</b> repeats the count on validation pages the rules were not picked from. {nhold} of {nrules} listed rules hold there.",
  "<b>What this is not.</b> These are regularities of the written glyph stream. They do not by themselves say whether the text is a language, a cipher or meaningless. Natural languages, some ciphers and some generators all produce rules of these kinds. What is unusual is their strength and where they sit (the word edge, the line, the page).",
 ],
 ablation_note="Cost of removing a family or rule set = how much worse checkpoint 6 predicts validation half A (bits per word, page-bootstrap 95% interval) when that part is removed and the model refitted. These are descriptive, not registered tests. Families overlap: the page glyph-mix sets can stand in for glyph-order rules, and the several previous-word sets stand in for each other. So a small cost for one set means 'covered by the others', not 'unimportant'.",
 families=fam,
 findings_intro="Grammar regularities found by dedicated tests, outside the scoreboard model. Status is as recorded in NOTES; withdrawn and corrected claims are left out, except where a correction narrows a claim. Each carries a pointer to its NOTES entry.",
 findings=[dict(level=l, items=i) for l, i in FINDINGS],
 caveats=[
  "Glyphs are EVA characters; ch and sh appear as two characters (c, h). ‹ › marks a glyph.",
  "Rules are picked by their fitted weight and the counts on the training pages, then re-counted on validation pages. Rules that share a context overlap: the same fact can show up in two families (e.g. Currier B's -edy appears under both A/B rule sets).",
  "Ratios compare against a simpler context, not against chance. A ratio of 2× means the glyph is twice as common here as the simpler context predicts.",
  "Source: reports/grammar_rules.json and reports/grammar_ablation.json; scripts grammar_fit.py, grammar_rules.py and build_grammar.py; model data/glm_cp6_model.pt.",
 ])
json.dump(D, open(R / "site/data/grammar.json", "w"), indent=1, ensure_ascii=False)
print("grammar.json:", len(fam), "families,", nrules, "rules,", nhold, "hold;", sum(len(i) for _, i in FINDINGS), "findings")

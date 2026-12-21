"""Census tab data: data/out_census.json (new rows) + reports/census_earlier.json (earlier results, checked against their JSON or
NOTES RESULT blocks) -> site/data/census.json. python -I."""
import json, pathlib, time
R = pathlib.Path(__file__).resolve().parents[1]
C = json.load(open(R / "data/out_census.json")) if (R / "data/out_census.json").exists() else {}
E = json.load(open(R / "reports/census_earlier.json")) if (R / "reports/census_earlier.json").exists() else []
CLS = [("Bible", "Bible prose"), ("Verse", "verse"), ("Timm", "Timm"), ("Davoid", "dice-avoid"),
       ("Dpersev", "dice-persev"), ("Ddrift", "dice-drift"), ("D2tab", "dice-2 tables"), ("Grille", "grille, random table"), ("GrilleS", "grille, small table"), ("GrilleL", "grille, large table"),
       ("DMark", "FITTED: affix Markov dice"), ("DEdge", "FITTED: edge-glyph chain dice"), ("D0", "dice-ideal")]
GEN = ("Timm", "Davoid", "Dpersev", "Ddrift", "D2tab", "Grille", "GrilleS", "GrilleL")   # unfitted (batch-4 rule)
# rows whose structure no census generator can represent (rule from the 2026-11-26 deviations): reported as "no generator could test it"
UNTESTABLE = {"P1": "Timm makes no paragraphs; dice are blind to paragraph starts by construction",
              "P2": "Timm makes no paragraphs; dice are blind to paragraph starts by construction",
              "P3": "Timm makes no paragraphs; dice are blind to paragraph starts by construction"}
NOTE = {"B-hand3": "not blind (B-hand's invalid self-test showed the VMS effect); two-table dice share the sign only (dice page cosines are on a smaller scale)",
        "B-lang3": "not blind (B-lang's invalid self-test showed the VMS effect); two-table dice share the sign only (dice page cosines are on a smaller scale)",

        "W4": "was the census's first flag (restored by the retest rule; held on Takahashi z 10.7); withdrawn in batch 3. Its whole-word number is reproduced by the unfitted random-table grille, but by a different route (core and suffix lengths, prefix ≈ 0, one arbitrary grille setting). Its structure (prefix +0.077, suffix +0.034, core ≈ 0) is reproduced only by the affix-Markov dice, which are fitted to the VMS neighbours",
        "W3": "reproduced by the FITTED edge-glyph chain (0.168-0.177) and exceeded by the degenerate small grille (0.195-0.271; 200 word types); other unfitted generators ≤ 0.05; inside the natural range (Bible ≤ 0.12, verse ≤ 0.17)",
        "W6": "above every unfitted generator's range (natural texts n/a: the prefix split is Voynich-specific); perseverating dice share the sign at a third to a half of the size (+0.024…+0.035), so it is not a candidate under the rule, although they repeat the previous prefix more often than the VMS does (1.13-1.14 vs 1.05): the VMS neighbours agree in prefix length without repeating the prefix; reproduced only by the FITTED affix-pair chain",
        "W7": "the VMS core lengths do not agree between neighbours, while every grille's do (+0.011…+0.16): the grilles reach W4 by this different route",
        "L1": "larger than any generator tried; none has a line-start rule (Timm, which copies a VMS seed line, 0.041-0.047; affix-Markov dice via their fitted line-first marginal 0.041-0.046); none has a line-start rule; inside the verse range",
        "L3": "larger than any generator tried (about 1.5× Timm: copying plus line fitting); none has a line-start rule; verse has the opposite sign"}
COSINE = ("Pg2", "S1", "F1", "F2") + tuple(k for k in C.get("rows", {}) if k.startswith("B-"))
POWER = {"S1": "Dsec", "B-quire3": "Dquire", "D1": "Ddraw", "D2": "Ddraw"}
NOTE.update({"S1": "the plant is a part-frequency table per section, weak on the cosine scale; the estimate is inconclusive, not a negative",
             "B-quire3": "the plant is a part-frequency table per quire, weak on the cosine scale; +0.011 (z 2.0) is inconclusive, not a negative",
             "D1": "an effect of the planted size (−0.09…−0.11) is excluded (VMS CI −0.057…+0.006); a smaller one is not",
             "D2": "an effect of the planted size (−0.16…−0.21) is excluded (VMS CI −0.134…−0.017, leaning negative); a smaller one is not"})   # planted-positive class for a block row
def g(x): return f"{x:+.3g}"
def cls(n): return n.split(":")[0]
def cell(c):
    if not c: return "n/a"
    return f"{c['k']}/{c['n']}{' ✓' if c['shares'] else ''} {g(c['lo'])}…{g(c['hi'])}"
def present_in(rid):
    """Reading rule added 2026-11-26 (for 'absent in the VMS, present in class X'): classes where at least half the texts show
    |z| >= 2 with one common sign, whatever the VMS sign."""
    out = []
    for c, lab in CLS[:-1]:
        if rid in ("W6", "W7", "W8") and c in ("Bible", "Verse"): continue   # n/a: Voynich-specific part split
        zs = [v[rid]["z"] for k, v in C.get("cells", {}).items() if cls(k) == c and rid in v]
        if not zs: continue
        for s in (1, -1):
            if sum(z * s >= 2 for z in zs) >= (len(zs) + 1) // 2: out.append(f"{lab} ({'+' if s > 0 else '−'}, {sum(z * s >= 2 for z in zs)}/{len(zs)})")
    return out
rows = []
for rid, d in C.get("rows", {}).items():
    sup = d.get("superseded")
    if d.get("broken"): verdict = "BROKEN null (self-test failed on " + ", ".join(d["broken"][:3]) + ("…" if len(d["broken"]) > 3 else "") + ")"; vms = "hidden"
    elif "VMS" not in d: continue
    else:
        v = d["VMS"]; vms = f"{g(v['E'])} ± {v['se']:.2g} (z {v['z']:.1f})"
        tak = C.get("cells", {}).get("Takahashi", {}).get(rid)
        shared = [lab for c, lab in CLS[:-1] if d["cmp"].get(c) and d["cmp"][c]["shares"]]
        if not d["shows"]:
            p = present_in(rid); verdict = "not shown" + (f"; present in {', '.join(p)}" if p else "")
            if rid in POWER:
                zs = [x[rid]["z"] for k, x in C.get("cells", {}).items() if cls(k) == POWER[rid] and rid in x]
                verdict += f" · power: planted {POWER[rid]} detected in {sum(abs(z) >= 3 for z in zs)}/{len(zs)} (at |z| ≥ 3)" if zs else " · power untested"
        elif d.get("candidate") and (rid in UNTESTABLE or not d["cmp"].get("Timm")):
            hold = tak and rid not in ("P1", "P2", "P3") and abs(tak["z"]) >= 3 and (tak["E"] > 0) == (v["E"] > 0)
            verdict = "shown" + (" (holds on Takahashi)" if hold else "") + "; " + (f"{', '.join(shared)} share it" if shared else "no class shares it") + "; no generator could test it (" + UNTESTABLE.get(rid, "Timm n/a") + ")"
        elif d.get("candidate"):
            ok = tak and abs(tak["z"]) >= 3 and (tak["E"] > 0) == (v["E"] > 0)
            verdict = "FLAG (holds on Takahashi)" if ok else ("candidate; fails on Takahashi" if tak else "candidate (Takahashi pending)")
        else: verdict = "shown; shared by " + (", ".join(shared) or "no class (but inside a generator range)")
        gen = [d["cmp"][c] for c in GEN if d["cmp"].get(c) and d["cmp"][c]["shares"]]
        if gen and rid not in COSINE:
            m = max(max(abs(x["lo"]), abs(x["hi"])) for x in gen)
            if m > 0: vms += f" · {abs(v['E']) / m:.1f}× the largest effect among generators that share it"
        if tak and rid in ("P1", "P2", "P3"): vms += " · Takahashi check void (it marks 278 paragraph starts vs ZL's 750)"
        elif tak: vms += f" · Takahashi {g(tak['E'])} (z {tak['z']:.1f})"
    if rid in NOTE: verdict += " · " + NOTE[rid]
    if sup: verdict = "SUPERSEDED by " + sup + " · was: " + verdict
    rows.append(dict(id=rid, pattern=d["desc"], level=d["level"], vms=vms, null=d["null"], verdict=verdict, src="census",
                     cmp={c: cell(d.get("cmp", {}).get(c)) for c, _ in CLS}))
for e in E:
    if not str(e.get("status", "")).startswith("verified"): continue
    src = e["source"]; notes_only = "no json" in src.lower() or "notes-only" in src.lower() or "json" not in src.lower()
    rows.append(dict(id=e["id"], pattern=e["pattern"], level=e["level"], vms=e["vms"], null=e["null"],
                     src="earlier: " + src + (" · checked against NOTES only (no output file)" if notes_only else "") + (f" · caveat: {e['caveat']}" if e.get("caveat") else ""),
                     verdict=("shown" if e.get("shows") else "not shown" if e.get("shows") is False else "descriptive") + (" (corrected value)" if e["status"] == "verified-corrected" else ""),
                     earlier=dict(naturals=e.get("naturals", ""), timm=e.get("timm", ""), dice=e.get("dice", ""))))
ORDER = ["glyph", "position in word", "word", "word-to-word", "line start", "line end", "line length", "line", "line (cross-line)", "paragraph", "page",
         "section", "hand", "Currier language", "quire", "folio side", "labels vs prose", "drawing layout"]
rows.sort(key=lambda r: (ORDER.index(r["level"]) if r["level"] in ORDER else 99, r["src"] != "census", r["id"]))
out = dict(updated=time.strftime("%F"), classes=[lab for _, lab in CLS], class_keys=[c for c, _ in CLS], rows=rows,
           log=C.get("log", [])[-5:], n_new=sum(r["src"] == "census" for r in rows), n_earlier=sum(r["src"] != "census" for r in rows),
           intro=["Every pattern the text shows at every level, each against a null that keeps the obvious structure, and whether natural languages, the Timm generator and dice-style generators show it too. Procedure registered once (reports/census_registration.md, with a dated list of deviations); rows are added under its rules and never edited after the Voynich value is seen. A changed row gets a new id and the old one is marked SUPERSEDED.",
                  "Effect = statistic minus the null mean, ± a page-bootstrap standard error. 'Shown' needs |z| ≥ 3. A comparison class 'shares' a pattern when at least half its texts show the same sign at |z| ≥ 2 (sign and significance, not size); each cell gives texts sharing / texts, then the range of their effects.",
                  "'Candidate' = shown in the Voynich text, shared by no unfitted generator (Timm, imperfect dice, grilles), and outside all their ranges. A candidate becomes a FLAG only if it also holds on the independent Takahashi transcription. Rows were chosen knowing the manuscript, so flags describe; they do not confirm anything. Paragraph rows pass the candidate rule only because no census generator makes paragraphs; they are reported as untestable, not as flags.",
                  "Ideal dice (independent draws from the Voynich word-part frequencies, in the Voynich layout) is a second null: above word level it has no structure by construction. Bible prose was line-wrapped by us, so it is n/a for rows that depend on where lines break; the verse texts supply real line breaks there.",
                  "Rows marked 'earlier' are results from before the census, checked against their output files or, where none exists, against their RESULT block in NOTES (marked). Their comparison columns say what that earlier test ran; dice were not run for almost all of them.",
                  "Comparison classes: Bible prose (10), verse with real line breaks (9), Timm port (5); unfitted dice (5 each) that avoid repeats, perseverate, drift, or use two tables (one per Currier language); Rugg-style grilles over a random table at three settings (5 each); FITTED generators, whose transition statistics are estimated from the Voynich neighbours (affix-pair Markov dice; edge-glyph chain dice) and which only locate an effect, never count for or against a flag; ideal dice (a second null). Planted positives for power checks only: one table per section, per quire, and shorter words in drawing-interrupted lines."])
json.dump(out, open(R / "site/data/census.json", "w"), indent=1); print(len(rows), "rows", out["n_new"], "new", out["n_earlier"], "earlier")

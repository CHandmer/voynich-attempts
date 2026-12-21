"""Sheets tab (Casey 2026-12-16: order the quires as if they were gathered later): evidence that scribes worked sheet by sheet, and the
replicated sheet order within each scribe (reports/sheet_order.json). -> site/data/sheets.json"""
import re, json, pathlib
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]
hdr = []
for line in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"<(f\w+)>\s+<!(.*)>", line)
    if m: hdr.append((m.group(1), dict(kv.split("=") for kv in m.group(2).replace("$", "").split() if "=" in kv)))
img = {f: p["i"] for p in json.load(open(R / "site/data/pages.json")) for f in p.get("folios", [])}
pages = defaultdict(list)
for f, d in hdr:
    i = img.get(f)
    if i is not None and (not pages[d["Q"] + d["B"]] or pages[d["Q"] + d["B"]][-1]["i"] != i): pages[d["Q"] + d["B"]].append(dict(f=f, i=i))
S = json.load(open(R / "reports/sheet_order.json")); O = json.load(open(R / "reports/sheet_order.json"))
hands = []
for key, title, flip, note in (
    ("hand1_herbal", "Hand 1, herbal (Currier A), 23 sheets", True, "The order follows one spelling habit almost exactly: the share of words containing eo (Spearman 0.91). Shown from the eo-poor end; the eo-rich end holds sheets from quires O and Q, which also look more like Currier B. Which end came first is not known."),
    ("hand2", "Hand 2 (Currier B), 11 sheets", False, "Mostly a section split: the bathing sheets (quire M) at one end, the herbal-B sheets at the other, the Rosettes foldout sheet between. It follows the -edy share."),
    ("hand3", "Hand 3 (stars section), 8 sheets", False, "Follows the -edy share. Small; the word-level version of the replication check fails for this hand.")):
    o = S[key]["order"]; o = o[::-1] if flip else o; n = len(o)
    hands.append(dict(title=title, note=note, gates=dict(recog=f"{S[key]['bigram']['gate1']['top1']} of {S[key]['n']}", tau=round(S[key]['bigram']['gate2']['tau'], 2), null95=round(S[key]['bigram']['gate2']['null95'], 2)),
                      sheets=[dict(id=x["sheet"], quire=x["sheet"][0], bif=x["sheet"][1:], pos=k + 1, ci=sorted([n + 1 - c for c in x["ci"]]) if flip else x["ci"], words=x["words"], pages=pages[x["sheet"]]) for k, x in enumerate(o)]))
mixed = []
for q in "DEFGQ":
    seq = []
    for f, d in hdr:
        if d["Q"] != q: continue
        lf = re.sub(r"[rv]\d*$", "", f)
        if not seq or seq[-1]["leaf"] != lf: seq.append(dict(leaf=lf, bif=d["B"], hand=d["H"], lang=d.get("L", "")))
    mixed.append(dict(quire=q, leaves=seq))
D = dict(title="Sheets: were the quires gathered later?",
 intro=["A sheet (bifolio) is one piece of vellum folded in half: two leaves, four pages. A quire is a nest of sheets. If the scribes wrote on loose sheets and the quires were gathered afterwards, the order to recover is the order of the sheets within each scribe's work, not the order of the quires.",
        "Everything here uses the Zandbergen-Landini transcription (ZL) and its page headers (quire, sheet, Lisa Fagin Davis's hand, Currier language). Each test was written down before it was run (NOTES.md, 2026-12-16). The loose-sheet idea itself was published this year by Layfield and Davis (see 'Published reorderings' below)."],
 evidence=["49 of the 52 sheets carry a single hand and a single Currier language. The three exceptions are special pages (the f57v ring page, the Rosettes, and one unassigned page).",
           "Seven quires mix hands, always by whole sheets. In quires D and G the second scribe's sheet is the second from the outside, and in F the sheets alternate between three scribes, so in binding order the hand changes four to six times inside one quire, each time exactly at a sheet edge (table below). That is natural if loose sheets were handed out and gathered later, and awkward if quires were written in their bound order.",
           "Weaker: the two pages that lie side by side on the open, unfolded sheet share glyph-pair habits more than the sheet's other pairs (p = 0.007, and 0.011 on our own OCR reading), but the registered whole-word version of that test did not pass (p = 0.16). A hint that sheets were written flat.",
           "Each sheet's text is recognisable: half its lines pick out the other half among all the same scribe's sheets 20 times in 23 for hand 1 (chance 1 in 23)."],
 method="Within each scribe, every sheet's glyph-pair profile is compared with every other's and the sheets are laid along the single line that best fits their similarities (spectral seriation). The check that an earlier reordering failed: the order computed from each sheet's odd lines must match the order computed from its even lines far better than chance. It does for all three scribes (Kendall tau below, against the 95th percentile of shuffled runs). The numbers under each sheet are its position and a 90% range from resampling its lines: the ends of each order are firm, the middle is soft.",
 published=dict(intro="Checked only after our orders were fixed and committed. Layfield and Davis, 'Singulion Structure and the Voynich Manuscript', Digital Medievalist 19 (2026), doi:10.4000/16k0a, argue the same thing from a different method (latent semantic analysis of whole pages, with two Latin manuscripts as controls): the book was meant as a stack of loose sheets. In the Voynich the two halves of a sheet are the most alike pages, the reverse of the controls. Davis (2020) had already found each sheet written by one scribe except 57|66 and 85|86, and they make the scribes-mixing-within-quires argument too, so our first two evidence points repeat theirs. They also note painting that crosses the gutter between a sheet's own pages (33v|40r, 58v|65r, 76v|83r, 78v|81r): decorated before nesting.",
   rows=[["Bathing quire (13): ours vs their preferred order", "ours M3 M2 M5 M1 M4; theirs M2 M3 M5 M1 M4 (76|83, 77|82, 79|80, 75|84, 78|81)", "agree except the first two (Kendall tau 0.80; p 0.08 with only 5 sheets)"],
         ["Bathing quire (13): ours vs their top-scoring order", "theirs M3 M4 M1 M2 M5", "no agreement (tau 0.00)"],
         ["Stars quire (20)", "ours T4 T5 T1 T2 T3 T6; theirs T3 T2 T4 T5 T6 T1", "no agreement (tau 0.07)"],
         ["Herbal sheets", "not ordered by them", "our hand-1 order is new"]],
   note="Their orders maximise how alike the pages are where one sheet meets the next; ours lays all of a scribe's sheets along one gradient of spelling habit. They answer different questions, so partial disagreement is not a contradiction, but neither order is confirmed by the other."),
 offsets=["Paint sometimes transferred to the facing page, leaving a faint mirror-image ghost (for example, f25v's leaves show on f26r). A ghost on a page that does not face its source today would show the two were once adjacent. Stolfi's survey found offsets only on today's facing pages, some shifted by about 8 mm, and Layfield and Davis also read the offsets as made in the present arrangement.",
          "Our automatic pilot (herbal quires A-G, 110 pages) first had to show it could find the offsets between pages that face today. It could not: its scores for facing pages were no higher than for any other pair (AUC 0.51). So it says nothing about past adjacency, and we stopped there as registered. The ghosts are clear by eye; the coarse matching method was the problem. A finer second version would need its own registration."],
 patterns=["You can now page through the manuscript in this order: in the Viewer, switch 'Binding order' to 'Proposed sheet order' (or open ?tab=ms&order=sheets). Pages are grouped by scribe; within hands 1, 2 and 3 the sheets follow the orders above, and everything else stays in binding order.",
           "Does anything other than the text change along hand 1's order? We registered five non-text checks before looking: position in today's binding, the share of plants drawn in a stylised rather than naturalistic way, and the amounts of blue, red and green paint. None tracks the order (all corrected p >= 0.59). Today's binding is only weakly related (Spearman 0.34, p 0.12), so the order cuts across the quires.",
           "Descriptively, the text grows along the order: about 60-85 words per page at the eo-poor end and 85-110 at the eo-rich end (Spearman 0.55), with more paragraphs. By eye, the eo-poor end has big single plants under short text, and the eo-rich end (sheets G3, Q1, O1) has denser text and many of the large figurative or animal-like roots. The book's first page, f1r, sits at position 16 of 23, not at either end.",
           "So the order is a real, repeatable gradient in the writing, but nothing physical confirms that it is the order of work. The painting may have been done in a separate pass, or the gradient may reflect something other than time."],
 caveats=["An order along a gradient is not a direction: which end came first is unknown.",
          "A gradient in spelling habit is a writing order only if the habit drifted steadily over time. Topic could also produce it; nothing here separates the two.",
          "Scribes may have worked in parallel, so there is one order per scribe, not one for the whole book. Small groups (hands 4 and 5, pharma sheets) are not ordered."],
 hands=hands, mixed=mixed)
# Viewer order (Casey 2026-12-17): every page, grouped by scribe; within the three ordered scribes, sheets in the proposed order
# (shown direction as on this tab); everything else in binding order. The order of the groups relative to each other is NOT known.
H = dict(hdr); PG = json.load(open(R / "site/data/pages.json"))
sheet_of = {}
for p in PG:
    f = [x for x in p["folios"] if x in H]
    if f: sheet_of[p["i"]] = (H[f[0]]["Q"] + H[f[0]].get("B", "?"), H[f[0]].get("H", "?"), p["section"])
seq, done = [], set()
def put(i, part, sheet, pos=None):
    if i not in done: seq.append(dict(i=i, part=part, sheet=sheet, pos=pos)); done.add(i)
for p in PG[:2]: put(p["i"], "front", None)
GROUPS = [("Hand 1, herbal (proposed order)", hands[0]), ("Hand 2 (proposed order)", hands[1]), ("Hand 3 (proposed order)", hands[2])]
def rest(test, part):
    for p in PG:
        if p["i"] in sheet_of and test(*sheet_of[p["i"]]): put(p["i"], part, sheet_of[p["i"]][0])
for gi, (part, h) in enumerate(GROUPS):
    for s in h["sheets"]:
        for pg in sorted(s["pages"], key=lambda q: q["i"]): put(pg["i"], part, s["id"], s["pos"])
    if gi == 0:
        rest(lambda sh, hd, sec: hd == "1" and sec == "herbal", "Hand 1, herbal (not ordered)")
        rest(lambda sh, hd, sec: hd == "1", "Hand 1, pharmaceutical (binding order)")
rest(lambda sh, hd, sec: hd == "4", "Hand 4 (binding order)")
rest(lambda sh, hd, sec: True, "Other hands (binding order)")
for p in PG: put(p["i"], "back", None)
assert len(seq) == len(PG)
D["viewer"] = dict(note="Pages grouped by scribe. Within hands 1 (herbal), 2 and 3, sheets follow the proposed order from the Sheets tab; which end came first is unknown, and so is the order of the groups. Everything else is in binding order.", pages=seq)
json.dump(D, open(R / "site/data/sheets.json", "w"), indent=1)
print("ok", [len(h["sheets"]) for h in hands])

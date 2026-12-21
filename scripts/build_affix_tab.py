"""Affixes tab (Casey, 2026-11-30: "a tab with a list of every prefix and every suffix, along with their frequency in Currier A
and B"). Descriptive only. Two views:
  1. The project's slot model (scripts/word_structure.py, registered T3 inventory): longest-match prefix from 9, suffix from 21,
     at most one of each, the rest is the core. Every token gets exactly one prefix slot and one suffix slot (or none).
  2. Data-driven, model-free: every word-initial and word-final sequence of 1-3 glyph units (EVA with ch, sh, cth, ckh, cph,
     cfh as single units) that leaves at least one unit, with token counts in A and B and the number of distinct remainders
     it attaches to. No affix list is assumed, so nothing is hidden by the choice of inventory.
Source: ZL transliteration (data/raw/ZL3b-n.txt), every locus with a Currier language tag (L=A or L=B); words containing
uncertain readings (? or *) are dropped. Writes site/data/affixes.json. python -I."""
import sys, json, pathlib, math, collections
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.ivtff import parse
from zodiac_variants import units

PRE = ["qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
SUF = ["aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
def dec(w):
    p = next((x for x in PRE if w.startswith(x) and len(w) > len(x)), "")
    rest = w[len(p):]; s = next((x for x in SUF if rest.endswith(x) and len(rest) > len(x)), "")
    return p, rest[:len(rest) - len(s)], s

W = {"A": [], "B": []}; LT = collections.Counter()
for l in parse(R / "data/raw/ZL3b-n.txt"):
    g = l.props.get("L")
    if g not in W: continue
    for w in l.words:
        if not w or "?" in w or "*" in w or not w.isalpha(): continue
        W[g].append(w); LT[(g, l.ltype[:1])] += 1
N = {g: len(v) for g, v in W.items()}

def rate(c, g): return 1000 * c / N[g]
def ratio(a, b):   # B rate over A rate, smoothed by half a token
    return ((b + 0.5) / N["B"]) / ((a + 0.5) / N["A"])

def slot_table(kind):
    tok = {g: collections.Counter() for g in W}; typ = {g: collections.defaultdict(set) for g in W}; ex = collections.defaultdict(collections.Counter)
    for g, ws in W.items():
        for w in ws:
            p, c, s = dec(w); k = p if kind == "prefix" else s
            k = k or "(none)"; tok[g][k] += 1; typ[g][k].add(w); ex[k][w] += 1
    order = (PRE if kind == "prefix" else SUF) + ["(none)"]
    return [dict(affix=k, a=tok["A"][k], b=tok["B"][k], a_pm=round(rate(tok["A"][k], "A"), 2), b_pm=round(rate(tok["B"][k], "B"), 2),
                 ratio=round(ratio(tok["A"][k], tok["B"][k]), 3), a_types=len(typ["A"][k]), b_types=len(typ["B"][k]),
                 examples=[w for w, _ in ex[k].most_common(4)]) for k in order]

def edge_table(kind, maxn=3, mintok=10):
    tok = {g: collections.Counter() for g in W}; rem = collections.defaultdict(set); ex = collections.defaultdict(collections.Counter)
    for g, ws in W.items():
        for w in ws:
            u = units(w)
            for n in range(1, min(maxn, len(u) - 1) + 1):
                k = "".join(u[:n]) if kind == "prefix" else "".join(u[-n:])
                r = "".join(u[n:]) if kind == "prefix" else "".join(u[:-n])
                tok[g][k] += 1; rem[k].add(r); ex[k][w] += 1
    keys = [k for k in set(tok["A"]) | set(tok["B"]) if tok["A"][k] + tok["B"][k] >= mintok]
    rows = [dict(affix=k, n=len(units(k)), a=tok["A"][k], b=tok["B"][k], a_pm=round(rate(tok["A"][k], "A"), 2), b_pm=round(rate(tok["B"][k], "B"), 2),
                 ratio=round(ratio(tok["A"][k], tok["B"][k]), 3), stems=len(rem[k]), examples=[w for w, _ in ex[k].most_common(3)]) for k in keys]
    return sorted(rows, key=lambda r: -(r["a"] + r["b"]))

OUT = dict(
    updated="2026-11-30",
    intro=["Every word beginning and ending, counted separately in Currier A and Currier B. Descriptive only: no test is made here.",
           f"Source: the ZL transliteration, every locus tagged A or B (paragraphs, labels, circular and radial text), dropping words with uncertain readings. "
           f"Currier A: {N['A']:,} words; Currier B: {N['B']:,} words. Rates are per 1,000 words of that dialect, so A and B are comparable despite B being about twice as large.",
           "A and B also differ in subject. By ZL illustration tag, A is 70% herbal and 23% pharmaceutical; B is 45% the recipe ('stars') section, 27% balneological, 14% herbal and 9% text-only pages. Most astronomical and zodiac text has no A/B tag and is not counted here. So an A/B difference mixes dialect (scribal convention, tied to hands) with subject matter. "
           "The B:A ratio is B's rate over A's (smoothed by half a token); above 1 means more frequent in B.",
           "There is no agreed list of Voynich prefixes and suffixes, so two views are given. The first is the project's own slot model, used in the word-structure tests. "
           "The second assumes nothing: every beginning and ending of one to three glyph units that occurs at least 10 times."],
    slot_note="Slot model (scripts/word_structure.py): each word is split by longest match into at most one prefix from 9, then at most one suffix from 21; the remainder is the core, and must be non-empty. "
              "'(none)' counts words with no listed prefix or suffix. Every word is counted once in each table, so the counts in each table sum to the dialect's word count. "
              "The lists were chosen by inspection (NOTES, 2026-11-21), not learned; the MDL inventory found mostly 1-2 chunks per word, so treat the three-slot split as a convenient description.",
    edge_note="Model-free: for every word, each initial (prefix table) or final (suffix table) run of 1, 2 or 3 glyph units that leaves at least one unit. A word therefore counts in up to three rows of each table "
              "(for example qokeedy counts under q, qo and qok as beginnings). 'Stems' is the number of different remainders the sequence attaches to: a high count means it combines freely, like an affix; a low count means it belongs to a few words. "
              "Glyph units are EVA letters with ch, sh, cth, ckh, cph and cfh as single units.",
    n=N, slot=dict(prefix=slot_table("prefix"), suffix=slot_table("suffix")), edge=dict(prefix=edge_table("prefix"), suffix=edge_table("suffix")))
json.dump(OUT, open(R / "site/data/affixes.json", "w"), ensure_ascii=False)
print(N, {k: len(v) for k, v in OUT["edge"].items()}, sum(r["a"] for r in OUT["slot"]["prefix"]), sum(r["b"] for r in OUT["slot"]["suffix"]))
for r in OUT["slot"]["suffix"][:8]: print(r["affix"], r["a_pm"], r["b_pm"], r["ratio"])

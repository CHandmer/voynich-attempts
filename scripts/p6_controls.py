"""P6 controls (advisor, NOTES 2026-11-23): M3 baselines by length, M3 split by spacing certainty, natural-language short words, reverse M2. -> data/out_p6_controls.json"""
import sys, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts")]
from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
from p6_fragments import loci, bounds, tok_bounds, WORDS
def m3_table(lines, rng):
    cnt = collections.Counter(w for l in lines for w in l); att = {w for w, c in cnt.items() if c >= 2}; inter = [w for l in lines for w in l[1:-1]]
    res = collections.defaultdict(list)
    for l in lines:
        for i, w in enumerate(l):
            real = (i + 1 < len(l) and w + l[i + 1] in att) or (i > 0 and l[i - 1] + w in att)
            nul = np.mean([(w + rng.choice(inter)) in att or (rng.choice(inter) + w) in att for _ in range(10)])
            res[w].append((real, nul))
    return res
def ratio(xs): r = np.mean([a for a, _ in xs]); n = np.mean([b for _, b in xs]); return float(r), float(n), float(r / n) if n else float("inf")
out = {}; rng = random.Random(0)
ZS, ZM, IT = loci("ZL3b-n.txt", True), loci("ZL3b-n.txt", False), loci("IT2a-n.txt", True)
lines = [ws for _, ws in ZS.values()]; T = m3_table(lines, rng)
bylen = collections.defaultdict(list)
for w, xs in T.items(): bylen[min(len(w), 6)] += xs
out["vms_by_length"] = {L: ratio(xs) for L, xs in sorted(bylen.items())}; print("VMS M3 by length (real, null, ratio):", {k: tuple(round(x, 2) for x in v) for k, v in out["vms_by_length"].items()})
# split by spacing certainty
cert = collections.defaultdict(lambda: ([], []))
for k, (lang, ws) in ZS.items():
    if k not in ZM or "".join(ZM[k][1]) != "".join(ws): continue
    mb = bounds(ZM[k][1]); tb = tok_bounds(ws); tot = len("".join(ws)); cnt = collections.Counter(w for l in lines for w in l)
    for i, w in enumerate(ws):
        if w not in WORDS: continue
        unc = any(x not in mb for x in tb[i] if 0 < x < tot)
        att = None
    # computed below using T lookups by position is complex; recompute directly
att = {w for w, c in collections.Counter(w for l in lines for w in l).items() if c >= 2}; inter = [w for l in lines for w in l[1:-1]]
for k, (lang, ws) in ZS.items():
    if k not in ZM or "".join(ZM[k][1]) != "".join(ws): continue
    mb = bounds(ZM[k][1]); tb = tok_bounds(ws); tot = len("".join(ws))
    for i, w in enumerate(ws):
        if w not in WORDS: continue
        unc = any(x not in mb for x in tb[i] if 0 < x < tot)
        real = (i + 1 < len(ws) and w + ws[i + 1] in att) or (i > 0 and ws[i - 1] + w in att)
        nul = np.mean([(w + rng.choice(inter)) in att or (rng.choice(inter) + w) in att for _ in range(10)])
        cert[w][1 if unc else 0].append((real, nul))
out["split_by_certainty"] = {w: {"certain": ratio(c) + (len(c),) if c else None, "uncertain": ratio(u) + (len(u),) if u else None} for w, (c, u) in cert.items()}
for w, d in out["split_by_certainty"].items(): print(f"  {w:3s} certain {tuple(round(x,2) for x in d['certain']) if d['certain'] else None} | uncertain {tuple(round(x,2) for x in d['uncertain']) if d['uncertain'] else None}")
# natural-language controls
C = load_comparison_corpora(min_tokens=20000); import genre_wordorder as GW
out["natural"] = {}
for nm in ("bible:Latin", "bible:Italian", "bible:English", "med:lat_med_herbal"):
    if nm not in C: continue
    ls = [l for p in GW.wrap([C[nm][1][:35000]], 0).values() for l in p]; Tn = m3_table(ls, rng)
    short = sorted(((w, xs) for w, xs in Tn.items() if len(w) <= 2 and len(xs) >= 50), key=lambda t: -len(t[1]))[:8]
    out["natural"][nm] = {w: ratio(xs) + (len(xs),) for w, xs in short}
    bl = collections.defaultdict(list)
    for w, xs in Tn.items(): bl[min(len(w), 6)] += xs
    out["natural"][nm]["_by_length"] = {L: ratio(xs) for L, xs in sorted(bl.items())}
    print(nm, {w: round(v[2], 2) for w, v in out["natural"][nm].items() if w != "_by_length"}, "| by length", {L: round(v[2], 2) for L, v in out["natural"][nm]["_by_length"].items()})
# reverse M2: IT2a one-glyph tokens that ZL does not have as a boundary
rev = collections.Counter(); tot1 = collections.Counter()
for k, (lang, ws) in IT.items():
    if k not in ZS or "".join(ZS[k][1]) != "".join(ws): continue
    zb = bounds(ZS[k][1]); tb = tok_bounds(ws); tt = len("".join(ws))
    for i, w in enumerate(ws):
        if len(w) == 1: tot1[w] += 1; rev[w] += any(x not in zb for x in tb[i] if 0 < x < tt)
out["reverse_M2"] = {w: (rev[w], tot1[w], rev[w] / tot1[w]) for w in tot1 if tot1[w] >= 20}; print("reverse M2 (IT2a one-glyph tokens ZL merges):", {w: f"{a}/{b}={c:.2f}" for w, (a, b, c) in out["reverse_M2"].items()})
json.dump(out, open(R / "data/out_p6_controls.json", "w"), indent=1, default=float)

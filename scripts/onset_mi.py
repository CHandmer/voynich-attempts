"""Post hoc check (NOTES 2026-11-24): held-out bits for the next word's first char (and first two chars) given features of the previous word in the line.
Train pairs from train+val pages, score test pairs; Witten-Bell backoff. -> data/out_onset_mi.json"""
import sys, json, pathlib, collections, math
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL
from vms.streams import _sp
def pairs(pages):
    out = []
    for p, s, ls in pages:
        for ws, ps, _ in ls:
            for i in range(1, len(ws)): out.append((ws[i - 1], ws[i], s))
    return out
FEATS = {"none": lambda a, s: (), "last1": lambda a, s: (a[-1:],), "last2": lambda a, s: (a[-2:],), "last3": lambda a, s: (a[-3:],),
         "whole prev word": lambda a, s: (a,), "last3+section": lambda a, s: (a[-3:], s)}
def score(tr, te, feat, tgt):
    chain = {"none": ["none"], "last1": ["none", "last1"], "last2": ["none", "last1", "last2"], "last3": ["none", "last1", "last2", "last3"],
             "whole prev word": ["none", "last1", "last2", "last3", "whole prev word"], "last3+section": ["none", "last1", "last2", "last3", "last3+section"]}[feat]
    C = collections.defaultdict(collections.Counter); V = set()
    for a, b, s in tr:
        y = tgt(b); V.add(y)
        for f in chain: C[(f,) + FEATS[f](a, s)][y] += 1
    tot = 0.0
    for a, b, s in te:
        y = tgt(b); pr = 1.0 / (len(V) + 1)
        for f in chain:
            t = C.get((f,) + FEATS[f](a, s))
            if not t: break
            N = sum(t.values()); T = len(t); pr = (t[y] + T * pr) / (N + T)
        tot -= math.log2(pr)
    return tot / len(te)
if __name__ == "__main__":
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pg = IL.vms_pages()
    tr = pairs([x for x in pg if _sp(x[0], split0) != "test"]); te = pairs([x for x in pg if _sp(x[0], split0) == "test"])
    out = {"n_test_pairs": len(te)}
    for tn, tgt in (("first char", lambda b: b[:1]), ("first two chars", lambda b: b[:2]), ("first glyph unit", lambda b: IL.units(b)[0])):
        out[tn] = {f: score(tr, te, f, tgt) for f in FEATS}
        print(tn, {f: round(v, 3) for f, v in out[tn].items()}, "MI(last3)", round(out[tn]["none"] - out[tn]["last3"], 3), flush=True)
    json.dump(out, open(D / "out_onset_mi.json", "w"), indent=1)

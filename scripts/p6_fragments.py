"""Pre-registered (NOTES 2026-11-23): P6 short words as spacing fragments vs words. -> data/out_p6_fragments.json"""
import sys, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, "-gemini/collab/gemini")
from ivtff_parser import RAW_DIR, parse_ivtff
WORDS = ["s", "r", "or", "o", "y", "d", "l", "ol", "ar", "al", "dy"]
def loci(name, split):
    return {(f.folio_id, l.line_id): (f.language, l.words) for f in parse_ivtff(RAW_DIR / name, split_uncertain_space=split) for l in f.loci if l.locus_type == "P" and l.words}
def bounds(ws):
    b, o = set(), 0
    for w in ws[:-1]: o += len(w); b.add(o)
    return b
def tok_bounds(ws):   # per token (start, end)
    out, o = [], 0
    for w in ws: out.append((o, o + len(w))); o += len(w)
    return out
if __name__ == "__main__":
    ZS, ZM, IT = loci("ZL3b-n.txt", True), loci("ZL3b-n.txt", False), loci("IT2a-n.txt", True)
    cnt = collections.Counter(w for _, ws in ZS.values() for w in ws); attested = {w for w, c in cnt.items() if c >= 2}
    inter = [w for _, ws in ZS.values() for w in ws[1:-1]]
    rows = collections.defaultdict(lambda: collections.defaultdict(list))   # group -> word -> list of (m1, m2 or None, m3)
    rng = random.Random(0)
    for k, (lang, ws) in ZS.items():
        if k not in ZM: continue
        mb = bounds(ZM[k][1]) if "".join(ZM[k][1]) == "".join(ws) else None
        itw = IT.get(k, (None, None))[1]; ib = bounds(itw) if itw and "".join(itw) == "".join(ws) else None
        tb = tok_bounds(ws); total = len("".join(ws))
        for i, w in enumerate(ws):
            s, e = tb[i]; inner = [x for x in (s, e) if 0 < x < total]
            m1 = None if mb is None else any(x not in mb for x in inner)
            m2 = None if ib is None else any(x not in ib for x in inner)
            m3 = (i + 1 < len(ws) and w + ws[i + 1] in attested) or (i > 0 and ws[i - 1] + w in attested)
            m3n = float(np.mean([(w + rng.choice(inter)) in attested or (rng.choice(inter) + w) in attested for _ in range(20)]))
            for g in ("all", lang):
                rows[g]["__all__"].append((m1, m2, m3, m3n))
                if w in WORDS: rows[g][w].append((m1, m2, m3, m3n))
    def rate(xs, j): v = [x[j] for x in xs if x[j] is not None]; return float(np.mean(v)) if v else float("nan")
    out = {}
    for g, d in rows.items():
        b1, b2 = rate(d["__all__"], 0), rate(d["__all__"], 1); out[g] = {"baseline": dict(m1=b1, m2=b2, n=len(d["__all__"]))}
        print(f"== {g}: baseline M1 {b1:.3f} M2 {b2:.3f} (n {len(d['__all__'])})")
        for w in WORDS:
            xs = d.get(w, [])
            if len(xs) < 20: continue
            r1, r2 = rate(xs, 0) / b1, rate(xs, 1) / b2; m3, m3n = rate(xs, 2), rate(xs, 3); r3 = m3 / m3n if m3n else float("inf")
            v = "fragment-like" if r1 >= 3 and r2 >= 3 and r3 >= 2 else ("word-like" if max(r1, r2, r3) <= 1.5 else "mixed")
            out[g][w] = dict(n=len(xs), M1=rate(xs, 0), M1x=r1, M2=rate(xs, 1), M2x=r2, M3=m3, M3null=m3n, M3x=r3, verdict=v)
            print(f"  {w:3s} n {len(xs):5d} | M1 {rate(xs,0):.3f} ({r1:4.1f}x) | M2 {rate(xs,1):.3f} ({r2:4.1f}x) | M3 {m3:.2f} vs {m3n:.2f} ({r3:4.1f}x) -> {v}")
    json.dump(out, open(R / "data/out_p6_fragments.json", "w"), indent=1)

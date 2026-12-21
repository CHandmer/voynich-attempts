"""DESCRIPTIVE companion to q_link (2026-12-14): per left context, observed share of the marked variant vs expected from the
stratum (X) base rates, for q (qo+X vs o+X) and o (o+X vs X)."""
import sys, json, collections, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from gap_starts import parse
from q_link import ctx, alt
P = parse(); rows = ctx(P, sorted(P)); out = {}
for k in ("q", "o", "chsh"):
    c = collections.Counter(alt(w, k) for _, w, _, _ in rows if alt(w, k)); base = {x: c[(1, x)] / (c[(0, x)] + c[(1, x)]) for _, x in c if c[(0, x)] >= 3 and c[(1, x)] >= 3}
    obs = collections.Counter(); exp = collections.Counter(); n = collections.Counter()
    for _, w, L, _ in rows:
        a = alt(w, k)
        if a and a[1] in base: obs[L] += a[0]; exp[L] += base[a[1]]; n[L] += 1
    out[k] = {L: dict(n=n[L], obs=round(obs[L] / n[L], 3), exp=round(exp[L] / n[L], 3), ratio=round(obs[L] / exp[L], 2)) for L, _ in n.most_common(10)}
    print(k, {L: (v["n"], v["ratio"]) for L, v in out[k].items()})
json.dump(out, open(HERE.parents[1] / "reports/q_link_desc.json", "w"), indent=1)

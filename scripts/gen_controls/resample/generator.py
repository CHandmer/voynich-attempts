"""Reachability control for gen_scorer (not a candidate): fills the SCORE skeleton with real FIT-half lines of the same word count and the
same paragraph-start flag, taken in FIT order within a section where possible. Its parameter count is the full FIT text, so it can never
PASS; it only shows whether real text pushed through the skeleton path lands inside the 14 tolerances."""
import random, collections
def fit(pages):
    by = collections.defaultdict(list)
    for p in pages:
        for l, s in zip(p["lines"], p["pstart"]): by[(p["section"], len(l), bool(s))].append(l); by[(None, len(l), bool(s))].append(l); by[(None, len(l), None)].append(l)
    return dict(by=by, n=sum(len(l) for p in pages for l in p["lines"]))
def n_params(m): return m["n"]
def generate(m, skel, seed):
    rng = random.Random(seed); by = {k: list(v) for k, v in m["by"].items()}; out = []
    for s in skel:
        L = []
        for n, ps in zip(s["words_per_line"], s["pstart"]):
            pool = by.get((s["section"], n, bool(ps))) or by.get((None, n, bool(ps))) or by.get((None, n, None))
            if not pool: L.append(["x"] * n); continue
            L.append(list(pool.pop(rng.randrange(len(pool)))))   # without replacement: each real line used at most once per pool
        out.append(L)
    return out

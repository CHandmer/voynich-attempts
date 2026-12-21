"""Pre-registered (NOTES 2026-11-24): count screen for rest-of-line structure. Held-out bits for a word's onset / ending / length given
earlier words in its line beyond the previous word's last character. VMS, A, B, cross-line page-shuffle null, 40 corpora, generators.
-> data/out_rest_of_line.json. Run with python -I, 2 workers."""
import sys, json, math, random, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL
TG = {"onset": lambda w: w[:1], "end": lambda w: w[-1:], "len": lambda w: min(len(w), 8)}
def mode(xs):
    c = collections.Counter(xs); m = max(c.values()); return next(x for x in reversed(xs) if c[x] == m)
X = {"X1 first char of line's first word": lambda ws, i, t: ws[0][:1],
     "X2 last char of word i-2": lambda ws, i, t: ws[i - 2][-1:] if i >= 2 else "|",
     "X3 first char of previous word": lambda ws, i, t: ws[i - 1][:1],
     "X4 line's first word, same feature": lambda ws, i, t: TG[t](ws[0]),
     "X5 commonest feature among earlier words": lambda ws, i, t: mode([TG[t](w) for w in ws[:i]])}
def events(pages):
    out = []
    for p, s, ls in pages:
        for ws, ps, _ in ls:
            for i in range(1, len(ws)): out.append((ws, i, i == len(ws) - 1))
    return out
def H(tr, te, t, x):
    """Witten-Bell chain: () -> (slot) -> (slot, prev last) [-> + x]."""
    def ctxs(ws, i, last):
        b = [(), (min(i, 3), last), (min(i, 3), last, ws[i - 1][-1:])]
        return b + ([b[-1] + (X[x](ws, i, t),)] if x else [])
    C = collections.defaultdict(collections.Counter); V = set()
    for ws, i, last in tr:
        y = TG[t](ws[i]); V.add(y)
        for k, c in enumerate(ctxs(ws, i, last)): C[(k,) + c][y] += 1
    tot = 0.0
    for ws, i, last in te:
        y = TG[t](ws[i]); pr = 1.0 / (len(V) + 1)
        for k, c in enumerate(ctxs(ws, i, last)):
            d = C.get((k,) + c)
            if not d: break
            N = sum(d.values()); T = len(d); pr = (d[y] + T * pr) / (N + T)
        tot -= math.log2(pr)
    return tot / len(te)
def page_shuffle(pages, seed):
    """Null: words moved across lines within a page, within slot (first / middle / last); line lengths kept."""
    rng = random.Random(seed); out = []
    for p, s, ls in pages:
        slots = collections.defaultdict(list)
        for ws, ps, st in ls:
            for i, w in enumerate(ws): slots[0 if i == 0 else 2 if i == len(ws) - 1 else 1].append(w)
        for v in slots.values(): rng.shuffle(v)
        nl = []
        for ws, ps, st in ls: nl.append(([slots[0 if i == 0 else 2 if i == len(ws) - 1 else 1].pop() for i in range(len(ws))], ps, st))
        out.append((p, s, nl))
    return out
def screen(pages):
    tr = events([p for i, p in enumerate(pages) if i % 7 != 3]); te = events([p for i, p in enumerate(pages) if i % 7 == 3]); r = {"n_test": len(te)}
    for t in TG:
        b = H(tr, te, t, None); r[t] = {"base": b, **{x: b - H(tr, te, t, x) for x in X}}
    return r
def job(name):
    if name.startswith("VMS page-shuffled"): pg = page_shuffle(IL.get("VMS"), int(name.split()[-1]))
    elif name in ("VMS A", "VMS B"): pg = [x for x in IL.get("VMS") if x[1].startswith(name[-1] + "|")]
    else: pg = IL.get(name)
    return name, screen(pg)
if __name__ == "__main__":
    from ivtff_parser import load_comparison_corpora
    corp = sorted(load_comparison_corpora(min_tokens=20000))
    names = ["VMS", "VMS A", "VMS B"] + [f"VMS page-shuffled {s}" for s in range(3)] + ["gen:Timm", "gen:Gemini"] + ["wrap:" + c for c in corp]
    with ProcessPoolExecutor(2) as ex: res = dict(ex.map(job, names))
    verdict = {}
    for t in TG:
        for x in X:
            nat = [v[t][x] for k, v in res.items() if k.startswith("wrap:")]; nul = max(res[f"VMS page-shuffled {s}"][t][x] for s in range(3))
            vv = [res[k][t][x] for k in ("VMS", "VMS A", "VMS B")]
            verdict[f"{t} | {x}"] = dict(vms=vv, null_max=nul, natural_max=max(nat), natural_median=sorted(nat)[len(nat) // 2],
                                         gens=[res["gen:Timm"][t][x], res["gen:Gemini"][t][x]], named=bool(vv[0] >= 0.03 and nul <= 0.01),
                                         distinctive=bool(min(vv) > max(nat)))
            print(f"{t:6s} {x:42s} VMS {vv[0]:+.3f} A {vv[1]:+.3f} B {vv[2]:+.3f} | null {nul:+.3f} | nat med {sorted(nat)[len(nat)//2]:+.3f} max {max(nat):+.3f} | Timm {res['gen:Timm'][t][x]:+.3f} Gem {res['gen:Gemini'][t][x]:+.3f}"
                  + ("  NAMED" if verdict[f'{t} | {x}']['named'] else "") + ("  DISTINCTIVE" if verdict[f'{t} | {x}']['distinctive'] else ""), flush=True)
    json.dump(dict(results=res, verdict=verdict), open(D / "out_rest_of_line.json", "w"), indent=1)

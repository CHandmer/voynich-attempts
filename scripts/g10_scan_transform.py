"""Pre-registered G10 'scan and transform' generator (NOTES.md). -> data/out_g10.json"""
import sys, json, pathlib, math, random
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as SO
from vms.battery import battery
from word_start_classes import KG
from line_vs_page_cache import items, bits, LG, T
TOL = json.load(open(R / "data/out_shootout.json"))["G0 independent words"]["tol"]
def tables(lang):
    tr = {k: v for k, v in SO.PAGES.items() if SO.LANG[k] == lang and SO.sp(k) == "train"}
    TL = [l for v in tr.values() for l in v]
    first = Counter(l[0] for l in TL); last = Counter(l[-1] for l in TL if len(l) > 1); mid = Counter(w for l in TL for w in l[1:-1])
    part = [defaultdict(Counter) for _ in range(3)]
    for w, n in mid.items():
        for i, x in enumerate(SO.parse3(w)): part[i][x][w] += n
    return tr, dict(first=first, last=last, mid=mid, part=part, lens=[len(l) for l in TL])
def gen(lang, tb, c, pi, seed, pages=None):
    rng = random.Random(seed); out = {}
    pages = pages or {k: v for k, v in SO.PAGES.items() if SO.LANG[k] == lang}
    for k, v in pages.items():
        pg = []
        for _ in v:
            n = rng.choice(tb["lens"]); line = []
            for j in range(n):
                if j == 0: w = SO.draw(rng, tb["first"])
                elif j == n - 1: w = SO.draw(rng, tb["last"])
                else:
                    win = line + (pg[-1] if pg else [])
                    if win and rng.random() < c:
                        src = rng.choice(win); i = rng.choices(range(3), weights=pi)[0]; key = SO.parse3(src)[i]
                        pool = tb["part"][i].get(key)
                        w = SO.draw(rng, pool) if pool else SO.draw(rng, tb["mid"])
                    else: w = SO.draw(rng, tb["mid"])
                line.append(w)
            pg.append(line)
        out[k] = pg
    return out
def echo(corpus):
    I = items(corpus); tr3 = [(q, a, w) for q, a, w, *_ in I["train"]]; va3 = [(q, a, w) for q, a, w, *_ in I["val"]]
    beta = min((0.5, 2, 8, 32, 128), key=lambda b: sum(-math.log2(KG(tr3, T, 3, b).p(a, T(w))) for _, a, w in va3))
    m = KG(tr3, T, 3, beta)
    pg = np.array([x[0] for x in I["test"]]); pages = np.unique(pg); idx = [np.where(pg == q)[0] for q in pages]
    rng = np.random.default_rng(0); boots = [np.concatenate([idx[i] for i in rng.integers(0, len(pages), len(pages))]) for _ in range(300)]
    b0 = bits(m, I["test"], [], [], []); r = dict(n=len(b0)); g = {}
    for arm, which in (("LINE", [0]), ("PAGE", [1])):
        lg = min(LG, key=lambda x: bits(m, I["val"], which, [x[0]], [x[1]]).sum())
        g[arm] = b0 - bits(m, I["test"], which, [lg[0]], [lg[1]]); r[arm] = dict(params=lg, gain=float(g[arm].mean()), se=float(np.std([g[arm][b].mean() for b in boots])))
    return r
def as_corpus(pages): return [(SO.sp(k), [l for l in v if l]) for k, v in pages.items()]
if __name__ == "__main__":
    res = {}; VMS = {"A": 0.028, "B": 0.017}
    for lang in ("A", "B"):
        tr, tb = tables(lang); ref = battery(tr); best = None
        for c in (0.1, 0.2, 0.3, 0.5):
            for pi in ((1, 0, 0), (0, 0, 1), (1, 1, 1), (1, 0, 1)):
                b = battery(gen(lang, tb, c, pi, 0, pages=tr))
                loss = abs(b["S11_local_repeat"] - ref["S11_local_repeat"]) / TOL["S11_local_repeat"] + abs(b["S12_sameline_ratio"] - ref["S12_sameline_ratio"]) / TOL["S12_sameline_ratio"]
                print(f"  {lang} c={c} pi={pi}: S11 {b['S11_local_repeat']:.2f} (ref {ref['S11_local_repeat']:.2f}) S12 {b['S12_sameline_ratio']:.2f} (ref {ref['S12_sameline_ratio']:.2f}) loss {loss:.2f}", flush=True)
                if best is None or loss < best[0]: best = (loss, c, pi)
        _, c, pi = best; r = dict(fit=dict(c=c, pi=pi, loss=best[0]))
        r["G10"] = [echo(as_corpus(gen(lang, tb, c, pi, s))) for s in range(3)]
        r["G0"] = [echo(as_corpus(gen(lang, tb, 0.0, (1, 0, 0), 100 + s))) for s in range(2)]
        for k in ("G10", "G0"):
            L = np.array([x["LINE"]["gain"] for x in r[k]]); P = np.array([x["PAGE"]["gain"] for x in r[k]]); se = float(np.mean([x["LINE"]["se"] for x in r[k]]))
            r[k + "_summary"] = dict(line=float(L.mean()), page=float(P.mean()), line_se=se, line_runs=L.tolist())
            print(f"{lang} {k}: LINE {L.mean():+.4f} (SE≈{se:.4f}, runs {np.round(L,4).tolist()})  PAGE {P.mean():+.4f}   [VMS LINE {VMS[lang]}]", flush=True)
        s = r["G10_summary"]
        r["P1"] = bool(s["line"] > 2 * s["line_se"] and 0.5 * VMS[lang] <= s["line"] <= 2 * VMS[lang]); r["P2"] = bool(s["line"] > s["page"]); r["P3"] = bool(s["line"] <= VMS[lang])
        r["control_ok"] = bool(abs(r["G0_summary"]["line"]) <= 2 * r["G0_summary"]["line_se"])
        print(f"{lang} fit c={c} pi={pi}  P1 {r['P1']}  P2 {r['P2']}  P3 {r['P3']}  control ok {r['control_ok']}", flush=True)
        res[lang] = r; json.dump(res, open(R / "data/out_g10.json", "w"), indent=1)

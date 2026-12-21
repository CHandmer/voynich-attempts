"""Advisor checks (NOTES 2026-11-24) on end->onset MI, plus count screens for the lag-2 and line-end tiers. Held-out = every 7th page. -> data/out_onset_checks.json"""
import sys, json, pathlib, random, collections, math, glob
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import onset_mi as O, info_ledger as IL, q5_noise_real as QN
def split(pg): return [p for i, p in enumerate(pg) if i % 7 != 3], [p for i, p in enumerate(pg) if i % 7 == 3]
def wbscore(tr, te):
    """tr/te: lists of (y, [ctx keys low->high]); returns mean held-out bits."""
    C = collections.defaultdict(collections.Counter); V = set()
    for y, ks in tr:
        V.add(y)
        for k in ks: C[k][y] += 1
    tot = 0.0
    for y, ks in te:
        pr = 1.0 / (len(V) + 1)
        for k in ks:
            t = C.get(k)
            if not t: break
            N = sum(t.values()); T = len(t); pr = (t[y] + T * pr) / (N + T)
        tot -= math.log2(pr)
    return tot / len(te)
def onset_ev(pg, trim=False, lag2=False):
    out = []
    for p, s, ls in pg:
        for l in ls:
            ws = l[0] if isinstance(l, tuple) else l
            for i in range(2 if lag2 else 1, len(ws)):
                if trim and (i == 1 or i == len(ws) - 1): continue
                y = ws[i][:1]; a = ws[i - 1][-1:]; base = [("n",), ("a", a)]
                if lag2: base = base + [("a2", a, ws[i - 2][-1:])]
                out.append((y, base))
    return out
def mi(pg, trim=False):
    tr, te = split(pg); a, b = onset_ev(tr, trim), onset_ev(te, trim)
    return wbscore([(y, k[:1]) for y, k in a], [(y, k[:1]) for y, k in b]) - wbscore(a, b)
def lag2(pg):
    tr, te = split(pg); a, b = onset_ev(tr, lag2=True), onset_ev(te, lag2=True)
    return dict(given_prev=wbscore([(y, k[:2]) for y, k in a], [(y, k[:2]) for y, k in b]), given_prev_and_lag2=wbscore(a, b))
def slot_shuffle(pg, seed):
    r = random.Random(seed); out = []
    for p, s, ls in pg:
        slots = collections.defaultdict(list)
        for li, (ws, ps, st) in enumerate(ls):
            for i, w in enumerate(ws): slots[(i == 0, i == len(ws) - 1)].append(w)
        for v in slots.values(): r.shuffle(v)
        it = {k: iter(v) for k, v in slots.items()}; nl = []
        for ws, ps, st in ls: nl.append(([next(it[(i == 0, i == len(ws) - 1)]) for i in range(len(ws))], ps, st))
        out.append((p, s, nl))
    return out
def timm_pages(f):
    L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; return [(f"p{i}", "x", [(l, False, "P") for l in L[i:i + 29]]) for i in range(0, len(L), 29)]
def line_end(pg):
    """held-out bits for 'line ends after this word' given (a) words-so-far vs prev line words, (b) chars-so-far vs prev line chars, (c) both."""
    def ev(pgs):
        out = []
        for p, s, ls in pgs:
            pw, pc = None, None
            for ws, ps, st in ls:
                c = 0
                for i, w in enumerate(ws):
                    c += len(w) + (1 if i else 0); y = i == len(ws) - 1
                    bw = "na" if pw is None else max(-3, min(3, i + 1 - pw)); bc = "na" if pc is None else max(-6, min(6, (c - pc) // 3))
                    out.append((y, bw, bc, ps))
                pw, pc = len(ws), c
        return out
    tr, te = split(pg); a, b = ev(tr), ev(te); f = lambda X, m: [(y, [("n",)] + m(bw, bc, ps)) for y, bw, bc, ps in X]
    ms = {"words": lambda bw, bc, ps: [("w", bw, ps)], "chars": lambda bw, bc, ps: [("c", bc, ps)], "both": lambda bw, bc, ps: [("c", bc, ps), ("wc", bw, bc, ps)]}
    return {k: wbscore(f(a, m), f(b, m)) for k, m in ms.items()}
if __name__ == "__main__":
    V = IL.get("VMS"); A = [x for x in V if x[1].startswith("A|")]; B = [x for x in V if x[1].startswith("B|")]; res = {}
    for nm, pg in (("VMS", V), ("VMS A", A), ("VMS B", B)):
        res[nm] = dict(MI=mi(pg), MI_trimmed=mi(pg, trim=True), slot_null=[mi(slot_shuffle(pg, s)) for s in range(5)])
        print(nm, {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in res[nm].items()}, flush=True)
    nA = sum(len(ws) for _, _, ls in A for ws, _, _ in ls); sub = []
    for s in range(5):
        r = random.Random(s); pages = B[:]; r.shuffle(pages); pick, k = [], 0
        for p in pages:
            if k >= nA: break
            pick.append(p); k += sum(len(ws) for ws, _, _ in p[2])
        sub.append(mi(pick))
    res["VMS B at A size"] = sub; print("B at A size", [round(x, 3) for x in sub], flush=True)
    res["Timm"] = {}
    for f in sorted(glob.glob(str(D / "timm_port/*_35k.txt"))):
        pg = timm_pages(f); plain = [(a, b, [l for l, _, _ in ls]) for a, b, ls in pg]
        nz = {p: mi([(a, b, [(l, False, "P") for l in ls]) for a, b, ls in QN.noisy(plain, p, 1)]) for p in (0.037, 0.073)}
        res["Timm"][pathlib.Path(f).name] = dict(MI=mi(pg), noisy=nz); print(pathlib.Path(f).name, round(res["Timm"][pathlib.Path(f).name]["MI"], 3), {k: round(v, 3) for k, v in nz.items()}, flush=True)
    vplain = [(a, b, [ws for ws, _, _ in ls]) for a, b, ls in V]
    res["VMS noisy"] = {p: mi([(a, b, [(l, False, "P") for l in ls]) for a, b, ls in QN.noisy(vplain, p, 1)]) for p in (0.037, 0.073)}; print("VMS noisy", res["VMS noisy"], flush=True)
    res["lag2"] = {}
    for nm in ("VMS", "VMS A", "VMS B", "wrap:bible:Tagalog", "wrap:genre:cat_coch", "wrap:genre:eng_simples", "wrap:bible:Latin"):
        pg = {"VMS": V, "VMS A": A, "VMS B": B}.get(nm) or IL.get(nm); r_ = lag2(pg); r_["gain"] = r_["given_prev"] - r_["given_prev_and_lag2"]; res["lag2"][nm] = r_
        print("lag2", nm, {k: round(v, 3) for k, v in r_.items()}, flush=True)
    res["line_end_VMS"] = line_end(V); print("line end VMS", {k: round(v, 4) for k, v in res["line_end_VMS"].items()}, flush=True)
    json.dump(res, open(D / "out_onset_checks.json", "w"), indent=1)

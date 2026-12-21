"""Exploratory, held-out (NOTES 2026-11-22): search deterministic sight-readable re-cut rules (cut after set A, cut before set B, keep the
plaintext word spaces or not) on the first 35k words of a real-line text; score the SAME rule on the next 35k words. Six word-identity
statistics vs VMS (own OCR). -> data/out_recut_search.json"""
import sys, json, pathlib, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI, verse_lines as VL, multilang_stats as M, genre_wordorder as GW
LET = "abcdefghijklmnopqrstuvwxyz"
def apply(lines, A, B, keep):
    out = []
    for l in lines:
        toks, cur = [], ""
        for wi, w in enumerate(l):
            for c in w:
                if c in B and cur: toks.append(cur); cur = ""
                cur += c
                if c in A: toks.append(cur); cur = ""
            if keep and cur: toks.append(cur); cur = ""
        if cur: toks.append(cur)
        if toks: out.append(toks)
    return out
def score(lines, A, B, keep):
    st = battery(KI.paginate(apply(lines, A, B, keep)), seed=0)
    d = {n: abs(st[n] - KI.REF[n]) / KI.TOL[n] for n in KI.INV}
    return sum(min(v, 5) for v in d.values()), sum(v <= 1 for v in d.values()), st
def half(lines, cap):
    out, n = [], 0
    for l in lines:
        out.append(l); n += len(l)
        if n >= cap: break
    return out, lines[len(out):]
def search(a):
    name, lines, seed, iters = a; rng = random.Random(seed); tr, te = half(lines, 35000)
    A, B, keep = set("e"), set(), False; f, k, _ = score(tr, A, B, keep)
    for it in range(iters):
        A2, B2, k2 = set(A), set(B), keep; r = rng.random()
        if r < 0.45: A2 ^= {rng.choice(LET)}
        elif r < 0.9: B2 ^= {rng.choice(LET)}
        else: k2 = not keep
        if not A2 and not k2: continue
        f2, kk, _ = score(tr, A2, B2, k2)
        if f2 <= f: A, B, keep, f, k = A2, B2, k2, f2, kk
    ftest, ktest, st = score(te, A, B, keep)
    return dict(text=name, seed=seed, A="".join(sorted(A)), B="".join(sorted(B)), keep_spaces=keep, train_fit=f, train_in=k,
                test_fit=ftest, test_in=ktest, test_stats=st, test_words=sum(map(len, te)))
if __name__ == "__main__":
    src = [(k, VL.lines_of(p, 70000)) for k, p in VL.SRC.items()]
    src = [(k, ls) for k, ls in src if sum(map(len, ls)) >= 50000]          # need >= 15k held-out words
    print("texts with >= 50k words:", [k for k, _ in src], flush=True)
    jobs = [(n, ls, s, 300) for n, ls in src for s in range(2)]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(search, jobs))
    res.sort(key=lambda r: (-r["test_in"], r["test_fit"]))
    print(f"{'text':26s} sd {'cut after':12s} {'cut before':10s} keep  train  test (words) " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV))
    for r in res:
        st = r["test_stats"]; flag = "" if r["test_words"] >= 30000 else " (short test half)"
        print(f"{r['text'][:26]:26s} {r['seed']}  {r['A'][:12]:12s} {r['B'][:10]:10s} {str(r['keep_spaces'])[0]}     {r['train_in']}/6   {r['test_in']}/6 ({r['test_words']}) "
              + " ".join((f"{st[n]:7.3f}" + ('' if abs(st[n] - KI.REF[n]) <= KI.TOL[n] else '*'))[:8].rjust(8) for n in KI.INV) + flag)
    json.dump(res, open(D / "out_recut_search.json", "w"), indent=1, default=float)

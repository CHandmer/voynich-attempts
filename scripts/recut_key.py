"""Pre-registered (NOTES 2026-11-22): plaintext lines written continuously and re-cut after any letter in a terminator set. Six word-identity
statistics vs VMS. -> data/out_recut_key.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI, verse_lines as VL, genre_wordorder as GW, multilang_stats as M
def recut(line, S):
    s = "".join(line); out, cur = [], ""
    for c in s:
        cur += c
        if c in S: out.append(cur); cur = ""
    if cur: out.append(cur)
    return out
def sets_for(lines):
    f = collections.Counter(c for l in lines for w in l for c in w); top = [c for c, _ in f.most_common()]
    S = {f"top{k}": set(top[:k]) for k in range(1, 9)}; S["vowels"] = set("aeiou"); S["vowels+y"] = set("aeiouy"); return S
def job(a):
    name, sname, S, lines = a; L = [recut(l, S) for l in lines]; L = [l for l in L if l]
    st = battery(KI.paginate(L), seed=0); return name, sname, "".join(sorted(S)), st, len({w for l in L for w in l})
if __name__ == "__main__":
    src = [(k, VL.lines_of(p, 35000)) for k, p in VL.SRC.items()]
    C = M.corpora(35000); w = C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]; lens = GW.LL; L, i, j = [], 0, 0
    while i < len(w): n = lens[j % len(lens)]; L.append(w[i:i + n]); i += n; j += 1
    src.append(("Latin herbal prose", L))
    jobs = [(n, s, S, ls) for n, ls in src for s, S in sets_for(ls).items()]
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(job, jobs))
    REF, TOL = KI.REF, KI.TOL; res = []
    for name, s, letters, st, nt in out:
        ok = [n for n in KI.INV if abs(st[n] - REF[n]) <= TOL[n]]; res.append(dict(text=name, set=s, letters=letters, stats=st, inside=ok, types=nt))
    res.sort(key=lambda r: (-len(r["inside"]), sum(min(abs(r["stats"][n] - REF[n]) / TOL[n], 5) for n in KI.INV)))
    print(f"{'text':26s} {'set':9s} {'letters':9s} {'types':>6s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV) + "  in")
    print(f"{'VMS':42s} {7379:6d} " + " ".join(f"{REF[n]:7.3f}" for n in KI.INV))
    for r in res[:20]:
        print(f"{r['text'][:26]:26s} {r['set']:9s} {r['letters'][:9]:9s} {r['types']:6d} " + " ".join((f"{r['stats'][n]:7.3f}" + ('' if n in r['inside'] else '*'))[:8].rjust(8) for n in KI.INV) + f"  {len(r['inside'])}/6")
    print("count by score:", collections.Counter(len(r["inside"]) for r in res))
    json.dump(res, open(D / "out_recut_key.json", "w"), indent=1)

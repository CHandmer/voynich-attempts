"""Pre-registered (NOTES.md, part 2): nomenclators and syllable codes, scored exactly as transform_grid.py. -> data/out_transform_grid2.json"""
import sys, json, pathlib, random, itertools
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as M, transform_grid as TG
from vowel_consonant import adj, sukhotin
N = TG.N; A20 = TG.OUT20
def substitution(alpha, seed):
    rng = random.Random(seed); return {c: rng.choice(A20) for c in alpha}
def N1(words, M_, seed):
    rng = random.Random(seed); cw = Counter(words); top = [w for w, _ in cw.most_common()] if M_ is None else [w for w, _ in cw.most_common(M_)]
    code = {w: "".join(rng.choice(A20) for _ in range(rng.randint(2, 5))) for w in top}; sub = substitution(TG.letters(words), seed + 1000)
    return [code.get(w) or "".join(sub[c] for c in w) for w in words]
def slot_codes(n, seed):
    rng = random.Random(seed); sizes = [6, 8, 6, 8] + ([8] if n > 2304 else []) + ([8] if n > 2304 * 8 else [])
    inv = [[ "".join(rng.choice(A20) for _ in range(rng.randint(1, 2))) for _ in range(k)] for k in sizes]
    out = []
    for i in range(n):
        x, parts = i, []
        for sl in reversed(inv): parts.append(sl[x % len(sl)]); x //= len(sl)
        out.append("".join(reversed(parts)))
    return out
def N2(words, M_, seed, order):
    cw = Counter(words); top = [w for w, _ in cw.most_common()] if M_ is None else [w for w, _ in cw.most_common(M_)]
    keys = sorted(top) if order == "alpha" else top; codes = slot_codes(len(keys), seed); code = dict(zip(keys, codes))
    sub = substitution(TG.letters(words), seed + 1000); return [code.get(w) or "".join(sub[c] for c in w) for w in words]
def syllables(w, V):
    out, cur, seen_v = [], "", False
    for c in w:
        if c in V: cur += c; seen_v = True
        else:
            if seen_v: out.append(cur); cur, seen_v = c, False
            else: cur += c
    if cur:
        if seen_v or not out: out.append(cur)
        else: out[-1] += cur
    return out
def S1(words, V, seed):
    rng = random.Random(seed); code = {}
    def enc(sy):
        if sy not in code: code[sy] = "".join(rng.choice(A20) for _ in range(rng.randint(1, 2)))
        return code[sy]
    # deterministic code assignment: by frequency order of syllable types
    st = Counter(s for w in words for s in syllables(w, V))
    for sy, _ in st.most_common(): enc(sy)
    return ["".join(code[s] for s in syllables(w, V)) for w in words]
def S2(words, V, seed):
    rng = random.Random(seed); ons, nuc, cod = A20[:8], A20[8:14], A20[14:20]
    def split(sy):
        i = 0
        while i < len(sy) and sy[i] not in V: i += 1
        j = i
        while j < len(sy) and sy[j] in V: j += 1
        return sy[:i], sy[i:j], sy[j:]
    tabs = [{}, {}, {}]
    def m(part, k, inv):
        if part == "": return ""
        if part not in tabs[k]:
            tabs[k][part] = inv[len(tabs[k])] if len(tabs[k]) < len(inv) else inv[(hash((part, seed)) & 0xffff) % len(inv)]
        return tabs[k][part]
    st = Counter(s for w in words for s in syllables(w, V))
    for sy, _ in st.most_common():
        o, n, c = split(sy); m(o, 0, ons); m(n, 1, nuc); m(c, 2, cod)
    return ["".join(m(o, 0, ons) + m(n, 1, nuc) + m(c, 2, cod) for o, n, c in map(split, syllables(w, V))) for w in words]
def transforms(words):
    al = TG.letters(words); S = set(g for g in al if Counter("".join(words[:20000]))[g] >= 20)
    V = sukhotin(adj([w for w in words[:20000] if all(g in S for g in w)], sorted(S)), sorted(S))
    T = {}
    for M_ in (500, 2000, None):
        tag = "all" if M_ is None else M_
        for s in range(3): T[f"N1 random M{tag} s{s}"] = (lambda M_, s: lambda w: N1(w, M_, s))(M_, s)
        for s in range(3): T[f"N2 onepart-alpha M{tag} s{s}"] = (lambda M_, s: lambda w: N2(w, M_, s, "alpha"))(M_, s)
        T[f"N3 systematic-rank M{tag}"] = (lambda M_: lambda w: N2(w, M_, 0, "rank"))(M_)
    for s in range(3): T[f"S1 syllable-random s{s}"] = (lambda s: lambda w: S1(w, V, s))(s)
    for s in range(3): T[f"S2 syllable-structured s{s}"] = (lambda s: lambda w: S2(w, V, s))(s)
    return T, V
def run_lang(args):
    """codebooks are built from the source text being encoded (sample-local, like a real nomenclator built for the document)"""
    name, words = args; T, V = transforms(words); res = {"_vowels": sorted(V)}
    for tn, fn in T.items():
        first = fn(words[:N]); rs = max(N, len(words) // 2); rep = fn(words[rs:rs + N]) if len(words) >= rs + N else None
        res[tn] = dict(first=M.stats(first[:N]), rep=M.stats(rep[:N]) if rep else None)
    return name, res
if __name__ == "__main__":
    ref, tol, extra = TG.vms_tol(); SC = TG.SCORED
    C = {k: v for k, v in M.corpora(N).items() if "ces_old_prose" not in k}
    with ProcessPoolExecutor(12) as ex: out = dict(ex.map(run_lang, C.items()))
    res = dict(ref=ref, tol=tol, cells={})
    for lang, r in out.items():
        for tn, v in r.items():
            if tn.startswith("_"): continue
            a, b = TG.score(v["first"], ref, tol), TG.score(v["rep"], ref, tol)
            res["cells"][f"{lang} | {tn}"] = dict(first=a, rep=b, passed=bool(a and b and a["n_in"] == len(SC) and b["n_in"] == len(SC)), stats_first=v["first"])
    json.dump(res, open(D / "out_transform_grid2.json", "w"), indent=1, default=float)
    cells = res["cells"]; print("PASSES:", [k for k, v in cells.items() if v["passed"]])
    for k, v in sorted(cells.items(), key=lambda kv: (-kv[1]["first"]["n_in"], kv[1]["first"]["mean_abs"]))[:15]:
        print(f"  {k:62s} in {v['first']['n_in']:2d}/20 rep {v['rep']['n_in'] if v['rep'] else '-':>2} mean|dz| {v['first']['mean_abs']:.2f} misses {[s for s, z in v['first']['dz'].items() if abs(z) > 1]}")
    fam = {}
    for k, v in cells.items(): fam.setdefault(k.split(" | ")[1].split()[0], []).append(v["first"]["n_in"])
    print("best n_in per family:", {f: max(x) for f, x in fam.items()})
    keys = ["h2", "h2_over_h1", "wlen", "wlen_sd", "density", "redup", "hapax", "types", "alternation_excess"]
    print("family ranges (first sample):")
    for f in sorted({k.split(" | ")[1].rsplit(" s", 1)[0] for k in cells}):
        L = [v["stats_first"] for k, v in cells.items() if k.split(" | ")[1].rsplit(" s", 1)[0] == f]
        print(f"  {f:28s} " + " ".join(f"{x[:5]} {min(l[x] for l in L):.2f}-{max(l[x] for l in L):.2f}" for x in keys))
    print("  VMS" + " " * 26 + " ".join(f"{x[:5]} {ref[x]:.2f}" for x in keys))

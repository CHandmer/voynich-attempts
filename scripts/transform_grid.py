"""Pre-registered (NOTES.md): forward-transform grid, statistics x languages x transforms, scored against the VMS (own OCR).
-> data/out_transform_grid.json"""
import sys, json, pathlib, random, string
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as M
from vowel_consonant import adj, sukhotin
N = 15000; SCORED = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "short12", "long9", "types", "hapax", "zipf", "top1", "top10", "redup",
                     "alternation_excess", "density", "gzip_per_letter", "gzip_per_word", "bzip2_per_letter", "bzip2_per_word"]
OUT20 = [chr(0x41 + i) for i in range(20)]; OUT22 = [chr(0x41 + i) for i in range(22)]
def letters(words): return [g for g, _ in Counter("".join(words)).most_common()]
def F1(words, order):
    rk = {c: i for i, c in enumerate(order)}; return ["".join(sorted(w, key=lambda c: rk.get(c, 999))) for w in words]
def F2(words, alpha, exp, seed):
    rng = random.Random(seed); code = {}
    for c in alpha:
        L = rng.choice([1, 2]) if exp == 1.5 else rng.choice([1, 2, 3])                     # mean expansion 1.5 or 2.0
        code[c] = "".join(rng.choice(OUT20) for _ in range(L))
    return ["".join(code.get(c, "") for c in w) for w in words]
def F3(words, alpha, seed):
    rng = random.Random(seed); m = {(c, p): rng.choice(OUT22) for c in alpha for p in "imf"}
    return ["".join(m[(c, "i" if i == 0 else "f" if i == len(w) - 1 else "m")] for i, c in enumerate(w)) for w in words]
def F4(words, vowels): return [x for x in ("".join(c for c in w if c not in vowels) for w in words) if x]
def F5(words, L):
    out, buf = [], ""
    for w in words:
        if len(w) <= L: buf += w
        else: out.append(buf + w); buf = ""
    return out
def F6(words, k): return [w[:k] + w[-1] if len(w) > k + 1 else w for w in words]
def transforms(words):
    al = letters(words); syms = [g for g in al if Counter("".join(words[:20000]))[g] >= 20]
    S = set(syms); Mx = adj([w for w in words[:20000] if all(g in S for g in w)], syms); vow = sukhotin(Mx, syms)
    T = {"F0 identity": lambda w: w, "F1 sort alpha": lambda w: F1(w, sorted(al))}
    for s in range(3): o = al[:]; random.Random(100 + s).shuffle(o); T[f"F1 sort rand{s}"] = (lambda o: lambda w: F1(w, o))(o)
    for e in (1.5, 2.0):
        for s in range(3): T[f"F2 verbose x{e} s{s}"] = (lambda e, s: lambda w: F2(w, al, e, s))(e, s)
    for s in range(3): T[f"F3 positional s{s}"] = (lambda s: lambda w: F3(w, al, s))(s)
    T["F4 abjad"] = lambda w: F4(w, vow)
    for L in (1, 2, 3): T[f"F5 attach<={L}"] = (lambda L: lambda w: F5(w, L))(L)
    for k in (2, 3): T[f"F6 abbrev k{k}"] = (lambda k: lambda w: F6(w, k))(k)
    T["F7 attach2+sort"] = lambda w: F1(F5(w, 2), sorted(al))
    for s in range(3): T[f"F7 attach2+positional s{s}"] = (lambda s: lambda w: F3(F5(w, 2), al, s))(s)
    T["F7 abjad+sort"] = lambda w: F1(F4(w, vow), sorted(al))
    T["F7 abbrev3+sort"] = lambda w: F1(F6(w, 3), sorted(al))
    return T, vow
def run_lang(args):
    name, words = args; T, vow = transforms(words); res = {"_vowels": sorted(vow)}
    for tn, fn in T.items():
        # count source words needed for N transformed tokens (for disjointness of the replication sample)
        lo, hi = 0, min(len(words), 3 * N)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(fn(words[:mid])) >= N: hi = mid
            else: lo = mid + 1
        first = fn(words[:lo])[:N] if len(fn(words[:lo])) >= N else None
        rep_start = max(lo, len(words) // 2); rep = fn(words[rep_start:rep_start + 3 * N]); rep = rep[:N] if len(rep) >= N else None
        res[tn] = dict(first=M.stats(first) if first else None, rep=M.stats(rep) if rep else None, src_words_used=lo)
    return name, res
def vms_tol():
    d = json.load(open(D / "ocr/own_transcription.json")); pages = [[w for _, t in d[sc] for w in t.split() if w and "?" not in w] for sc in sorted(d)]
    allw = [w for p in pages for w in p]; ref = M.stats(allw[:N]); rng = np.random.default_rng(0); boots = []
    for b in range(200):
        ws = []
        while len(ws) < N: ws += pages[rng.integers(len(pages))]
        boots.append(M.stats(ws[:N]))
    h1 = M.stats(allw[:len(allw) // 2][:N]); h2 = M.stats(allw[len(allw) // 2:][:N])
    zl = M.vms_words("zl"); zr = M.stats(zl[:N])
    tol = {k: max(2 * float(np.std([b[k] for b in boots])), abs(h1[k] - h2[k]), abs(zr[k] - ref[k])) for k in SCORED}
    return ref, tol, dict(boot_sd={k: float(np.std([b[k] for b in boots])) for k in SCORED}, half=[h1, h2], zl=zr)
def score(st, ref, tol):
    if st is None: return None
    d = {k: (st[k] - ref[k]) / tol[k] for k in SCORED}; return dict(n_in=sum(abs(v) <= 1 for v in d.values()), mean_abs=float(np.mean([abs(v) for v in d.values()])), dz=d)
if __name__ == "__main__":
    ref, tol, extra = vms_tol(); print("VMS ref (own OCR, N=15k):", {k: round(ref[k], 3) for k in SCORED}); print("tol:", {k: round(tol[k], 3) for k in SCORED}, flush=True)
    C = {k: v for k, v in M.corpora(N).items() if "ces_old_prose" not in k}
    with ProcessPoolExecutor(12) as ex: out = dict(ex.map(run_lang, C.items()))
    res = dict(ref=ref, tol=tol, extra=extra, cells={})
    for lang, r in out.items():
        for tn, v in r.items():
            if tn.startswith("_"): continue
            a, b = score(v["first"], ref, tol), score(v["rep"], ref, tol)
            res["cells"][f"{lang} | {tn}"] = dict(first=a, rep=b, passed=bool(a and b and a["n_in"] == len(SCORED) and b["n_in"] == len(SCORED)), src_words_used=v["src_words_used"],
                                                  stats_first=v["first"])
        res["cells"][f"{lang} | _vowels"] = r["_vowels"]
    json.dump(res, open(D / "out_transform_grid.json", "w"), indent=1, default=float)
    cells = {k: v for k, v in res["cells"].items() if isinstance(v, dict) and v["first"]}
    print("\nPASSES:", [k for k, v in cells.items() if v["passed"]])
    print("\nbest 15 cells by n_in (first sample), then mean|dz|:")
    for k, v in sorted(cells.items(), key=lambda kv: (-kv[1]["first"]["n_in"], kv[1]["first"]["mean_abs"]))[:15]:
        print(f"  {k:70s} in {v['first']['n_in']:2d}/20  rep {v['rep']['n_in'] if v['rep'] else '-':>2}  mean|dz| {v['first']['mean_abs']:.2f}  misses {[s for s, z in v['first']['dz'].items() if abs(z) > 1]}")
    print("\nbaseline (identity) n_in:", sorted([v["first"]["n_in"] for k, v in cells.items() if "F0 identity" in k], reverse=True))
    fam = {}
    for k, v in cells.items():
        f = k.split(" | ")[1].split()[0]; fam.setdefault(f, []).append(v["first"]["n_in"])
    print("best n_in per family:", {f: max(x) for f, x in fam.items()})
    reach = {s: [k for k, v in cells.items() if abs(v["first"]["dz"][s]) <= 1 and "F0" not in k] for s in ["h2", "h3", "h2_over_h1", "density", "redup", "alternation_excess", "hapax"]}
    print("transformed cells reaching each outlier stat:", {s: len(v) for s, v in reach.items()})

"""Pre-registered (NOTES 2026-11-22): human-randomness signatures in VMS word-part choices; controls gate; bits saved. -> data/out_human_random.json"""
import sys, json, random, pathlib, collections, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import core_syllable as CS
from genre_wordorder import OWN
GAL = ("k", "t", "p", "f"); BEN = ("cth", "ckh", "cph", "cfh", "ch", "sh")
def feats(w):
    p, c, s = CS.dec(w); g = next((x for x in w if x in GAL), "-"); b = next((x for x in BEN if x in w), "-"); return {"prefix": p or "-", "suffix": s or "-", "gallows": g, "bench": b}
VARS = ["prefix", "suffix", "gallows", "bench"]
def stats(F):
    """F: list of lines, each a list of feature dicts -> per var (r1, r2, cyc) raw rates"""
    out = {}
    for v in VARS:
        n1 = s1 = n2 = s2 = n3 = s3 = 0
        for l in F:
            x = [f[v] for f in l]
            for i in range(len(x) - 1): n1 += 1; s1 += x[i] == x[i + 1]
            for i in range(len(x) - 2): n2 += 1; s2 += x[i] == x[i + 2]; n3 += 1; s3 += len({x[i], x[i + 1], x[i + 2]}) == 3
        out[v] = (s1 / max(n1, 1), s2 / max(n2, 1), s3 / max(n3, 1))
    return out
def analyse(lines, seed=0, nnull=200):
    F = [[feats(w) for w in l] for l in lines]; real = stats(F); rng = random.Random(seed); N = [stats([rng.sample(l, len(l)) for l in F]) for _ in range(nnull)]
    res = {}
    for v in VARS:
        r1, r2, cy = real[v]; a1 = np.array([n[v][0] for n in N]); a2 = np.array([n[v][1] for n in N]); a3 = np.array([n[v][2] for n in N]); alt = r2 - r1; an = a2 - a1
        res[v] = dict(R1=r1 / a1.mean(), R2=r2 / a2.mean(), CYC=cy / a3.mean(), ALT=alt - an.mean(),
                      p_r1_low=(1 + (a1 <= r1).sum()) / (nnull + 1), p_r1_high=(1 + (a1 >= r1).sum()) / (nnull + 1),
                      p_r2_dev=min(1, 2 * min((1 + (a2 <= r2).sum()), (1 + (a2 >= r2).sum())) / (nnull + 1)),
                      p_r1_dev=min(1, 2 * min((1 + (a1 <= r1).sum()), (1 + (a1 >= r1).sum())) / (nnull + 1)), p_alt_high=(1 + (an >= alt).sum()) / (nnull + 1))
    P = [res[v] for v in ("prefix", "suffix")]
    if all(r["p_r1_low"] < 0.01 and r["p_alt_high"] < 0.01 for r in P): lab = "human-like"
    elif all(r["p_r1_dev"] >= 0.05 and r["p_r2_dev"] >= 0.05 for r in P): lab = "dice-like"
    elif res["suffix"]["p_r1_high"] < 0.01: lab = "language-like"
    else: lab = "mixed"
    return res, lab
def bits_saved(pages):
    keys = sorted(pages); test = set(keys[::5]); tr = collections.defaultdict(collections.Counter); uni = collections.Counter(); T = []
    for k in keys:
        for l in pages[k]:
            x = [(f["prefix"], f["suffix"]) for f in (feats(w) for w in l)]
            for i, s in enumerate(x):
                ctx = tuple(x[max(0, i - 2):i])
                if k in test: T.append((ctx, s))
                else: tr[ctx][s] += 1; uni[s] += 1
    V = len(uni) + 1; tot = sum(uni.values()); h0 = h2 = 0
    for ctx, s in T:
        pu = (uni[s] + .5) / (tot + .5 * V); c = tr.get(ctx); h0 -= math.log2(pu)
        h2 -= math.log2((c[s] + 2 * pu) / (sum(c.values()) + 2) if c else pu)
    n = len(T); words_pp = np.mean([sum(map(len, pages[k])) for k in test]); return dict(h_unigram=h0 / n, h_ctx2=h2 / n, saved_bits_per_word=(h0 - h2) / n, saved_bits_per_page=(h0 - h2) / n * words_pp)
def synth(kind, seed, n=34985):
    rng = random.Random(seed); toks = [w for v in OWN.values() for l in v for w in l]; d = [CS.dec(w) for w in toks]
    P = collections.Counter(p for p, c, s in d); S = collections.Counter(s for p, c, s in d); cores = [c for p, c, s in d]
    def draw(cnt, prev, prev2):
        ks = list(cnt); w = [cnt[k] * ((0.8 if k == prev else 1) * (1.1 if (k == prev2 and k != prev) else 1) if kind == "human" else 1) for k in ks]; return rng.choices(ks, w)[0]
    out = []; lines = [l for v in CS.lay(list(range(n)), n).values() for l in v]
    for l in lines:
        pp = [None, None]; ss = [None, None]; row = []
        for _ in l:
            p = draw(P, pp[-1], pp[-2]); s = draw(S, ss[-1], ss[-2]); pp.append(p); ss.append(s); row.append(p + rng.choice(cores) + s)
        out.append(row)
    return out
def ranksub(words):
    vt = [w for w, _ in collections.Counter(w for v in OWN.values() for l in v for w in l).most_common()]; m = {w: vt[i % len(vt)] for i, (w, _) in enumerate(collections.Counter(words).most_common())}
    return [l for v in CS.lay([m[w] for w in words], 34985).values() for l in v]
def job(a):
    name, lines = a; res, lab = analyse(lines); return name, res, lab
if __name__ == "__main__":
    TX = CS.texts(); jobs = [(f"control dice s{s}", synth("dice", s)) for s in range(5)] + [(f"control human s{s}", synth("human", 100 + s)) for s in range(5)]
    jobs += [("control Latin herbal (rank-substituted)", ranksub(TX["Latin herbal"][:34985])), ("control Dante (rank-substituted)", ranksub(TX["Dante (it)"][:34985]))]
    RC = json.load(open(D / "out_robust_checks.json")); DL = {"VMS pooled": OWN, "VMS A": {k: OWN[k] for k in RC["dialect_A"]["pages"]}, "VMS B": {k: OWN[k] for k in RC["dialect_B"]["pages"]}}
    jobs += [(k, [l for v in p.values() for l in v]) for k, p in DL.items()]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    OUT = {n: dict(stats=r, label=l) for n, r, l in res}
    print(f"{'':42s} " + " ".join(f"{v[:6]:>6s}:R1   R2  ALT  CYC" for v in VARS[:2]) + "   label")
    for n, r, l in res: print(f"{n:42s} " + " ".join(f"{r[v]['R1']:6.3f} {r[v]['R2']:5.3f} {r[v]['ALT']:+.4f} {r[v]['CYC']:5.3f}" for v in VARS[:2]) + f"   {l}")
    print("\nsecondary (R1, R2): " + "; ".join(f"{n}: " + ", ".join(f"{v} {r[v]['R1']:.3f}/{r[v]['R2']:.3f}" for v in VARS[2:]) for n, r, l in res if n.startswith("VMS") or "Latin" in n))
    lab = {n: l for n, r, l in res}
    valid = sum(lab[f"control human s{s}"] == "human-like" for s in range(5)) >= 4 and sum(lab[f"control dice s{s}"] == "dice-like" for s in range(5)) >= 4 and all(lab[k] != "human-like" for k in lab if "rank-substituted" in k)
    OUT["valid"] = valid; print("\ncontrols gate:", "VALID" if valid else "FAILED -> VMS labels not interpreted")
    for k, p in DL.items(): b = bits_saved(p); OUT[k]["bits"] = b; print(f"{k}: (prefix,suffix) unigram {b['h_unigram']:.2f} bits/word, given previous two {b['h_ctx2']:.2f}; saved {b['saved_bits_per_word']:.2f} bits/word = {b['saved_bits_per_page']:.0f} bits/page")
    json.dump(OUT, open(D / "out_human_random.json", "w"), indent=1, default=float)

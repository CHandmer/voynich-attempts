"""Pre-registered compression ladder (NOTES.md). Incremental -> data/out_compress.json
usage: compress_ladder.py [--part fast|tf|hmm]"""
import sys, json, pathlib, math, subprocess, argparse, time
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import corpora, nospace
import longrange as LR
import os; OUT = R / ("data/out_compress" + os.environ.get("OUTSUF", "") + ".json")
def load(): return json.load(open(OUT)) if OUT.exists() else {}
def save(r): json.dump(r, open(OUT, "w"), indent=1)
def unigram(d):
    c = Counter(d["train"]); n = sum(c.values()); V = set(d["train"] + d["test"])
    return -np.mean([math.log2((c[ch] + 0.5) / (n + 0.5 * len(V))) for ch in d["test"]])
def compressors(d):
    out = {}
    for name, cmd in (("xz", ["xz", "-9e", "-c"]), ("zstd", ["zstd", "-19", "--ultra", "-c"]), ("bzip2", ["bzip2", "-9", "-c"])):
        sz = lambda s: len(subprocess.run(cmd, input=s.encode(), capture_output=True).stdout)
        out[name] = (sz(d["train"] + d["test"]) - sz(d["train"])) * 8 / len(d["test"])
    return out
def space_restore(S, k=4):
    """bits per glyph-gap to restore spaces in stream N, given k glyphs either side (hierarchical smoothing)."""
    def gaps(text):
        out = []
        for line in text.split("\n"):
            g = line.replace(" ", ""); labs = []; j = 0
            for i, ch in enumerate(line):
                if ch == " ": continue
                if i + 1 < len(line) and line[i + 1] != " " or i + 1 == len(line): labs.append(0)
                else: labs.append(1)
            labs = labs[:-1]   # gaps between consecutive glyphs of the line
            pad = "^" * k + g + "$" * k
            for p, y in enumerate(labs):
                out.append((pad[p + 1:p + 1 + k], pad[p + 1 + k:p + 1 + 2 * k], y))
        return out
    tr, te = gaps(S["train"]), gaps(S["test"])
    cnt = [defaultdict(lambda: [0, 0]) for _ in range(k + 1)]
    for l, r, y in tr:
        for j in range(k + 1): cnt[j][(l[k - j:], r[:j])][y] += 1
    base = sum(y for *_, y in tr) / len(tr)
    def p(l, r):
        q = base
        for j in range(k + 1):
            c = cnt[j].get((l[k - j:], r[:j]))
            if c: q = (c[1] + 2 * q) / (sum(c) + 2)
        return q
    b = -np.mean([math.log2(p(l, r) if y else 1 - p(l, r)) for l, r, y in te])
    h0 = -(base * math.log2(base) + (1 - base) * math.log2(1 - base))
    return dict(bits_per_gap=float(b), marginal_bits_per_gap=float(h0), space_rate=base, gaps=len(te))
def enc_all(d):
    V = sorted(set("".join(d.values()))); ix = {c: i for i, c in enumerate(V)}
    return V, {k: [ix[c] for c in v] for k, v in d.items()}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="fast"); ap.add_argument("--only", default=""); a = ap.parse_args()
    C = corpora(); res = load(); only = set(x for x in a.only.split(",") if x)
    for name, S in C.items():
        if only and name not in only: continue
        streams = {"S": S, "N": nospace(S)}; r = res.setdefault(name, {})
        if a.part == "fast":
            for st, d in streams.items():
                rr = r.setdefault(st, {}); rr["test_glyphs"] = len(d["test"]); rr["unigram"] = unigram(d)
                rr["kn"] = {n: LR.KN(d["train"], n).bpc(d["test"], prefix=d["train"][-(n - 1):] if n > 1 else "") for n in range(2, 11)}
                rr["compressors"] = compressors(d)
            r["space_restore"] = space_restore(S)
            save(res); print(name, "S kn", {n: round(v, 3) for n, v in r["S"]["kn"].items()}, "\n  N kn", {n: round(v, 3) for n, v in r["N"]["kn"].items()},
                             "\n  comp N", {k: round(v, 3) for k, v in r["N"]["compressors"].items()}, "\n  space", r["space_restore"], flush=True)
        if a.part == "tf":
            for st, d in streams.items():
                t0 = time.time(); runs = [LR.transformer_bpc(d["train"], d["val"], d["test"], seed=s)["test"] for s in range(2)]
                r.setdefault(st, {})["tf"] = runs; save(res); print(name, st, "tf", [round(x, 4) for x in runs], round(time.time() - t0), "s", flush=True)
        if a.part == "hmm":
            from vms import hmm
            for st, d in streams.items():
                V, E = enc_all(d); hh = r.setdefault(st, {}).setdefault("hmm", {})
                for K in (2, 4, 8, 16, 32, 64, 128):
                    if str(K) in hh: continue
                    best = None
                    for seed in range(2):
                        m, v = hmm.fit(E["train"], E["val"], len(V), K, seed=seed, steps=1500, lr=0.05 if K <= 32 else 0.03)
                        if best is None or v < best[0]: best = (v, hmm.bits(m, E["test"]), m)
                    hh[str(K)] = dict(val=best[0], test=best[1])
                    import torch; torch.save({"state": best[2].state_dict(), "V": V}, R / f"data/hmm_{name.replace(' ', '_')}_{st}_{K}.pt")
                    save(res); print(name, st, "K", K, "test", round(best[1], 4), flush=True)

"""Registered 2026-12-13 (NOTES, "which reordering model matches VMS word order"; Casey's Yoda question). CPU only.
Plants are degraded by 3 reordering models, each tuned to the VMS lag-1 excess MI at matched size; the untuned statistics (lag-2/3 excess MI,
line-position excess MI) are then compared with the VMS. -> reports/reorder_models.json"""
import sys, json, random, collections, math, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, sparse_key as SK, repeat_by_word as RB
R = MD.R; OUT = R / "reports/reorder_models.json"; SEEDS = 5
def mi_lag(lines, top, k):
    c = collections.Counter(); a = collections.Counter(); b = collections.Counter(); n = 0
    for l in lines:
        m = [w if w in top else "_" for w in l]
        for x, y in zip(m, m[k:]): c[(x, y)] += 1; a[x] += 1; b[y] += 1; n += 1
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items()) if n else 0.0
def mi_pos(lines, top):
    c = collections.Counter(); a = collections.Counter(); b = collections.Counter(); n = 0
    for l in lines:
        for i, w in enumerate(l):
            p = "F" if i == 0 else ("L" if i == len(l) - 1 else "M"); x = w if w in top else "_"; c[(x, p)] += 1; a[x] += 1; b[p] += 1; n += 1
    return sum(v / n * math.log2(v * n / (a[x] * b[p])) for (x, p), v in c.items())
def stats(lines, seed=0, S=5):
    lines = [l for l in lines if len(l) >= 2]; freq = collections.Counter(w for l in lines for w in l); top = {w for w, _ in freq.most_common(50)}; rng = random.Random(seed)
    sh = [[rng.sample(l, len(l)) for l in lines] for _ in range(S)]
    out = {f"E{k}": mi_lag(lines, top, k) - np.mean([mi_lag(s, top, k) for s in sh]) for k in (1, 2, 3)}
    out["Epos"] = mi_pos(lines, top) - np.mean([mi_pos(s, top) for s in sh]); return out
def m_shuffle(lines, q, rng): return [rng.sample(l, len(l)) if rng.random() < q else list(l) for l in lines]
def m_local(lines, r, rng):
    out = []
    for l in lines:
        l = list(l)
        for _ in range(int(round(r * len(l)))):
            if len(l) > 1: i = rng.randrange(len(l) - 1); l[i], l[i + 1] = l[i + 1], l[i]
        out.append(l)
    return out
def m_chunks(lines, q, rng, L=2.5):
    out = []
    for l in lines:
        if rng.random() >= q: out.append(list(l)); continue
        ch, i = [], 0
        while i < len(l):
            n = 1
            while rng.random() < 1 - 1 / L: n += 1
            ch.append(l[i:i + n]); i += n
        rng.shuffle(ch); out.append([w for c in ch for w in c])
    return out
MODELS = {"line_shuffle": (m_shuffle, np.linspace(0, 1, 21)), "local_swaps": (m_local, np.linspace(0, 3, 31)),
          "chunks_L2.5": (m_chunks, np.linspace(0, 1, 21)), "chunks_L4": (lambda l, q, r: m_chunks(l, q, r, 4), np.linspace(0, 1, 21))}
if __name__ == "__main__":
    vlines = [l for p in RB.load(R / "data/raw/ZL3b-n.txt").values() for l in p]; res = {}
    for spec, ls in SK.PLANTS:
        P0, _ = MD.plant(spec, "one-to-one", 5); lines = [l for k in sorted(P0) for l in P0[k]]; ntok = sum(map(len, lines))
        vs = []
        for s in range(SEEDS):   # VMS at matched size: random contiguous runs of lines
            r = random.Random(100 + s); st = r.randrange(len(vlines)); sub, n = [], 0
            while n < ntok: l = vlines[(st + len(sub)) % len(vlines)]; sub.append(l); n += len(l)
            vs.append(stats(sub, s))
        V = {k: (float(np.mean([v[k] for v in vs])), float(np.std([v[k] for v in vs]))) for k in vs[0]}
        row = {"ntok": ntok, "vms": V, "models": {}}
        for nm, (fn, grid) in MODELS.items():
            g = [(p, stats(fn(lines, p, random.Random(7)), 0)["E1"]) for p in grid]; p = min(g, key=lambda x: abs(x[1] - V["E1"][0]))[0]
            st = [stats(fn(lines, p, random.Random(7 + s)), s) for s in range(SEEDS)]
            M = {k: (float(np.mean([x[k] for x in st])), float(np.std([x[k] for x in st]))) for k in st[0]}
            z = {k: (M[k][0] - V[k][0]) / math.hypot(M[k][1], V[k][1], 1e-9) for k in ("E2", "E3", "Epos")}
            row["models"][nm] = dict(param=round(float(p), 3), stats=M, z_vs_vms=z, dist=round(float(math.sqrt(z["E2"] ** 2 + z["E3"] ** 2)), 2))
            print(spec, nm, row["models"][nm]["param"], {k: round(v[0], 4) for k, v in M.items()}, "VMS", {k: round(v[0], 4) for k, v in V.items()}, "z", {k: round(v, 1) for k, v in z.items()}, flush=True)
        res[spec] = row; json.dump(res, open(OUT, "w"), indent=1)
    res["best_by_lag_profile"] = {s: min(res[s]["models"], key=lambda m: res[s]["models"][m]["dist"]) for s, _ in SK.PLANTS}
    json.dump(res, open(OUT, "w"), indent=1); print("BEST", res["best_by_lag_profile"])

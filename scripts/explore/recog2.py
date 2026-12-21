"""Registered 2026-12-12 (NOTES, "blind-reader recognition controls"). Builds 26 blinded decoded passages -> data/recog2/passages/<id>.txt,
answer key data/recog2/answer_key.json (never shown to judges)."""
import sys, json, random, collections, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, sparse_key as SK
R = MD.R; OUT = R / "data/recog2"; (OUT / "passages").mkdir(parents=True, exist_ok=True); NB = 4; BLOCK = 8
def band_key(types, truth, f, rng):
    bands = [types[i:i + 5] for i in range(0, 100, 5)]; tb = set(rng.sample(range(20), int(round(f * 20)))); k = {}
    for bi, b in enumerate(bands):
        v = [truth[t] for t in b]; k.update(zip(b, v if bi in tb else v[1:] + v[:1]))
    return k
def render(lines, key): return "\n".join(" ".join(key.get(t, "…") for t in l) for l in lines)
if __name__ == "__main__":
    rng = random.Random(12); items = []
    runs = []
    for spec, ls in SK.PLANTS:
        P, truth = MD.plant(spec, "one-to-one", 5); runs.append((spec, ls, SK.shuffle(P, 0.75), truth))
    lmL = MD.LM(MD.lm_tokens("Latin")); P = SK.shuffle(MD.nulls_text("Dstream"), 0.75)
    runs.append(("Dstream", "Latin", P, None))
    for spec, ls, P, truth in runs:
        fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]
        lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
        MD.MINC = 10; MD.SWAPS = 20; sol = MD.solve(P, lm, seed=5, truth=truth if truth else {t: "?" for t in fc}, keep_keys=True)
        bk = sol["keys"][sol["best_chain"]]; bk = {t: bk.get(t, rk[t]) for t in types}
        start = len(held) // 3; lines = held[start:start + NB * BLOCK]
        keys = [("rank_match", rk), ("bigram", bk)]
        if truth:
            keys += [("truth", {t: truth[t] for t in types}), ("band50", band_key(types, truth, 0.5, rng)), ("band25", band_key(types, truth, 0.25, rng)), ("band0", band_key(types, truth, 0.0, rng))]
        for nm, k in keys:
            share = None if not truth else round(sum(fc[t] for t in types if k[t] == truth[t]) / sum(fc[t] for t in types), 3)
            items.append(dict(plant=spec, key=nm, tw_share=share, text=render(lines, k)))
    rng.shuffle(items); ids = rng.sample(range(100, 1000), len(items)); ans = {}
    for i, it in zip(ids, items):
        (OUT / "passages" / f"P{i}.txt").write_text(it["text"]); ans[f"P{i}"] = {k: v for k, v in it.items() if k != "text"}
    json.dump(ans, open(OUT / "answer_key.json", "w"), indent=1); print(len(ans), "passages")

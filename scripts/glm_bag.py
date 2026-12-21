"""Like-for-like comparison (registered NOTES 2026-12-03 before running): CP5 averaged over K=8 refits, each on a random 80% of TRAIN pages
(sub-bagging, without replacement, so the page-fold cross-fitting of XB stays leak-free), same groups and lambdas as CP5. Per character,
true-char probabilities are averaged (a valid mixture, as for big4). VAL only.
Rule: if bagged CP5 beats single CP5 by >= 0.02 bits/word on val with page-bootstrap CI > 0, it becomes the checkpoint-6 candidate
(test once, judged against CP5 on test). Otherwise: averaging does not help the named model; the gap to big4 is transformer variance.
-> data/out_glm_bag.json"""
import sys, json, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
for g in ["PUL1", "PUL2", "XG", "XWA"]: lam[g] = 1e-4
groups = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
single = np.load(D / "glm_cp5_val_bits.npy").astype(float); probs = []
for k in range(8):
    f = D / f"glm_bag_{k}_val.npy"
    if not f.exists():
        rng = random.Random(100 + k); tr = list(P["train"]); sub = sorted(rng.sample(range(len(tr)), int(0.8 * len(tr))))
        Pk = dict(P); Pk["train"] = [tr[i] for i in sub]; b, e, _, sec = G.run_split(groups, Pk, lam, V); np.save(f, b); print("fit", k, round(sec), "s", flush=True)
    probs.append(2.0 ** -np.load(f).astype(float))
bag = -np.log2(np.mean(probs, axis=0)); e = G.stream(P["val"]); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
res = dict(single=G.per_word(single, e[2])[0], bag=G.per_word(bag, e[2])[0], members=[G.per_word(-np.log2(p), e[2])[0] for p in probs])
res["gain"] = res["single"] - res["bag"]; res["ci95"] = G.boot_diff(bag, single, sp, "X"); res["candidate_cp6"] = bool(res["gain"] >= 0.02 and res["ci95"][0] > 0)
print(json.dumps(res, indent=1)); json.dump(res, open(D / "out_glm_bag.json", "w"), indent=1)

"""Is there a nameable pocket left? (registered NOTES 2026-12-03, before running; advisor). Splits the gap between CP5 and the big4
ensemble on VAL into, per character:
  A = mean single-seed loss - big4 loss   (averaging; not a naming target)
  B = CP5 loss - mean single-seed loss    (what ONE transformer reliably knows that CP5 doesn't; two-sided)
  python scripts/glm_seedsplit.py train   retrain the 4 big4 seeds exactly as glm_floor.py (d=256, L=6, seeds 10-13, stop=test, eval=val),
                                          saving each seed's per-char bits (validity: seed means within 0.003 of glm_floor.log;
                                          ensemble within 0.003 bits/char of glm_floor_big4_val.npy)
  python scripts/glm_seedsplit.py map     two-sided map of B (and A), per val word, cells partition the total:
      glyph position in word (0..5+, sep), word index in line (0..4+), word new to page vs repeat, train frequency band of the word
      (0, 1-2, 3-9, 10+), line class (L/C/P/...). Page-bootstrap 95% CIs (1,000).
Rule: a POCKET is a cell whose B contribution is >= 0.02 bits per val word with CI lower bound > 0. Any pocket -> one new input aimed
at it (round 13, val, usual bar). No pocket -> 'rule-naming exhausted at this data size'; stop 0.01 probes.  -> data/out_glm_seedsplit.json"""
import sys, json, pathlib, random, numpy as np
from collections import defaultdict, Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
D = R / "data"
def train():
    import context_split as CS, dialect_label as DL
    from vms.streams import vms
    ref = vms(); d = DL.streams(); lab = {k: d[k][1] for k in ("train", "val", "test")}
    for s in range(4):
        f = D / f"glm_seed_big4_s{s}_val.npy"
        if f.exists(): continue
        r = CS.run(ref["train"], ref["test"], ref["val"], 10 + s, "full", per_char=True, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6)
        np.save(f, r["per_char"]); print("seed", s, round(r["test"], 4), flush=True)
    S = [np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)]; ens = -np.log2(np.mean([2.0 ** -x for x in S], axis=0))
    old = np.load(D / "glm_floor_big4_val.npy"); ok = ~np.isnan(old)
    print("ensemble", np.nanmean(ens), "saved", np.nanmean(old), "max|diff|", float(np.nanmax(np.abs(ens[ok] - old[ok]))), flush=True)
def boot(vals_by_page, nw_by_page, n=1000, seed=0):
    rng = random.Random(seed); pg = list(vals_by_page); out = []
    for _ in range(n):
        s = [rng.choice(pg) for _ in pg]; out.append(sum(vals_by_page[p] for p in s) / max(1, sum(nw_by_page[p] for p in s)))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
def map_():
    import glm as G
    P = G.load(); e = G.stream(P["val"]); text = e[0]
    S = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)], float); big = -np.log2(np.mean(2.0 ** -S, axis=0))   # retrained ensemble (deviation: per-char nondeterminism, see NOTES)
    cp5 = np.load(D / "glm_cp5_val_bits.npy").astype(float); ms = S.mean(0); A = ms - big; B = cp5 - ms; ok = ~np.isnan(big) & ~np.isnan(ms)
    tr = Counter(); te = G.stream(P["train"])
    for a, n, c, pi in te[2]: tr[te[0][a:a + n - 1]] += 1
    band = lambda k: "0" if k == 0 else "1-2" if k <= 2 else "3-9" if k <= 9 else "10+"
    keys = {k: np.zeros(len(text), object) for k in ("pos_in_word", "word_in_line", "new_or_repeat", "train_freq", "line_class")}
    page = np.zeros(len(text), int); wordpage = []; cur = None
    for a, n, c, pi in e[2]:
        if pi != cur: cur = pi; onpage = set(); wi = 0
        w = text[a:a + n - 1]
        if c != "L": wi = 0
        for j in range(n):
            i = a + j; page[i] = pi; keys["pos_in_word"][i] = "sep" if j == n - 1 else str(min(j, 5)); keys["word_in_line"][i] = str(min(wi, 4))
            keys["new_or_repeat"][i] = "repeat" if w in onpage else "new"; keys["train_freq"][i] = band(tr[w]); keys["line_class"][i] = c
        onpage.add(w); wi += 1; wordpage.append(pi)
    nwp = Counter(wordpage); nw = len(e[2]); res = dict(n_words=nw, totals=dict(A=float(A[ok].sum() / nw), B=float(B[ok].sum() / nw),
               cp5=float(cp5[ok].sum() / nw), single_mean=float(ms[ok].sum() / nw), big4=float(big[ok].sum() / nw)), cells={}, pockets=[])
    for kname, key in keys.items():
        cells = {}
        for cell in sorted(set(key[ok])):
            m = ok & (key == cell); vb = defaultdict(float); va = defaultdict(float)
            for i in np.where(m)[0]: vb[page[i]] += B[i]; va[page[i]] += A[i]
            for p in nwp: vb.setdefault(p, 0.0); va.setdefault(p, 0.0)
            cells[cell] = dict(B=float(B[m].sum() / nw), B_ci=boot(vb, nwp), A=float(A[m].sum() / nw), chars=int(m.sum()))
            if cells[cell]["B"] >= 0.02 and cells[cell]["B_ci"][0] > 0: res["pockets"].append(f"{kname}={cell}")
        res["cells"][kname] = cells; print(kname, json.dumps({k: (round(v["B"], 4), [round(x, 4) for x in v["B_ci"]], round(v["A"], 4)) for k, v in cells.items()}), flush=True)
    res["verdict"] = "pocket(s): round 13 aims at the largest" if res["pockets"] else "rule-naming exhausted at this data size"
    print(json.dumps(res["totals"]), res["pockets"], res["verdict"]); json.dump(res, open(D / "out_glm_seedsplit.json", "w"), indent=1)
if __name__ == "__main__":
    {"train": train, "map": map_}[sys.argv[1]]()

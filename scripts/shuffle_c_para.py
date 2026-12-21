"""Pre-registered (NOTES 2026-11-26): is the between-line order information paragraph-level? C_in vs C_x. -> data/out_shuffle_c_para.json. python -I."""
import sys, json, pathlib, random, math, time
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import shuffle_c_variants as SV, word_order_test as W, longrange as LR
import torch
DUTY = 1.15
class SlowAdamW(torch.optim.AdamW):
    """Sleeps DUTY x (time since the previous step) after each step: keeps the GPU share under ~50%."""
    _t = None
    def step(self, *a, **k):
        r = super().step(*a, **k); torch.cuda.synchronize(); now = time.time()
        if self._t is not None: time.sleep(DUTY * (now - self._t))
        self._t = time.time(); return r
torch.optim.AdamW = SlowAdamW   # longrange imports torch inside the function, so patch the module attribute
def para_ids(ls):
    pid, out = 0, []
    for i, (_, p) in enumerate(ls):
        if p and i > 0: pid += 1
        out.append(pid)
    return out
def variant(mode, seed):
    rng = random.Random(seed); out = []; moved = tot = 0
    for f, ls in SV.pages.items():
        nl = [list(w) for w, _ in ls]; pid = para_ids(ls)
        tot += sum(len(l) for l in nl)
        if len(set(pid)) >= 2:
            free = [i for i, (_, p) in enumerate(ls) if not p]
            slots = {}
            for li in free:
                for k in range(1, len(nl[li]) - 1): slots.setdefault(k, []).append(li)
            for k, lis in slots.items():
                if mode == "in":
                    for q in set(pid[li] for li in lis):
                        g = [li for li in lis if pid[li] == q]; vals = [nl[li][k] for li in g]; perm = vals[:]; rng.shuffle(perm)
                        for li, v, o in zip(g, perm, vals): nl[li][k] = v; moved += v is not o
                else:
                    vals = {li: nl[li][k] for li in lis}; order = lis[:]; rng.shuffle(order); used = set()
                    for li in order:
                        cand = [lj for lj in lis if pid[lj] != pid[li] and lj not in used]
                        if cand: lj = rng.choice(cand); used.add(lj); nl[li][k] = vals[lj]; moved += 1
                        else: nl[li][k] = vals[li]
                    # lines whose source was not used keep a value; duplicates are avoided by drawing each source once
        out.append((SV.sp(f), nl))
    return out, moved / tot
if __name__ == "__main__":
    prev = json.load(open(R / "data/out_word_order.json"))["VMS"]; o = np.array([x["tf_bits_per_word"] for x in prev["orig"]])
    res = {}
    for mode in ("in", "x"):
        runs, fs = [], []
        for s in range(3):
            c, f = variant(mode, 500 + s); fs.append(f); t0 = time.time(); runs.append(W.score(c, s)["tf_bits_per_word"])
            print(mode, s, "f", round(f, 3), "bits/word", round(runs[-1], 4), round(time.time() - t0), "s", flush=True)
        sh = np.array(runs); D = float(sh.mean() - o.mean()); sg = float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2)); f = float(np.mean(fs))
        res[mode] = dict(D=D, sigma=sg, f=f, d=D / f, sigma_d=sg / f, runs=runs)
        json.dump(res, open(R / "data/out_shuffle_c_para.json", "w"), indent=1)
    di, dx = res["in"]["d"], res["x"]["d"]; s = math.hypot(res["in"]["sigma_d"], res["x"]["sigma_d"])
    res["verdict"] = "paragraph-level" if (dx - di > 2 * s and di <= dx / 2) else ("line-level, not paragraph" if abs(dx - di) < 2 * s else "mixed")
    print("RESULT", {k: (v if isinstance(v, str) else {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items() if a != "runs"}) for k, v in res.items()}, flush=True)
    json.dump(res, open(R / "data/out_shuffle_c_para.json", "w"), indent=1)

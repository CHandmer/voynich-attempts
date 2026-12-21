"""POST-HOC: shuffle C variants on real VMS (see NOTES). -> data/out_shuffle_c_variants.json"""
import sys, json, pathlib, random, math, zlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from vms.ivtff import parse
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
def sp(f):
    if f in split0: return split0[f]
    r = zlib.crc32(f.encode()) % 7
    return "test" if r == 3 else "val" if r == 6 else "train"
pages = {}
for l in parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
    pages.setdefault(l.page, []).append((list(l.words), l.para_start))
def swap_slots(nl, idxs, rng):
    slots = {}
    for li in idxs:
        for k in range(1, len(nl[li]) - 1): slots.setdefault(k, []).append(li)
    for k, lis in slots.items():
        vals = [nl[li][k] for li in lis]; rng.shuffle(vals)
        for li, v in zip(lis, vals): nl[li][k] = v
def c_local(seed):
    rng = random.Random(seed); out = []
    for f, ls in pages.items():
        nl = [list(w) for w, _ in ls]; free = [i for i, (_, p) in enumerate(ls) if not p]
        i = 0
        while i < len(free) - 1:
            if free[i + 1] == free[i] + 1: swap_slots(nl, [free[i], free[i + 1]], rng); i += 2
            else: i += 1
        out.append((sp(f), nl))
    return out
def c_nopara(seed):
    rng = random.Random(seed); out = []
    for f, ls in pages.items():
        nl = [list(w) for w, _ in ls]; swap_slots(nl, [i for i, (_, p) in enumerate(ls) if not p], rng); out.append((sp(f), nl))
    return out
if __name__ == "__main__":
    orig_corpus = [(sp(f), [list(w) for w, _ in ls]) for f, ls in pages.items()]
    prev = json.load(open(R / "data/out_word_order.json"))["VMS"]
    o = np.array([x["tf_bits_per_word"] for x in prev["orig"]])
    # sanity: same corpus as the word-order test
    assert sum(len(l) for _, ls in orig_corpus for l in ls) == sum(len(l) for _, ls in W.vms_lines() for l in ls)
    res = {}
    for name, fn in (("C_local", c_local), ("C_nopara", c_nopara)):
        sh = np.array([W.score(fn(300 + s), s)["tf_bits_per_word"] for s in range(3)])
        res[name] = dict(D=float(sh.mean() - o.mean()), sigma=float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2)), runs=sh.tolist())
        print(f"{name}: D {res[name]['D']:+.3f} ± {res[name]['sigma']:.3f}   (D_A {prev['DA']:+.3f}, D_C {prev['DC']:+.3f})", flush=True)
    json.dump(res, open(R / "data/out_shuffle_c_variants.json", "w"), indent=1)

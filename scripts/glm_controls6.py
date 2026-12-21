"""Cipher control for the local glyph climate (advisor 2026-12-02; registered NOTES before running): own verbose + homophone Latin plant
(plants.stage4 recipe: 1-2 glyph groups, homophones for the commonest letters, 5% nulls; NOT the sealed bank), with the homophone choice
'sticky': with probability s the encoder reuses the last homophone it chose for that letter, else picks uniformly. s in 0, 0.5, 0.8, 0.95.
Same Latin Bible text and page/line layout as the Latin control; measure = glm_controls4.measure (PU1+PU2 added last). -> out_glm_controls6.json"""
import sys, json, random, pathlib
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import glm_controls2_lib as C, info_ledger as IL, plants as PL
from glm_controls4 import measure, BASE
lat = IL.get("wrap:bible:Latin"); words = [w for _, _, ls in lat for ws, _, _ in ls for w in ws]
def sticky_cipher(s, seed=4, homophones=12, k=3, nulls=0.05):
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words)); pool = PL._groups(rng)
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(homophones):
        for _ in range(k - 1): code[c].append(pool.pop())
    last = {}
    def enc_letter(c):
        if c in last and rng.random() < s: return last[c]
        g = rng.choice(code[c]); last[c] = g; return g
    out = {}
    for w in set(words): pass
    def enc(w):
        h = []
        for c in w:
            h += list(enc_letter(c))
            if rng.random() < nulls: h.append(rng.choice([20, 21]))
        return "".join(PL.A[x] for x in h)
    return [(p, sec, [([enc(w) for w in ws], ps, st) for ws, ps, st in ls]) for p, sec, ls in lat]
if __name__ == "__main__":
    res = {}
    for s in (0.0, 0.5, 0.8, 0.95):
        P = C.split(sticky_cipher(s)); res[f"sticky {s}"] = measure(P, BASE)
        print(f"sticky {s}", json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in res[f"sticky {s}"].items()}), flush=True)
    json.dump(res, open(C.D / "out_glm_controls6.json", "w"), indent=1)

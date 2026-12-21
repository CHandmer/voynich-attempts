"""DEV-only check (advisor 2026-12-02): is F5 a dial for edit size? Copiers whose substitutions replace two-glyph blocks with share b;
F5 by cipher cell. -> data/cc/v2_blockcheck.json"""
import sys, json, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import cc, cc2
GL = cc.GL
def copier_block(shape, b, rng, lay):
    pc, ms, back = rng.uniform(0.3, 0.7), rng.uniform(0.05, 0.3), rng.randint(1, 4)
    lex, T = cc.lexicon({"short": 5, "long": 10}[shape], 2000, rng); wts = np.array([1 / (r + 1) for r in range(len(lex))]); wts /= wts.sum(); nr = np.random.default_rng(rng.randrange(1 << 30))
    def mutate(w):
        w = list(w); i = 0
        while i < len(w):
            if rng.random() < ms:
                if rng.random() < b and i + 1 < len(w): w[i], w[i + 1] = rng.choice(GL[:20]), rng.choice(GL[:20]); i += 2; continue
                w[i] = rng.choice(GL[:20])
            i += 1
        return "".join(w)
    pages, n = [], 0
    for pg in lay:
        lines = []
        for ln in pg:
            new = []
            for wi in range(len(ln)):
                src = lines[-back:]
                w = mutate(rng.choice([x for l in src for x in l])) if src and rng.random() < pc else lex[int(nr.choice(len(lex), p=wts))]
                new.append(w)
            lines.append(new)
        pages.append(lines); n += sum(map(len, lines))
        if n >= 35000: break
    return pages
pt = cc.plaintext("bible"); out = {}
for shape in ("short", "long"):
    for b in (0.0, 0.5, 0.9, 1.0):
        v = [cc2.FEAT(copier_block(shape, b, random.Random(50 + s), cc.layout(pt, s)))["F5"] for s in range(2)]
        out[f"copier {shape} block {b}"] = v; print(shape, b, [round(x, 3) for x in v], flush=True)
F = json.load(open(cc.D / "v2_dev.json"))
for k in sorted({(r["shape"], r["route"]) for r in F if r.get("mech") == "cipher"}):
    v = [r["F5"] for r in F if r.get("mech") == "cipher" and (r["shape"], r["route"]) == k]; out[f"cipher {k}"] = [min(v), float(np.mean(v)), max(v)]; print("cipher", k, [round(x, 3) for x in out[f"cipher {k}"]])
json.dump(out, open(cc.D / "v2_blockcheck.json", "w"), indent=1)

"""Power for the Petersen/voynich.nu pairing (30 pairs), with OCR error: a planted label (a page-specific word of the matched herbal page)
survives as an exact match only with probability a (label read exactly right); otherwise it becomes a random pharma label word.
Scenarios a = 1.0, 0.6 (our exact-read rate on hapax text words), 0.4 (pessimistic for faint labels). Also N = 30 and a 20-pair subset."""
import sys, json, random, numpy as np, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
sys.argv = [sys.argv[0], str(R / "data/pharma/pharma_labels.json")]
import pharma_herbal_power as PH
U = [p for p in json.load(open(R / "data/pharma/petersen_pairs.json"))["pairs"] if p["use"]]; PAGES = [p["herbal_canvas"] for p in U]
rng = random.Random(3)
for n in (30, 20):
    pg_list = PAGES[:n]
    for a in (1.0, 0.6, 0.4):
        for f in (0.0, 0.2, 0.3, 0.5):
            for e in (0.0, 0.25):
                ps = []
                for rep in range(150):
                    items = []
                    for pg in pg_list:
                        plant = rng.random() < f and PH.NAMES[pg]
                        w = rng.choice(PH.NAMES[pg]) if plant and rng.random() < a else rng.choice(PH.LAB)
                        items.append((w, rng.choice(PH.HP) if rng.random() < e else pg))
                    ps.append(PH.test(items, 300, rng)[1])
                ps = np.array(ps)
                print(f"N={n} a={a:.1f} f={f:.1f} wrong={e:.2f}: power(p<0.01) {np.mean(ps < 0.01):.2f}  P(p>0.2) {np.mean(ps > 0.2):.2f}", flush=True)

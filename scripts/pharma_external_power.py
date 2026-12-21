"""Power for the external-pairing version (Knowles 2020 list + Zandbergen f37v pair): fixed herbal page list, alpha 0.01, statistic and null as
pre-registered (idf-weighted exact match; permutation of herbal assignment). Uses pharma_herbal_power's helpers."""
import sys, random, numpy as np, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
_A = sys.argv[:]; sys.argv = [sys.argv[0], sys.argv[1]]
import pharma_herbal_power as PH
PAGES = [int(x) for x in _A[2].split(",")] if len(_A) > 2 else [21, 61, 74, 86, 107, 15, 101, 34, 104, 32, 87, 4, 33, 6, 74, 65, 73]
rng = random.Random(1)
for f in (0.0, 0.1, 0.2, 0.3):
    for e in (0.0, 0.25):
        ps = []
        for rep in range(150):
            items = []
            for pg in PAGES:
                w = rng.choice(PH.NAMES[pg]) if (rng.random() < f and PH.NAMES[pg]) else rng.choice(PH.LAB)
                items.append((w, rng.choice(PH.HP) if rng.random() < e else pg))
            ps.append(PH.test(items, 300, rng)[1])
        print(f"N={len(PAGES)} f={f:.1f} wrong pairs {e:.2f}: power(alpha 0.01) {np.mean(np.array(ps) < 0.01):.2f}  size-like p<0.05 {np.mean(np.array(ps) < 0.05):.2f}", flush=True)

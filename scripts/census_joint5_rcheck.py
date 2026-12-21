"""Registered 2026-12-04 (NOTES): does copy rate drive W9 in Dhab5? Fitted settings, r x m grid, seeds 301-302."""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census_joint5 as J5, w9_cipher_plants as W
J5.setup(); J5.P.update(a=1.5, g=0.7, b=1, beta=1); out = []
for r in (0, 0.05, 0.3, 1):
    for m in (0.25, 1):
        J5.P.update(r=r, m=m)
        for sd in (301, 302):
            t = J5.gen(sd); row = dict(r=r, m=m, seed=sd, cov=W.cov(t), **{k: J5.ev(t, k, sd) for k in ("W9", "W9b", "W1", "W7")})
            out.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
json.dump(out, open(R / "reports/census_joint5_rcheck.json", "w"), indent=1)
print("DONE", flush=True)

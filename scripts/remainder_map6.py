"""Post-checkpoint-6 remap (2026-12-14), val HALF A only, saved arrays: CP6 - big4 per target glyph x position (ahead/behind separately),
by cache state, and the share on the page-tracking alternations (ch/sh choice, k/t choice). -> reports/remainder_map6.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); S = e[0]
tf = np.load(D / "glm_floor_big4_val.npy"); c6 = np.load(D / "glm_cp6_val_bits.npy")
sp = [s for s in e[2] if s[3] % 2 == 0 and not np.isnan(tf[s[0]:s[0] + s[1]]).any()]; N = len(sp)
seen = {}; cells = {}; state_tot = {}; alt = {}
pp = None; page = set()
for a, n, c, pi in e[2]:
    if pi != pp: page = set(); pp = pi
    w = S[a:a + n - 1]; st = "seen" if w in page else "new"; page.add(w)
    if (a, n, c, pi) not in set() and pi % 2 == 0 and not np.isnan(tf[a:a + n]).any():
        lf = S[a + n - 1] == "\n"
        for j in range(n):
            d = float(c6[a + j] - tf[a + j]); sep = j == n - 1
            ch = "SEP" if sep else S[a + j]; pos = "sep" if sep else str(min(j, 5))
            k = ("LF" if lf else "mid", st, "sep" if sep else "in")
            state_tot[k] = state_tot.get(k, 0) + d
            if not sep and not lf:
                cells.setdefault((ch, pos), []).append(d)
                nxt = S[a + j + 1] if j + 1 < n - 1 else ""
                if ch in "cs" and nxt == "h": ak = "ch/sh choice"
                elif ch in "kt": ak = "k/t choice"
                elif ch in "pf": ak = "p/f choice"
                else: ak = "other"
                alt.setdefault((st, ak), []).append(d)
res = {"n_words": N, "by_state": {"/".join(k): round(v / N, 4) for k, v in sorted(state_tot.items())}}
tot_in = sum(np.sum(v) for v in cells.values())
rows = sorted(((k, np.sum(v) / N, len(v), np.mean(v)) for k, v in cells.items()), key=lambda x: -x[1])
res["top_behind"] = [dict(glyph=k[0], pos=k[1], bits_per_word=round(b, 4), n=m, mean=round(mu, 3)) for k, b, m, mu in rows[:12]]
res["top_ahead"] = [dict(glyph=k[0], pos=k[1], bits_per_word=round(b, 4), n=m, mean=round(mu, 3)) for k, b, m, mu in rows[-6:]]
res["alternations"] = {f"{s}/{a}": dict(n=len(v), bits_per_word=round(np.sum(v) / N, 4), mean=round(float(np.mean(v)), 3)) for (s, a), v in sorted(alt.items())}
res["in_word_mid_total"] = round(tot_in / N, 4)
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/remainder_map6.json", "w"), indent=1)

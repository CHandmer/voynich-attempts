"""Descriptive 2026-12-14 (NOTES): where in the line CP6's remaining gap to big4 sits (val half A)."""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); S, F, SP = G.stream(P["val"]); c6 = np.load(D / "glm_cp6_val_bits.npy")
Sd = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)]); bg = -np.log2(np.mean(2.0 ** -Sd, axis=0))
rows = []
for a, n, c, pi in SP:
    if pi % 2 or np.isnan(bg[a:a + n]).any(): continue
    rec = F[a]; wi = rec[2]; last = S[a + n - 1] == "\n"; plen = rec[10]
    rows.append(dict(gap=float(c6[a:a + n].sum() - bg[a:a + n].sum()), wi=min(wi, 6), last=last, cls=c, n1=n - 1, first_line=plen is None,
                     sepgap=float(c6[a + n - 1] - bg[a + n - 1]), ingap=float(c6[a:a + n - 1].sum() - bg[a:a + n - 1].sum())))
N = len(rows); tot = sum(r["gap"] for r in rows)
def cut(name, f):
    out = {}
    for r in rows: k = str(f(r)); o = out.setdefault(k, [0, 0.0, 0.0, 0.0]); o[0] += 1; o[1] += r["gap"]; o[2] += r["ingap"]; o[3] += r["sepgap"]
    return {k: dict(words=v[0], gap_per_word=round(v[1] / v[0], 3), share_of_gap=round(v[1] / tot, 3), in_word=round(v[2] / v[0], 3), separator=round(v[3] / v[0], 3)) for k, v in sorted(out.items())}
res = dict(words=N, gap_per_word=tot / N, by_word_index=cut("wi", lambda r: r["wi"] if not r["last"] else "last"),
           by_line_type=cut("cls", lambda r: {"P": "para-first line, first word", "C": "other line, first word", "L": "not first word"}[r["cls"]]),
           by_page_first_line=cut("fl", lambda r: "page's first line" if r["first_line"] else "later line"),
           by_length=cut("len", lambda r: min(r["n1"], 9)))
json.dump(res, open(R / "reports/remainder_lineprofile.json", "w"), indent=1)
print(json.dumps(res, indent=0)[:3500])

"""Advisor follow-up (NOTES 2026-11-22): (a) genre texts (recipes, glossaries, charms, herbals) against the per-dialect references, size-matched;
(b) within-page word shuffle of ZL held-out pages as a null for the G12/G13 comparison. -> data/out_robust_genre_null.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import invariant_recheck as IR, genre_wordorder as GW
from vms.battery_inv import battery_inv, INVU
if __name__ == "__main__":
    RC = json.load(open(D / "out_robust_checks.json")); OUT = {"genre": {}}
    man = json.load(open(D / "corpora/genre/manifest.json")); items = {}
    for e in man:
        f = D / "corpora/genre" / f"{e['code']}.txt"
        if f.exists(): items[f"[{e['genre']}] {e['code']}"] = GW.items_of(e["code"], text=f.read_text(encoding="utf-8"), cap=10 ** 9)
    for d in ("A", "B"):
        X = RC[f"dialect_{d}"]; IR.N = X["tokens"]; ref, tol = X["ref"], X["tol"]
        ok_len = {k: v for k, v in items.items() if sum(map(len, v)) >= 0.9 * IR.N}; short = sorted(set(items) - set(ok_len))
        with ProcessPoolExecutor(8) as ex: out = list(ex.map(IR.job, [(k, "items", v) for k, v in ok_len.items()]))
        res = {n: dict(tokens=t, stats=st, inside=[k for k in INVU if abs(st[k] - ref[k]) <= tol[k]]) for n, t, st in out}
        print(f"== dialect {d} ({IR.N} tokens): {len(res)} genre texts comparable; too short: {short}")
        for n, r in sorted(res.items(), key=lambda x: -len(x[1]["inside"])): print(f"   {n[:44]:44s} {r['tokens']:6d} {len(r['inside'])}/6 {r['inside']}")
        OUT["genre"][d] = dict(res=res, too_short=short)
    import shuffle_c_variants as SV
    real = {f: [l for l, _ in ls] for f, ls in SV.pages.items() if SV.sp(f) != "train"}
    zl_ref, ztol = RC["ZL_ref"], RC["ZL_tol"]; S = []
    for s in range(3):
        rng = random.Random(s); sh = {}
        for f, v in real.items():
            ws = [w for l in v for w in l]; rng.shuffle(ws); it = iter(ws); sh[f] = [[next(it) for _ in l] for l in v]
        S.append(battery_inv(sh, seed=s))
    st = {k: float(np.mean([x[k] for x in S])) for k in INVU}; ok = [k for k in INVU if abs(st[k] - zl_ref[k]) <= ztol[k]]
    strict = [k for k in ok if k != "S10_redup" or abs(st[k] - zl_ref[k]) <= 0.001]
    g = {n: RC[n] for n in ("G12", "G13")}
    print("\n== null for G12/G13: ZL held-out pages, words shuffled within page")
    print("   ZL held-out", {k: round(zl_ref[k], 4) for k in INVU}); print("   tolerance  ", {k: round(ztol[k], 4) for k in INVU})
    print(f"   page shuffle {len(ok)}/6 {ok}", {k: round(st[k], 4) for k in INVU})
    for n, r in g.items():
        s10 = abs(r["stats"]["S10_redup"] - zl_ref["S10_redup"]) <= 0.001
        print(f"   {n} {len(r['inside'])}/6 {r['inside']} | with S10 at +-0.001: {len([k for k in r['inside'] if k != 'S10_redup' or s10])}/6")
    OUT["page_shuffle_null"] = dict(stats=st, inside=ok)
    json.dump(OUT, open(D / "out_robust_genre_null.json", "w"), indent=1)

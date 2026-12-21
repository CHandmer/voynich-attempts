"""Advisor item 3 (2026-12-14): knowledge or averaging? Val half A, saved arrays: CP6 vs single big4 seeds (retrained, glm_seed_big4_s*_val)
and vs their 4-seed ensemble, per cell; averaging gain = mean single - ensemble. -> reports/remainder_avg_ctx.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); S = e[0]
c6 = np.load(D / "glm_cp6_val_bits.npy"); seeds = [np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)]
ens = -np.log2(np.mean([2.0 ** -x for x in seeds], axis=0)); single = np.mean(seeds, axis=0)
ok = ~np.isnan(ens)
cells = {}; N = 0; pp = None; seen = set()
for a, n, c, pi in e[2]:
    if pi != pp: seen = set(); pp = pi
    w = S[a:a + n - 1]; new = w not in seen; seen.add(w)
    if pi % 2 or not ok[a:a + n].all(): continue
    N += 1; lf = S[a + n - 1] == "\n"
    for j in range(n):
        if j == n - 1: k = "sep/" + ("linefinal" if lf else "space")
        else:
            last = "^" if j == 0 else S[a + j - 1]
            alt = last in set("pf^lytkr") | set("yolc^")   # CONTEXT-defined (not outcome-defined): positions where a ch/sh or k/t choice is common (train share >= 5%)
            k = ("new" if new else "seen") + "/in/" + ("alt" if alt else "other") + ("/LF" if lf else "")
        cells.setdefault(k, []).append((c6[a + j], single[a + j], ens[a + j]))
res = {"n_words": N, "cells": {}}
for k, v in sorted(cells.items()):
    v = np.array(v); res["cells"][k] = dict(n=len(v), cp6_minus_single=round(float((v[:, 0] - v[:, 1]).sum() / N), 4), cp6_minus_ens=round(float((v[:, 0] - v[:, 2]).sum() / N), 4),
                                         averaging_gain=round(float((v[:, 1] - v[:, 2]).sum() / N), 4))
tot = np.array([x for v in cells.values() for x in v])
res["total"] = dict(cp6_minus_single=round(float((tot[:, 0] - tot[:, 1]).sum() / N), 4), cp6_minus_ens=round(float((tot[:, 0] - tot[:, 2]).sum() / N), 4), averaging_gain=round(float((tot[:, 1] - tot[:, 2]).sum() / N), 4))
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/remainder_avg_ctx.json", "w"), indent=1)

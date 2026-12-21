"""
Phase 8A: Pre-Registered Tests 8.1 & 8.2
  - Test 8.1: Exact driver of Currier B's residual I_CV(K=32) and k2 > k1 even/odd oscillation
      (a) Micro-gap re-merging (d.aiin, s.aiin, r.aiin, r.ain, or.aiin, ar.aiin, o.l, o.r, l.k* + no-comma check)
      (b) 4-state {q?, -y?} rhythmic transition matrix T4 + eigenvalues + surrogate streams
      (c) Full (first_char, last_char) shape-sequence surrogate stream
      (d) Lag-2 vs Lag-1 morphological match attribution (same_q, same_y, same_bench, same_core, same_affix)
  - Test 8.2: Codicological Vocalism Trajectory (V_e, V_eo, V_edy) across Quires ($Q), Folios & Hands ($H)
      (a) Per-quire and per-hand table across all 20 quires
      (b) Spearman monotonicity tests within H1_Herbal, H1_All, H2_All, H3_Stars
      (c) Kruskal-Wallis & eta^2 within-quire clustering tests (flagging discrete vs continuous & out-of-order quires!)
      (d) Bifolio-level check in Hand 1 Herbal (are high-V_eo folios clustered by quire or scattered?)
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase8a_results.json.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import kruskal, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, parse_ivtff
from phase1_fingerprint import cv_cluster_bigram_mi, order_damage_word_level
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import norm_lev
from phase4b_showdown import boundary_char_mi

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 8.1: Currier B Residual I_CV & k2 > k1 Driver
# ---------------------------------------------------------------------------

def merge_micro_gaps_in_line(words: List[str]) -> List[str]:
    """Re-merge the exact calligraphic micro-gap pairs identified in Test 7.1."""
    out: List[str] = []
    i = 0
    L = len(words)
    while i < L:
        if i + 1 < L:
            u, v = words[i], words[i + 1]
            if (u in ("d", "s", "r", "or", "ar") and v in ("aiin", "ain", "aiir", "air")) or (
                u == "o" and v in ("l", "r")
            ) or (u == "l" and v.startswith("k")) or (u == "s" and v == "y"):
                out.append(u + v)
                i += 2
                continue
        out.append(words[i])
        i += 1
    return out


def state4(w: str) -> str:
    q = "Q" if w.startswith("q") else "nQ"
    y = "Y" if w.endswith("y") else "nY"
    return f"{q}_{y}"


def eval_lag1_8_and_icv(
    pages: List[Tuple[str, str, List[List[str]]]],
    n_shuffles: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    rng = random.Random(seed)
    lev_cache: Dict[Tuple[str, str], float] = {}

    def _d(u: str, v: str) -> float:
        key = (u, v) if u <= v else (v, u)
        val = lev_cache.get(key)
        if val is None:
            val = norm_lev(u, v)
            lev_cache[key] = val
        return val

    page_seqs = [[w for ln in lns for w in ln] for _, _, lns in pages if sum(len(ln) for ln in lns) >= 35]
    all_w = [w for s in page_seqs for w in s]
    cvm = cv_cluster_bigram_mi(all_w, ks=(16, 32), block_size=400, seed=seed)
    od = order_damage_word_level(all_w, block_size=250, n_shuffles=3, seed=seed)
    bmi = boundary_char_mi(all_w, seed=seed)

    # Pre-generate within-page shuffles
    shuf_pages = []
    for _ in range(n_shuffles):
        sp = []
        for s in page_seqs:
            c = list(s)
            rng.shuffle(c)
            sp.append(c)
        shuf_pages.append(sp)

    lags = {}
    for k in range(1, 9):
        odist = [
            _d(s[i], s[i + k])
            for s in page_seqs
            for i in range(len(s) - k)
            if s[i] != s[i + k]
        ]
        m_obs = float(np.mean(odist))
        nmeans = [
            float(np.mean([_d(s[i], s[i + k]) for s in sp for i in range(len(s) - k) if s[i] != s[i + k]]))
            for sp in shuf_pages
        ]
        mu, sd = float(np.mean(nmeans)), float(np.std(nmeans, ddof=1))
        lags[f"k{k}"] = {"diff": round(m_obs - mu, 4), "z": round((m_obs - mu) / max(1e-9, sd), 2)}

    return {
        "N": len(all_w),
        "I_CV_K16": cvm["mi_K16"],
        "I_CV_K32": cvm["mi_K32"],
        "delta_local": od["delta_local"],
        "MI_bnd_all": bmi["mi_boundary_all"],
        "MI_bnd_ex30": bmi["mi_boundary_excl30"],
        "lags": lags,
        "k2_minus_k1": round(lags["k2"]["diff"] - lags["k1"]["diff"], 4),
    }


def make_shape_surrogate(
    pages: List[Tuple[str, str, List[List[str]]]],
    shape_fn,
    within_page: bool = False,
    seed: int = 42,
) -> List[Tuple[str, str, List[List[str]]]]:
    """
    Preserve the EXACT sequence of `shape_fn(w)` tokens while randomly permuting word
    identities within each shape stratum (either globally across section or strictly within each page!).
    """
    rng = random.Random(seed)
    if within_page:
        out = []
        for fid, sec, lns in pages:
            pools: Dict[object, List[str]] = defaultdict(list)
            for ln in lns:
                for w in ln:
                    pools[shape_fn(w)].append(w)
            for k in pools:
                rng.shuffle(pools[k])
            ptrs = {k: 0 for k in pools}
            nlns = []
            for ln in lns:
                nln = []
                for w in ln:
                    sh = shape_fn(w)
                    nln.append(pools[sh][ptrs[sh]])
                    ptrs[sh] += 1
                nlns.append(nln)
            out.append((fid, sec, nlns))
        return out
    else:
        pools = defaultdict(list)
        for _, _, lns in pages:
            for ln in lns:
                for w in ln:
                    pools[shape_fn(w)].append(w)
        for k in pools:
            rng.shuffle(pools[k])
        ptrs = {k: 0 for k in pools}
        out = []
        for fid, sec, lns in pages:
            nlns = []
            for ln in lns:
                nln = []
                for w in ln:
                    sh = shape_fn(w)
                    nln.append(pools[sh][ptrs[sh]])
                    ptrs[sh] += 1
                nlns.append(nln)
            out.append((fid, sec, nlns))
        return out


def lag2_vs_lag1_attribution(
    pages: List[Tuple[str, str, List[List[str]]]], seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Attribute WHY non-identical words at lag 2 are closer than at lag 1 in Currier B!
    Compare match rates of morphological features at k=1, k=2, k=3 vs within-page shuffle:
      - same_first_char, same_last_char, same_q, same_y, same_bench (ch/sh),
        same_MDL_prefix, same_MDL_core, same_MDL_suffix, same_4state!
    """
    rng = random.Random(seed)
    page_seqs = [[w for ln in lns for w in ln] for _, _, lns in pages if sum(len(ln) for ln in lns) >= 35]

    feats = [
        ("same_q_prefix", lambda a, b: a.startswith("q") == b.startswith("q") and a.startswith("q")),
        ("same_y_end", lambda a, b: a.endswith("y") and b.endswith("y")),
        ("same_4state", lambda a, b: state4(a) == state4(b)),
        ("same_first_ch", lambda a, b: a[0] == b[0]),
        ("same_last_ch", lambda a, b: a[-1] == b[-1]),
        ("same_bench", lambda a, b: ("ch" in a or "sh" in a) and ("ch" in b or "sh" in b)),
        ("same_MDL_P", lambda a, b: seg_map[a][0] == seg_map[b][0] and seg_map[a][0] != ""),
        ("same_MDL_C", lambda a, b: seg_map[a][1] == seg_map[b][1]),
        ("same_MDL_S", lambda a, b: seg_map[a][2] == seg_map[b][2] and seg_map[a][2] != ""),
    ]

    # Single null baseline from 10 within-page shuffles
    shuf_seqs = []
    for _ in range(10):
        for s in page_seqs:
            c = list(s)
            rng.shuffle(c)
            shuf_seqs.append(c)

    out: Dict[str, Dict[str, float]] = {}
    for fname, fn in feats:
        # Null rate (non-identical pairs at lag 1 in shuffled pages)
        n_hit = n_tot = 0
        for s in shuf_seqs:
            for i in range(len(s) - 1):
                if s[i] != s[i + 1]:
                    n_tot += 1
                    if fn(s[i], s[i + 1]):
                        n_hit += 1
        null_r = n_hit / max(1, n_tot)
        row = {"null_rate": round(null_r, 4)}
        for k in (1, 2, 3, 4):
            h = t = 0
            for s in page_seqs:
                for i in range(len(s) - k):
                    if s[i] != s[i + k]:
                        t += 1
                        if fn(s[i], s[i + k]):
                            h += 1
            obs_r = h / max(1, t)
            row[f"k{k}_diff"] = round(obs_r - null_r, 4)
            row[f"k{k}_ratio"] = round(obs_r / max(1e-6, null_r), 3)
        out[fname] = row
    return out


# ---------------------------------------------------------------------------
# Test 8.2: Codicological Vocalism Trajectory Across Quires, Folios & Hands
# ---------------------------------------------------------------------------

def compute_folio_vocalism(words: Sequence[str]) -> Dict[str, float]:
    """
    Pre-registered 3-axis vocalism & suffix coordinate:
      - V_e:   count(e/ee immediately after {ch,sh,k,t}) / count(e/ee or o immediately after {ch,sh,k,t})
      - V_eo:  fraction of words containing 'eo' digraph
      - V_edy: count(words ending in edy/dy) / count(words ending in ol/or/edy/dy)
    """
    e_cnt = o_cnt = 0
    eo_w = 0
    edy_cnt = olor_cnt = 0
    for w in words:
        if "eo" in w:
            eo_w += 1
        for m in re.finditer(r"(?:ch|sh|k|t)(e+|o)", w):
            if m.group(1).startswith("e"):
                e_cnt += 1
            else:
                o_cnt += 1
        if w.endswith("edy") or w.endswith("dy"):
            edy_cnt += 1
        elif w.endswith("ol") or w.endswith("or"):
            olor_cnt += 1
    n = max(1, len(words))
    return {
        "n_tok": len(words),
        "V_e": round(e_cnt / max(1, e_cnt + o_cnt), 4),
        "V_eo": round(eo_w / n, 4),
        "V_edy": round(edy_cnt / max(1, edy_cnt + olor_cnt), 4),
    }


def codicological_vocalism_analysis(zl_folios, min_tokens: int = 40, seed: int = 42) -> Dict[str, object]:
    records = []
    for idx, f in enumerate(zl_folios):
        ws = f.paragraph_words()
        if len(ws) < min_tokens:
            continue
        voc = compute_folio_vocalism(ws)
        records.append(
            {
                "idx": idx,
                "fid": f.folio_id,
                "Q": f.quire,
                "I": f.section,
                "L": f.language,
                "H": f.hand,
                "n_tok": voc["n_tok"],
                "V_e": voc["V_e"],
                "V_eo": voc["V_eo"],
                "V_edy": voc["V_edy"],
            }
        )

    # 1. Per-Quire summary table (preserving physical quire order by first folio index!)
    by_q: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_q[r["Q"]].append(r)
    quire_order = sorted(by_q.keys(), key=lambda q: min(r["idx"] for r in by_q[q]))
    quire_table = []
    for q in quire_order:
        rs = by_q[q]
        hands = Counter(r["H"] for r in rs).most_common()
        secs = Counter(r["I"] for r in rs).most_common()
        langs = Counter(r["L"] for r in rs).most_common()
        quire_table.append(
            {
                "Q": q,
                "folios": f"{rs[0]['fid']}..{rs[-1]['fid']}",
                "n_folios": len(rs),
                "hands": dict(hands),
                "sections": dict(secs),
                "langs": dict(langs),
                "mean_V_e": round(float(np.mean([r["V_e"] for r in rs])), 4),
                "sd_V_e": round(float(np.std([r["V_e"] for r in rs])), 4),
                "mean_V_eo": round(float(np.mean([r["V_eo"] for r in rs])), 4),
                "mean_V_edy": round(float(np.mean([r["V_edy"] for r in rs])), 4),
            }
        )

    # 2. Monotonicity tests (Spearman rho vs folio index) + Quire clustering (Kruskal-Wallis & eta^2)
    rng = random.Random(seed)
    groups = {
        "H1_Herbal": [r for r in records if r["H"] == "1" and r["I"] == "H"],
        "H1_All": [r for r in records if r["H"] == "1"],
        "H2_Herbal": [r for r in records if r["H"] == "2" and r["I"] == "H"],
        "H2_All": [r for r in records if r["H"] == "2"],
        "H3_Stars": [r for r in records if r["H"] == "3" and r["I"] == "S"],
        "H3_All": [r for r in records if r["H"] == "3"],
        "All_Currier_A": [r for r in records if r["L"] == "A"],
        "All_Currier_B": [r for r in records if r["L"] == "B"],
    }

    group_tests = {}
    for gname, rs in groups.items():
        if len(rs) < 10:
            continue
        idxs = [r["idx"] for r in rs]
        g_res = {"n_folios": len(rs), "axes": {}}
        for ax in ("V_e", "V_eo", "V_edy"):
            vals = [r[ax] for r in rs]
            rho, p_sp = spearmanr(idxs, vals)
            # Quire clustering (Kruskal-Wallis & ANOVA eta^2 among quires with >= 3 folios)
            q_buckets = defaultdict(list)
            for r in rs:
                q_buckets[r["Q"]].append(r[ax])
            valid_qs = [v for v in q_buckets.values() if len(v) >= 3]
            if len(valid_qs) >= 2:
                kw_stat, kw_p = kruskal(*valid_qs)
                all_v = np.array([x for v in valid_qs for x in v], dtype=np.float64)
                grand_mu = float(all_v.mean())
                ss_tot = float(np.sum((all_v - grand_mu) ** 2))
                ss_bet = float(sum(len(v) * (float(np.mean(v)) - grand_mu) ** 2 for v in valid_qs))
                eta2 = ss_bet / max(1e-12, ss_tot)
            else:
                kw_p, eta2 = None, None
            g_res["axes"][ax] = {
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p_sp),
                "quire_eta2": round(float(eta2), 4) if eta2 is not None else None,
                "quire_kw_p": float(kw_p) if kw_p is not None else None,
            }
        group_tests[gname] = g_res

    # 3. Hand 1 Herbal quire-by-quire breakdown + top-12 highest & lowest V_eo folios in Hand 1 Herbal
    h1h = groups["H1_Herbal"]
    h1h_by_q = defaultdict(list)
    for r in h1h:
        h1h_by_q[r["Q"]].append(r)
    h1h_q_summary = []
    for q in sorted(h1h_by_q.keys(), key=lambda x: min(r["idx"] for r in h1h_by_q[x])):
        rs = h1h_by_q[q]
        h1h_q_summary.append(
            {
                "Q": q,
                "folios": f"{rs[0]['fid']}..{rs[-1]['fid']}",
                "n": len(rs),
                "mean_V_e": round(float(np.mean([r["V_e"] for r in rs])), 4),
                "mean_V_eo": round(float(np.mean([r["V_eo"] for r in rs])), 4),
                "mean_V_edy": round(float(np.mean([r["V_edy"] for r in rs])), 4),
            }
        )
    # Also append H1 Pharma quires right after for direct visual comparison!
    h1p = [r for r in records if r["H"] == "1" and r["I"] == "P"]
    h1p_by_q = defaultdict(list)
    for r in h1p:
        h1p_by_q[r["Q"]].append(r)
    for q in sorted(h1p_by_q.keys(), key=lambda x: min(r["idx"] for r in h1p_by_q[x])):
        rs = h1p_by_q[q]
        h1h_q_summary.append(
            {
                "Q": f"{q}(Pharma)",
                "folios": f"{rs[0]['fid']}..{rs[-1]['fid']}",
                "n": len(rs),
                "mean_V_e": round(float(np.mean([r["V_e"] for r in rs])), 4),
                "mean_V_eo": round(float(np.mean([r["V_eo"] for r in rs])), 4),
                "mean_V_edy": round(float(np.mean([r["V_edy"] for r in rs])), 4),
            }
        )

    h1h_sorted_eo = sorted(h1h, key=lambda r: r["V_eo"], reverse=True)
    top_eo_h1h = [(r["fid"], r["Q"], r["V_eo"], r["V_e"]) for r in h1h_sorted_eo[:12]]
    bot_eo_h1h = [(r["fid"], r["Q"], r["V_eo"], r["V_e"]) for r in h1h_sorted_eo[-12:]]

    return {
        "n_folios": len(records),
        "quire_table": quire_table,
        "group_tests": group_tests,
        "H1_Herbal_plus_Pharma_by_quire": h1h_q_summary,
        "H1_Herbal_top12_V_eo": top_eo_h1h,
        "H1_Herbal_bot12_V_eo": bot_eo_h1h,
    }


def main() -> None:
    print("Loading Voynich ZL3b (and no-comma ZL3b)...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_nc_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt", split_uncertain_space=False)

    all_zl_w = [w for f in zl_folios for w in f.paragraph_words()]
    seg_map = fit_mdl_slots(all_zl_w, max_affix=3, n_iter=8, seed=42)

    b_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_folios if f.language == "B"]
    b_pages = [p for p in b_pages if p[2]]
    b_nc_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_nc_folios if f.language == "B"]
    b_nc_pages = [p for p in b_nc_pages if p[2]]
    b_merged_pages = [(fid, sec, [merge_micro_gaps_in_line(ln) for ln in lns]) for fid, sec, lns in b_pages]
    b_nc_merged_pages = [(fid, sec, [merge_micro_gaps_in_line(ln) for ln in lns]) for fid, sec, lns in b_nc_pages]

    results = {}

    # --- TEST 8.1: Exact Driver of Currier B's Residual I_CV and k2 > k1 ---
    print()
    print("=== TEST 8.1A: 4-State {Q/nQ x Y/nY} Transition Matrix T4 & Eigenvalues in Currier B ===")
    states = ["Q_Y", "Q_nY", "nQ_Y", "nQ_nY"]
    s2i = {s: i for i, s in enumerate(states)}
    T4 = np.zeros((4, 4), dtype=np.float64)
    for _, _, lns in b_pages:
        for ln in lns:
            for i in range(len(ln) - 1):
                T4[s2i[state4(ln[i])], s2i[state4(ln[i + 1])]] += 1.0
    T4_prob = T4 / T4.sum(axis=1, keepdims=True)
    eigs_T4 = sorted([round(float(ev.real), 4) for ev in np.linalg.eigvals(T4_prob)])
    print("  States:", states, "| Row counts:", [int(x) for x in T4.sum(axis=1)])
    for i, st in enumerate(states):
        print(f"    {st:6s} -> " + "  ".join(f"{states[j]}:{T4_prob[i, j]:.3f}" for j in range(4)))
    print("  T4 real eigenvalues:", eigs_T4)

    print()
    print("=== TEST 8.1B: Micro-Gap Merging & Rhythmic Shape-Surrogate Showdown (Currier B) ===")
    surr_4st_page = make_shape_surrogate(b_pages, state4, within_page=True, seed=42)
    surr_4st_sec = make_shape_surrogate(b_pages, state4, within_page=False, seed=42)
    surr_fclc_page = make_shape_surrogate(b_pages, lambda w: (w[0], w[-1]), within_page=True, seed=42)
    surr_fclc_sec = make_shape_surrogate(b_pages, lambda w: (w[0], w[-1]), within_page=False, seed=42)
    surr_4st_merged_page = make_shape_surrogate(b_merged_pages, state4, within_page=True, seed=42)

    t81b = {}
    for nm, pgs in [
        ("Real_Currier_B", b_pages),
        ("B_microgap_merged", b_merged_pages),
        ("B_no_comma", b_nc_pages),
        ("B_no_comma+merged", b_nc_merged_pages),
        ("Surr_4state_inPage", surr_4st_page),
        ("Surr_4state_inSec", surr_4st_sec),
        ("Surr_fclc_inPage", surr_fclc_page),
        ("Surr_fclc_inSec", surr_fclc_sec),
        ("Surr_4st_merged_pg", surr_4st_merged_page),
    ]:
        ev = eval_lag1_8_and_icv(pgs, n_shuffles=20, seed=42)
        t81b[nm] = ev
        lg = ev["lags"]
        print(
            f"  {nm:20s} | I32={ev['I_CV_K32']:.3f} dLoc={ev['delta_local']:+.3f} bndMI={ev['MI_bnd_all']:.3f} | "
            f"k1={lg['k1']['diff']:+.4f} k2={lg['k2']['diff']:+.4f} k3={lg['k3']['diff']:+.4f} k4={lg['k4']['diff']:+.4f} "
            f"k5={lg['k5']['diff']:+.4f} k6={lg['k6']['diff']:+.4f} | k2-k1={ev['k2_minus_k1']:+.4f}"
        )

    print()
    print("=== TEST 8.1C: Lag-2 vs Lag-1 Morphological Attribution in Currier B ===")
    attr = lag2_vs_lag1_attribution(b_pages, seg_map, seed=42)
    for fn, row in attr.items():
        print(
            f"  {fn:15s} | null={row['null_rate']:.4f} | "
            f"k1={row['k1_diff']:+.4f} ({row['k1_ratio']:.2f}x) | "
            f"k2={row['k2_diff']:+.4f} ({row['k2_ratio']:.2f}x) | "
            f"k3={row['k3_diff']:+.4f} ({row['k3_ratio']:.2f}x) | "
            f"k4={row['k4_diff']:+.4f} ({row['k4_ratio']:.2f}x)"
        )
    results["test_8_1"] = {"T4_states": states, "T4_prob": T4_prob.tolist(), "T4_eigs": eigs_T4, "surrogates": t81b, "lag_attribution": attr}

    # --- TEST 8.2: Codicological Vocalism Trajectory Across Quires & Hands ---
    print()
    print("=== TEST 8.2: Codicological Vocalism Trajectory (V_e, V_eo, V_edy) Across Quires & Hands ===")
    t82 = codicological_vocalism_analysis(zl_folios, min_tokens=40, seed=42)
    results["test_8_2_codicology"] = t82

    print("  Quire-by-Quire Vocalism Table (all folios >= 40 para tokens):")
    print(f"    {'Q':3s} | {'Folios':13s} | {'n':>2s} | {'Hands':14s} | {'Secs':12s} | {'V_e':>6s} | {'V_eo':>6s} | {'V_edy':>6s}")
    for row in t82["quire_table"]:
        hs = ",".join(f"H{k}:{v}" for k, v in row["hands"].items())
        ss = ",".join(f"{k}:{v}" for k, v in row["sections"].items())
        print(
            f"    {row['Q']:3s} | {row['folios']:13s} | {row['n_folios']:2d} | {hs:14s} | {ss:12s} | "
            f"{row['mean_V_e']:6.3f} | {row['mean_V_eo']:6.3f} | {row['mean_V_edy']:6.3f}"
        )

    print()
    print("  Monotonicity (Spearman rho vs folio index) & Quire Clustering (eta^2, Kruskal-Wallis p):")
    for gnm, gd in t82["group_tests"].items():
        ax_e = gd["axes"]["V_e"]
        ax_eo = gd["axes"]["V_eo"]
        ax_ed = gd["axes"]["V_edy"]
        print(
            f"    {gnm:14s} (n={gd['n_folios']:2d}) | "
            f"V_e: rho={ax_e['spearman_rho']:+.3f}(p={ax_e['spearman_p']:.2e}) eta2={ax_e['quire_eta2']} | "
            f"V_eo: rho={ax_eo['spearman_rho']:+.3f}(p={ax_eo['spearman_p']:.2e}) eta2={ax_eo['quire_eta2']} | "
            f"V_edy: rho={ax_ed['spearman_rho']:+.3f}(p={ax_ed['spearman_p']:.2e}) eta2={ax_ed['quire_eta2']}"
        )

    print()
    print("  Hand 1 Herbal -> Pharma Quire-by-Quire Trajectory:")
    for row in t82["H1_Herbal_plus_Pharma_by_quire"]:
        print(
            f"    Q={row['Q']:10s} ({row['folios']:13s}, n={row['n']:2d}) | "
            f"V_e={row['mean_V_e']:.3f} | V_eo={row['mean_V_eo']:.3f} | V_edy={row['mean_V_edy']:.3f}"
        )
    print("  Hand 1 Herbal top-10 highest V_eo folios (fid, Q, V_eo, V_e):", t82["H1_Herbal_top12_V_eo"][:10])
    print("  Hand 1 Herbal bottom-10 lowest V_eo folios (fid, Q, V_eo, V_e):", t82["H1_Herbal_bot12_V_eo"][:10])

    out_path = OUT_DIR / "phase8a_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 8A results to {out_path}")


if __name__ == "__main__":
    main()

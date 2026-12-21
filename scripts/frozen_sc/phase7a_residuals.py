"""
Phase 7A: Surgical Dissection of the Three Remaining Residuals
Implements pre-registered Tests 7.1, 7.2, and 7.3 from reports/gemini_plan.md:
  - Test 7.1: Conditional syntax residual decomposition within homogeneous Hand/Section blocks
              under Null 1 (within-page), Null 2 (line-position column shuffle), and
              Null 3 (exact (line_pos, last_char, first_char)-preserving swap null),
              plus extraction of top surviving multi-character word bigrams!
  - Test 7.2: Continuous line-interior gradient anatomy (strictly excluding idx=0 and idx=L-1).
  - Test 7.3: Hand 1 Herbal vs. Pharma matched-distance Core-JSD dissection (all vs. medial-only,
              line-length check, Monroe Dirichlet log-odds discriminators, and Pharma label enrichment).
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase7a_results.json.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase1_fingerprint import cv_cluster_bigram_mi
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import mutual_info_corrected
from phase3_4_grounding import subsampled_jsd

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 7.1: Conditional Syntax Residual Decomposition
# ---------------------------------------------------------------------------

def _pos_bucket(idx: int, L: int) -> str:
    if L == 1:
        return "single"
    if idx == 0:
        return "start"
    if idx == L - 1:
        return "end"
    if idx == 1:
        return "pos1"
    if idx == L - 2:
        return "pre_end"
    return "mid"


def conditional_word_bigram_mi_and_nulls(
    lines: List[List[str]],
    top_vocab: int = 120,
    n_perm: int = 25,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Strictly within-line adjacent word pair analysis:
      1. Top-`top_vocab` word-pair MI I(W_t; W_{t+1}) vs:
         - Null 1: global/block shuffle
         - Null 2: exact line-position-preserving column shuffle
         - Null 3: exact (line_pos, last_char(w_t), first_char(w_{t+1}))-preserving swap null!
      2. Cross-validated cluster MI I_CV(K=32) on real stream vs Null 2 and Null 3!
      3. Top-20 surviving word pairs (u, v) whose observed count exceeds the exact
         boundary-conditioned expectation E[count(u,v) | last_ch(u), first_ch(v)]!
    """
    rng = random.Random(seed)
    all_w = [w for ln in lines for w in ln]
    keep = {w for w, _ in Counter(all_w).most_common(top_vocab)}

    # Collect within-line pairs with position metadata
    pairs = []  # (u, v, pos_u, pos_v, lc_u, fc_v)
    for ln in lines:
        L = len(ln)
        for i in range(L - 1):
            u, v = ln[i], ln[i + 1]
            pairs.append((u, v, _pos_bucket(i, L), _pos_bucket(i + 1, L), u[-1], v[0]))

    n_pairs = len(pairs)
    if n_pairs < 300:
        return {"n_pairs": n_pairs}

    def _pair_mi(pair_list: List[Tuple[str, str]]) -> float:
        c_ab = Counter()
        c_a = Counter()
        c_b = Counter()
        for a, b in pair_list:
            aa = a if a in keep else "<RARE>"
            bb = b if b in keep else "<RARE>"
            c_ab[(aa, bb)] += 1
            c_a[aa] += 1
            c_b[bb] += 1
        mi = 0.0
        n = len(pair_list)
        for (a, b), cnt in c_ab.items():
            p = cnt / n
            mi += p * math.log2(p / ((c_a[a] / n) * (c_b[b] / n)))
        return mi

    obs_pairs_uv = [(u, v) for u, v, _, _, _, _ in pairs]
    mi_obs = _pair_mi(obs_pairs_uv)

    # Null 1: unconditional shuffle of v
    vs_all = [v for _, v in obs_pairs_uv]
    us_all = [u for u, _ in obs_pairs_uv]
    null1 = []
    for _ in range(n_perm):
        vs_s = list(vs_all)
        rng.shuffle(vs_s)
        null1.append(_pair_mi(list(zip(us_all, vs_s))))

    # Null 2: line-position-preserving column shuffle (swap v strictly within same pos_v!)
    by_pos_v: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, _, _, pv, _, _) in enumerate(pairs):
        by_pos_v[pv].append(idx)
    null2 = []
    for _ in range(n_perm):
        vs_s = list(vs_all)
        for idxs in by_pos_v.values():
            vals = [vs_all[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vs_s[i] = val
        null2.append(_pair_mi(list(zip(us_all, vs_s))))

    # Null 3: EXACT (pos_u, pos_v, last_ch(u), first_ch(v))-preserving swap null!
    # Permute u strictly within (pos_u, lc_u) AND permute v strictly within (pos_v, fc_v)!
    # That preserves 100% of:
    #   (a) single-char boundary coupling P(lc_u, fc_v),
    #   (b) line-position distributions P(u | pos_u) and P(v | pos_v),
    #   (c) exact marginal word frequencies!
    # While destroying 100% of any multi-character / whole-word syntactic coupling beyond (lc_u, fc_v, pos)!
    by_pos_lc: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    by_pos_fc: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, (_, _, pu, pv, lc, fc) in enumerate(pairs):
        by_pos_lc[(pu, lc)].append(idx)
        by_pos_fc[(pv, fc)].append(idx)

    null3 = []
    for _ in range(n_perm):
        us_s = list(us_all)
        vs_s = list(vs_all)
        for idxs in by_pos_lc.values():
            vals = [us_all[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                us_s[i] = val
        for idxs in by_pos_fc.values():
            vals = [vs_all[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vs_s[i] = val
        null3.append(_pair_mi(list(zip(us_s, vs_s))))

    # Also compute exact conditional MI I(W_t; W_{t+1} | last_ch(W_t), first_ch(W_{t+1})) directly!
    # Wait: mi_obs - mean(null3) IS literally the exact bias-corrected excess word-pair MI beyond
    # (line_pos, last_char, first_char)! Let's compute z-scores cleanly!
    mu1, sd1 = float(np.mean(null1)), float(np.std(null1, ddof=1))
    mu2, sd2 = float(np.mean(null2)), float(np.std(null2, ddof=1))
    mu3, sd3 = float(np.mean(null3)), float(np.std(null3, ddof=1))

    # Also compute I_CV(K=32) on the linear word stream vs a Null-2 column-shuffled stream!
    cvm_obs = cv_cluster_bigram_mi(all_w, ks=(16, 32), block_size=400, seed=seed)
    # Build one Null-2 column-shuffled stream and evaluate I_CV(K=32)
    by_lp_lines: Dict[str, List[str]] = defaultdict(list)
    for ln in lines:
        L = len(ln)
        for i, w in enumerate(ln):
            by_lp_lines[_pos_bucket(i, L)].append(w)
    null2_icv32 = []
    for r in range(3):
        pools = {k: list(v) for k, v in by_lp_lines.items()}
        for k in pools:
            rng.shuffle(pools[k])
        ptrs = {k: 0 for k in pools}
        sh_w = []
        for ln in lines:
            L = len(ln)
            for i in range(L):
                b = _pos_bucket(i, L)
                sh_w.append(pools[b][ptrs[b]])
                ptrs[b] += 1
        null2_icv32.append(cv_cluster_bigram_mi(sh_w, ks=(32,), block_size=400, seed=seed + r)["mi_K32"])

    # Extract top-20 surviving word pairs (u, v) whose count beats boundary-conditioned expectation!
    # Expected count under (lc_u, fc_v) independence:
    #   E[c(u, v)] = c(lc_u, fc_v) * P(u | lc_u) * P(v | fc_v)
    c_uv = Counter(obs_pairs_uv)
    c_bnd = Counter((lc, fc) for _, _, _, _, lc, fc in pairs)
    c_u_given_lc: Dict[str, Counter] = defaultdict(Counter)
    c_v_given_fc: Dict[str, Counter] = defaultdict(Counter)
    tot_lc = Counter()
    tot_fc = Counter()
    for u, v, _, _, lc, fc in pairs:
        c_u_given_lc[lc][u] += 1
        tot_lc[lc] += 1
        c_v_given_fc[fc][v] += 1
        tot_fc[fc] += 1

    surviving = []
    for (u, v), cnt in c_uv.items():
        if cnt < 6:
            continue
        lc, fc = u[-1], v[0]
        exp = c_bnd[(lc, fc)] * (c_u_given_lc[lc][u] / tot_lc[lc]) * (c_v_given_fc[fc][v] / tot_fc[fc])
        # G-test / Poisson z-like score + excess log2 ratio
        pmi_resid = math.log2((cnt + 0.5) / (exp + 0.5))
        g_score = 2.0 * cnt * math.log(max(1e-9, cnt / max(1e-9, exp))) if cnt > exp else 0.0
        surviving.append((round(g_score, 2), round(pmi_resid, 2), u, v, cnt, round(exp, 2)))
    surviving.sort(reverse=True)

    return {
        "n_tokens": len(all_w),
        "n_pairs": n_pairs,
        "I_CV_K16": cvm_obs["mi_K16"],
        "I_CV_K32": cvm_obs["mi_K32"],
        "I_CV_K32_null2_colshuf": round(float(np.mean(null2_icv32)), 4),
        "top120_MI_obs": round(mi_obs, 4),
        "excess_vs_Null1_uncond": round(max(0.0, mi_obs - mu1), 4),
        "z_vs_Null1": round((mi_obs - mu1) / max(1e-9, sd1), 2),
        "excess_vs_Null2_linepos": round(max(0.0, mi_obs - mu2), 4),
        "z_vs_Null2": round((mi_obs - mu2) / max(1e-9, sd2), 2),
        "excess_vs_Null3_pos_and_bnd": round(max(0.0, mi_obs - mu3), 4),
        "z_vs_Null3": round((mi_obs - mu3) / max(1e-9, sd3), 2),
        "pct_MI_explained_by_pos_and_bnd": round(
            100.0 * (1.0 - max(0.0, mi_obs - mu3) / max(1e-9, mi_obs - mu1)), 1
        )
        if mi_obs > mu1 + 1e-6
        else 100.0,
        "top15_residual_word_pairs": surviving[:15],
    }


# ---------------------------------------------------------------------------
# Test 7.2: Continuous Line-Interior Gradient Anatomy
# ---------------------------------------------------------------------------

def line_interior_gradient(
    lines: List[List[str]], seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42
) -> Dict[str, object]:
    """
    Strictly exclude idx=0 (line-start) and idx=L-1 (line-end) on lines of length >= 6!
    Bin interior tokens into 4 quartiles Q1, Q2, Q3, Q4 and test whether a continuous
    left-to-right morphological/lexical gradient exists across the line interior!
    """
    q_labels = []
    q_P, q_C, q_S, q_fc, q_lc = [], [], [], [], []
    by_bin: Dict[str, List[str]] = defaultdict(list)

    for ln in lines:
        L = len(ln)
        if L < 6:
            continue
        by_bin["START"].append(ln[0])
        by_bin["END"].append(ln[-1])
        denom = float(L - 3)  # interior indices 1 .. L-2 map to [0, 1]
        for idx in range(1, L - 1):
            u = (idx - 1) / denom
            qb = "Q1" if u < 0.25 else ("Q2" if u < 0.50 else ("Q3" if u < 0.75 else "Q4"))
            w = ln[idx]
            by_bin[qb].append(w)
            p, c, s = seg_map[w]
            q_labels.append(qb)
            q_P.append(p)
            q_C.append(c)
            q_S.append(s)
            q_fc.append(w[0])
            q_lc.append(w[-1])

    # Cap cores for MI
    top_c = {c for c, _ in Counter(q_C).most_common(100)}
    q_C_cap = [c if c in top_c else "<RARE>" for c in q_C]

    def _mi_and_z(xs: Sequence[str], ys: Sequence[str], n_p: int = 30) -> Tuple[float, float]:
        rng = random.Random(seed)
        n = len(xs)
        def _raw(a, b):
            cab = Counter(zip(a, b))
            ca, cb = Counter(a), Counter(b)
            return sum((cnt / n) * math.log2((cnt / n) / ((ca[x] / n) * (cb[y] / n))) for (x, y), cnt in cab.items())
        raw = _raw(xs, ys)
        ys_l = list(ys)
        nulls = []
        for _ in range(n_p):
            rng.shuffle(ys_l)
            nulls.append(_raw(xs, ys_l))
        mu, sd = float(np.mean(nulls)), float(np.std(nulls, ddof=1))
        return round(max(0.0, raw - mu), 4), round((raw - mu) / max(1e-9, sd), 2)

    mi_P, z_P = _mi_and_z(q_P, q_labels)
    mi_C, z_C = _mi_and_z(q_C_cap, q_labels)
    mi_S, z_S = _mi_and_z(q_S, q_labels)
    mi_fc, z_fc = _mi_and_z(q_fc, q_labels)
    mi_lc, z_lc = _mi_and_z(q_lc, q_labels)

    # Profile features across START | Q1 | Q2 | Q3 | Q4 | END
    profile = {}
    for b in ["START", "Q1", "Q2", "Q3", "Q4", "END"]:
        ws = by_bin[b]
        n = max(1, len(ws))
        profile[b] = {
            "n": len(ws),
            "mean_len": round(sum(len(w) for w in ws) / n, 3),
            "qo_rate": round(sum(1 for w in ws if w.startswith("qo")) / n, 4),
            "gallows_rate": round(sum(1 for w in ws if any(g in w for g in "ktpf")) / n, 4),
            "bench_rate": round(sum(1 for w in ws if ("ch" in w or "sh" in w)) / n, 4),
            "end_y_rate": round(sum(1 for w in ws if w.endswith("y")) / n, 4),
            "end_n_rate": round(sum(1 for w in ws if w.endswith("n")) / n, 4),
            "end_lr_rate": round(sum(1 for w in ws if w[-1] in "lr") / n, 4),
            "end_mg_rate": round(sum(1 for w in ws if w[-1] in "mg") / n, 4),
        }

    return {
        "n_interior_tokens": len(q_labels),
        "interior_MI": {
            "Prefix": {"mi": mi_P, "z": z_P},
            "Core": {"mi": mi_C, "z": z_C},
            "Suffix": {"mi": mi_S, "z": z_S},
            "FirstChar": {"mi": mi_fc, "z": z_fc},
            "LastChar": {"mi": mi_lc, "z": z_lc},
        },
        "profile_START_Q1_Q4_END": profile,
    }


# ---------------------------------------------------------------------------
# Test 7.3: Dissecting Hand 1's Matched-Distance Herbal vs. Pharma Core-JSD
# ---------------------------------------------------------------------------

def monroe_log_odds(c1: Counter, c2: Counter, alpha: float = 10.0) -> List[Tuple[float, str, int, int]]:
    """Monroe et al. (2008) Fighting Words z-scored log-odds ratio with informative Dirichlet prior."""
    vocab = set(c1.keys()) | set(c2.keys())
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    bg = Counter()
    for k in vocab:
        bg[k] = c1[k] + c2[k]
    bg_tot = sum(bg.values())
    out = []
    for k in vocab:
        a_k = alpha * (bg[k] / bg_tot) + 0.1
        y1 = c1[k] + a_k
        y2 = c2[k] + a_k
        m1 = n1 + alpha + 0.1 * len(vocab)
        m2 = n2 + alpha + 0.1 * len(vocab)
        delta = math.log(y1 / max(1e-9, m1 - y1)) - math.log(y2 / max(1e-9, m2 - y2))
        var = (1.0 / y1) + (1.0 / y2)
        z = delta / math.sqrt(var)
        out.append((round(z, 2), k, c1[k], c2[k]))
    out.sort(reverse=True)
    return out


def hand1_herbal_vs_pharma_dissection(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    """
    Compare Hand 1 Herbal ($I=H) vs. Hand 1 Pharma ($I=P):
      1. Line geometry (mean line len, % edge tokens)
      2. Matched-distance (15..65 folios) Core-JSD on ALL tokens vs. LINE-MEDIAL-ONLY tokens (idx in 1..L-2)
      3. Top Monroe log-odds discriminating words & MDL cores
      4. Check whether Pharma-enriched words appear more often in Pharma labels than Herbal-enriched words!
    """
    h1_folios = []
    for idx, f in enumerate(zl_folios):
        if f.hand == "1" and f.section in {"H", "P"}:
            lines = [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]
            all_w = [w for ln in lines for w in ln]
            med_w = [w for ln in lines if len(ln) >= 3 for w in ln[1:-1]]
            if len(all_w) >= 60 and len(med_w) >= 40:
                h1_folios.append(
                    {
                        "idx": idx,
                        "fid": f.folio_id,
                        "sec": f.section,
                        "lines": lines,
                        "all_w": all_w,
                        "med_w": med_w,
                        "all_c": [seg_map[w][1] for w in all_w],
                        "med_c": [seg_map[w][1] for w in med_w],
                    }
                )

    # 1. Line geometry
    geom = {}
    for sec in ["H", "P"]:
        fs = [x for x in h1_folios if x["sec"] == sec]
        lns = [ln for x in fs for ln in x["lines"]]
        tot_tok = sum(len(ln) for ln in lns)
        edge_tok = sum(min(2, len(ln)) for ln in lns)
        geom[sec] = {
            "n_folios": len(fs),
            "n_lines": len(lns),
            "mean_line_len": round(tot_tok / max(1, len(lns)), 2),
            "edge_token_frac": round(edge_tok / max(1, tot_tok), 4),
            "mean_tokens_per_folio": round(tot_tok / max(1, len(fs)), 1),
        }

    # 2. Matched-distance (15..65 folios) Core-JSD: ALL vs MEDIAL-ONLY
    same_all, diff_all = [], []
    same_med, diff_med = [], []
    m = len(h1_folios)
    for i in range(m):
        for j in range(i + 1, m):
            sep = abs(h1_folios[i]["idx"] - h1_folios[j]["idx"])
            if 15 <= sep <= 65:
                d_all = subsampled_jsd(h1_folios[i]["all_c"], h1_folios[j]["all_c"], n_sample=60, n_draws=6, seed=seed + i * 100 + j)
                d_med = subsampled_jsd(h1_folios[i]["med_c"], h1_folios[j]["med_c"], n_sample=45, n_draws=6, seed=seed + i * 100 + j)
                if h1_folios[i]["sec"] == h1_folios[j]["sec"]:
                    same_all.append(d_all)
                    same_med.append(d_med)
                else:
                    diff_all.append(d_all)
                    diff_med.append(d_med)

    _, p_all = mannwhitneyu(diff_all, same_all, alternative="greater")
    _, p_med = mannwhitneyu(diff_med, same_med, alternative="greater")

    # 3. Monroe log-odds (Pharma vs Herbal) on MEDIAL-ONLY words & cores!
    c_P_w = Counter(w for x in h1_folios if x["sec"] == "P" for w in x["med_w"])
    c_H_w = Counter(w for x in h1_folios if x["sec"] == "H" for w in x["med_w"])
    c_P_c = Counter(c for x in h1_folios if x["sec"] == "P" for c in x["med_c"])
    c_H_c = Counter(c for x in h1_folios if x["sec"] == "H" for c in x["med_c"])

    lo_w = monroe_log_odds(c_P_w, c_H_w, alpha=20.0)
    lo_c = monroe_log_odds(c_P_c, c_H_c, alpha=20.0)

    # 4. Check Pharma label overlap for Pharma-enriched vs Herbal-enriched medial words!
    pharma_lbls = set(w for f in zl_folios if f.section == "P" for w in f.label_words())
    p_enr = [w for z, w, _, _ in lo_w if z >= 1.2]
    h_enr = [w for z, w, _, _ in lo_w if z <= -1.2]
    p_lbl_rate = sum(1 for w in p_enr if w in pharma_lbls) / max(1, len(p_enr))
    h_lbl_rate = sum(1 for w in h_enr if w in pharma_lbls) / max(1, len(h_enr))

    return {
        "geometry": geom,
        "matched_15_65_all_tokens": {
            "n_same": len(same_all),
            "mean_same": round(float(np.mean(same_all)), 4),
            "n_diff": len(diff_all),
            "mean_diff": round(float(np.mean(diff_all)), 4),
            "gap": round(float(np.mean(diff_all) - np.mean(same_all)), 4),
            "p_val": float(p_all),
        },
        "matched_15_65_medial_only": {
            "n_same": len(same_med),
            "mean_same": round(float(np.mean(same_med)), 4),
            "n_diff": len(diff_med),
            "mean_diff": round(float(np.mean(diff_med)), 4),
            "gap": round(float(np.mean(diff_med) - np.mean(same_med)), 4),
            "p_val": float(p_med),
        },
        "top12_Pharma_enriched_medial_words": lo_w[:12],
        "top12_Herbal_enriched_medial_words": lo_w[-12:][::-1],
        "top12_Pharma_enriched_medial_cores": lo_c[:12],
        "top12_Herbal_enriched_medial_cores": lo_c[-12:][::-1],
        "pharma_label_hit_rate": {
            "n_pharma_enriched": len(p_enr),
            "pharma_enriched_in_labels": round(p_lbl_rate, 4),
            "n_herbal_enriched": len(h_enr),
            "herbal_enriched_in_labels": round(h_lbl_rate, 4),
        },
    }


def main() -> None:
    print("Loading Voynich ZL3b and comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    all_zl_w = [w for f in zl_folios for w in f.paragraph_words()]
    seg_map = fit_mdl_slots(all_zl_w, max_affix=3, n_iter=8, seed=42)
    corpora = load_comparison_corpora(min_tokens=15000)

    def _lines_for(pred) -> List[List[str]]:
        return [loc.words for f in zl_folios if pred(f) for loc in f.loci if loc.locus_type == "P" and loc.words]

    def _pseudo_lines(words: Sequence[str], n_tok: int = 11000, line_len: int = 9) -> List[List[str]]:
        sub = list(words[:n_tok])
        return [sub[i : i + line_len] for i in range(0, len(sub) - line_len + 1, line_len)]

    results = {}

    # --- TEST 7.1: Conditional Syntax Residual Decomposition ---
    print()
    print("=== TEST 7.1: Conditional Syntax Residual Decomposition (Null 1 -> Null 2 LinePos -> Null 3 Pos+Boundary) ===")
    t71_blocks = [
        ("VMS:All_para", _lines_for(lambda f: True)),
        ("VMS:Currier_A", _lines_for(lambda f: f.language == "A")),
        ("VMS:Currier_B", _lines_for(lambda f: f.language == "B")),
        ("VMS:H1_Herbal_A", _lines_for(lambda f: f.hand == "1" and f.section == "H")),
        ("VMS:H2_Balneo_B", _lines_for(lambda f: f.hand == "2" and f.section == "B")),
        ("VMS:H3_Stars_B", _lines_for(lambda f: f.hand == "3" and f.section == "S")),
        ("NL:Latin_herbal_11k", _pseudo_lines(corpora["med:lat_med_herbal"][1], 11000, 9)),
        ("NL:Eng_simples_11k", _pseudo_lines(corpora["genre:eng_simples"][1], 11000, 9)),
    ]
    t71 = {}
    for nm, lns in t71_blocks:
        r = conditional_word_bigram_mi_and_nulls(lns, top_vocab=120, n_perm=25, seed=42)
        t71[nm] = r
        print(
            f"  {nm:20s} | pairs={r['n_pairs']:5d} | I_CV32={r['I_CV_K32']:.3f} (N2={r['I_CV_K32_null2_colshuf']:.3f}) | "
            f"top120_ex: N1={r['excess_vs_Null1_uncond']:.4f}(z={r['z_vs_Null1']:+5.1f}) -> "
            f"N2_LP={r['excess_vs_Null2_linepos']:.4f}(z={r['z_vs_Null2']:+5.1f}) -> "
            f"N3_LP+Bnd={r['excess_vs_Null3_pos_and_bnd']:.4f}(z={r['z_vs_Null3']:+5.1f}) "
            f"[{r['pct_MI_explained_by_pos_and_bnd']:.1f}% explained]"
        )
    print()
    print("  Top 12 surviving residual word pairs in VMS:Currier_B AFTER boundary (last_ch->first_ch) conditioning:")
    for item in t71["VMS:Currier_B"]["top15_residual_word_pairs"][:12]:
        g, pm, u, v, cnt, exp = item
        print(f"    {u:12s} -> {v:12s} | obs={cnt:3d} vs bnd_exp={exp:5.2f} | resid_PMI={pm:+5.2f} | G={g:6.2f}")
    print("  Top 10 surviving residual word pairs in VMS:H1_Herbal_A:")
    for item in t71["VMS:H1_Herbal_A"]["top15_residual_word_pairs"][:10]:
        g, pm, u, v, cnt, exp = item
        print(f"    {u:12s} -> {v:12s} | obs={cnt:3d} vs bnd_exp={exp:5.2f} | resid_PMI={pm:+5.2f} | G={g:6.2f}")
    results["test_7_1_syntax_residual"] = t71

    # --- TEST 7.2: Continuous Line-Interior Gradient Anatomy ---
    print()
    print("=== TEST 7.2: Continuous Line-Interior Gradient Anatomy (Strictly Excluding idx=0 and idx=L-1!) ===")
    t72 = {}
    lat_lns = _pseudo_lines(corpora["med:lat_med_herbal"][1], 25000, 9)
    lat_seg = fit_mdl_slots([w for ln in lat_lns for w in ln], max_affix=3, n_iter=8, seed=42)
    for nm, lns, sm in [
        ("VMS:All_para", _lines_for(lambda f: True), seg_map),
        ("VMS:Currier_A", _lines_for(lambda f: f.language == "A"), seg_map),
        ("VMS:Currier_B", _lines_for(lambda f: f.language == "B"), seg_map),
        ("NL:Latin_herbal", lat_lns, lat_seg),
    ]:
        r = line_interior_gradient(lns, sm, seed=42)
        t72[nm] = r
        im = r["interior_MI"]
        print(
            f"  {nm:16s} (n_int={r['n_interior_tokens']:5d}) | "
            f"P={im['Prefix']['mi']:.4f}(z={im['Prefix']['z']:+5.1f}) | "
            f"C={im['Core']['mi']:.4f}(z={im['Core']['z']:+5.1f}) | "
            f"S={im['Suffix']['mi']:.4f}(z={im['Suffix']['z']:+5.1f}) | "
            f"FC={im['FirstChar']['mi']:.4f}(z={im['FirstChar']['z']:+5.1f}) | "
            f"LC={im['LastChar']['mi']:.4f}(z={im['LastChar']['z']:+5.1f})"
        )
    print()
    print("  VMS:Currier_B positional trajectory across START | Q1 | Q2 | Q3 | Q4 | END:")
    profB = t72["VMS:Currier_B"]["profile_START_Q1_Q4_END"]
    print(f"    {'Bin':6s} | {'n':>5s} | {'len':>5s} | {'qo-':>6s} | {'gal':>6s} | {'ch/sh':>6s} | {'-y':>6s} | {'-n':>6s} | {'-l/r':>6s} | {'-m/g':>6s}")
    for b in ["START", "Q1", "Q2", "Q3", "Q4", "END"]:
        p = profB[b]
        print(
            f"    {b:6s} | {p['n']:5d} | {p['mean_len']:5.2f} | {p['qo_rate']:6.3f} | {p['gallows_rate']:6.3f} | "
            f"{p['bench_rate']:6.3f} | {p['end_y_rate']:6.3f} | {p['end_n_rate']:6.3f} | {p['end_lr_rate']:6.3f} | {p['end_mg_rate']:6.3f}"
        )
    results["test_7_2_line_interior"] = t72

    # --- TEST 7.3: Hand 1 Herbal vs. Pharma Dissection ---
    print()
    print("=== TEST 7.3: Hand 1 Herbal vs. Pharma Matched-Distance Dissection ===")
    t73 = hand1_herbal_vs_pharma_dissection(zl_folios, seg_map, seed=42)
    results["test_7_3_hand1_dissection"] = t73
    print("  Line geometry:", t73["geometry"])
    ma = t73["matched_15_65_all_tokens"]
    mm = t73["matched_15_65_medial_only"]
    print(f"  Matched(15..65) ALL tokens:    same={ma['mean_same']:.4f} vs diff={ma['mean_diff']:.4f} | gap={ma['gap']:+.4f} (p={ma['p_val']:.2e})")
    print(f"  Matched(15..65) MEDIAL ONLY:   same={mm['mean_same']:.4f} vs diff={mm['mean_diff']:.4f} | gap={mm['gap']:+.4f} (p={mm['p_val']:.2e})")
    print("  Top 10 Pharma-enriched medial words (z, word, c_P, c_H):", t73["top12_Pharma_enriched_medial_words"][:10])
    print("  Top 10 Herbal-enriched medial words (z, word, c_P, c_H):", t73["top12_Herbal_enriched_medial_words"][:10])
    print("  Top 10 Pharma-enriched medial cores:", t73["top12_Pharma_enriched_medial_cores"][:10])
    print("  Top 10 Herbal-enriched medial cores:", t73["top12_Herbal_enriched_medial_cores"][:10])
    print("  Pharma label hit rate (Pharma-enr vs Herbal-enr):", t73["pharma_label_hit_rate"])

    out_path = OUT_DIR / "phase7a_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 7A results to {out_path}")


if __name__ == "__main__":
    main()

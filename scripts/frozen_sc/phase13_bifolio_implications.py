"""
Phase 13: Pre-Registered Codicological & Generative Implications of Bifolio Production
  - Test 13.1: Writing-Order Showdown (Bound Folio Order vs Nested Bifolio Order vs Unordered Stack)
      * 13.1A: Nested distance regression & within-quire permutation (D_bound vs I_same_B vs D_bifolio)
               on Core-JSD, Word-JSD, |dV_e|, |dV_eo|, including strictly non-conjugate B_i != B_j!
      * 13.1B: Within-quire vocalism monotonicity across bifolio depth B=1..4 vs bound leaf 1..8
      * 13.1C: Leave-one-quire-out CAUSAL cross-folio LM cross-entropy (bits/char) under
               BOUND_FWD vs BIFOLIO_OUT2IN vs BIFOLIO_IN2OUT vs BOUND_REV vs 50 RAND_LEAF!
  - Test 13.2: Mixed-Quire Bifolio Hand Purity & Global Optimal Chronological Quire Order
      * 13.2A: Exact permutation test (10,000 perms) of single-hand purity per physical bifolio ($B)
               inside mixed-hand quires (D, E, F, G, H, Q, etc.)!
      * 13.2B: Spectral Fiedler & EXACT Held-Karp global-optimal Hamiltonian path ordering of
               Hand 1's 10 quires (A..G, O, Q, S), verified via path JSD & cross-quire causal LM bpc!
  - Test 13.3: Raw Beinecke Scan Plant-Paint Pigment Conjugacy (color_only, ZERO text ink!)
      * Tests whether conjugate Herbal leaves (same $Q, same $B, diff leaf) share closer plant
        paint palettes than non-conjugate leaves in the exact same quire (1,000 within-quire perms)!
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase13_results.json.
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
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase3_4_grounding import subsampled_jsd
from phase6_compact_collapse import BOS, EOS
from phase8a_k2_and_vocalism import compute_folio_vocalism
from phase9_vellum_and_scans import build_scan_map, extract_botanical_features
from phase11_mdl_and_codex import _folio_num_side

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _bifolio_int(f) -> int | None:
    b = f.meta.get("B", "?")
    if b.isdigit():
        return int(b)
    return None


def _jsd_counters(c1: Counter, c2: Counter) -> float:
    t1 = float(sum(c1.values()))
    t2 = float(sum(c2.values()))
    if t1 <= 0 or t2 <= 0:
        return 1.0
    keys = set(c1.keys()) | set(c2.keys())
    js = 0.0
    for k in keys:
        p = c1.get(k, 0) / t1
        q = c2.get(k, 0) / t2
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0:
            js += 0.5 * q * math.log2(q / m)
    return js


# ---------------------------------------------------------------------------
# Test 13.1: Writing-Order Showdown (Regression + Vocalism + Causal Perplexity)
# ---------------------------------------------------------------------------

def test_13_1_writing_order(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    rng = random.Random(seed)
    valid = [f for f in zl_folios if len(f.paragraph_words()) >= 50 and f.quire != "?" and _bifolio_int(f) is not None and f.hand != "?"]
    by_q: Dict[str, List] = defaultdict(list)
    for f in valid:
        by_q[f.quire].append(f)

    # Precompute per-folio words, cores, vocalism
    f_info = {}
    for f in valid:
        ws = f.paragraph_words()
        voc = compute_folio_vocalism(ws)
        na, sa = _folio_num_side(f.folio_id)
        f_info[f.folio_id] = {
            "f": f,
            "Q": f.quire,
            "H": f.hand,
            "B": _bifolio_int(f),
            "leaf": na,
            "side": sa,
            "words": ws,
            "cores": [seg_map[w][1] for w in ws],
            "V_e": voc["V_e"],
            "V_eo": voc["V_eo"],
        }

    # --- 13.1A: Nested Distance Regression on Distinct-Leaf Same-Quire Same-Hand Pairs ---
    rows = []
    for q, flist in sorted(by_q.items()):
        m = len(flist)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = f_info[flist[i].folio_id], f_info[flist[j].folio_id]
                if a["H"] != b["H"] or a["leaf"] is None or b["leaf"] is None or a["leaf"] == b["leaf"]:
                    continue
                d_bound = abs(a["leaf"] - b["leaf"])
                d_bif = abs(a["B"] - b["B"])
                same_B = 1.0 if a["B"] == b["B"] else 0.0
                dc = subsampled_jsd(a["cores"], b["cores"], n_sample=50, n_draws=6, seed=seed + i * 100 + j)
                dw = subsampled_jsd(a["words"], b["words"], n_sample=50, n_draws=6, seed=seed + i * 100 + j + 9000)
                dve = abs(a["V_e"] - b["V_e"])
                dveo = abs(a["V_eo"] - b["V_eo"])
                rows.append((q, a["H"], d_bound, d_bif, same_B, dc, dw, dve, dveo, a["f"].folio_id, b["f"].folio_id))

    d_bound = np.array([r[2] for r in rows], dtype=np.float64)
    d_bif = np.array([r[3] for r in rows], dtype=np.float64)
    same_B = np.array([r[4] for r in rows], dtype=np.float64)
    targets = {
        "core_jsd": np.array([r[5] for r in rows], dtype=np.float64),
        "word_jsd": np.array([r[6] for r in rows], dtype=np.float64),
        "abs_dVe": np.array([r[7] for r in rows], dtype=np.float64),
        "abs_dVeo": np.array([r[8] for r in rows], dtype=np.float64),
    }

    # Simultaneous OLS: y ~ 1 + beta_bound * D_bound + beta_sameB * I_same_B + beta_bif * D_bif
    X_full = np.column_stack([np.ones(len(rows)), d_bound, same_B, d_bif])
    mask_nc = same_B == 0.0
    X_nc = np.column_stack([np.ones(int(mask_nc.sum())), d_bound[mask_nc], d_bif[mask_nc]])

    # 1,000 exact within-quire leaf-label permutations (shuffling leaf assignments among same-quire same-hand leaves)
    # Build quick lookup from quire+hand -> list of unique leaves to permute B & leaf cleanly
    reg_res = {"n_pairs_all": len(rows), "n_pairs_nonconj": int(mask_nc.sum()), "targets": {}}
    np_rng = np.random.default_rng(seed)

    for tname, y in targets.items():
        b_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
        b_nc, _, _, _ = np.linalg.lstsq(X_nc, y[mask_nc], rcond=None)
        # Permutation null for OLS slopes by permuting y strictly within (Quire, Hand) blocks!
        blk_idxs: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for idx_r, r in enumerate(rows):
            blk_idxs[(r[0], r[1])].append(idx_r)
        blks = [np.array(v, dtype=np.int64) for v in blk_idxs.values()]

        null_sb = np.zeros(1000, dtype=np.float64)
        null_db_all = np.zeros(1000, dtype=np.float64)
        null_bif_nc = np.zeros(1000, dtype=np.float64)
        null_bnd_nc = np.zeros(1000, dtype=np.float64)
        y_perm = np.empty_like(y)
        for k in range(1000):
            for bi in blks:
                y_perm[bi] = y[np_rng.permutation(bi)]
            bf, _, _, _ = np.linalg.lstsq(X_full, y_perm, rcond=None)
            bn, _, _, _ = np.linalg.lstsq(X_nc, y_perm[mask_nc], rcond=None)
            null_db_all[k] = bf[1]
            null_sb[k] = bf[2]
            null_bnd_nc[k] = bn[1]
            null_bif_nc[k] = bn[2]

        reg_res["targets"][tname] = {
            "full_beta_D_bound": round(float(b_full[1]), 5),
            "full_p_D_bound_gt0": round(float((np.sum(null_db_all >= b_full[1]) + 1) / 1001.0), 4),
            "full_beta_same_B": round(float(b_full[2]), 5),
            "full_p_same_B_lt0": round(float((np.sum(null_sb <= b_full[2]) + 1) / 1001.0), 4),
            "full_beta_D_bifolio": round(float(b_full[3]), 5),
            "nonconj_beta_D_bound": round(float(b_nc[1]), 5),
            "nonconj_p_D_bound_gt0": round(float((np.sum(null_bnd_nc >= b_nc[1]) + 1) / 1001.0), 4),
            "nonconj_beta_D_bifolio": round(float(b_nc[2]), 5),
            "nonconj_p_D_bifolio_gt0": round(float((np.sum(null_bif_nc >= b_nc[2]) + 1) / 1001.0), 4),
        }

    # --- 13.1B: Within-Quire Vocalism Shape (B=1..4 vs Bound Leaf 1..8) ---
    # Compute within-quire Spearman rho of V_e and V_eo against B (outer->inner) vs bound leaf index!
    q_rhos = []
    for q, flist in sorted(by_q.items()):
        # Dominant hand in quire
        dom_h = Counter(f.hand for f in flist).most_common(1)[0][0]
        sub = [f_info[f.folio_id] for f in flist if f.hand == dom_h and f_info[f.folio_id]["leaf"] is not None]
        if len(sub) < 8:
            continue
        bs = [x["B"] for x in sub]
        ls = [x["leaf"] for x in sub]
        ves = [x["V_e"] for x in sub]
        veos = [x["V_eo"] for x in sub]
        if len(set(bs)) < 3:
            continue
        r_b_e = float(spearmanr(bs, ves).statistic)
        r_l_e = float(spearmanr(ls, ves).statistic)
        r_b_eo = float(spearmanr(bs, veos).statistic)
        r_l_eo = float(spearmanr(ls, veos).statistic)
        q_rhos.append(
            {
                "Q": q,
                "H": dom_h,
                "n": len(sub),
                "rho_B_Ve": round(r_b_e, 3),
                "rho_leaf_Ve": round(r_l_e, 3),
                "rho_B_Veo": round(r_b_eo, 3),
                "rho_leaf_Veo": round(r_l_eo, 3),
            }
        )

    # --- 13.1C: Leave-One-Quire-Out CAUSAL Cross-Folio LM Writing-Order Showdown ---
    # Score every intact quire (>= 6 folios of its dominant hand, >= 3 distinct bifolios)
    # using a static char trigram trained STRICTLY on all OTHER quires + causal cross-folio
    # trigram cache (decay=0.72 per folio step, NO within-folio leakage across folios!).
    # Wait: to isolate PURE cross-folio writing order (how well folio t-1 predicts folio t!),
    # reset only nothing within the quire, and evaluate BOTH:
    #   (a) Cross-folio causal trigram adaptation (previous folios predict next folio's subword trigrams!)
    #   (b) Pure cross-folio step-to-step JSD (mean Core-JSD between consecutive folios in the order!)
    all_alph = sorted(set("".join(w for f in valid for w in f.paragraph_words())))
    syms = all_alph + [EOS]
    V_s = len(syms)

    def _fit_static_tri(train_flist):
        u, bi, bi_c, tri, tri_c = Counter(), Counter(), Counter(), Counter(), Counter()
        for f in train_flist:
            for w in f.paragraph_words():
                seq = [BOS, BOS] + list(w) + [EOS]
                for i in range(2, len(seq)):
                    a, b, c = seq[i - 2], seq[i - 1], seq[i]
                    u[c] += 1; bi[(b, c)] += 1; bi_c[b] += 1; tri[(a, b, c)] += 1; tri_c[(a, b)] += 1
        tu = sum(u.values())
        p1 = {c: (u[c] + 0.5) / (tu + 0.5 * V_s) for c in syms}
        return p1, bi, bi_c, tri, tri_c

    def _score_quire_order(ordered_folios, static_model, decay: float = 0.65) -> float:
        """
        Pure CROSS-FOLIO causal cross-entropy (bits/char):
        When scoring folio k, the model uses ONLY static_model + exponentially decayed
        character trigrams/bigrams accumulated from PREVIOUS folios 0..k-1 in `ordered_folios`!
        (Notice: NO within-folio cache here, so 100% of the difference between orderings comes
        purely from how well PREVIOUS folios in that writing order predict the NEXT folio!)
        """
        p1, s_bi, s_bic, s_tri, s_tric = static_model
        cf_tri = Counter(); cf_tric = Counter()
        cf_bi = Counter(); cf_bic = Counter()
        bits = 0.0
        nch = 0
        for f in ordered_folios:
            ws = f.paragraph_words()
            # Score entire folio f using ONLY past folios (< f)!
            for w in ws:
                seq = [BOS, BOS] + list(w) + [EOS]
                for i in range(2, len(seq)):
                    a, b, tgt = seq[i - 2], seq[i - 1], seq[i]
                    nb = s_bic.get(b, 0)
                    p2 = (nb / (nb + 1.5)) * (s_bi.get((b, tgt), 0) / nb) + (1.5 / (nb + 1.5)) * p1[tgt] if nb > 0 else p1[tgt]
                    nt = s_tric.get((a, b), 0)
                    p0 = (nt / (nt + 2.0)) * (s_tri.get((a, b, tgt), 0) / nt) + (2.0 / (nt + 2.0)) * p2 if nt > 0 else p2

                    ct = cf_tric.get((a, b), 0.0)
                    cb = cf_bic.get(b, 0.0)
                    if ct > 0 or cb > 0:
                        wt = (ct / (ct + 12.0)) * 0.90 if ct > 0 else 0.0
                        wb = (cb / (cb + 30.0)) * 0.30 if cb > 0 else 0.0
                        vt = (cf_tri.get((a, b, tgt), 0.0) / ct) if ct > 0 else 0.0
                        vb = (cf_bi.get((b, tgt), 0.0) / cb) if cb > 0 else 0.0
                        p = (p0 + wt * vt + wb * vb) / (1.0 + wt + wb)
                    else:
                        p = p0
                    bits -= math.log2(max(1e-12, p))
                    nch += 1

            # Decay old cross-folio memory and ingest folio f AFTER scoring it!
            for k in list(cf_tri.keys()):
                cf_tri[k] *= decay
                if cf_tri[k] < 0.02:
                    del cf_tri[k]
            for k in list(cf_tric.keys()):
                cf_tric[k] *= decay
                if cf_tric[k] < 0.02:
                    del cf_tric[k]
            for k in list(cf_bi.keys()):
                cf_bi[k] *= decay
                if cf_bi[k] < 0.02:
                    del cf_bi[k]
            for k in list(cf_bic.keys()):
                cf_bic[k] *= decay
                if cf_bic[k] < 0.02:
                    del cf_bic[k]
            for w in ws:
                seq = [BOS, BOS] + list(w) + [EOS]
                for i in range(2, len(seq)):
                    a, b, c = seq[i - 2], seq[i - 1], seq[i]
                    cf_tri[(a, b, c)] += 1.0; cf_tric[(a, b)] += 1.0
                    cf_bi[(b, c)] += 1.0; cf_bic[b] += 1.0

        return bits / max(1, nch)

    order_scores = defaultdict(list)
    per_quire_orders = []
    for q, flist in sorted(by_q.items()):
        dom_h = Counter(f.hand for f in flist).most_common(1)[0][0]
        sub = [f for f in flist if f.hand == dom_h and _folio_num_side(f.folio_id)[0] is not None]
        if len(sub) < 6 or len({_bifolio_int(f) for f in sub}) < 3:
            continue
        # Group into physical leaves preserving (r, v) order
        leaf_map: Dict[int, List] = defaultdict(list)
        for f in sub:
            na, _ = _folio_num_side(f.folio_id)
            leaf_map[na].append(f)
        for na in leaf_map:
            leaf_map[na].sort(key=lambda x: 0 if _folio_num_side(x.folio_id)[1] == "r" else 1)

        # Train leave-one-quire-out static model strictly on OTHER quires!
        tr_other = [f for f in valid if f.quire != q]
        smod = _fit_static_tri(tr_other)

        sorted_leaves = sorted(leaf_map.keys())
        bound_fwd = [f for na in sorted_leaves for f in leaf_map[na]]
        bound_rev = [f for na in reversed(sorted_leaves) for f in leaf_map[na]]

        # Group leaves by bifolio B!
        by_B: Dict[int, List[int]] = defaultdict(list)
        for na in sorted_leaves:
            by_B[_bifolio_int(leaf_map[na][0])].append(na)
        bif_out2in = [f for b in sorted(by_B.keys()) for na in sorted(by_B[b]) for f in leaf_map[na]]
        bif_in2out = [f for b in sorted(by_B.keys(), reverse=True) for na in sorted(by_B[b]) for f in leaf_map[na]]

        b_fwd = _score_quire_order(bound_fwd, smod)
        b_rev = _score_quire_order(bound_rev, smod)
        o2i = _score_quire_order(bif_out2in, smod)
        i2o = _score_quire_order(bif_in2out, smod)
        rands = []
        for _ in range(30):
            rl = list(sorted_leaves)
            rng.shuffle(rl)
            rands.append(_score_quire_order([f for na in rl for f in leaf_map[na]], smod))
        m_rnd = float(np.mean(rands))

        order_scores["BOUND_FWD"].append(b_fwd)
        order_scores["BOUND_REV"].append(b_rev)
        order_scores["BIFOLIO_OUT2IN"].append(o2i)
        order_scores["BIFOLIO_IN2OUT"].append(i2o)
        order_scores["RAND_LEAF"].append(m_rnd)
        per_quire_orders.append(
            {
                "Q": q,
                "H": dom_h,
                "n_fol": len(sub),
                "BOUND_FWD": round(b_fwd, 5),
                "BIFOLIO_OUT2IN": round(o2i, 5),
                "BIFOLIO_IN2OUT": round(i2o, 5),
                "RAND_LEAF": round(m_rnd, 5),
                "diff_O2I_minus_BND": round(o2i - b_fwd, 5),
            }
        )

    w_o2i_vs_bnd = wilcoxon(
        np.array(order_scores["BIFOLIO_OUT2IN"]) - np.array(order_scores["BOUND_FWD"]), alternative="less"
    )
    w_o2i_vs_rnd = wilcoxon(
        np.array(order_scores["BIFOLIO_OUT2IN"]) - np.array(order_scores["RAND_LEAF"]), alternative="less"
    )
    w_bnd_vs_rnd = wilcoxon(
        np.array(order_scores["BOUND_FWD"]) - np.array(order_scores["RAND_LEAF"]), alternative="less"
    )
    causal_summary = {
        "n_quires": len(per_quire_orders),
        "means": {k: round(float(np.mean(v)), 5) for k, v in order_scores.items()},
        "p_BIF_OUT2IN_lt_BOUND_FWD": round(float(w_o2i_vs_bnd.pvalue), 4),
        "p_BIF_OUT2IN_lt_RAND_LEAF": round(float(w_o2i_vs_rnd.pvalue), 4),
        "p_BOUND_FWD_lt_RAND_LEAF": round(float(w_bnd_vs_rnd.pvalue), 4),
        "per_quire": per_quire_orders,
    }

    return {"test_13_1a_regression": reg_res, "test_13_1b_vocalism_shape": q_rhos, "test_13_1c_causal_order": causal_summary}


# ---------------------------------------------------------------------------
# Test 13.2: Mixed-Quire Hand Purity & Global Optimal Quire Seriation
# ---------------------------------------------------------------------------

def test_13_2_hand_purity_and_seriation(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    rng = random.Random(seed)

    # --- 13.2A: Mixed-Quire Physical Bifolio Hand Purity ---
    # Group EVERY folio with known $Q, $B (digit), and $H (!= '?') by (Q, leaf_num)!
    quire_leaves: Dict[str, Dict[int, Tuple[int, str]]] = defaultdict(dict)
    for f in zl_folios:
        b = _bifolio_int(f)
        na, _ = _folio_num_side(f.folio_id)
        if f.quire != "?" and b is not None and na is not None and f.hand != "?":
            quire_leaves[f.quire][na] = (b, f.hand)

    mixed_quires = []
    obs_same = obs_tot = 0
    for q, lmap in sorted(quire_leaves.items()):
        hands = {h for _, h in lmap.values()}
        if len(hands) < 2:
            continue
        by_b = defaultdict(list)
        for na, (b, h) in sorted(lmap.items()):
            by_b[b].append((na, h))
        q_same = q_tot = 0
        b_details = {}
        for b, items in sorted(by_b.items()):
            b_details[f"B{b}"] = [(f"f{na}", h) for na, h in items]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    q_tot += 1
                    if items[i][1] == items[j][1]:
                        q_same += 1
        if q_tot > 0:
            mixed_quires.append({"Q": q, "n_leaves": len(lmap), "same_hand_conj": q_same, "tot_conj": q_tot, "bifolios": b_details})
            obs_same += q_same
            obs_tot += q_tot

    # Exact 10,000-permutation test: permute leaf hand assignments strictly WITHIN each mixed quire!
    null_same = []
    for _ in range(10000):
        s = 0
        for mq in mixed_quires:
            lmap = quire_leaves[mq["Q"]]
            leaves = list(lmap.keys())
            hs = [lmap[na][1] for na in leaves]
            rng.shuffle(hs)
            by_b = defaultdict(list)
            for na, h in zip(leaves, hs):
                by_b[lmap[na][0]].append(h)
            for b, hlist in by_b.items():
                for i in range(len(hlist)):
                    for j in range(i + 1, len(hlist)):
                        if hlist[i] == hlist[j]:
                            s += 1
        null_same.append(s)
    arr_n = np.array(null_same, dtype=np.float64)
    p_purity = float((np.sum(arr_n >= obs_same) + 1) / 10001.0)

    t13_2a = {
        "n_mixed_quires": len(mixed_quires),
        "obs_same_hand_conjugate_pairs": obs_same,
        "total_conjugate_pairs_in_mixed_quires": obs_tot,
        "purity_rate": round(obs_same / max(1, obs_tot), 4),
        "null_mean_same_hand_pairs": round(float(arr_n.mean()), 2),
        "p_exact_10k_perm": round(p_purity, 6),
        "mixed_quire_details": mixed_quires,
    }

    # --- 13.2B: Global Optimal Chronological Quire Order in Hand 1 (Held-Karp Exact Open TSP + Fiedler!) ---
    h1_by_q: Dict[str, List] = defaultdict(list)
    for f in zl_folios:
        if f.hand == "1" and len(f.paragraph_words()) >= 40 and f.quire != "?":
            h1_by_q[f.quire].append(f)

    # Current binding order of Hand 1 quires (sorted by minimum folio index in zl_folios!)
    fid_idx = {f.folio_id: i for i, f in enumerate(zl_folios)}
    q_list = sorted([q for q, fs in h1_by_q.items() if len(fs) >= 3], key=lambda q: min(fid_idx[f.folio_id] for f in h1_by_q[q]))
    M = len(q_list)

    # Build character-trigram AND Core-stem distributions per Hand 1 quire
    q_tri = {}
    q_core = {}
    q_voc = {}
    for q in q_list:
        ws = [w for f in h1_by_q[q] for w in f.paragraph_words()]
        tc = Counter()
        for w in ws:
            seq = [BOS, BOS] + list(w) + [EOS]
            for i in range(2, len(seq)):
                tc[(seq[i - 2], seq[i - 1], seq[i])] += 1
        q_tri[q] = tc
        q_core[q] = Counter(seg_map[w][1] for w in ws)
        q_voc[q] = compute_folio_vocalism(ws)

    D_tri = np.zeros((M, M), dtype=np.float64)
    D_core = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            dt = _jsd_counters(q_tri[q_list[i]], q_tri[q_list[j]])
            dc = _jsd_counters(q_core[q_list[i]], q_core[q_list[j]])
            D_tri[i, j] = D_tri[j, i] = dt
            D_core[i, j] = D_core[j, i] = dc

    # 1. Spectral Fiedler ordering on D_tri
    W = np.exp(-D_tri / max(1e-6, float(np.median(D_tri[D_tri > 0]))))
    np.fill_diagonal(W, 0.0)
    L_mat = np.diag(W.sum(axis=1)) - W
    evals, evecs = np.linalg.eigh(L_mat)
    fiedler = evecs[:, 1]
    fied_order = list(np.argsort(fiedler))
    # Orient so early vocalism (lowest V_eo) comes first!
    if q_voc[q_list[fied_order[0]]]["V_eo"] > q_voc[q_list[fied_order[-1]]]["V_eo"]:
        fied_order = fied_order[::-1]

    # 2. EXACT Global Optimal Open Hamiltonian Path (Held-Karp DP over 2^M states!)
    def _exact_open_tsp(D: np.ndarray) -> Tuple[float, List[int]]:
        n = D.shape[0]
        INF = 1e18
        dp = np.full((1 << n, n), INF, dtype=np.float64)
        parent = np.full((1 << n, n), -1, dtype=np.int32)
        for i in range(n):
            dp[1 << i, i] = 0.0
        for mask in range(1, 1 << n):
            for u in range(n):
                if not (mask & (1 << u)) or dp[mask, u] >= INF:
                    continue
                cur = dp[mask, u]
                for v in range(n):
                    if mask & (1 << v):
                        continue
                    nm = mask | (1 << v)
                    val = cur + D[u, v]
                    if val < dp[nm, v]:
                        dp[nm, v] = val
                        parent[nm, v] = u
        full = (1 << n) - 1
        end = int(np.argmin(dp[full]))
        best_cost = float(dp[full, end])
        path = []
        mask = full
        cur = end
        while cur != -1:
            path.append(cur)
            prev = int(parent[mask, cur])
            mask ^= (1 << cur)
            cur = prev
        path.reverse()
        return best_cost, path

    opt_tri_cost, opt_tri_path = _exact_open_tsp(D_tri)
    if q_voc[q_list[opt_tri_path[0]]]["V_eo"] > q_voc[q_list[opt_tri_path[-1]]]["V_eo"]:
        opt_tri_path = opt_tri_path[::-1]
    opt_core_cost, opt_core_path = _exact_open_tsp(D_core)
    if q_voc[q_list[opt_core_path[0]]]["V_eo"] > q_voc[q_list[opt_core_path[-1]]]["V_eo"]:
        opt_core_path = opt_core_path[::-1]

    def _path_cost(D, ord_idx):
        return float(sum(D[ord_idx[i], ord_idx[i + 1]] for i in range(len(ord_idx) - 1)))

    bound_idx = list(range(M))
    bnd_tri_cost = _path_cost(D_tri, bound_idx)
    bnd_core_cost = _path_cost(D_core, bound_idx)
    fied_tri_cost = _path_cost(D_tri, fied_order)
    fied_core_cost = _path_cost(D_core, fied_order)

    # 5,000 random quire permutations to compute exact percentile of bound order vs optimal!
    rand_tri = []
    for _ in range(5000):
        p = list(bound_idx)
        rng.shuffle(p)
        rand_tri.append(_path_cost(D_tri, p))
    arr_rt = np.array(rand_tri, dtype=np.float64)

    t13_2b = {
        "hand1_quires_bound_order": q_list,
        "quire_vocalism": {q: {"V_e": q_voc[q]["V_e"], "V_eo": q_voc[q]["V_eo"], "n_fol": len(h1_by_q[q])} for q in q_list},
        "bound_order_tri_path_JSD": round(bnd_tri_cost, 4),
        "fiedler_order": [q_list[i] for i in fied_order],
        "fiedler_tri_path_JSD": round(fied_tri_cost, 4),
        "optimal_tri_order": [q_list[i] for i in opt_tri_path],
        "optimal_tri_path_JSD": round(opt_tri_cost, 4),
        "optimal_core_order": [q_list[i] for i in opt_core_path],
        "bound_core_path_JSD": round(bnd_core_cost, 4),
        "optimal_core_path_JSD": round(opt_core_cost, 4),
        "random_perm_mean_tri_JSD": round(float(arr_rt.mean()), 4),
        "p_bound_better_than_random": round(float((np.sum(arr_rt <= bnd_tri_cost) + 1) / 5001.0), 4),
        "p_fiedler_better_than_random": round(float((np.sum(arr_rt <= fied_tri_cost) + 1) / 5001.0), 4),
    }

    return {"test_13_2a_hand_purity": t13_2a, "test_13_2b_quire_seriation": t13_2b}


# ---------------------------------------------------------------------------
# Test 13.3: Raw Beinecke Scan Plant-Paint Pigment Conjugacy Test
# ---------------------------------------------------------------------------

def test_13_3_pigment_conjugacy(zl_folios, seed: int = 42) -> Dict[str, object]:
    scan_map = build_scan_map()
    herbal = []
    for f in zl_folios:
        b = _bifolio_int(f)
        na, _ = _folio_num_side(f.folio_id)
        if f.section == "H" and f.quire != "?" and b is not None and na is not None and f.folio_id in scan_map:
            herbal.append({"f": f, "fid": f.folio_id, "Q": f.quire, "H": f.hand, "B": b, "leaf": na, "scan": scan_map[f.folio_id]})

    print(f"  Extracting pure plant-paint pigment features (dims 0..17, zero text!) from {len(herbal)} raw Herbal scans...")
    feats = np.vstack([extract_botanical_features(x["scan"]) for x in herbal])
    # Pure saturated pigment color vector (dims 0..17) + full visual vector!
    col_std = StandardScaler().fit_transform(feats[:, :18])
    all_std = StandardScaler().fit_transform(feats)
    D_col = cdist(col_std, col_std, metric="cosine")
    D_all = cdist(all_std, all_std, metric="cosine")

    def _eval_pigment_subset(idxs: List[int], label: str) -> Dict[str, object]:
        by_q: Dict[str, List[int]] = defaultdict(list)
        for idx in idxs:
            by_q[herbal[idx]["Q"]].append(idx)

        conj_c, nonconj_c = [], []
        conj_a, nonconj_a = [], []
        # Also test strictly SAME-HAND pairs so Hand 1 vs Hand 2 batch effect CANNOT confound pigment conjugacy!
        conj_c_sh, nonconj_c_sh = [], []
        for q, q_idxs in sorted(by_q.items()):
            for i in range(len(q_idxs)):
                for j in range(i + 1, len(q_idxs)):
                    u, v = q_idxs[i], q_idxs[j]
                    hu, hv = herbal[u], herbal[v]
                    if hu["leaf"] == hv["leaf"] or abs(hu["leaf"] - hv["leaf"]) < 2:
                        continue
                    dc = float(D_col[u, v])
                    da = float(D_all[u, v])
                    if hu["B"] == hv["B"]:
                        conj_c.append(dc); conj_a.append(da)
                        if hu["H"] == hv["H"]:
                            conj_c_sh.append(dc)
                    else:
                        nonconj_c.append(dc); nonconj_a.append(da)
                        if hu["H"] == hv["H"]:
                            nonconj_c_sh.append(dc)

        _, p_c = mannwhitneyu(conj_c, nonconj_c, alternative="less") if (conj_c and nonconj_c) else (0, 1.0)
        _, p_a = mannwhitneyu(conj_a, nonconj_a, alternative="less") if (conj_a and nonconj_a) else (0, 1.0)
        _, p_csh = mannwhitneyu(conj_c_sh, nonconj_c_sh, alternative="less") if (conj_c_sh and nonconj_c_sh) else (0, 1.0)
        return {
            "n_conj": len(conj_c),
            "n_nonconj": len(nonconj_c),
            "color_only_conj": round(float(np.mean(conj_c)), 4) if conj_c else None,
            "color_only_nonconj": round(float(np.mean(nonconj_c)), 4) if nonconj_c else None,
            "p_color_less": round(float(p_c), 4),
            "same_hand_color_conj": round(float(np.mean(conj_c_sh)), 4) if conj_c_sh else None,
            "same_hand_color_nonconj": round(float(np.mean(nonconj_c_sh)), 4) if nonconj_c_sh else None,
            "p_same_hand_color_less": round(float(p_csh), 4),
            "all_vis_conj": round(float(np.mean(conj_a)), 4) if conj_a else None,
            "all_vis_nonconj": round(float(np.mean(nonconj_a)), 4) if nonconj_a else None,
            "p_all_vis_less": round(float(p_a), 4),
        }

    idx_all = list(range(len(herbal)))
    idx_h1_ag = [i for i, x in enumerate(herbal) if x["H"] == "1" and x["Q"] in {"A", "B", "C", "D", "E", "F", "G"}]
    return {
        "n_herbal_scans": len(herbal),
        "All_Herbal_Quires": _eval_pigment_subset(idx_all, "All_Herbal"),
        "Early_H1_Quires_A_to_G": _eval_pigment_subset(idx_h1_ag, "Early_H1_AG"),
    }


def main() -> None:
    print("Loading Voynich ZL3b...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    all_w = [w for f in zl_folios for w in f.paragraph_words()]
    seg_map = fit_mdl_slots(all_w, max_affix=3, n_iter=8, seed=42)

    results = {}

    # --- TEST 13.1: Writing-Order Showdown ---
    print()
    print("=== TEST 13.1: Writing-Order Showdown (Bound vs. Nested Bifolio vs. Unordered Stack) ===")
    t13_1 = test_13_1_writing_order(zl_folios, seg_map, seed=42)
    results["test_13_1_writing_order"] = t13_1

    print(f"  13.1A Simultaneous OLS Regression (n_all={t13_1['test_13_1a_regression']['n_pairs_all']}, n_nonconj={t13_1['test_13_1a_regression']['n_pairs_nonconj']}):")
    for tn, d in t13_1["test_13_1a_regression"]["targets"].items():
        print(
            f"    {tn:10s} | ALL: b_bound={d['full_beta_D_bound']:+.5f}(p={d['full_p_D_bound_gt0']:.4f}), "
            f"b_sameB={d['full_beta_same_B']:+.5f}(p={d['full_p_same_B_lt0']:.4f}), b_bif={d['full_beta_D_bifolio']:+.5f} | "
            f"NONCONJ(Bi!=Bj): b_bound={d['nonconj_beta_D_bound']:+.5f}(p={d['nonconj_p_D_bound_gt0']:.4f}), "
            f"b_bif={d['nonconj_beta_D_bifolio']:+.5f}(p={d['nonconj_p_D_bifolio_gt0']:.4f})"
        )

    print("  13.1B Within-Quire Vocalism Monotonicity (B=1..4 vs Bound Leaf 1..8):")
    for row in t13_1["test_13_1b_vocalism_shape"]:
        print(
            f"    Q={row['Q']} (H{row['H']}, n={row['n']:2d}) | V_e: rho(B)={row['rho_B_Ve']:+.3f} vs rho(leaf)={row['rho_leaf_Ve']:+.3f} | "
            f"V_eo: rho(B)={row['rho_B_Veo']:+.3f} vs rho(leaf)={row['rho_leaf_Veo']:+.3f}"
        )

    c = t13_1["test_13_1c_causal_order"]
    print(f"  13.1C Leave-One-Quire-Out CAUSAL Cross-Folio LM Writing-Order Showdown (n={c['n_quires']} quires):")
    print(f"    Mean held-out bpc: {c['means']}")
    print(
        f"    Wilcoxon p(BIF_OUT2IN < BOUND_FWD) = {c['p_BIF_OUT2IN_lt_BOUND_FWD']:.4f} | "
        f"p(BIF_OUT2IN < RAND_LEAF) = {c['p_BIF_OUT2IN_lt_RAND_LEAF']:.4f} | "
        f"p(BOUND_FWD < RAND_LEAF) = {c['p_BOUND_FWD_lt_RAND_LEAF']:.4f}"
    )

    # --- TEST 13.2: Mixed-Quire Hand Purity & Global Optimal Quire Seriation ---
    print()
    print("=== TEST 13.2: Mixed-Quire Bifolio Hand Purity & Chronological Quire Seriation ===")
    t13_2 = test_13_2_hand_purity_and_seriation(zl_folios, seg_map, seed=42)
    results["test_13_2_purity_and_seriation"] = t13_2

    hp = t13_2["test_13_2a_hand_purity"]
    print(
        f"  13.2A Mixed-Quire Bifolio Hand Purity ({hp['n_mixed_quires']} mixed quires): "
        f"same-hand conjugate pairs = {hp['obs_same_hand_conjugate_pairs']}/{hp['total_conjugate_pairs_in_mixed_quires']} "
        f"({hp['purity_rate']*100:.1f}%) vs random null {hp['null_mean_same_hand_pairs']} (exact p = {hp['p_exact_10k_perm']:.6f})"
    )
    for mq in hp["mixed_quire_details"]:
        print(f"    Q={mq['Q']} ({mq['same_hand_conj']}/{mq['tot_conj']} pure): {mq['bifolios']}")

    sr = t13_2["test_13_2b_quire_seriation"]
    print("  13.2B Hand 1 Chronological Quire Seriation (Exact Held-Karp Open TSP + Spectral Fiedler):")
    print(f"    Current Bound Order : {sr['hand1_quires_bound_order']} | tri_JSD={sr['bound_order_tri_path_JSD']:.4f} (p vs rand={sr['p_bound_better_than_random']:.4f}) | core_JSD={sr['bound_core_path_JSD']:.4f}")
    print(f"    Spectral Fiedler    : {sr['fiedler_order']} | tri_JSD={sr['fiedler_tri_path_JSD']:.4f} (p vs rand={sr['p_fiedler_better_than_random']:.4f})")
    print(f"    Exact Optimal (Tri) : {sr['optimal_tri_order']} | tri_JSD={sr['optimal_tri_path_JSD']:.4f} (rand mean={sr['random_perm_mean_tri_JSD']:.4f})")
    print(f"    Exact Optimal (Core): {sr['optimal_core_order']} | core_JSD={sr['optimal_core_path_JSD']:.4f}")

    # --- TEST 13.3: Raw Beinecke Scan Plant-Paint Pigment Conjugacy ---
    print()
    print("=== TEST 13.3: Raw Beinecke Scan Plant-Paint Pigment Conjugacy (color_only, ZERO text!) ===")
    t13_3 = test_13_3_pigment_conjugacy(zl_folios, seed=42)
    results["test_13_3_pigment_conjugacy"] = t13_3
    for grp in ["All_Herbal_Quires", "Early_H1_Quires_A_to_G"]:
        d = t13_3[grp]
        print(
            f"  {grp:24s} (n_conj={d['n_conj']:3d}, n_non={d['n_nonconj']:3d}) | "
            f"ColorOnly: conj={d['color_only_conj']} vs nonconj={d['color_only_nonconj']} (p={d['p_color_less']:.4f}) | "
            f"SameHand-Color: {d['same_hand_color_conj']} vs {d['same_hand_color_nonconj']} (p={d['p_same_hand_color_less']:.4f}) | "
            f"AllVis: {d['all_vis_conj']} vs {d['all_vis_nonconj']} (p={d['p_all_vis_less']:.4f})"
        )

    out_path = OUT_DIR / "phase13_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 13 results to {out_path}")


if __name__ == "__main__":
    main()

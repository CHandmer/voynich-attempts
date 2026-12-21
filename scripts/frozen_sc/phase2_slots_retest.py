"""
Phase 2 (Part B): Fixed Type-Level MDL 3-Slot (Prefix, Core, Suffix) Decomposition
for Test 2.1, plus non-degenerate Rugg Grille & Timm Self-Citation controls
and prose Finnish (Bible) check for Test 2.3.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase1_fingerprint import mm_entropy
from phase2_structure import (
    cond_mi_corrected,
    evaluate_self_citation_drift,
    generate_rugg_grille,
    generate_timm_selfcite,
    make_pseudo_pages,
    mutual_info_corrected,
)

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_mdl_slots(
    words: Sequence[str], max_affix: int = 3, n_iter: int = 8, seed: int = 42
) -> Dict[str, Tuple[str, str, str]]:
    """
    Unsupervised Morfessor/Goldsmith-style Type-Level Two-Part MDL 3-slot segmenter.
    Each word type w is assigned a split (p, c, s) with |p|<=max_affix, |s|<=max_affix, |c|>=1.
    Objective:
      MDL = sum_{u in V_P U V_C U V_S} (|u| + 1) * B_char
            + sum_{w in V_W} (-log2 P(p_w) - log2 P(c_w) - log2 P(s_w))
    where B_char = log2(|Sigma| + 1) and probabilities are type-level frequencies.
    """
    rng = random.Random(seed)
    types = sorted(set(words))
    alph_size = max(2, len(set("".join(types))))
    B = math.log2(alph_size + 1)

    # Candidate splits per word type
    splits: Dict[str, List[Tuple[str, str, str]]] = {}
    for w in types:
        L = len(w)
        cands = []
        max_p = min(max_affix, L - 1)
        for lp in range(0, max_p + 1):
            max_s = min(max_affix, L - lp - 1)
            for ls in range(0, max_s + 1):
                p = w[:lp]
                s = w[L - ls :] if ls > 0 else ""
                c = w[lp : L - ls] if ls > 0 else w[lp:]
                cands.append((p, c, s))
        splits[w] = cands

    # Initialize by choosing a balanced split (e.g. heuristic middle core or random)
    # Using unsegmented init first causes coordinate descent to immediately discover shared affixes!
    assign: Dict[str, Tuple[str, str, str]] = {}
    cp = Counter()
    cc = Counter()
    cs = Counter()
    # Warm-start: score candidate prefixes/suffixes by raw type frequency across lexicon
    pre_freq = Counter()
    suf_freq = Counter()
    for w in types:
        L = len(w)
        for lp in range(1, min(max_affix, L - 1) + 1):
            pre_freq[w[:lp]] += 1
        for ls in range(1, min(max_affix, L - 1) + 1):
            suf_freq[w[L - ls :]] += 1

    for w in types:
        # Pick initial split maximizing pre_freq + suf_freq (only if affix occurs >= 5 times)
        best = ("", w, "")
        best_sc = 0
        for p, c, s in splits[w]:
            sc = (pre_freq[p] if len(p) > 0 and pre_freq[p] >= 5 else 0) + (
                suf_freq[s] if len(s) > 0 and suf_freq[s] >= 5 else 0
            )
            if sc > best_sc:
                best_sc = sc
                best = (p, c, s)
        assign[w] = best
        cp[best[0]] += 1
        cc[best[1]] += 1
        cs[best[2]] += 1

    N_types = len(types)
    log_N = math.log2(N_types + 1)

    # Coordinate descent minimizing two-part MDL over word types
    order = list(types)
    for it in range(n_iter):
        rng.shuffle(order)
        changed = 0
        for w in order:
            old_p, old_c, old_s = assign[w]
            cp[old_p] -= 1
            if cp[old_p] == 0:
                del cp[old_p]
            cc[old_c] -= 1
            if cc[old_c] == 0:
                del cc[old_c]
            cs[old_s] -= 1
            if cs[old_s] == 0:
                del cs[old_s]

            best_cost = float("inf")
            best_split = (old_p, old_c, old_s)
            for p, c, s in splits[w]:
                np_cnt = cp.get(p, 0)
                nc_cnt = cc.get(c, 0)
                ns_cnt = cs.get(s, 0)

                # Incremental lexicon cost (only paid if morpheme is not yet in lexicon)
                lex_cost = 0.0
                if np_cnt == 0 and p != "":
                    lex_cost += (len(p) + 1) * B
                if nc_cnt == 0:
                    lex_cost += (len(c) + 1) * B
                if ns_cnt == 0 and s != "":
                    lex_cost += (len(s) + 1) * B

                # Incremental pointer encoding cost (Dirichlet-smoothed type probability)
                ptr_cost = (
                    (log_N - math.log2(np_cnt + 0.5))
                    + (log_N - math.log2(nc_cnt + 0.5))
                    + (log_N - math.log2(ns_cnt + 0.5))
                )
                cost = lex_cost + ptr_cost
                if cost < best_cost:
                    best_cost = cost
                    best_split = (p, c, s)

            assign[w] = best_split
            cp[best_split[0]] += 1
            cc[best_split[1]] += 1
            cs[best_split[2]] += 1
            if best_split != (old_p, old_c, old_s):
                changed += 1
        if changed == 0:
            break

    return assign


def evaluate_mdl_slot_channels(
    pages: List[Tuple[str, str, List[List[str]]]],
    seg_map: Dict[str, Tuple[str, str, str]],
    seed: int = 42,
) -> Dict[str, object]:
    """Compute the full pre-registered Test 2.1 Slot Information Profile."""
    all_words = [w for _, _, lines in pages for ln in lines for w in ln]
    Ps, Cs, Ss = [], [], []
    page_ids, sec_ids, line_pos = [], [], []
    p_prev, c_prev, s_prev = [], [], []
    p_next, c_next, s_next = [], [], []

    for pid, sid, lines in pages:
        for ln in lines:
            L = len(ln)
            if L == 0:
                continue
            parsed = [seg_map[w] for w in ln]
            for idx, (p, c, s) in enumerate(parsed):
                Ps.append(p)
                Cs.append(c)
                Ss.append(s)
                page_ids.append(pid)
                sec_ids.append(sid)
                lp = "single" if L == 1 else ("start" if idx == 0 else ("end" if idx == L - 1 else "mid"))
                line_pos.append(lp)
            for idx in range(L - 1):
                p0, c0, s0 = parsed[idx]
                p1, c1, s1 = parsed[idx + 1]
                p_prev.append(p0)
                c_prev.append(c0)
                s_prev.append(s0)
                p_next.append(p1)
                c_next.append(c1)
                s_next.append(s1)

    def _cap(seq: List[str], topk: int = 80) -> List[str]:
        keep = {k for k, _ in Counter(seq).most_common(topk)}
        return [x if x in keep else "<RARE>" for x in seq]

    Ps_c = _cap(Ps, 60)
    Cs_c = _cap(Cs, 100)
    Ss_c = _cap(Ss, 60)
    pp_c, cp_c, sp_c = _cap(p_prev, 60), _cap(c_prev, 100), _cap(s_prev, 60)
    pn_c, cn_c, sn_c = _cap(p_next, 60), _cap(c_next, 100), _cap(s_next, 60)

    H_P = mm_entropy(Counter(Ps))
    H_C = mm_entropy(Counter(Cs))
    H_S = mm_entropy(Counter(Ss))

    mi_PS, _ = mutual_info_corrected(Ps_c, Ss_c, n_perm=15, seed=seed)
    cmi_PS_given_C = cond_mi_corrected(Ps_c, Ss_c, Cs_c, n_perm=15, seed=seed)

    mi_P_sec, _ = mutual_info_corrected(Ps_c, sec_ids, n_perm=15, seed=seed)
    mi_C_sec, _ = mutual_info_corrected(Cs_c, sec_ids, n_perm=15, seed=seed)
    mi_S_sec, _ = mutual_info_corrected(Ss_c, sec_ids, n_perm=15, seed=seed)

    cmi_P_page = cond_mi_corrected(Ps_c, page_ids, sec_ids, n_perm=12, seed=seed)
    cmi_C_page = cond_mi_corrected(Cs_c, page_ids, sec_ids, n_perm=12, seed=seed)
    cmi_S_page = cond_mi_corrected(Ss_c, page_ids, sec_ids, n_perm=12, seed=seed)

    mi_P_lp, _ = mutual_info_corrected(Ps_c, line_pos, n_perm=15, seed=seed)
    mi_C_lp, _ = mutual_info_corrected(Cs_c, line_pos, n_perm=15, seed=seed)
    mi_S_lp, _ = mutual_info_corrected(Ss_c, line_pos, n_perm=15, seed=seed)

    mi_S_to_P, _ = mutual_info_corrected(sp_c, pn_c, n_perm=15, seed=seed)
    mi_P_to_P, _ = mutual_info_corrected(pp_c, pn_c, n_perm=15, seed=seed)
    mi_C_to_C, _ = mutual_info_corrected(cp_c, cn_c, n_perm=15, seed=seed)
    mi_S_to_S, _ = mutual_info_corrected(sp_c, sn_c, n_perm=15, seed=seed)
    mi_C_to_P, _ = mutual_info_corrected(cp_c, pn_c, n_perm=15, seed=seed)
    mi_S_to_C, _ = mutual_info_corrected(sp_c, cn_c, n_perm=15, seed=seed)

    # Effective rank (participation ratio of SVD singular values) of the P x S count matrix
    p_top = [k for k, _ in Counter(Ps).most_common(40)]
    s_top = [k for k, _ in Counter(Ss).most_common(40)]
    p2i = {k: i for i, k in enumerate(p_top)}
    s2i = {k: i for i, k in enumerate(s_top)}
    M = np.zeros((len(p_top), len(s_top)), dtype=np.float64)
    for p, s in zip(Ps, Ss):
        if p in p2i and s in s2i:
            M[p2i[p], s2i[s]] += 1.0
    sv = np.linalg.svd(M, compute_uv=False)
    sv2 = sv ** 2
    eff_rank_PS = float((sv2.sum() ** 2) / max(1e-12, (sv2 ** 2).sum()))

    return {
        "n_tokens": len(all_words),
        "n_P": len(set(Ps)),
        "n_C": len(set(Cs)),
        "n_S": len(set(Ss)),
        "H_P": round(H_P, 3),
        "H_C": round(H_C, 3),
        "H_S": round(H_S, 3),
        "I_P_S": round(mi_PS, 4),
        "I_P_S_given_C": round(cmi_PS_given_C, 4),
        "eff_rank_PS": round(eff_rank_PS, 3),
        "I_P_sec": round(mi_P_sec, 4),
        "I_C_sec": round(mi_C_sec, 4),
        "I_S_sec": round(mi_S_sec, 4),
        "I_P_page_g_sec": round(cmi_P_page, 4),
        "I_C_page_g_sec": round(cmi_C_page, 4),
        "I_S_page_g_sec": round(cmi_S_page, 4),
        "I_P_linepos": round(mi_P_lp, 4),
        "I_C_linepos": round(mi_C_lp, 4),
        "I_S_linepos": round(mi_S_lp, 4),
        "I_Sprev_Pnext": round(mi_S_to_P, 4),
        "I_Pprev_Pnext": round(mi_P_to_P, 4),
        "I_Cprev_Cnext": round(mi_C_to_C, 4),
        "I_Sprev_Snext": round(mi_S_to_S, 4),
        "I_Cprev_Pnext": round(mi_C_to_P, 4),
        "I_Sprev_Cnext": round(mi_S_to_C, 4),
        "top_P": [(k, v) for k, v in Counter(Ps).most_common(10)],
        "top_C": [(k, v) for k, v in Counter(Cs).most_common(10)],
        "top_S": [(k, v) for k, v in Counter(Ss).most_common(10)],
    }


def main() -> None:
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    vms_pages, vms_pages_A, vms_pages_B = [], [], []
    for f in zl_folios:
        lines = [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]
        if not lines:
            continue
        item = (f.folio_id, f.section, lines)
        vms_pages.append(item)
        if f.language == "A":
            vms_pages_A.append(item)
        elif f.language == "B":
            vms_pages_B.append(item)

    vms_words_all = [w for _, _, lines in vms_pages for ln in lines for w in ln]
    print("Fitting Type-Level MDL 3-slot segmenter on Voynich...")
    vms_seg = fit_mdl_slots(vms_words_all, max_affix=3, n_iter=8, seed=42)

    # Generate FIXED non-degenerate Rugg Grille and Timm Self-Citation controls
    rugg_pages = generate_rugg_grille(vms_pages, vms_seg, seed=42)
    timm_pages = generate_timm_selfcite(vms_pages, vms_seg, copy_prob=0.65, mutate_prob=0.75, window=20, seed=42)

    corpora = load_comparison_corpora(min_tokens=15000)
    comp_keys = [
        "med:lat_med_herbal",
        "med:gmh",
        "med:fro",
        "med:ara_cla",
        "med:heb_med",
        "genre:eng_simples",
        "genre:cat_coch",
        "bible:Italian",
        "bible:Turkish",
        "bible:Finnish",
        "bible:Vietnamese",
    ]
    comp_pages = {k: make_pseudo_pages(corpora[k][1], n_tokens=25000) for k in comp_keys if k in corpora}

    results = {"test_2_1_mdl_slots": {}, "test_2_3_fixed_controls": {}}

    print()
    print("=== TEST 2.1 (MDL Fixed): Unsupervised 3-Slot Information Channels ===")
    targets = [
        ("VMS:ZL_all", vms_pages, vms_seg),
        ("VMS:ZL_A", vms_pages_A, None),
        ("VMS:ZL_B", vms_pages_B, None),
        ("ctrl:Rugg_Grille", rugg_pages, None),
        ("ctrl:Timm_SelfCite", timm_pages, None),
    ] + [(k, comp_pages[k], None) for k in comp_keys if k in comp_pages]

    for name, pgs, pre_seg in targets:
        w_all = [w for _, _, lines in pgs for ln in lines for w in ln]
        seg = pre_seg if pre_seg is not None else fit_mdl_slots(w_all, max_affix=3, n_iter=8, seed=42)
        sc = evaluate_mdl_slot_channels(pgs, seg, seed=42)
        results["test_2_1_mdl_slots"][name] = sc
        print(
            f"  {name:18s} | H(P/C/S)={sc['H_P']:.2f}/{sc['H_C']:.2f}/{sc['H_S']:.2f} | "
            f"I(P;S)={sc['I_P_S']:.3f} I(P;S|C)={sc['I_P_S_given_C']:.3f} rk={sc['eff_rank_PS']:.2f} | "
            f"Sec(P/C/S)={sc['I_P_sec']:.3f}/{sc['I_C_sec']:.3f}/{sc['I_S_sec']:.3f} | "
            f"Pg|S(P/C/S)={sc['I_P_page_g_sec']:.3f}/{sc['I_C_page_g_sec']:.3f}/{sc['I_S_page_g_sec']:.3f} | "
            f"LP(P/C/S)={sc['I_P_linepos']:.3f}/{sc['I_C_linepos']:.3f}/{sc['I_S_linepos']:.3f} | "
            f"S->P={sc['I_Sprev_Pnext']:.3f} C->C={sc['I_Cprev_Cnext']:.3f} S->S={sc['I_Sprev_Snext']:.3f}"
        )

    print()
    for inspect in ["VMS:ZL_all", "med:lat_med_herbal", "bible:Turkish", "med:ara_cla"]:
        if inspect in results["test_2_1_mdl_slots"]:
            sc = results["test_2_1_mdl_slots"][inspect]
            print(f"  [{inspect}] top P: {[x[0] for x in sc['top_P'][:8]]}")
            print(f"  [{inspect}] top C: {[x[0] for x in sc['top_C'][:8]]}")
            print(f"  [{inspect}] top S: {[x[0] for x in sc['top_S'][:8]]}")

    print()
    print("=== TEST 2.3 (Fixed Controls & Prose Finnish): Self-Citation Drift ===")
    for name, pgs in [
        ("ctrl:Rugg_Grille", rugg_pages),
        ("ctrl:Timm_SelfCite", timm_pages),
        ("bible:Finnish", comp_pages["bible:Finnish"]),
    ]:
        dr = evaluate_self_citation_drift(pgs, lags=(1, 2, 3, 5, 10, 20), n_shuffles=25, seed=42)
        results["test_2_3_fixed_controls"][name] = dr
        k1, k2, k5 = dr["lags"]["k1"], dr["lags"]["k2"], dr["lags"]["k5"]
        nd = dr["near_dup_regions"]
        print(
            f"  {name:18s} | k1_d={k1['diff_dist']:+.4f} (z={k1['z_nonid_dist']:+6.1f}) | "
            f"k2_d={k2['diff_dist']:+.4f} (z={k2['z_nonid_dist']:+6.1f}) | "
            f"k5_d={k5['diff_dist']:+.4f} (z={k5['z_nonid_dist']:+6.1f}) | "
            f"ndRat={nd['total_ratio']:.2f} (pre/cor/suf={nd['prefix_only']['ratio']:.2f}/{nd['core_only']['ratio']:.2f}/{nd['suffix_only']['ratio']:.2f}) | "
            f"drift={dr['beta_drift']:+.5f} (r={dr['r_drift']:+.2f}, p={dr['p_drift']:.4f})"
        )

    out_path = OUT_DIR / "phase2_slots_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

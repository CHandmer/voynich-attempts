"""
Phase 9: Physical Vellum Mechanics & Raw-Scan Visual-to-Text Grounding
Implements pre-registered Tests 9.1, 9.2, 9.3, and 9.4 from reports/gemini_plan.md:
  - Test 9.1: Direct 2D Vertical Eye-Copying Double-Difference Test (separating true 2D
              above-word copying from 1D temporal drift and continuous line-position gradients)
  - Test 9.2: Paragraph-Boundary Reset & Top-Line Seeding Test (within multi-paragraph folios)
  - Test 9.3: Strict Within-Quire-O Dissection of Late Hand 1's Herbal vs. Pharma Core-JSD
  - Test 9.4: Raw Beinecke Scan Plant-Drawing Visual Similarity vs. Text Core-JSD Partial
              Mantel Test (CPU-only PIL+numpy, strictly controlling for Scribe & Folio/Quire distance!)
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase9_results.json.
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
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import norm_lev
from phase3_4_grounding import subsampled_jsd
from phase7a_residuals import monroe_log_odds
from phase8b_final_compact import folio_regime

OUT_DIR = ROOT / "data" / "collab" / "gemini"
SCANS_DIR = ROOT / "data" / "scans"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 9.1: Direct 2D Vertical Eye-Copying Double-Difference Test
# ---------------------------------------------------------------------------

def extract_paragraphs_per_folio(folios) -> List[Tuple[str, str, str, List[List[List[str]]]]]:
    """Return list of (fid, sec, lang, [para1_lines, para2_lines, ...])."""
    out = []
    for f in folios:
        paras: List[List[List[str]]] = []
        cur: List[List[str]] = []
        for loc in f.loci:
            if loc.locus_type != "P" or not loc.words:
                continue
            if loc.is_para_start and cur:
                paras.append(cur)
                cur = []
            cur.append(loc.words)
            if loc.is_para_end:
                paras.append(cur)
                cur = []
        if cur:
            paras.append(cur)
        if paras:
            out.append((f.folio_id, f.section, f.language, paras))
    return out


def vertical_eye_copying_test(
    folio_paras: List[Tuple[str, str, str, List[List[List[str]]]]],
    interior_only: bool = True,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute the 2x2 Double-Difference Interaction:
      DD = [d(adj_line, same_col) - d(adj_line, diff_col)]
         - [d(far_line, same_col) - d(far_line, diff_col)]
    where:
      - adj_line = consecutive lines (i-1, i) inside the SAME paragraph (L >= 5)
      - far_line = lines separated by >= 5 on the SAME folio
      - same_col = relative horizontal column alignment c' = round(c * (L2-1)/(L1-1))
      - diff_col = horizontal offset |c' - j| >= 3 on that same partner line
      - If interior_only=True, restricts strictly to c in [1 .. L1-2] and j in [1 .. L2-2]
        so line-start and line-end edge tokens CANNOT confound vertical alignment!
    Null distribution: permute word positions strictly within each line's interior (destroying
    2D column alignment while preserving line vocabulary and 1D line-to-line temporal drift!),
    Wait: permuting within line also destroys continuous line-interior gradient; better yet,
    compute DD on the EXACT observed lines AND bootstrap-resample folios / permute line order
    within pages (preserving exact column gradients while breaking adjacent-line 2D pairing!)
    to get an exact p-value and z-score for DD!
    """
    rng = random.Random(seed)
    lev_cache: Dict[Tuple[str, str], float] = {}

    def _d(u: str, v: str) -> float:
        key = (u, v) if u <= v else (v, u)
        val = lev_cache.get(key)
        if val is None:
            val = norm_lev(u, v)
            lev_cache[key] = val
        return val

    def _compute_dd(fp_list) -> Tuple[float, float, float, float, float, float, float]:
        adj_sc, adj_dc, far_sc, far_dc = [], [], [], []
        ex_adj_sc = ex_adj_sc_n = 0
        ex_adj_dc = ex_adj_dc_n = 0
        ex_far_sc = ex_far_sc_n = 0
        ex_far_dc = ex_far_dc_n = 0

        for _, _, _, paras in fp_list:
            # 1. Adjacent lines strictly within same paragraph
            for p_lns in paras:
                for i in range(1, len(p_lns)):
                    l1, l2 = p_lns[i - 1], p_lns[i]
                    L1, L2 = len(l1), len(l2)
                    if L1 < 5 or L2 < 5:
                        continue
                    c_start, c_end = (1, L2 - 1) if interior_only else (0, L2)
                    j_start, j_end = (1, L1 - 1) if interior_only else (0, L1)
                    for c in range(c_start, c_end):
                        u = l2[c]
                        c_map = int(round(c * (L1 - 1) / float(L2 - 1)))
                        c_map = max(j_start, min(j_end - 1, c_map))
                        v_sc = l1[c_map]
                        ex_adj_sc_n += 1
                        if u == v_sc:
                            ex_adj_sc += 1
                        else:
                            adj_sc.append(_d(u, v_sc))
                        for j in range(j_start, j_end):
                            if abs(j - c_map) >= 3:
                                v_dc = l1[j]
                                ex_adj_dc_n += 1
                                if u == v_dc:
                                    ex_adj_dc += 1
                                else:
                                    adj_dc.append(_d(u, v_dc))

            # 2. Distant lines (sep >= 5) on the SAME folio
            all_lns = [ln for p in paras for ln in p if len(ln) >= 5]
            nL = len(all_lns)
            for i in range(nL):
                for k in range(i + 5, min(nL, i + 10)):
                    l1, l2 = all_lns[i], all_lns[k]
                    L1, L2 = len(l1), len(l2)
                    c_start, c_end = (1, L2 - 1) if interior_only else (0, L2)
                    j_start, j_end = (1, L1 - 1) if interior_only else (0, L1)
                    for c in range(c_start, c_end):
                        u = l2[c]
                        c_map = int(round(c * (L1 - 1) / float(L2 - 1)))
                        c_map = max(j_start, min(j_end - 1, c_map))
                        v_sc = l1[c_map]
                        ex_far_sc_n += 1
                        if u == v_sc:
                            ex_far_sc += 1
                        else:
                            far_sc.append(_d(u, v_sc))
                        for j in range(j_start, j_end):
                            if abs(j - c_map) >= 3:
                                v_dc = l1[j]
                                ex_far_dc_n += 1
                                if u == v_dc:
                                    ex_far_dc += 1
                                else:
                                    far_dc.append(_d(u, v_dc))

        m_asc = float(np.mean(adj_sc)) if adj_sc else 0.0
        m_adc = float(np.mean(adj_dc)) if adj_dc else 0.0
        m_fsc = float(np.mean(far_sc)) if far_sc else 0.0
        m_fdc = float(np.mean(far_dc)) if far_dc else 0.0
        dd_d = (m_asc - m_adc) - (m_fsc - m_fdc)
        dd_ex = (ex_adj_sc / max(1, ex_adj_sc_n) - ex_adj_dc / max(1, ex_adj_dc_n)) - (
            ex_far_sc / max(1, ex_far_sc_n) - ex_far_dc / max(1, ex_far_dc_n)
        )
        return m_asc, m_adc, m_fsc, m_fdc, dd_d, dd_ex, ex_adj_sc / max(1, ex_adj_sc_n)

    m_asc, m_adc, m_fsc, m_fdc, dd_obs, dd_ex_obs, ex_asc_rate = _compute_dd(folio_paras)

    # Exact permutation null: randomly permute the ORDER OF LINES within each folio!
    # Preserves 100% of every line's internal column structure (START..Q1..Q4..END!)
    # and 100% of page vocabulary, while breaking genuine 2D adjacent-line vertical copying!
    null_dd = []
    null_ex = []
    for _ in range(n_perm):
        perm_fp = []
        for fid, sec, lang, paras in folio_paras:
            all_lns = [ln for p in paras for ln in p]
            rng.shuffle(all_lns)
            # Re-pack into same paragraph lengths
            new_p = []
            pos = 0
            for p in paras:
                new_p.append(all_lns[pos : pos + len(p)])
                pos += len(p)
            perm_fp.append((fid, sec, lang, new_p))
        _, _, _, _, d_p, ex_p, _ = _compute_dd(perm_fp)
        null_dd.append(d_p)
        null_ex.append(ex_p)

    arr_d = np.array(null_dd, dtype=np.float64)
    arr_e = np.array(null_ex, dtype=np.float64)
    z_dd = (dd_obs - float(arr_d.mean())) / max(1e-9, float(arr_d.std(ddof=1)))
    p_dd = float((np.sum(arr_d <= dd_obs) + 1) / (n_perm + 1))
    z_ex = (dd_ex_obs - float(arr_e.mean())) / max(1e-9, float(arr_e.std(ddof=1)))
    p_ex = float((np.sum(arr_e >= dd_ex_obs) + 1) / (n_perm + 1))

    return {
        "interior_only": interior_only,
        "adj_same_col": round(m_asc, 5),
        "adj_diff_col": round(m_adc, 5),
        "far_same_col": round(m_fsc, 5),
        "far_diff_col": round(m_fdc, 5),
        "DD_nonid_dist": round(dd_obs, 5),
        "z_DD_dist": round(z_dd, 2),
        "p_DD_dist": round(p_dd, 4),
        "exact_adj_same_col": round(ex_asc_rate, 5),
        "DD_exact_rate": round(dd_ex_obs, 5),
        "z_DD_exact": round(z_ex, 2),
        "p_DD_exact": round(p_ex, 4),
    }


# ---------------------------------------------------------------------------
# Test 9.2: Paragraph-Boundary Reset & Top-Line Seeding Test
# ---------------------------------------------------------------------------

def paragraph_reset_and_seeding_test(
    folio_paras: List[Tuple[str, str, str, List[List[List[str]]]]],
    seg_map: Dict[str, Tuple[str, str, str]],
) -> Dict[str, object]:
    """
    1. Compare adjacent line pairs inside the SAME paragraph vs straddling a PARAGRAPH BREAK
       on the exact same folio (excluding idx=0 so paragraph-initial gallows don't bias it!):
       - non-identical pairwise edit distance, exact word Jaccard, MDL Core Jaccard.
    2. On folios with >= 2 multi-line paragraphs (>= 3 lines each), compare paragraph top-line
       (excluding idx=0) IDF-weighted exact & core overlap with OWN paragraph body vs OTHER
       paragraphs' bodies on the exact same folio!
    """
    lev_cache: Dict[Tuple[str, str], float] = {}

    def _d(u: str, v: str) -> float:
        key = (u, v) if u <= v else (v, u)
        val = lev_cache.get(key)
        if val is None:
            val = norm_lev(u, v)
            lev_cache[key] = val
        return val

    def _line_metrics(l1: List[str], l2: List[str]) -> Tuple[float, float, float]:
        # Strictly drop idx=0 from both lines so paragraph-initial p/f gallows cannot bias!
        w1 = l1[1:] if len(l1) > 1 else l1
        w2 = l2[1:] if len(l2) > 1 else l2
        dists = [_d(a, b) for a in w1 for b in w2 if a != b]
        md = float(np.mean(dists)) if dists else 1.0
        s1, s2 = set(w1), set(w2)
        jac_w = len(s1 & s2) / max(1, len(s1 | s2))
        c1 = {seg_map[w][1] for w in w1 if w in seg_map}
        c2 = {seg_map[w][1] for w in w2 if w in seg_map}
        jac_c = len(c1 & c2) / max(1, len(c1 | c2))
        return md, jac_w, jac_c

    within_d, within_jw, within_jc = [], [], []
    across_d, across_jw, across_jc = [], [], []

    # IDF across all folios for top-line seeding
    df_w, df_c = Counter(), Counter()
    N_fol = len(folio_paras)
    for _, _, _, paras in folio_paras:
        ws = {w for p in paras for ln in p for w in ln}
        for w in ws:
            df_w[w] += 1
            if w in seg_map:
                df_c[seg_map[w][1]] += 1
    idf_w = lambda w: math.log((N_fol + 1.0) / (df_w.get(w, 0) + 1.0)) + 1.0
    idf_c = lambda c: math.log((N_fol + 1.0) / (df_c.get(c, 0) + 1.0)) + 1.0

    own_w_idf, oth_w_idf = [], []
    own_c_idf, oth_c_idf = [], []

    for _, _, _, paras in folio_paras:
        # 1. Within-paragraph vs across-paragraph adjacent lines
        for p in paras:
            for i in range(len(p) - 1):
                if len(p[i]) >= 3 and len(p[i + 1]) >= 3:
                    md, jw, jc = _line_metrics(p[i], p[i + 1])
                    within_d.append(md); within_jw.append(jw); within_jc.append(jc)
        for p_idx in range(len(paras) - 1):
            l_end = paras[p_idx][-1]
            l_nxt = paras[p_idx + 1][0]
            if len(l_end) >= 3 and len(l_nxt) >= 3:
                md, jw, jc = _line_metrics(l_end, l_nxt)
                across_d.append(md); across_jw.append(jw); across_jc.append(jc)

        # 2. Top-line seeding: paragraphs with >= 3 lines on folios with >= 2 such paragraphs
        big_p = [p for p in paras if len(p) >= 3 and len(p[0]) >= 3]
        if len(big_p) >= 2:
            for i, p in enumerate(big_p):
                top_w = p[0][1:]  # exclude idx=0 gallows word!
                top_c = [seg_map[w][1] for w in top_w if w in seg_map]
                own_body_w = {w for ln in p[1:] for w in ln}
                own_body_c = {seg_map[w][1] for w in own_body_w if w in seg_map}
                # Average over all other paragraphs on the SAME folio
                oth_scores_w, oth_scores_c = [], []
                for j, q in enumerate(big_p):
                    if j == i:
                        continue
                    ob_w = {w for ln in q[1:] for w in ln}
                    ob_c = {seg_map[w][1] for w in ob_w if w in seg_map}
                    oth_scores_w.append(sum(idf_w(w) for w in top_w if w in ob_w) / max(1e-9, sum(idf_w(w) for w in top_w)))
                    oth_scores_c.append(sum(idf_c(c) for c in top_c if c in ob_c) / max(1e-9, sum(idf_c(c) for c in top_c)))
                ow_s = sum(idf_w(w) for w in top_w if w in own_body_w) / max(1e-9, sum(idf_w(w) for w in top_w))
                oc_s = sum(idf_c(c) for c in top_c if c in own_body_c) / max(1e-9, sum(idf_c(c) for c in top_c))
                own_w_idf.append(ow_s); oth_w_idf.append(float(np.mean(oth_scores_w)))
                own_c_idf.append(oc_s); oth_c_idf.append(float(np.mean(oth_scores_c)))

    _, p_d = mannwhitneyu(across_d, within_d, alternative="greater")
    _, p_jw = mannwhitneyu(within_jw, across_jw, alternative="greater")
    _, p_jc = mannwhitneyu(within_jc, across_jc, alternative="greater")
    _, p_seed_w = wilcoxon(np.array(own_w_idf) - np.array(oth_w_idf), alternative="greater")
    _, p_seed_c = wilcoxon(np.array(own_c_idf) - np.array(oth_c_idf), alternative="greater")

    return {
        "n_within_adj": len(within_d),
        "n_across_break": len(across_d),
        "nonid_edit_dist": {
            "within_para": round(float(np.mean(within_d)), 4),
            "across_break": round(float(np.mean(across_d)), 4),
            "diff": round(float(np.mean(across_d) - np.mean(within_d)), 4),
            "p_across_gt_within": float(p_d),
        },
        "word_jaccard": {
            "within_para": round(float(np.mean(within_jw)), 4),
            "across_break": round(float(np.mean(across_jw)), 4),
            "p_within_gt_across": float(p_jw),
        },
        "core_jaccard": {
            "within_para": round(float(np.mean(within_jc)), 4),
            "across_break": round(float(np.mean(across_jc)), 4),
            "p_within_gt_across": float(p_jc),
        },
        "top_line_seeding": {
            "n_paragraphs": len(own_w_idf),
            "own_word_idf": round(float(np.mean(own_w_idf)), 4),
            "other_para_same_folio_word_idf": round(float(np.mean(oth_w_idf)), 4),
            "p_word_seeding": float(p_seed_w),
            "own_core_idf": round(float(np.mean(own_c_idf)), 4),
            "other_para_same_folio_core_idf": round(float(np.mean(oth_c_idf)), 4),
            "p_core_seeding": float(p_seed_c),
        },
    }


# ---------------------------------------------------------------------------
# Test 9.3: Strict Within-Quire-O Dissection of Late Hand 1
# ---------------------------------------------------------------------------

def within_quire_O_dissection(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    items = []
    for f in zl_folios:
        ws = f.paragraph_words()
        if folio_regime(f) == "1L" and f.section in {"H", "P"} and len(ws) >= 45:
            items.append(
                {
                    "fid": f.folio_id,
                    "Q": f.quire,
                    "I": f.section,
                    "words": ws,
                    "cores": [seg_map[w][1] for w in ws],
                }
            )
    cells = defaultdict(list)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            d = subsampled_jsd(a["cores"], b["cores"], n_sample=45, n_draws=8, seed=seed + i * 100 + j)
            if a["Q"] == "O" and b["Q"] == "O":
                key = "within_QO_sameSec" if a["I"] == b["I"] else "within_QO_Herbal_vs_Pharma"
            elif a["Q"] == "S" and b["Q"] == "S":
                key = "within_QS_Pharma"
            elif {a["Q"], b["Q"]} == {"O", "S"} and a["I"] == "P" and b["I"] == "P":
                key = "QO_Pharma_vs_QS_Pharma"
            elif a["I"] != b["I"]:
                key = "diffQ_Herbal_vs_Pharma"
            else:
                key = "other_sameSec_diffQ"
            cells[key].append(d)

    summary = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in cells.items()}
    if cells["within_QO_sameSec"] and cells["within_QO_Herbal_vs_Pharma"]:
        _, p_qo = mannwhitneyu(cells["within_QO_Herbal_vs_Pharma"], cells["within_QO_sameSec"], alternative="greater")
        summary["p_within_QO_diff_gt_same"] = float(p_qo)
    if cells["within_QO_sameSec"] and cells["QO_Pharma_vs_QS_Pharma"]:
        _, p_os = mannwhitneyu(cells["QO_Pharma_vs_QS_Pharma"], cells["within_QO_sameSec"], alternative="greater")
        summary["p_QO_vs_QS_Pharma_gt_within_QO"] = float(p_os)

    # Top Monroe log-odds words separating Late-H1 Pharma from Late-H1 Herbal!
    cP = Counter(w for x in items if x["I"] == "P" for w in x["words"])
    cH = Counter(w for x in items if x["I"] == "H" for w in x["words"])
    lo = monroe_log_odds(cP, cH, alpha=15.0)
    summary["late_H1_folios"] = [(x["fid"], x["Q"], x["I"], len(x["words"])) for x in items]
    summary["top8_LateH1_Pharma_words"] = lo[:8]
    summary["top8_LateH1_Herbal_words"] = lo[-8:][::-1]
    return summary


# ---------------------------------------------------------------------------
# Test 9.4: Raw Beinecke Scan Plant-Drawing Visual Similarity vs. Text Core-JSD
# ---------------------------------------------------------------------------

def build_scan_map() -> Dict[str, Path]:
    """Map folio IDs like 'f1r' -> data/scans/002_1r.jpg."""
    mp: Dict[str, Path] = {}
    for p in SCANS_DIR.glob("*.jpg"):
        m = re.match(r"^\d+_(\d+[rv][0-9]*)\.jpg$", p.name)
        if m:
            mp["f" + m.group(1)] = p
    return mp


def extract_botanical_features(img_path: Path) -> np.ndarray:
    """
    Extract interpretable, CPU-fast botanical visual feature vector from raw scan:
      1. Pigment color profile (HSV hue histogram over saturated plant-paint pixels + pigment coverage)
      2. 2D botanical silhouette (8x8 grid + 12 vertical slices + 8 horizontal slices of non-parchment mass)
      3. Edge-orientation texture (8-bin Sobel orientation histogram + magnitude quantiles)
    Crops 8% outer border to remove scanner background & binding shadows.
    """
    im = Image.open(img_path).convert("RGB").resize((220, 300), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    H, W, _ = arr.shape
    arr = arr[int(0.08 * H) : int(0.92 * H), int(0.08 * W) : int(0.92 * W), :]

    # Compute HSV manually in vectorized numpy
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(1e-6, cmax), 0.0)
    val = cmax

    hue = np.zeros_like(cmax)
    mask_d = delta > 1e-5
    mr = mask_d & (cmax == r)
    mg = mask_d & (cmax == g)
    mb = mask_d & (cmax == b)
    hue[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    hue[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    hue[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
    hue /= 6.0

    # Estimate parchment background via 75th percentile brightness/color
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    parch_med = float(np.median(gray))
    # Non-parchment ink/paint mask: significantly darker than parchment OR strongly colored
    fg_mask = ((parch_med - gray) > 0.12) | (sat > 0.28)
    paint_mask = (sat > 0.25) & (val < 0.85) & (val > 0.12)

    # 1. Color/pigment features (18 dims)
    if paint_mask.sum() > 20:
        h_hist, _ = np.histogram(hue[paint_mask], bins=12, range=(0.0, 1.0), density=False)
        h_hist = h_hist.astype(np.float64) / max(1.0, float(paint_mask.sum()))
        # Specific pigment bands: red/crimson, ochre/brown, green, blue/teal
        red_f = float(((hue[paint_mask] < 0.08) | (hue[paint_mask] > 0.90)).mean())
        och_f = float(((hue[paint_mask] >= 0.08) & (hue[paint_mask] < 0.18)).mean())
        grn_f = float(((hue[paint_mask] >= 0.18) & (hue[paint_mask] < 0.48)).mean())
        blu_f = float(((hue[paint_mask] >= 0.48) & (hue[paint_mask] < 0.75)).mean())
    else:
        h_hist = np.zeros(12, dtype=np.float64)
        red_f = och_f = grn_f = blu_f = 0.0
    cov_fg = float(fg_mask.mean())
    cov_paint = float(paint_mask.mean())
    color_vec = np.concatenate([h_hist, [red_f, och_f, grn_f, blu_f, cov_fg, cov_paint]])

    # 2. Botanical silhouette (8x8 + 12 vertical + 8 horizontal = 84 dims, normalized)
    fg_f = fg_mask.astype(np.float64)
    hh, ww = fg_f.shape
    grid = np.zeros((8, 8), dtype=np.float64)
    for bi in range(8):
        y0, y1 = int(bi * hh / 8), int((bi + 1) * hh / 8)
        for bj in range(8):
            x0, x1 = int(bj * ww / 8), int((bj + 1) * ww / 8)
            grid[bi, bj] = fg_f[y0:y1, x0:x1].mean()
    v_prof = np.array([fg_f[int(k * hh / 12) : int((k + 1) * hh / 12), :].mean() for k in range(12)])
    h_prof = np.array([fg_f[:, int(k * ww / 8) : int((k + 1) * ww / 8)].mean() for k in range(8)])
    sil_vec = np.concatenate([grid.ravel(), v_prof, h_prof])
    sil_norm = np.linalg.norm(sil_vec)
    if sil_norm > 1e-9:
        sil_vec /= sil_norm

    # 3. Sobel edge-orientation & texture on foreground region (10 dims)
    gx = gray[1:-1, 2:] - gray[1:-1, :-2]
    gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi)  # in [0, 1)
    edge_m = mag > np.percentile(mag, 75)
    if edge_m.sum() > 20:
        e_hist, _ = np.histogram(ang[edge_m], bins=8, range=(0.0, 1.0), weights=mag[edge_m])
        e_hist = e_hist / max(1e-9, float(e_hist.sum()))
    else:
        e_hist = np.zeros(8, dtype=np.float64)
    tex_vec = np.concatenate([e_hist, [float(mag.mean()), float(np.percentile(mag, 90))]])

    return np.concatenate([color_vec * 1.5, sil_vec * 1.5, tex_vec])


def partial_mantel_test(
    D_vis: np.ndarray,
    D_txt: np.ndarray,
    D_sep: np.ndarray,
    D_sameQ: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Strict Partial Mantel test: residualize both D_vis and D_txt on (1, D_sep, D_sameQ),
    compute Pearson r of upper-triangle residuals, and permute matrix rows/cols simultaneously
    `n_perm` times for exact empirical p-value!
    """
    n = D_vis.shape[0]
    iu = np.triu_indices(n, k=1)
    v = D_vis[iu]
    t = D_txt[iu]
    s = D_sep[iu]
    q = D_sameQ[iu]

    r_raw = float(pearsonr(v, t).statistic)

    # Residualize v and t on [1, s, q]
    X = np.column_stack([np.ones(len(s)), s, q])
    bv, _, _, _ = np.linalg.lstsq(X, v, rcond=None)
    bt, _, _, _ = np.linalg.lstsq(X, t, rcond=None)
    rv = v - X @ bv
    rt = t - X @ bt
    r_part = float(pearsonr(rv, rt).statistic)

    # Reconstruct residual matrices for exact Mantel row/col permutation
    M_rv = np.zeros((n, n), dtype=np.float64)
    M_rt = np.zeros((n, n), dtype=np.float64)
    M_rv[iu] = rv; M_rv[(iu[1], iu[0])] = rv
    M_rt[iu] = rt; M_rt[(iu[1], iu[0])] = rt

    rng = np.random.default_rng(seed)
    null_rs = np.zeros(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm = rng.permutation(n)
        pv = M_rv[np.ix_(perm, perm)][iu]
        null_rs[k] = pearsonr(pv, rt).statistic

    p_one = float((np.sum(null_rs >= r_part) + 1) / (n_perm + 1))
    z_part = (r_part - float(null_rs.mean())) / max(1e-9, float(null_rs.std(ddof=1)))
    return {
        "n_folios": n,
        "r_raw_mantel": round(r_raw, 4),
        "r_partial_mantel": round(r_part, 4),
        "z_partial": round(z_part, 2),
        "p_one_sided": round(p_one, 4),
    }


def raw_scan_visual_grounding(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    scan_map = build_scan_map()
    herbal = []
    for idx, f in enumerate(zl_folios):
        ws = f.paragraph_words()
        if f.section == "H" and len(ws) >= 60 and f.folio_id in scan_map:
            herbal.append(
                {
                    "idx": idx,
                    "fid": f.folio_id,
                    "Q": f.quire,
                    "H": f.hand,
                    "L": f.language,
                    "reg": folio_regime(f),
                    "scan": scan_map[f.folio_id],
                    "words": ws,
                    "cores": [seg_map[w][1] for w in ws],
                }
            )

    print(f"  Extracting CPU botanical visual features from {len(herbal)} raw Beinecke Herbal scans...")
    feats = np.vstack([extract_botanical_features(x["scan"]) for x in herbal])
    # Standardize features across Herbal corpus before cosine distance
    feats_std = StandardScaler().fit_transform(feats)

    def _run_subset(sub_idxs: List[int], label: str) -> Dict[str, object]:
        m = len(sub_idxs)
        sub_h = [herbal[i] for i in sub_idxs]
        F_sub = feats_std[sub_idxs]
        # Full visual distance + pigment-only (dims 0..17) + silhouette-only (dims 18..101)
        D_vis_all = cdist(F_sub, F_sub, metric="cosine")
        D_vis_col = cdist(F_sub[:, :18], F_sub[:, :18], metric="cosine")
        D_vis_sil = cdist(F_sub[:, 18:102], F_sub[:, 18:102], metric="cosine")

        D_core = np.zeros((m, m), dtype=np.float64)
        D_word = np.zeros((m, m), dtype=np.float64)
        D_sep = np.zeros((m, m), dtype=np.float64)
        D_sameQ = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                dc = subsampled_jsd(sub_h[i]["cores"], sub_h[j]["cores"], n_sample=60, n_draws=5, seed=seed + i * 100 + j)
                dw = subsampled_jsd(sub_h[i]["words"], sub_h[j]["words"], n_sample=60, n_draws=5, seed=seed + i * 100 + j)
                D_core[i, j] = D_core[j, i] = dc
                D_word[i, j] = D_word[j, i] = dw
                sep = abs(sub_h[i]["idx"] - sub_h[j]["idx"])
                sq = 1.0 if sub_h[i]["Q"] == sub_h[j]["Q"] else 0.0
                D_sep[i, j] = D_sep[j, i] = sep
                D_sameQ[i, j] = D_sameQ[j, i] = sq

        return {
            "all_vis_vs_core": partial_mantel_test(D_vis_all, D_core, D_sep, D_sameQ, n_perm=1000, seed=seed),
            "all_vis_vs_word": partial_mantel_test(D_vis_all, D_word, D_sep, D_sameQ, n_perm=1000, seed=seed + 1),
            "color_only_vs_core": partial_mantel_test(D_vis_col, D_core, D_sep, D_sameQ, n_perm=1000, seed=seed + 2),
            "silhouette_only_vs_core": partial_mantel_test(D_vis_sil, D_core, D_sep, D_sameQ, n_perm=1000, seed=seed + 3),
        }

    idx_all = list(range(len(herbal)))
    idx_h1e = [i for i, x in enumerate(herbal) if x["reg"] == "1E"]
    idx_h2 = [i for i, x in enumerate(herbal) if x["H"] == "2"]

    out = {
        "n_herbal_scans_matched": len(herbal),
        "All_Herbal": _run_subset(idx_all, "All_Herbal"),
        "Early_H1_Herbal": _run_subset(idx_h1e, "Early_H1_Herbal"),
        "Hand2_Herbal": _run_subset(idx_h2, "Hand2_Herbal"),
    }

    # Codicological check: can raw plant-drawing features predict Currier A vs B (or Hand 1 vs Hand 2)?
    ab_idxs = [i for i, x in enumerate(herbal) if x["L"] in {"A", "B"}]
    y_ab = np.array([1 if herbal[i]["L"] == "B" else 0 for i in ab_idxs])
    X_ab = feats_std[ab_idxs]
    clf = LogisticRegression(C=0.2, max_iter=500)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    auc_all = float(np.mean(cross_val_score(clf, X_ab, y_ab, cv=cv, scoring="roc_auc")))
    auc_col = float(np.mean(cross_val_score(clf, X_ab[:, :18], y_ab, cv=cv, scoring="roc_auc")))
    auc_sil = float(np.mean(cross_val_score(clf, X_ab[:, 18:102], y_ab, cv=cv, scoring="roc_auc")))
    out["visual_predicts_Currier_A_vs_B_5fold_AUC"] = {
        "n_folios": len(ab_idxs),
        "AUC_all_vis": round(auc_all, 4),
        "AUC_color_only": round(auc_col, 4),
        "AUC_silhouette_only": round(auc_sil, 4),
    }
    return out


def main() -> None:
    print("Loading Voynich ZL3b and comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    all_zl_w = [w for f in zl_folios for w in f.paragraph_words()]
    seg_map = fit_mdl_slots(all_zl_w, max_affix=3, n_iter=8, seed=42)
    corpora = load_comparison_corpora(min_tokens=15000)

    fp_all = extract_paragraphs_per_folio(zl_folios)
    fp_A = [x for x in fp_all if x[2] == "A"]
    fp_B = [x for x in fp_all if x[2] == "B"]

    # Build matched pseudo-paragraph pages for medieval Latin & English recipes (9 words/line, 10 lines/para, 2 paras/page)
    def _nl_fp(words: Sequence[str], n_tok: int = 22000):
        sub = list(words[:n_tok])
        lns = [sub[i : i + 9] for i in range(0, len(sub) - 8, 9)]
        out = []
        for p_i, st in enumerate(range(0, len(lns) - 19, 20)):
            out.append((f"P{p_i}", "S", "NL", [lns[st : st + 10], lns[st + 10 : st + 20]]))
        return out

    fp_lat = _nl_fp(corpora["med:lat_med_herbal"][1])
    fp_eng = _nl_fp(corpora["genre:eng_simples"][1])

    results = {}

    # --- TEST 9.1: Direct 2D Vertical Eye-Copying Double-Difference Test ---
    print()
    print("=== TEST 9.1: Direct 2D Vertical Eye-Copying Double-Difference Test ===")
    t91 = {}
    for nm, fp, int_only in [
        ("VMS:All_interior", fp_all, True),
        ("VMS:All_fullLine", fp_all, False),
        ("VMS:Currier_A_int", fp_A, True),
        ("VMS:Currier_B_int", fp_B, True),
        ("VMS:Currier_B_full", fp_B, False),
        ("NL:Latin_herbal_int", fp_lat, True),
        ("NL:Eng_simples_int", fp_eng, True),
    ]:
        r = vertical_eye_copying_test(fp, interior_only=int_only, n_perm=200, seed=42)
        t91[nm] = r
        print(
            f"  {nm:20s} | adj(sc/dc)={r['adj_same_col']:.4f}/{r['adj_diff_col']:.4f} | "
            f"far(sc/dc)={r['far_same_col']:.4f}/{r['far_diff_col']:.4f} | "
            f"DD_dist={r['DD_nonid_dist']:+.5f} (z={r['z_DD_dist']:+5.2f}, p={r['p_DD_dist']:.4f}) | "
            f"DD_exact={r['DD_exact_rate']:+.5f} (z={r['z_DD_exact']:+5.2f}, p={r['p_DD_exact']:.4f})"
        )
    results["test_9_1_vertical_eye_copying"] = t91

    # --- TEST 9.2: Paragraph-Boundary Reset & Top-Line Seeding ---
    print()
    print("=== TEST 9.2: Paragraph-Boundary Reset & Top-Line Seeding Test ===")
    t92 = {}
    for nm, fp in [("VMS:All", fp_all), ("VMS:Currier_A", fp_A), ("VMS:Currier_B", fp_B)]:
        r = paragraph_reset_and_seeding_test(fp, seg_map)
        t92[nm] = r
        ed = r["nonid_edit_dist"]
        jw = r["word_jaccard"]
        jc = r["core_jaccard"]
        sd = r["top_line_seeding"]
        print(
            f"  {nm:14s} (w/in={r['n_within_adj']}, brk={r['n_across_break']}) | "
            f"dist: in={ed['within_para']:.4f} vs brk={ed['across_break']:.4f} (diff={ed['diff']:+.4f}, p={ed['p_across_gt_within']:.2e}) | "
            f"JacW={jw['within_para']:.4f}/{jw['across_break']:.4f} (p={jw['p_within_gt_across']:.2e}) | "
            f"TopSeed(n={sd['n_paragraphs']}): W={sd['own_word_idf']:.4f} vs {sd['other_para_same_folio_word_idf']:.4f} (p={sd['p_word_seeding']:.2e}), "
            f"C={sd['own_core_idf']:.4f} vs {sd['other_para_same_folio_core_idf']:.4f} (p={sd['p_core_seeding']:.2e})"
        )
    results["test_9_2_paragraph_reset"] = t92

    # --- TEST 9.3: Strict Within-Quire-O Dissection of Late Hand 1 ---
    print()
    print("=== TEST 9.3: Strict Within-Quire-O Dissection of Late Hand 1 (Quires O, Q, S) ===")
    t93 = within_quire_O_dissection(zl_folios, seg_map, seed=42)
    results["test_9_3_within_quire_O"] = t93
    for k in ["within_QO_sameSec", "within_QO_Herbal_vs_Pharma", "within_QS_Pharma", "QO_Pharma_vs_QS_Pharma", "diffQ_Herbal_vs_Pharma"]:
        if k in t93:
            print(f"  {k:28s}: n={t93[k]['n']:3d}, mean_Core_JSD={t93[k]['mean']:.4f}")
    print(f"  p(within_QO_diff > within_QO_same) = {t93.get('p_within_QO_diff_gt_same')}")
    print(f"  p(QO_Pharma_vs_QS_Pharma > within_QO_same) = {t93.get('p_QO_vs_QS_Pharma_gt_within_QO')}")
    print("  Top Late-H1 Pharma words:", t93["top8_LateH1_Pharma_words"][:6])
    print("  Top Late-H1 Herbal words:", t93["top8_LateH1_Herbal_words"][:6])

    # --- TEST 9.4: Raw Beinecke Scan Plant-Drawing Visual Similarity vs. Text Core-JSD ---
    print()
    print("=== TEST 9.4: Raw Beinecke Scan Plant-Drawing Visual Similarity vs. Text Core-JSD ===")
    t94 = raw_scan_visual_grounding(zl_folios, seg_map, seed=42)
    results["test_9_4_raw_scan_grounding"] = t94
    for grp in ["All_Herbal", "Early_H1_Herbal", "Hand2_Herbal"]:
        gd = t94[grp]
        a = gd["all_vis_vs_core"]
        w = gd["all_vis_vs_word"]
        c = gd["color_only_vs_core"]
        s = gd["silhouette_only_vs_core"]
        print(
            f"  {grp:16s} (n={a['n_folios']:3d}) | "
            f"AllVis->Core: raw={a['r_raw_mantel']:+.4f} partial={a['r_partial_mantel']:+.4f} (z={a['z_partial']:+5.2f}, p={a['p_one_sided']:.4f}) | "
            f"AllVis->Word: part={w['r_partial_mantel']:+.4f}(p={w['p_one_sided']:.4f}) | "
            f"Col->Core: part={c['r_partial_mantel']:+.4f}(p={c['p_one_sided']:.4f}) | "
            f"Sil->Core: part={s['r_partial_mantel']:+.4f}(p={s['p_one_sided']:.4f})"
        )
    print("  Visual features predicting Currier A vs B (5-fold AUC):", t94["visual_predicts_Currier_A_vs_B_5fold_AUC"])

    out_path = OUT_DIR / "phase9_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 9 results to {out_path}")


if __name__ == "__main__":
    main()

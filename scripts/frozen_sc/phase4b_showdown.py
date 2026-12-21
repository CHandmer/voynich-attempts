"""
Phase 4B: Space-Trigger Stream Cipher vs. Boundary-Coupled Scribal Automaton Showdown
Implements pre-registered Tests 4.2A, 4.2B, and 4.2C from reports/gemini_plan.md.
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase4b_results.json.
"""
from __future__ import annotations

import json
import lzma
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
from phase1_fingerprint import (
    char_entropy_rates,
    cv_cluster_bigram_mi,
    mm_entropy,
    order_damage_word_level,
)
from phase2_slots_retest import evaluate_mdl_slot_channels, fit_mdl_slots
from phase2_structure import evaluate_self_citation_drift, make_pseudo_pages, mutual_info_corrected
from phase3_4_grounding import subsampled_jsd

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Space-Free Beyond-Markov Compressibility & Boundary MI Helpers
# ---------------------------------------------------------------------------

def boundary_char_mi(words: Sequence[str], seed: int = 42) -> Dict[str, float]:
    """Compute MI(last_char(w_{t-1}); first_char(w_t)) on all pairs and excluding top-30 words."""
    top30 = {w for w, _ in Counter(words).most_common(30)}
    lc_all, fc_all = [], []
    lc_rare, fc_rare = [], []
    for i in range(len(words) - 1):
        u, v = words[i], words[i + 1]
        if not u or not v:
            continue
        lc_all.append(u[-1])
        fc_all.append(v[0])
        if u not in top30 and v not in top30:
            lc_rare.append(u[-1])
            fc_rare.append(v[0])
    mi_all, _ = mutual_info_corrected(lc_all, fc_all, n_perm=15, seed=seed)
    mi_rare, _ = mutual_info_corrected(lc_rare, fc_rare, n_perm=15, seed=seed)
    return {
        "mi_boundary_all": round(mi_all, 4),
        "mi_boundary_excl30": round(mi_rare, 4),
    }


def make_space_trigger_stream(words: Sequence[str], trigger_chars: set, min_len: int = 2, max_len: int = 9) -> List[str]:
    """
    Strip ALL real spaces from a natural-language corpus and insert fake spaces
    after any character in `trigger_chars` (with min_len/max_len bounds matching Voynich lengths).
    """
    raw = "".join(words)
    out = []
    cur = []
    for ch in raw:
        cur.append(ch)
        if (len(cur) >= min_len and ch in trigger_chars) or len(cur) >= max_len:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def lzma_bpc(stream: str) -> float:
    """LZMA compressed bits per character on UTF-8 byte-encoded integer symbols."""
    # Map unique chars to bytes (0..255) so Unicode multi-byte encodings don't bias bpc!
    alph = sorted(set(stream))
    c2i = {c: i for i, c in enumerate(alph)}
    if len(alph) <= 255:
        raw = bytes(c2i[c] for c in stream)
    else:
        raw = np.array([c2i[c] for c in stream], dtype=np.uint16).tobytes()
    comp = lzma.compress(raw, preset=6)
    return (len(comp) * 8.0) / max(1, len(stream))


def sample_char_markov(stream: str, order: int, n_chars: int, seed: int = 42) -> str:
    """Generate a synthetic character stream from the exact empirical `order`-th order Markov chain."""
    rng = random.Random(seed)
    trans: Dict[str, List[str]] = defaultdict(list)
    # Build compressed transition tables (counts -> cumulative arrays for fast sampling)
    cnts: Dict[str, Counter] = defaultdict(Counter)
    for i in range(len(stream) - order):
        ctx = stream[i : i + order]
        cnts[ctx][stream[i + order]] += 1
    tables: Dict[str, Tuple[List[str], List[int]]] = {}
    for ctx, c in cnts.items():
        ks = list(c.keys())
        ws = list(c.values())
        cum = []
        s = 0
        for w in ws:
            s += w
            cum.append(s)
        tables[ctx] = (ks, cum)

    all_ctxs = list(tables.keys())
    cur = stream[:order]
    out = list(cur)
    import bisect

    for _ in range(n_chars - order):
        ctx = "".join(out[-order:])
        tab = tables.get(ctx)
        if tab is None:
            ctx = rng.choice(all_ctxs)
            tab = tables[ctx]
        ks, cum = tab
        r = rng.randint(1, cum[-1])
        idx = bisect.bisect_left(cum, r)
        out.append(ks[idx])
    return "".join(out)


def space_free_analysis(words: Sequence[str], n_chars: int = 100000, seed: int = 42) -> Dict[str, float]:
    """
    Completely word-boundary-invariant analysis on the space-stripped stream:
      - h1, h2, h3, h4 (Miller-Madow)
      - bpc_real (LZMA bits/char)
      - Delta_M2 = bpc(CharMarkov2) - bpc_real
      - Delta_M3 = bpc(CharMarkov3) - bpc_real
      - chunk_order_gap = bpc(within-1250-char-page-shuffled 5-char chunks) - bpc_real
    """
    stream = "".join(words)[:n_chars]
    L = len(stream)
    H1 = mm_entropy(Counter(stream))
    H2 = mm_entropy(Counter(stream[i : i + 2] for i in range(L - 1)))
    H3 = mm_entropy(Counter(stream[i : i + 3] for i in range(L - 2)))
    H4 = mm_entropy(Counter(stream[i : i + 4] for i in range(L - 3)))

    bpc_real = lzma_bpc(stream)
    m2_bpcs = [lzma_bpc(sample_char_markov(stream, 2, L, seed=seed + k)) for k in range(3)]
    m3_bpcs = [lzma_bpc(sample_char_markov(stream, 3, L, seed=seed + 10 + k)) for k in range(3)]
    bpc_m2 = float(np.mean(m2_bpcs))
    bpc_m3 = float(np.mean(m3_bpcs))

    # Within-page (1250 chars ~ 250 words) 5-char chunk shuffle
    rng = random.Random(seed)
    chunks = [stream[i : i + 5] for i in range(0, L - 4, 5)]
    shuf_bpcs = []
    for _ in range(3):
        sh = list(chunks)
        for st in range(0, len(sh), 250):
            en = min(len(sh), st + 250)
            part = sh[st:en]
            rng.shuffle(part)
            sh[st:en] = part
        shuf_bpcs.append(lzma_bpc("".join(sh)))
    bpc_chunk_shuf = float(np.mean(shuf_bpcs))

    return {
        "N_chars": L,
        "h1": round(H1, 3),
        "h2": round(H2 - H1, 3),
        "h3": round(H3 - H2, 3),
        "h4": round(H4 - H3, 3),
        "bpc_real": round(bpc_real, 4),
        "bpc_M2": round(bpc_m2, 4),
        "bpc_M3": round(bpc_m3, 4),
        "Delta_M2": round(bpc_m2 - bpc_real, 4),
        "Delta_M3": round(bpc_m3 - bpc_real, 4),
        "chunk_order_gap": round(bpc_chunk_shuf - bpc_real, 4),
    }


# ---------------------------------------------------------------------------
# Test 4.2B: Minimal 4-Ingredient Asemantic Scribal Generator (VMS_Scribal_Sim)
# ---------------------------------------------------------------------------

def build_and_run_scribal_sim(
    zl_folios,
    seg_map: Dict[str, Tuple[str, str, str]],
    copy_prob: float = 0.45,
    mutate_prob: float = 0.72,
    window: int = 25,
    n_candidates: int = 12,
    boundary_temp: float = 1.0,
    seed: int = 42,
) -> List[Tuple[str, str, List[List[str]]]]:
    """
    4-ingredient purely asemantic scribal generator (ZERO per-page parameters!):
      1. Per-scribe ($H) global 3-slot (P, C, S) & word-unigram vocabulary.
      2. Per-scribe line-position preferences P(first_ch, last_ch | line_pos in {start, mid, end}).
      3. Per-scribe 25x25 single-char boundary transition likelihood P(first_ch | prev_last_ch).
      4. Page-local copy+mutate self-citation (window=25 words, copy_prob, mutate_prob):
         generates `n_candidates` candidate words (mix of fresh scribe words & mutated recent
         page words) and samples one proportional to boundary * line-position likelihood!
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Fit per-hand global parameters (NO folio-specific parameters!)
    hand_words: Dict[str, List[str]] = defaultdict(list)
    hand_P: Dict[str, List[str]] = defaultdict(list)
    hand_C: Dict[str, List[str]] = defaultdict(list)
    hand_S: Dict[str, List[str]] = defaultdict(list)
    hand_trans: Dict[str, Counter] = defaultdict(Counter)
    hand_prev_c: Dict[str, Counter] = defaultdict(Counter)
    hand_next_c: Dict[str, Counter] = defaultdict(Counter)
    hand_lp_fc: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    hand_lp_lc: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    hand_lp_tot: Dict[str, Counter] = defaultdict(Counter)
    hand_fc_tot: Dict[str, Counter] = defaultdict(Counter)
    hand_lc_tot: Dict[str, Counter] = defaultdict(Counter)

    for f in zl_folios:
        h = f.hand
        for loc in f.loci:
            if loc.locus_type != "P" or not loc.words:
                continue
            ws = loc.words
            L = len(ws)
            for idx, w in enumerate(ws):
                hand_words[h].append(w)
                p, c, s = seg_map[w]
                hand_P[h].append(p)
                hand_C[h].append(c)
                hand_S[h].append(s)
                lp = "start" if idx == 0 else ("end" if idx == L - 1 else "mid")
                hand_lp_fc[h][lp][w[0]] += 1
                hand_lp_lc[h][lp][w[-1]] += 1
                hand_lp_tot[h][lp] += 1
                hand_fc_tot[h][w[0]] += 1
                hand_lc_tot[h][w[-1]] += 1
                if idx > 0:
                    plc, fc = ws[idx - 1][-1], w[0]
                    hand_trans[h][(plc, fc)] += 1
                    hand_prev_c[h][plc] += 1
                    hand_next_c[h][fc] += 1

    # Precompute smoothed lift ratios for boundary and line position
    def _boundary_lift(h: str, plc: str, fc: str) -> float:
        tot = sum(hand_prev_c[h].values())
        if tot < 20:
            return 1.0
        p_cond = (hand_trans[h][(plc, fc)] + 0.5) / (hand_prev_c[h][plc] + 12.0)
        p_marg = (hand_next_c[h][fc] + 0.5) / (tot + 12.0)
        return (p_cond / max(1e-6, p_marg)) ** boundary_temp

    def _lp_lift(h: str, lp: str, fc: str, lc: str) -> float:
        tot = sum(hand_lp_tot[h].values())
        if tot < 20:
            return 1.0
        n_lp = hand_lp_tot[h][lp]
        p_fc_lp = (hand_lp_fc[h][lp][fc] + 0.5) / (n_lp + 12.0)
        p_fc = (hand_fc_tot[h][fc] + 0.5) / (tot + 12.0)
        p_lc_lp = (hand_lp_lc[h][lp][lc] + 0.5) / (n_lp + 12.0)
        p_lc = (hand_lc_tot[h][lc] + 0.5) / (tot + 12.0)
        return (p_fc_lp / max(1e-6, p_fc)) * (p_lc_lp / max(1e-6, p_lc))

    sim_pages: List[Tuple[str, str, List[List[str]]]] = []
    for f in zl_folios:
        lines = [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]
        if not lines:
            continue
        h = f.hand
        hw = hand_words[h]
        hP, hC, hS = hand_P[h], hand_C[h], hand_S[h]
        history: List[Tuple[str, str, str, str]] = []  # (word, p, c, s)
        sim_lines: List[List[str]] = []

        for ln in lines:
            L = len(ln)
            cur_ln: List[str] = []
            prev_last = None
            for idx in range(L):
                lp = "start" if idx == 0 else ("end" if idx == L - 1 else "mid")
                cands = []
                weights = []
                for _ in range(n_candidates):
                    if len(history) >= 3 and rng.random() < copy_prob:
                        # Prefer slightly older or recent words from window
                        w0, p0, c0, s0 = rng.choice(history[-window:])
                        if rng.random() < mutate_prob:
                            r = rng.random()
                            if r < 0.35:
                                p0 = rng.choice(hP)
                            elif r < 0.65:
                                c0 = rng.choice(hC)
                            else:
                                s0 = rng.choice(hS)
                            w_cand = f"{p0}{c0}{s0}"
                        else:
                            w_cand = w0
                        cand = (w_cand, p0, c0, s0)
                    else:
                        w_cand = rng.choice(hw)
                        p0, c0, s0 = seg_map[w_cand]
                        cand = (w_cand, p0, c0, s0)

                    w_str = cand[0]
                    wt = _lp_lift(h, lp, w_str[0], w_str[-1])
                    if prev_last is not None:
                        wt *= _boundary_lift(h, prev_last, w_str[0])
                    cands.append(cand)
                    weights.append(max(1e-6, wt))

                w_arr = np.array(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                pick = cands[int(np_rng.choice(len(cands), p=w_arr))]
                cur_ln.append(pick[0])
                history.append(pick)
                prev_last = pick[0][-1]
            sim_lines.append(cur_ln)
        sim_pages.append((f.folio_id, f.section, sim_lines))

    return sim_pages


# ---------------------------------------------------------------------------
# Test 4.2C: Quire/Folio-Distance Drift vs. True Within-Scribe Section Effect
# ---------------------------------------------------------------------------

def quire_drift_vs_section_test(
    zl_folios, seg_map: Dict[str, Tuple[str, str, str]], min_tokens: int = 80, seed: int = 42
) -> Dict[str, object]:
    """
    Test whether within the SAME scribe ($H), folio-to-folio Core-stem JSD increases
    with folio-order separation |idx_i - idx_j|, and whether sameH_diffI STILL exceeds
    sameH_sameI after controlling for folio-order distance via OLS regression + matched bins!
    """
    valid = []
    for order_idx, f in enumerate(zl_folios):
        ws = f.paragraph_words()
        if len(ws) >= min_tokens and f.hand in {"1", "2", "3"} and f.section != "?":
            valid.append(
                {
                    "idx": order_idx,
                    "fid": f.folio_id,
                    "H": f.hand,
                    "I": f.section,
                    "Q": f.quire,
                    "cores": [seg_map[w][1] for w in ws],
                }
            )

    # 1. Within each multi-folio (H, I) group: Mantel Spearman correlation of Core JSD vs |idx_i - idx_j|
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for v in valid:
        groups[(v["H"], v["I"])].append(v)

    rng = random.Random(seed)
    mantel_res = {}
    for (h, sec), items in sorted(groups.items()):
        if len(items) < 10:
            continue
        m = len(items)
        jsd_mat = np.zeros((m, m), dtype=np.float64)
        dist_mat = np.zeros((m, m), dtype=np.float64)
        xs, ys = [], []
        for i in range(m):
            for j in range(i + 1, m):
                d = subsampled_jsd(items[i]["cores"], items[j]["cores"], n_sample=80, n_draws=5, seed=seed + i * 100 + j)
                sep = abs(items[i]["idx"] - items[j]["idx"])
                jsd_mat[i, j] = jsd_mat[j, i] = d
                dist_mat[i, j] = dist_mat[j, i] = sep
                xs.append(sep)
                ys.append(d)
        rho_obs = float(spearmanr(xs, ys).statistic)
        # Mantel permutation test (permute folio order labels 500 times)
        ge = 0
        idxs = list(range(m))
        for _ in range(500):
            perm = list(idxs)
            rng.shuffle(perm)
            pxs = [dist_mat[perm[i], perm[j]] for i in range(m) for j in range(i + 1, m)]
            r_p = float(spearmanr(pxs, ys).statistic)
            if r_p >= rho_obs:
                ge += 1
        p_mantel = (ge + 1) / 501.0
        mantel_res[f"H{h}_I{sec}"] = {
            "n_folios": m,
            "n_pairs": len(xs),
            "spearman_rho": round(rho_obs, 4),
            "p_mantel": round(p_mantel, 4),
            "mean_jsd_near_le10": round(float(np.mean([y for x, y in zip(xs, ys) if x <= 10])), 4),
            "mean_jsd_far_gt30": round(float(np.mean([y for x, y in zip(xs, ys) if x > 30])), 4)
            if any(x > 30 for x in xs)
            else None,
        }

    # 2. Within each Hand (H1, H2, H3): OLS regression JSD ~ intercept + beta_dist * sep + beta_sec * diffI
    # PLUS matched-distance Mann-Whitney test (sep in [15, 60])!
    within_hand = {}
    for h in ["1", "2", "3"]:
        items = [v for v in valid if v["H"] == h]
        m = len(items)
        seps, diffs, jsds = [], [], []
        same_matched, diff_matched = [], []
        for i in range(m):
            for j in range(i + 1, m):
                d = subsampled_jsd(items[i]["cores"], items[j]["cores"], n_sample=80, n_draws=5, seed=seed + i * 100 + j)
                sep = abs(items[i]["idx"] - items[j]["idx"])
                is_diff = 1.0 if items[i]["I"] != items[j]["I"] else 0.0
                seps.append(sep)
                diffs.append(is_diff)
                jsds.append(d)
                if 15 <= sep <= 65:
                    if is_diff == 0.0:
                        same_matched.append(d)
                    else:
                        diff_matched.append(d)
        X = np.column_stack([np.ones(len(seps)), np.array(seps, dtype=np.float64), np.array(diffs, dtype=np.float64)])
        y = np.array(jsds, dtype=np.float64)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        # Residual std & t-stats (descriptive; pair-level dependence handled by folio-level permutation below)
        # Permutation test on section labels within Hand h (fixing folio positions? Wait: sections are contiguous,
        # so matched-distance comparison is the sharpest check!)
        p_matched = None
        if len(same_matched) >= 10 and len(diff_matched) >= 10:
            _, p_matched = mannwhitneyu(diff_matched, same_matched, alternative="greater")
        within_hand[f"H{h}"] = {
            "n_folios": m,
            "sections": dict(Counter(v["I"] for v in items)),
            "ols_intercept": round(float(beta[0]), 4),
            "ols_beta_per_10folios": round(float(beta[1] * 10.0), 4),
            "ols_beta_diff_section": round(float(beta[2]), 4),
            "matched_sep_15_65": {
                "n_sameI": len(same_matched),
                "mean_sameI": round(float(np.mean(same_matched)), 4) if same_matched else None,
                "n_diffI": len(diff_matched),
                "mean_diffI": round(float(np.mean(diff_matched)), 4) if diff_matched else None,
                "p_diff_gt_same": float(p_matched) if p_matched is not None else None,
            },
        }

    return {"mantel_within_hand_section": mantel_res, "within_hand_controlled": within_hand}


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading Voynich raw data (ZL3b, GC2a) and comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    gc_folios = parse_ivtff(RAW_DIR / "GC2a-n.txt", alphabet="v101")
    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_folios]
    vms_pages = [p for p in vms_pages if p[2]]
    zl_para = [w for _, _, lns in vms_pages for ln in lns for w in ln]
    zl_B = [w for f in zl_folios if f.language == "B" for w in f.paragraph_words()]
    gc_para = [w for f in gc_folios for w in f.paragraph_words()]

    seg_map = fit_mdl_slots(zl_para, max_affix=3, n_iter=8, seed=42)
    corpora = load_comparison_corpora(min_tokens=15000)

    results = {}

    # --- Generate VMS_Scribal_Sim (Test 4.2B) FIRST so we can include it in Test 4.2A too! ---
    print()
    print("Generating 4-ingredient asemantic VMS_Scribal_Sim (zero per-page parameters)...")
    sim_pages = build_and_run_scribal_sim(
        zl_folios, seg_map, copy_prob=0.45, mutate_prob=0.72, window=25, n_candidates=12, boundary_temp=1.0, seed=42
    )
    sim_words = [w for _, _, lns in sim_pages for ln in lns for w in ln]

    # --- TEST 4.2A: Space-Trigger-Chopped Prose & Space-Free Beyond-Markov Compressibility ---
    print()
    print("=== TEST 4.2A: Boundary MI Benchmark, Space-Trigger Cipher & Space-Free Beyond-Markov ===")
    lat_w = corpora["med:lat_med_herbal"][1][:35000]
    ita_w = corpora["bible:Italian"][1][:35000]
    # Trigger chars tuned to yield mean word length ~5.0 (Latin: s,m,t,n -> ~26% of chars; Italian: e,a,o -> ~33%)
    lat_trig = make_space_trigger_stream(lat_w, set("smtn"), min_len=2, max_len=9)
    ita_trig = make_space_trigger_stream(ita_w, set("aeo"), min_len=2, max_len=9)

    t42a_targets = [
        ("VMS:ZL_para", zl_para),
        ("VMS:ZL_B", zl_B),
        ("VMS:GC_v101", gc_para),
        ("SIM:VMS_Scribal_Sim", sim_words),
        ("CTRL:Latin_space_trig", lat_trig),
        ("CTRL:Italian_space_trig", ita_trig),
        ("med:lat_med_herbal", lat_w),
        ("bible:Italian", ita_w),
        ("med:gmh", corpora["med:gmh"][1][:35000]),
        ("med:fro", corpora["med:fro"][1][:35000]),
        ("med:ara_cla", corpora["med:ara_cla"][1][:35000]),
        ("med:heb_med", corpora["med:heb_med"][1][:35000]),
        ("genre:eng_simples", corpora["genre:eng_simples"][1][:35000]),
        ("genre:cat_coch", corpora["genre:cat_coch"][1][:35000]),
        ("bible:Turkish", corpora["bible:Turkish"][1][:35000]),
        ("bible:Finnish", corpora["bible:Finnish"][1][:35000]),
        ("bible:Vietnamese", corpora["bible:Vietnamese"][1][:35000]),
    ]

    t42a_res = {}
    for name, wlist in t42a_targets:
        bmi = boundary_char_mi(wlist[:25000], seed=42)
        sf = space_free_analysis(wlist, n_chars=90000, seed=42)
        entry = {"mean_len": round(float(np.mean([len(w) for w in wlist[:25000]])), 2)}
        entry.update(bmi)
        entry.update(sf)
        # For the space-trigger controls, also measure word-level dLoc, I_CV(K=32), and beta_drift!
        if name.startswith("CTRL:"):
            od = order_damage_word_level(wlist[:25000], block_size=250, n_shuffles=3, seed=42)
            cvm = cv_cluster_bigram_mi(wlist[:25000], ks=(16, 32), block_size=500, seed=42)
            pgs = make_pseudo_pages(wlist, n_tokens=25000)
            dr = evaluate_self_citation_drift(pgs, lags=(1, 2, 5), n_shuffles=15, seed=42)
            entry["delta_local"] = od["delta_local"]
            entry["delta_topic"] = od["delta_topic"]
            entry["mi_K32"] = cvm["mi_K32"]
            entry["k1_z"] = dr["lags"]["k1"]["z_nonid_dist"]
            entry["k2_z"] = dr["lags"]["k2"]["z_nonid_dist"]
            entry["beta_drift"] = dr["beta_drift"]
        t42a_res[name] = entry
        print(
            f"  {name:23s} | len={entry['mean_len']:.2f} | bndMI={entry['mi_boundary_all']:.4f} (ex30={entry['mi_boundary_excl30']:.4f}) | "
            f"sf_bpc={entry['bpc_real']:.3f} | dM2={entry['Delta_M2']:+.3f} dM3={entry['Delta_M3']:+.3f} | chkGap={entry['chunk_order_gap']:+.3f}"
        )
        if name.startswith("CTRL:"):
            print(
                f"    -> Space-trigger word metrics: dLoc={entry['delta_local']:+.3f} dTop={entry['delta_topic']:+.3f} "
                f"I32={entry['mi_K32']:.3f} k1_z={entry['k1_z']:+.1f} k2_z={entry['k2_z']:+.1f} drift={entry['beta_drift']:+.5f}"
            )
    results["test_4_2a_space_free"] = t42a_res

    # --- TEST 4.2B: Full 12-Metric Head-to-Head Showdown: Real Voynich vs. VMS_Scribal_Sim ---
    print()
    print("=== TEST 4.2B: 12-Metric Showdown — Real Voynich (ZL3b) vs. 4-Ingredient VMS_Scribal_Sim ===")
    sim_seg = fit_mdl_slots(sim_words, max_affix=3, n_iter=8, seed=42)

    def _full_battery(pgs, wlist, smap):
        ce = char_entropy_rates(wlist[:25000])
        od = order_damage_word_level(wlist[:25000], block_size=250, n_shuffles=5, seed=42)
        cvm = cv_cluster_bigram_mi(wlist[:25000], ks=(16, 32, 64), block_size=500, seed=42)
        sc = evaluate_mdl_slot_channels(pgs, smap, seed=42)
        dr = evaluate_self_citation_drift(pgs, lags=(1, 2, 5), n_shuffles=20, seed=42)
        bmi = boundary_char_mi(wlist[:25000], seed=42)
        sf = space_free_analysis(wlist, n_chars=90000, seed=42)
        return {
            "h2_char": ce["h2"],
            "V_25k": len(set(wlist[:25000])),
            "H_word_25k": round(mm_entropy(Counter(wlist[:25000])), 3),
            "delta_local": od["delta_local"],
            "delta_topic": od["delta_topic"],
            "I_CV_K32": cvm["mi_K32"],
            "I_P_S_given_C": sc["I_P_S_given_C"],
            "S_to_P": sc["I_Sprev_Pnext"],
            "C_to_C": sc["I_Cprev_Cnext"],
            "MI_lastCh_firstCh": bmi["mi_boundary_all"],
            "MI_lastCh_firstCh_ex30": bmi["mi_boundary_excl30"],
            "LP_P": sc["I_P_linepos"],
            "LP_S": sc["I_S_linepos"],
            "k1_diff": dr["lags"]["k1"]["diff_dist"],
            "k1_z": dr["lags"]["k1"]["z_nonid_dist"],
            "k2_diff": dr["lags"]["k2"]["diff_dist"],
            "k2_z": dr["lags"]["k2"]["z_nonid_dist"],
            "k5_diff": dr["lags"]["k5"]["diff_dist"],
            "beta_drift": dr["beta_drift"],
            "r_drift": dr["r_drift"],
            "sf_Delta_M3": sf["Delta_M3"],
            "sf_chunk_gap": sf["chunk_order_gap"],
        }

    bat_real = _full_battery(vms_pages, zl_para, seg_map)
    bat_sim = _full_battery(sim_pages, sim_words, sim_seg)
    results["test_4_2b_showdown"] = {"real_VMS": bat_real, "VMS_Scribal_Sim": bat_sim}
    print(f"  {'Metric':24s} | {'Real VMS':>12s} | {'Scribal_Sim':>12s}")
    print("  " + "-" * 54)
    for k in bat_real:
        print(f"  {k:24s} | {str(bat_real[k]):>12s} | {str(bat_sim[k]):>12s}")

    # --- TEST 4.2C: Quire/Folio-Distance Drift vs. True Within-Scribe Section Effect ---
    print()
    print("=== TEST 4.2C: Quire/Folio-Distance Drift vs. True Within-Scribe Section Effect ===")
    t42c_res = quire_drift_vs_section_test(zl_folios, seg_map, min_tokens=80, seed=42)
    results["test_4_2c_quire_vs_section"] = t42c_res
    print("  Within-(Hand, Section) Mantel tests (Core JSD vs folio-order distance):")
    for grp, d in t42c_res["mantel_within_hand_section"].items():
        print(
            f"    {grp:8s} (folios={d['n_folios']:2d}) | rho={d['spearman_rho']:+.4f} (p={d['p_mantel']:.4f}) | "
            f"near(<=10)={d['mean_jsd_near_le10']:.4f} vs far(>30)={d['mean_jsd_far_gt30']}"
        )
    print("  Within-Hand controlled regression & matched-distance (15..65 folios) contrast:")
    for h, d in t42c_res["within_hand_controlled"].items():
        ms = d["matched_sep_15_65"]
        print(
            f"    {h} {d['sections']} | OLS: per10fol={d['ols_beta_per_10folios']:+.4f}, diffSec={d['ols_beta_diff_section']:+.4f} | "
            f"matched(15..65): sameI={ms['mean_sameI']} (n={ms['n_sameI']}) vs diffI={ms['mean_diffI']} (n={ms['n_diffI']}), p={ms['p_diff_gt_same']}"
        )

    out_path = OUT_DIR / "phase4b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 4B results to {out_path}")


if __name__ == "__main__":
    main()

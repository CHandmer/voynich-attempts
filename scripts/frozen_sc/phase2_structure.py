"""
Phase 2: Unsupervised Slot Information Channels, Paradigmatic Homophone-Collapse Probe,
and Self-Citation Drift vs. Semantic Clustering.
Implements pre-registered Tests 2.1, 2.2, and 2.3 from reports/gemini_plan.md.
CPU-only, reproducible RNG seeds, saves JSON to data/collab/gemini/phase2_results.json.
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
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase1_fingerprint import cv_cluster_bigram_mi, mm_entropy, order_damage_word_level

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast Levenshtein distance (pure Python with memoization / short-word speed)
# ---------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = prev[j] + 1
            ins = cur[j - 1] + 1
            sub = prev[j - 1] + cost
            if ins < v:
                v = ins
            if sub < v:
                v = sub
            cur[j] = v
        prev = cur
    return prev[lb]


def norm_lev(a: str, b: str) -> float:
    m = max(len(a), len(b))
    if m == 0:
        return 0.0
    return levenshtein(a, b) / m


def mutual_info_corrected(xs: Sequence, ys: Sequence, n_perm: int = 20, seed: int = 42) -> Tuple[float, float]:
    """
    Compute plug-in MI(X; Y) and permutation-null-subtracted MI(X; Y) in bits.
    Returns (mi_corrected, mi_raw).
    """
    n = len(xs)
    if n < 20:
        return 0.0, 0.0

    def _raw_mi(a_seq: Sequence, b_seq: Sequence) -> float:
        c_xy = Counter(zip(a_seq, b_seq))
        c_x = Counter(a_seq)
        c_y = Counter(b_seq)
        mi = 0.0
        for (x, y), cnt in c_xy.items():
            p_xy = cnt / n
            mi += p_xy * math.log2(p_xy / ((c_x[x] / n) * (c_y[y] / n)))
        return mi

    raw = _raw_mi(xs, ys)
    rng = random.Random(seed)
    ys_list = list(ys)
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(ys_list)
        nulls.append(_raw_mi(xs, ys_list))
    corr = max(0.0, raw - float(np.mean(nulls)))
    return corr, raw


def cond_mi_corrected(xs: Sequence, ys: Sequence, zs: Sequence, n_perm: int = 15, seed: int = 42) -> float:
    """
    Compute permutation-null-subtracted I(X; Y | Z) by permuting Y strictly within each Z stratum.
    """
    by_z: Dict = defaultdict(list)
    for x, y, z in zip(xs, ys, zs):
        by_z[z].append((x, y))
    n_tot = len(xs)
    if n_tot < 20:
        return 0.0

    def _raw_cmi(groups: Dict) -> float:
        tot = 0.0
        for z, pairs in groups.items():
            nz = len(pairs)
            if nz < 2:
                continue
            c_xy = Counter(pairs)
            c_x = Counter(x for x, _ in pairs)
            c_y = Counter(y for _, y in pairs)
            mi_z = 0.0
            for (x, y), cnt in c_xy.items():
                p_xy = cnt / nz
                mi_z += p_xy * math.log2(p_xy / ((c_x[x] / nz) * (c_y[y] / nz)))
            tot += (nz / n_tot) * mi_z
        return tot

    raw = _raw_cmi(by_z)
    rng = random.Random(seed)
    nulls = []
    for _ in range(n_perm):
        perm_groups = {}
        for z, pairs in by_z.items():
            x_s = [p[0] for p in pairs]
            y_s = [p[1] for p in pairs]
            rng.shuffle(y_s)
            perm_groups[z] = list(zip(x_s, y_s))
        nulls.append(_raw_cmi(perm_groups))
    return max(0.0, raw - float(np.mean(nulls)))


# ---------------------------------------------------------------------------
# Unsupervised 3-Slot (Prefix, Core, Suffix) EM Segmenter
# ---------------------------------------------------------------------------

def fit_unsupervised_slots(
    words: Sequence[str], max_affix: int = 3, n_iter: int = 15
) -> Dict[str, Tuple[str, str, str]]:
    """
    Unsupervised 3-slot (Prefix, Core, Suffix) EM segmentation maximizing
    P(w) = sum_{p+c+s=w} P(p) P(c) P(s) with mild sparsity prior (alpha=0.5 on P, S)
    and core length >= 1. Identically applied to Voynich and all comparison languages.
    """
    wc = Counter(words)
    types = list(wc.keys())

    # Precompute valid candidate splits (p, c, s) for every word type
    splits: Dict[str, List[Tuple[str, str, str]]] = {}
    p_init = Counter()
    c_init = Counter()
    s_init = Counter()
    for w, cnt in wc.items():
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
        # Uniform fractional init across splits
        frac = cnt / len(cands)
        for p, c, s in cands:
            p_init[p] += frac
            c_init[c] += frac
            s_init[s] += frac

    def _norm(cnts: Counter, power: float = 1.0) -> Dict[str, float]:
        tot = sum(max(0.0, v) ** power for v in cnts.values())
        if tot <= 0:
            return {}
        return {k: (max(0.0, v) ** power) / tot for k, v in cnts.items() if v > 0}

    # Slight sharpening (power=1.08 on affixes) encourages compact prefix/suffix inventories (MDL-like)
    theta_p = _norm(p_init, 1.0)
    theta_c = _norm(c_init, 1.0)
    theta_s = _norm(s_init, 1.0)

    for it in range(n_iter):
        ep = defaultdict(float)
        ec = defaultdict(float)
        es = defaultdict(float)
        for w, cnt in wc.items():
            cands = splits[w]
            probs = [theta_p.get(p, 1e-9) * theta_c.get(c, 1e-9) * theta_s.get(s, 1e-9) for p, c, s in cands]
            z = sum(probs)
            if z <= 0:
                continue
            inv_z = cnt / z
            for (p, c, s), pr in zip(cands, probs):
                wt = pr * inv_z
                ep[p] += wt
                ec[c] += wt
                es[s] += wt
        # Mild sparse Dirichlet/MDL pressure on affixes after warm-up
        pw = 1.05 if it >= 2 else 1.0
        theta_p = _norm(ep, pw)
        theta_c = _norm(ec, 1.0)
        theta_s = _norm(es, pw)

    # MAP decode each word type
    seg_map: Dict[str, Tuple[str, str, str]] = {}
    for w in types:
        best = max(
            splits[w],
            key=lambda pcs: theta_p.get(pcs[0], 1e-12)
            * theta_c.get(pcs[1], 1e-12)
            * theta_s.get(pcs[2], 1e-12),
        )
        seg_map[w] = best
    return seg_map


# ---------------------------------------------------------------------------
# Synthetic Asemantic Positive Controls (Rugg Grille & Timm Self-Citation)
# ---------------------------------------------------------------------------

def generate_rugg_grille(
    vms_pages: List[Tuple[str, str, List[List[str]]]],
    seg_map: Dict[str, Tuple[str, str, str]],
    seed: int = 42,
) -> List[Tuple[str, str, List[List[str]]]]:
    """
    Independent-column Rugg table-and-grille generator:
    Within each section, draws (P, C, S) independently from that section's marginal
    slot distributions, matching Voynich's exact page and line lengths.
    """
    rng = np.random.default_rng(seed)
    sec_p: Dict[str, Counter] = defaultdict(Counter)
    sec_c: Dict[str, Counter] = defaultdict(Counter)
    sec_s: Dict[str, Counter] = defaultdict(Counter)
    for _, sec, lines in vms_pages:
        for ln in lines:
            for w in ln:
                p, c, s = seg_map[w]
                sec_p[sec][p] += 1
                sec_c[sec][c] += 1
                sec_s[sec][s] += 1

    def _table(cnt: Counter) -> Tuple[List[str], np.ndarray]:
        ks = list(cnt.keys())
        ps = np.array([cnt[k] for k in ks], dtype=np.float64)
        ps /= ps.sum()
        return ks, ps

    tables = {sec: (_table(sec_p[sec]), _table(sec_c[sec]), _table(sec_s[sec])) for sec in sec_p}
    out_pages = []
    for fid, sec, lines in vms_pages:
        (pk, pp), (ck, cp), (sk, sp) = tables[sec]
        new_lines = []
        for ln in lines:
            L = len(ln)
            ps = rng.choice(pk, size=L, p=pp)
            cs = rng.choice(ck, size=L, p=cp)
            ss = rng.choice(sk, size=L, p=sp)
            new_lines.append([f"{a}{b}{c}" for a, b, c in zip(ps, cs, ss)])
        out_pages.append((fid, sec, new_lines))
    return out_pages


def generate_timm_selfcite(
    vms_pages: List[Tuple[str, str, List[List[str]]]],
    seg_map: Dict[str, Tuple[str, str, str]],
    copy_prob: float = 0.65,
    mutate_prob: float = 0.75,
    window: int = 20,
    seed: int = 42,
) -> List[Tuple[str, str, List[List[str]]]]:
    """
    Timm-style self-citation generator matched to Voynich's exact page & line lengths:
    Generates each word by either copying a recent word from the last `window` tokens
    on the page (with probability `copy_prob`) and mutating one of its slots (P, C, or S)
    with probability `mutate_prob`, or sampling a fresh word from the section lexicon.
    """
    rng = random.Random(seed)
    sec_words: Dict[str, List[str]] = defaultdict(list)
    sec_p: Dict[str, List[str]] = defaultdict(list)
    sec_c: Dict[str, List[str]] = defaultdict(list)
    sec_s: Dict[str, List[str]] = defaultdict(list)
    for _, sec, lines in vms_pages:
        for ln in lines:
            for w in ln:
                sec_words[sec].append(w)
                p, c, s = seg_map[w]
                sec_p[sec].append(p)
                sec_c[sec].append(c)
                sec_s[sec].append(s)

    out_pages = []
    for fid, sec, lines in vms_pages:
        history: List[Tuple[str, str, str]] = []
        new_lines = []
        sw = sec_words[sec]
        sp, sc, ss = sec_p[sec], sec_c[sec], sec_s[sec]
        for ln in lines:
            nln = []
            for _ in ln:
                if len(history) >= 3 and rng.random() < copy_prob:
                    p, c, s = rng.choice(history[-window:])
                    if rng.random() < mutate_prob:
                        slot_choice = rng.random()
                        if slot_choice < 0.35:
                            p = rng.choice(sp)
                        elif slot_choice < 0.65:
                            c = rng.choice(sc)
                        else:
                            s = rng.choice(ss)
                else:
                    w0 = rng.choice(sw)
                    p, c, s = seg_map[w0]
                history.append((p, c, s))
                nln.append(f"{p}{c}{s}")
            new_lines.append(nln)
        out_pages.append((fid, sec, new_lines))
    return out_pages


# ---------------------------------------------------------------------------
# Test 2.1: Slot Information Channel Decomposition
# ---------------------------------------------------------------------------

def evaluate_slot_channels(
    pages: List[Tuple[str, str, List[List[str]]]],
    name: str,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Run unsupervised 3-slot EM segmentation on `pages = [(page_id, section_id, [[w,...], ...])]`
    and compute the complete pre-registered Slot Information Profile.
    """
    all_words = [w for _, _, lines in pages for ln in lines for w in ln]
    seg_map = fit_unsupervised_slots(all_words, max_affix=3, n_iter=15)

    Ps, Cs, Ss = [], [], []
    page_ids, sec_ids, line_pos = [], [], []
    # Adjacent pairs strictly within the same line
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
                if L == 1:
                    lp = "single"
                elif idx == 0:
                    lp = "start"
                elif idx == L - 1:
                    lp = "end"
                else:
                    lp = "mid"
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

    # Cap inventories to top-100 + OTHER for stable MI estimation (especially for Core C)
    def _cap(seq: List[str], topk: int = 100) -> List[str]:
        keep = {k for k, _ in Counter(seq).most_common(topk)}
        return [x if x in keep else "<RARE>" for x in seq]

    Ps_c = _cap(Ps, 80)
    Cs_c = _cap(Cs, 120)
    Ss_c = _cap(Ss, 80)
    pp_c, cp_c, sp_c = _cap(p_prev, 80), _cap(c_prev, 120), _cap(s_prev, 80)
    pn_c, cn_c, sn_c = _cap(p_next, 80), _cap(c_next, 120), _cap(s_next, 80)

    # 1. Marginal entropies & inventory sizes
    H_P = mm_entropy(Counter(Ps))
    H_C = mm_entropy(Counter(Cs))
    H_S = mm_entropy(Counter(Ss))

    # 2. Within-word coupling: I(P; S) and I(P; S | C)
    mi_PS, _ = mutual_info_corrected(Ps_c, Ss_c, n_perm=15, seed=seed)
    cmi_PS_given_C = cond_mi_corrected(Ps_c, Ss_c, Cs_c, n_perm=15, seed=seed)

    # 3. Topic / Section & Page|Section channels
    mi_P_sec, _ = mutual_info_corrected(Ps_c, sec_ids, n_perm=15, seed=seed)
    mi_C_sec, _ = mutual_info_corrected(Cs_c, sec_ids, n_perm=15, seed=seed)
    mi_S_sec, _ = mutual_info_corrected(Ss_c, sec_ids, n_perm=15, seed=seed)

    cmi_P_page = cond_mi_corrected(Ps_c, page_ids, sec_ids, n_perm=12, seed=seed)
    cmi_C_page = cond_mi_corrected(Cs_c, page_ids, sec_ids, n_perm=12, seed=seed)
    cmi_S_page = cond_mi_corrected(Ss_c, page_ids, sec_ids, n_perm=12, seed=seed)

    # 4. Layout / LinePos channel
    mi_P_lp, _ = mutual_info_corrected(Ps_c, line_pos, n_perm=15, seed=seed)
    mi_C_lp, _ = mutual_info_corrected(Cs_c, line_pos, n_perm=15, seed=seed)
    mi_S_lp, _ = mutual_info_corrected(Ss_c, line_pos, n_perm=15, seed=seed)

    # 5. Cross-word sequential transitions
    mi_S_to_P, _ = mutual_info_corrected(sp_c, pn_c, n_perm=15, seed=seed)
    mi_P_to_P, _ = mutual_info_corrected(pp_c, pn_c, n_perm=15, seed=seed)
    mi_C_to_C, _ = mutual_info_corrected(cp_c, cn_c, n_perm=15, seed=seed)
    mi_S_to_S, _ = mutual_info_corrected(sp_c, sn_c, n_perm=15, seed=seed)
    mi_C_to_P, _ = mutual_info_corrected(cp_c, pn_c, n_perm=15, seed=seed)
    mi_S_to_C, _ = mutual_info_corrected(sp_c, cn_c, n_perm=15, seed=seed)

    # Top 8 learned prefixes & suffixes for inspection
    top_p = [k for k, _ in Counter(Ps).most_common(10)]
    top_c = [k for k, _ in Counter(Cs).most_common(10)]
    top_s = [k for k, _ in Counter(Ss).most_common(10)]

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
        "top_P": top_p,
        "top_C": top_c,
        "top_S": top_s,
    }


def make_pseudo_pages(
    words: Sequence[str],
    n_tokens: int = 25000,
    words_per_line: int = 8,
    lines_per_page: int = 25,
    pages_per_sec: int = 25,
) -> List[Tuple[str, str, List[List[str]]]]:
    """Partition a natural-language word stream into Voynich-sized pseudo-pages and pseudo-sections."""
    sub = list(words[:n_tokens])
    pages = []
    wpp = words_per_line * lines_per_page
    for p_idx, start in enumerate(range(0, len(sub), wpp)):
        chunk = sub[start : min(len(sub), start + wpp)]
        if len(chunk) < 40:
            continue
        lines = [chunk[i : i + words_per_line] for i in range(0, len(chunk), words_per_line)]
        sec_id = f"S{p_idx // pages_per_sec}"
        pages.append((f"P{p_idx}", sec_id, lines))
    return pages


# ---------------------------------------------------------------------------
# Test 2.2: Paradigmatic Homophone-Collapse Decipherment Probe
# ---------------------------------------------------------------------------

def make_letter_homophonic_cipher(words: Sequence[str], seed: int = 42) -> List[str]:
    """
    Planted positive control: encrypt each letter of medieval Latin with a 2x-3x
    random homophonic substitution (top 10 letters -> 3 symbols, next 8 -> 2 symbols,
    rest -> 1 symbol), fracturing plaintext words into multiple ciphertext spellings.
    """
    rng = random.Random(seed)
    ch_counts = Counter("".join(words))
    ranked = [ch for ch, _ in ch_counts.most_common()]
    sym_code = 0xE300
    mapping: Dict[str, List[str]] = {}
    for idx, ch in enumerate(ranked):
        mult = 3 if idx < 10 else (2 if idx < 18 else 1)
        syms = []
        for _ in range(mult):
            syms.append(chr(sym_code))
            sym_code += 1
        mapping[ch] = syms

    out = []
    for w in words:
        out.append("".join(rng.choice(mapping[ch]) for ch in w))
    return out


def paradigmatic_merge_probe(
    words: Sequence[str],
    target_sizes: Sequence[int] = (16, 12, 10, 8, 6),
    n_rand: int = 3,
    block_size: int = 500,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Learn greedy paradigmatic (within-word left/right context cosine similarity)
    character merges strictly on EVEN blocks (train), then evaluate word-level
    order-damage (delta_local) and I_CV(K=32) on the FULL stream and ODD blocks,
    comparing against random merges of the exact same alphabet size M.
    """
    sub = list(words[:25000])
    train_words = []
    test_words = []
    for idx, start in enumerate(range(0, len(sub), block_size)):
        blk = sub[start : min(len(sub), start + block_size)]
        if idx % 2 == 0:
            train_words.extend(blk)
        else:
            test_words.extend(blk)

    alph = [ch for ch, _ in Counter("".join(train_words)).most_common()]
    orig_M = len(alph)

    def _eval_stream(wlist: List[str]) -> Dict[str, float]:
        od = order_damage_word_level(wlist, block_size=250, n_shuffles=3, seed=seed)
        cvm = cv_cluster_bigram_mi(wlist, ks=(16, 32), block_size=500, seed=seed)
        return {
            "V": len(set(wlist)),
            "delta_local": od["delta_local"],
            "mi_K16": cvm["mi_K16"],
            "mi_K32": cvm["mi_K32"],
        }

    out: Dict[str, Dict[str, float]] = {"raw": _eval_stream(sub)}
    out["raw"]["M"] = orig_M

    # Greedy agglomerative paradigmatic merging on train_words
    cur_map = {ch: ch for ch in alph}
    active = list(alph)
    cur_train = list(train_words)

    def _context_vectors(wlist: List[str], syms: List[str]) -> np.ndarray:
        s2i = {s: i for i, s in enumerate(syms)}
        m = len(syms)
        # Context features: left neighbor (m+1 for BOS) + right neighbor (m+1 for EOS)
        mat = np.zeros((m, 2 * (m + 1)), dtype=np.float64)
        for w in wlist:
            L = len(w)
            for i, ch in enumerate(w):
                ci = s2i.get(ch)
                if ci is None:
                    continue
                li = s2i.get(w[i - 1], m) if i > 0 else m
                ri = s2i.get(w[i + 1], m) if i + 1 < L else m
                mat[ci, li] += 1.0
                mat[ci, (m + 1) + ri] += 1.0
        # PPMI-like log(1 + count) + L2 normalize
        mat = np.log1p(mat)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    targets_sorted = sorted([m for m in target_sizes if m < orig_M], reverse=True)
    merge_history: List[Tuple[str, str, float]] = []

    while len(active) > (targets_sorted[-1] if targets_sorted else 6):
        vecs = _context_vectors(cur_train, active)
        sim = vecs @ vecs.T
        np.fill_diagonal(sim, -1.0)
        flat_idx = int(np.argmax(sim))
        i, j = divmod(flat_idx, len(active))
        best_sim = float(sim[i, j])
        a, b = active[i], active[j]
        merge_history.append((a, b, round(best_sim, 3)))
        # Merge b into a
        for k, v in list(cur_map.items()):
            if v == b:
                cur_map[k] = a
        active.remove(b)
        cur_train = [w.replace(b, a) for w in cur_train]

        if len(active) in targets_sorted:
            M = len(active)
            collapsed = ["".join(cur_map.get(ch, ch) for ch in w) for w in sub]
            ev = _eval_stream(collapsed)
            ev["M"] = M

            # Random merge controls of exact same alphabet size M
            rng = random.Random(seed + M)
            rand_dloc, rand_mi16, rand_mi32, rand_V = [], [], [], []
            for r in range(n_rand):
                shuffled = list(alph)
                rng.shuffle(shuffled)
                rmap = {ch: shuffled[idx % M] for idx, ch in enumerate(shuffled)}
                rcol = ["".join(rmap.get(ch, ch) for ch in w) for w in sub]
                rev = _eval_stream(rcol)
                rand_dloc.append(rev["delta_local"])
                rand_mi16.append(rev["mi_K16"])
                rand_mi32.append(rev["mi_K32"])
                rand_V.append(rev["V"])
            ev["rand_V"] = round(float(np.mean(rand_V)), 1)
            ev["rand_delta_local"] = round(float(np.mean(rand_dloc)), 4)
            ev["rand_mi_K16"] = round(float(np.mean(rand_mi16)), 4)
            ev["rand_mi_K32"] = round(float(np.mean(rand_mi32)), 4)
            ev["gain_delta_local"] = round(ev["delta_local"] - ev["rand_delta_local"], 4)
            ev["gain_mi_K32"] = round(ev["mi_K32"] - ev["rand_mi_K32"], 4)
            out[f"M{M}"] = ev

    out["first_12_merges"] = merge_history[:12]
    return out


# ---------------------------------------------------------------------------
# Test 2.3: Self-Citation Drift vs. Semantic Clustering
# ---------------------------------------------------------------------------

def classify_edit_region(a: str, b: str) -> str:
    """
    For a non-identical near-duplicate pair (a, b), classify where the difference sits:
    - 'suffix_only': shared prefix >= 60% of max len (classic inflection: herba/herbam)
    - 'prefix_only': shared suffix >= 60% of max len (classic Voynich: chedy/shedy/qokedy)
    - 'core_only':   shared start >= 1 AND shared end >= 1, total shared edges >= 50%
    - 'mixed':       otherwise
    """
    la, lb = len(a), len(b)
    mlen = max(la, lb)
    # Longest common prefix
    lcp = 0
    while lcp < min(la, lb) and a[lcp] == b[lcp]:
        lcp += 1
    # Longest common suffix
    lcs = 0
    while lcs < min(la, lb) - lcp and a[la - 1 - lcs] == b[lb - 1 - lcs]:
        lcs += 1

    if lcp / mlen >= 0.55 and lcs == 0:
        return "suffix_only"
    if lcs / mlen >= 0.55 and lcp == 0:
        return "prefix_only"
    if lcp >= 1 and lcs >= 1 and (lcp + lcs) / mlen >= 0.50:
        return "core_only"
    if lcp > lcs and lcp / mlen >= 0.50:
        return "suffix_only"
    if lcs > lcp and lcs / mlen >= 0.50:
        return "prefix_only"
    return "mixed"


def evaluate_self_citation_drift(
    pages: List[Tuple[str, str, List[List[str]]]],
    lags: Sequence[int] = (1, 2, 3, 5, 10, 20),
    n_shuffles: int = 30,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Measure:
      1. Lag-k exact-repeat rate and non-identical normalized Levenshtein distance
         compared against within-page token shuffles (exact z-scores).
      2. Edit-location breakdown (prefix_only / core_only / suffix_only / mixed)
         for near-duplicates (d <= 0.35, w1 != w2) at lags k <= 5 vs within-page shuffle.
      3. Within-page line-separation diffusion curve: mean non-identical edit distance
         between line i and line j as a function of Delta_L = |i - j| on pages with >= 15 lines.
    """
    rng = random.Random(seed)
    # Cache normalized edit distances for speed
    lev_cache: Dict[Tuple[str, str], float] = {}

    def _d(u: str, v: str) -> float:
        key = (u, v) if u <= v else (v, u)
        val = lev_cache.get(key)
        if val is None:
            val = norm_lev(u, v)
            lev_cache[key] = val
        return val

    page_seqs = [[w for ln in lines for w in ln] for _, _, lines in pages if sum(len(ln) for ln in lines) >= 40]

    # 1. Lag-k analysis
    lag_stats = {}
    for k in lags:
        obs_dists = []
        obs_exact = 0
        obs_total = 0
        for seq in page_seqs:
            for i in range(len(seq) - k):
                u, v = seq[i], seq[i + k]
                obs_total += 1
                if u == v:
                    obs_exact += 1
                else:
                    obs_dists.append(_d(u, v))
        mean_obs = float(np.mean(obs_dists)) if obs_dists else 1.0
        exact_obs = obs_exact / max(1, obs_total)

        null_means = []
        null_exacts = []
        for _ in range(n_shuffles):
            nd = []
            ne = 0
            nt = 0
            for seq in page_seqs:
                sh = list(seq)
                rng.shuffle(sh)
                for i in range(len(sh) - k):
                    u, v = sh[i], sh[i + k]
                    nt += 1
                    if u == v:
                        ne += 1
                    else:
                        nd.append(_d(u, v))
            null_means.append(float(np.mean(nd)) if nd else 1.0)
            null_exacts.append(ne / max(1, nt))

        mu_null = float(np.mean(null_means))
        sd_null = float(np.std(null_means, ddof=1)) if len(null_means) > 1 else 1e-6
        z_dist = (mean_obs - mu_null) / max(1e-6, sd_null)

        mu_ex = float(np.mean(null_exacts))
        sd_ex = float(np.std(null_exacts, ddof=1)) if len(null_exacts) > 1 else 1e-6
        z_ex = (exact_obs - mu_ex) / max(1e-6, sd_ex)

        lag_stats[f"k{k}"] = {
            "nonid_dist": round(mean_obs, 4),
            "null_dist": round(mu_null, 4),
            "diff_dist": round(mean_obs - mu_null, 4),
            "z_nonid_dist": round(z_dist, 2),
            "exact_rate": round(exact_obs, 4),
            "null_exact": round(mu_ex, 4),
            "z_exact": round(z_ex, 2),
        }

    # 2. Edit-region breakdown of local near-duplicates (k in 1..5, w1 != w2, d <= 0.35)
    obs_reg = Counter()
    null_reg = Counter()
    for seq in page_seqs:
        L = len(seq)
        for i in range(L):
            for k in range(1, 6):
                if i + k < L:
                    u, v = seq[i], seq[i + k]
                    if u != v and _d(u, v) <= 0.35:
                        obs_reg[classify_edit_region(u, v)] += 1
        # Matched single shuffle per page (averaged over 5 shuffles)
        for _ in range(5):
            sh = list(seq)
            rng.shuffle(sh)
            for i in range(L):
                for k in range(1, 6):
                    if i + k < L:
                        u, v = sh[i], sh[i + k]
                        if u != v and _d(u, v) <= 0.35:
                            null_reg[classify_edit_region(u, v)] += 0.2

    reg_summary = {}
    tot_obs_nd = sum(obs_reg.values())
    tot_null_nd = sum(null_reg.values())
    for r in ["prefix_only", "core_only", "suffix_only", "mixed"]:
        o = obs_reg[r]
        nu = null_reg[r]
        reg_summary[r] = {
            "obs": o,
            "null": round(nu, 1),
            "ratio": round(o / max(1.0, nu), 3),
            "share": round(o / max(1, tot_obs_nd), 3),
        }
    reg_summary["total_ratio"] = round(tot_obs_nd / max(1.0, tot_null_nd), 3)

    # 3. Within-page line-separation spatial diffusion curve (pages with >= 15 lines)
    diff_by_dL: Dict[int, List[float]] = defaultdict(list)
    n_long_pages = 0
    for _, _, lines in pages:
        nonempty = [ln for ln in lines if len(ln) >= 3]
        if len(nonempty) < 15:
            continue
        n_long_pages += 1
        nL = len(nonempty)
        for i in range(nL):
            for j in range(i + 1, min(nL, i + 13)):
                dL = j - i
                # Sample up to 25 cross-line word pairs per line pair for speed
                dists = []
                for u in nonempty[i]:
                    for v in nonempty[j]:
                        if u != v:
                            dists.append(_d(u, v))
                if dists:
                    diff_by_dL[dL].append(float(np.mean(dists)))

    dL_curve = {dL: round(float(np.mean(vals)), 5) for dL, vals in sorted(diff_by_dL.items())}
    if len(dL_curve) >= 5:
        xs = np.array(sorted(dL_curve.keys()), dtype=np.float64)
        ys = np.array([dL_curve[int(x)] for x in xs], dtype=np.float64)
        lr = linregress(xs, ys)
        beta_drift = float(lr.slope)
        r_drift = float(lr.rvalue)
        p_drift = float(lr.pvalue)
    else:
        beta_drift, r_drift, p_drift = 0.0, 0.0, 1.0

    return {
        "lags": lag_stats,
        "near_dup_regions": reg_summary,
        "n_long_pages": n_long_pages,
        "dL_curve": dL_curve,
        "beta_drift": round(beta_drift, 6),
        "r_drift": round(r_drift, 3),
        "p_drift": round(p_drift, 6),
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    results = {"test_2_1_slots": {}, "test_2_2_homophone_collapse": {}, "test_2_3_self_citation": {}}

    print("Loading Voynich ZL3b (by folio, section, and paragraph lines)...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    vms_pages: List[Tuple[str, str, List[List[str]]]] = []
    vms_pages_A: List[Tuple[str, str, List[List[str]]]] = []
    vms_pages_B: List[Tuple[str, str, List[List[str]]]] = []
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
    vms_seg = fit_unsupervised_slots(vms_words_all, max_affix=3, n_iter=15)

    # Synthetic controls matched to exact Voynich page & line geometry
    rugg_pages = generate_rugg_grille(vms_pages, vms_seg, seed=42)
    timm_pages = generate_timm_selfcite(vms_pages, vms_seg, copy_prob=0.65, mutate_prob=0.75, window=20, seed=42)

    corpora = load_comparison_corpora(min_tokens=15000)
    comp_keys = [
        "med:lat_med_herbal",
        "med:gmh",
        "med:fro",
        "med:enm",
        "med:ara_cla",
        "med:heb_med",
        "med:fin",
        "med:nah",
        "genre:eng_simples",
        "genre:cat_coch",
        "bible:Italian",
        "bible:Turkish",
        "bible:Vietnamese",
    ]
    comp_pages = {
        k: make_pseudo_pages(corpora[k][1], n_tokens=25000)
        for k in comp_keys
        if k in corpora
    }

    # --- TEST 2.1: Slot Information Channel Decomposition ---
    print()
    print("=== TEST 2.1: Unsupervised 3-Slot (Prefix, Core, Suffix) Information Channels ===")
    slot_targets = [
        ("VMS:ZL_all", vms_pages),
        ("VMS:ZL_A", vms_pages_A),
        ("VMS:ZL_B", vms_pages_B),
        ("ctrl:Rugg_Grille", rugg_pages),
        ("ctrl:Timm_SelfCite", timm_pages),
    ] + [(k, comp_pages[k]) for k in comp_keys if k in comp_pages]

    for name, pgs in slot_targets:
        sc = evaluate_slot_channels(pgs, name, seed=42)
        results["test_2_1_slots"][name] = sc
        print(
            f"  {name:20s} | H(P/C/S)={sc['H_P']:.2f}/{sc['H_C']:.2f}/{sc['H_S']:.2f} | "
            f"I(P;S|C)={sc['I_P_S_given_C']:.3f} | "
            f"Page|Sec(P/C/S)={sc['I_P_page_g_sec']:.3f}/{sc['I_C_page_g_sec']:.3f}/{sc['I_S_page_g_sec']:.3f} | "
            f"LP(P/C/S)={sc['I_P_linepos']:.3f}/{sc['I_C_linepos']:.3f}/{sc['I_S_linepos']:.3f} | "
            f"S->P={sc['I_Sprev_Pnext']:.3f} C->C={sc['I_Cprev_Cnext']:.3f} S->S={sc['I_Sprev_Snext']:.3f}"
        )

    print("  VMS top learned Prefixes:", results["test_2_1_slots"]["VMS:ZL_all"]["top_P"])
    print("  VMS top learned Cores:   ", results["test_2_1_slots"]["VMS:ZL_all"]["top_C"])
    print("  VMS top learned Suffixes:", results["test_2_1_slots"]["VMS:ZL_all"]["top_S"])

    # --- TEST 2.2: Paradigmatic Homophone-Collapse Decipherment Probe ---
    print()
    print("=== TEST 2.2: Paradigmatic Homophone-Collapse Decipherment Probe ===")
    lat_w = corpora["med:lat_med_herbal"][1][:25000]
    lat_hom = make_letter_homophonic_cipher(lat_w, seed=42)
    eng_w = corpora["genre:eng_simples"][1][:25000]
    eng_hom = make_letter_homophonic_cipher(eng_w, seed=42)

    hom_targets = [
        ("VMS:ZL_para", vms_words_all[:25000], (16, 12, 10, 8, 6)),
        ("VMS:ZL_B", [w for _, _, lines in vms_pages_B for ln in lines for w in ln][:20000], (16, 12, 10, 8, 6)),
        ("ctrl:HomLetter_Latin", lat_hom, (24, 18, 14, 10, 8)),
        ("ctrl:HomLetter_EngSimples", eng_hom, (24, 18, 14, 10, 8)),
    ]
    for name, wlist, tsizes in hom_targets:
        res = paradigmatic_merge_probe(wlist, target_sizes=tsizes, n_rand=3, seed=42)
        results["test_2_2_homophone_collapse"][name] = res
        raw = res["raw"]
        print(f"  {name:26s} | RAW M={raw['M']:2d} V={raw['V']:5d} dLoc={raw['delta_local']:+.3f} I32={raw['mi_K32']:.3f}")
        for m in tsizes:
            key = f"M{m}"
            if key in res:
                r = res[key]
                print(
                    f"    -> M={m:2d} | V={r['V']:5d} (rand {r['rand_V']:6.1f}) | "
                    f"dLoc={r['delta_local']:+.3f} (rand {r['rand_delta_local']:+.3f}, gain {r['gain_delta_local']:+.3f}) | "
                    f"I32={r['mi_K32']:.3f} (rand {r['rand_mi_K32']:.3f}, gain {r['gain_mi_K32']:+.3f})"
                )
        if name.startswith("VMS"):
            print(f"    First 12 EVA paradigmatic merges: {res['first_12_merges']}")

    # --- TEST 2.3: Self-Citation Drift vs. Semantic Clustering ---
    print()
    print("=== TEST 2.3: Self-Citation Orthographic Drift vs. Semantic Clustering ===")
    drift_targets = [
        ("VMS:ZL_all", vms_pages),
        ("VMS:ZL_A", vms_pages_A),
        ("VMS:ZL_B", vms_pages_B),
        ("ctrl:Rugg_Grille", rugg_pages),
        ("ctrl:Timm_SelfCite", timm_pages),
    ] + [(k, comp_pages[k]) for k in ["med:lat_med_herbal", "med:gmh", "med:ara_cla", "med:heb_med", "med:fin", "genre:eng_simples", "bible:Italian", "bible:Turkish", "bible:Vietnamese"] if k in comp_pages]

    for name, pgs in drift_targets:
        dr = evaluate_self_citation_drift(pgs, lags=(1, 2, 3, 5, 10, 20), n_shuffles=25, seed=42)
        results["test_2_3_self_citation"][name] = dr
        k1 = dr["lags"]["k1"]
        k2 = dr["lags"]["k2"]
        k5 = dr["lags"]["k5"]
        nd = dr["near_dup_regions"]
        print(
            f"  {name:20s} | k1_d={k1['diff_dist']:+.4f} (z={k1['z_nonid_dist']:+6.1f}) | "
            f"k2_d={k2['diff_dist']:+.4f} (z={k2['z_nonid_dist']:+6.1f}) | "
            f"k5_d={k5['diff_dist']:+.4f} (z={k5['z_nonid_dist']:+6.1f}) | "
            f"ndRat={nd['total_ratio']:.2f} (pre/cor/suf={nd['prefix_only']['ratio']:.2f}/{nd['core_only']['ratio']:.2f}/{nd['suffix_only']['ratio']:.2f}) | "
            f"drift={dr['beta_drift']:+.5f} (r={dr['r_drift']:+.2f}, p={dr['p_drift']:.4f})"
        )

    out_path = OUT_DIR / "phase2_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 2 results to {out_path}")


if __name__ == "__main__":
    main()

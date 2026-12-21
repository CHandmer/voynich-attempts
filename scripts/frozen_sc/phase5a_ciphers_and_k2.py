"""
Phase 5A:
  - Test 5.1: Lag-1..10 non-identical orthographic profile & spectral period-2 anatomy of k2 > k1
  - Test 5.2A: Boundary-chained cipher "un-chaining" test with planted invertible Latin/English controls
  - Test 5.2B: Steganographic / free-choice carrier channel test (gallows, bench, liquid, e-run, i-run, qo)
               with planted Baconian-Latin positive control
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase5a_results.json.
"""
from __future__ import annotations

import json
import lzma
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase1_fingerprint import cv_cluster_bigram_mi, mm_entropy, order_damage_word_level
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import mutual_info_corrected, norm_lev

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 5.1: Lag-1..10 Profile & Spectral Anatomy of k2 > k1
# ---------------------------------------------------------------------------

def lag_profile_and_spectrum(
    pages: List[Tuple[str, str, List[List[str]]]],
    max_lag: int = 10,
    n_shuffles: int = 30,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Compute non-identical normalized Levenshtein distance and exact-repeat rate
    at lags k = 1..max_lag vs within-page shuffles (and separately within lines
    for k=1..6), PLUS the eigenvalue spectrum of the last_char->first_char matrix
    and 16-cluster word-transition matrix T.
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

    page_seqs = [[w for ln in lines for w in ln] for _, _, lines in pages if sum(len(ln) for ln in lines) >= 40]
    line_seqs = [ln for _, _, lines in pages for ln in lines if len(ln) >= 4]

    # 1. Page-level lag 1..max_lag
    lag_res = {}
    # Pre-generate shuffles once so lags share paired nulls
    shuf_pages = []
    for _ in range(n_shuffles):
        sp = []
        for seq in page_seqs:
            s = list(seq)
            rng.shuffle(s)
            sp.append(s)
        shuf_pages.append(sp)

    for k in range(1, max_lag + 1):
        obs_d = []
        obs_ex = 0
        obs_tot = 0
        for seq in page_seqs:
            for i in range(len(seq) - k):
                u, v = seq[i], seq[i + k]
                obs_tot += 1
                if u == v:
                    obs_ex += 1
                else:
                    obs_d.append(_d(u, v))
        m_obs = float(np.mean(obs_d))
        ex_obs = obs_ex / max(1, obs_tot)

        n_means = []
        n_ex = []
        for sp in shuf_pages:
            nd = []
            ne = 0
            nt = 0
            for seq in sp:
                for i in range(len(seq) - k):
                    u, v = seq[i], seq[i + k]
                    nt += 1
                    if u == v:
                        ne += 1
                    else:
                        nd.append(_d(u, v))
            n_means.append(float(np.mean(nd)))
            n_ex.append(ne / max(1, nt))
        mu = float(np.mean(n_means))
        sd = float(np.std(n_means, ddof=1))
        z = (m_obs - mu) / max(1e-9, sd)

        mu_e = float(np.mean(n_ex))
        sd_e = float(np.std(n_ex, ddof=1))
        ze = (ex_obs - mu_e) / max(1e-9, sd_e)

        # Also check strictly within-line for k <= 6
        wl_d = None
        if k <= 6:
            wd = []
            for ln in line_seqs:
                for i in range(len(ln) - k):
                    if ln[i] != ln[i + k]:
                        wd.append(_d(ln[i], ln[i + k]))
            wl_d = round(float(np.mean(wd)), 4) if wd else None

        lag_res[f"k{k}"] = {
            "nonid_dist": round(m_obs, 4),
            "null_dist": round(mu, 4),
            "diff_dist": round(m_obs - mu, 4),
            "z_nonid": round(z, 2),
            "exact_rate": round(ex_obs, 4),
            "null_exact": round(mu_e, 4),
            "z_exact": round(ze, 2),
            "within_line_dist": wl_d,
        }

    # 2. Eigenvalue spectrum of word-cluster transition matrix T (K=16) and boundary-char matrix
    all_w = [w for seq in page_seqs for w in seq]
    top_w = [w for w, _ in Counter(all_w).most_common(1200)]
    w2i = {w: i for i, w in enumerate(top_w)}
    V = len(top_w)
    ctx_V = min(250, V)
    bg = Counter()
    ul, ur = Counter(), Counter()
    tot_bg = 0
    for seq in page_seqs:
        for i in range(len(seq) - 1):
            a, b = w2i.get(seq[i]), w2i.get(seq[i + 1])
            if a is not None and b is not None:
                bg[(a, b)] += 1
                ul[a] += 1
                ur[b] += 1
                tot_bg += 1
    rows, cols, data = [], [], []
    for (a, b), c in bg.items():
        pmi = math.log2((c * tot_bg) / (ul[a] * ur[b]))
        if pmi > 0:
            if b < ctx_V:
                rows.append(a); cols.append(b); data.append(pmi)
            if a < ctx_V:
                rows.append(b); cols.append(ctx_V + a); data.append(pmi)
    X = csr_matrix((data, (rows, cols)), shape=(V, 2 * ctx_V), dtype=np.float64)
    u, s, _ = svds(X, k=min(24, min(X.shape) - 2))
    order = np.argsort(-s)
    emb = u[:, order] * np.sqrt(np.maximum(s[order], 0.0))[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb /= norms
    km = MiniBatchKMeans(n_clusters=16, random_state=seed, n_init=5, batch_size=512)
    cl = km.fit_predict(emb)
    w2c = {top_w[i]: int(cl[i]) for i in range(V)}

    T = np.zeros((16, 16), dtype=np.float64)
    for seq in page_seqs:
        for i in range(len(seq) - 1):
            ca, cb = w2c.get(seq[i]), w2c.get(seq[i + 1])
            if ca is not None and cb is not None:
                T[ca, cb] += 1.0
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    T /= row_sums
    eigvals = np.linalg.eigvals(T)
    real_eigs = sorted([float(ev.real) for ev in eigvals if abs(ev.imag) < 0.05])
    all_eigs_sorted = sorted([(round(float(ev.real), 4), round(float(ev.imag), 4)) for ev in eigvals], key=lambda x: x[0])

    # Also check first-char -> first-char transition matrix (word-start Markov chain!)
    top_fc = [c for c, _ in Counter(w[0] for w in all_w).most_common(12)]
    fc2i = {c: i for i, c in enumerate(top_fc)}
    Fmat = np.zeros((len(top_fc), len(top_fc)), dtype=np.float64)
    for ln in line_seqs:
        for i in range(len(ln) - 1):
            a, b = fc2i.get(ln[i][0]), fc2i.get(ln[i + 1][0])
            if a is not None and b is not None:
                Fmat[a, b] += 1.0
    rs = Fmat.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    Fmat /= rs
    f_eigs = sorted([round(float(ev.real), 4) for ev in np.linalg.eigvals(Fmat) if abs(ev.imag) < 0.05])

    return {
        "lags": lag_res,
        "cluster16_min_real_eig": round(min(real_eigs), 4) if real_eigs else 0.0,
        "cluster16_bottom5_eigs": all_eigs_sorted[:5],
        "cluster16_top5_eigs": all_eigs_sorted[-5:],
        "firstChar_min_real_eig": min(f_eigs) if f_eigs else 0.0,
        "firstChar_bottom5_eigs": f_eigs[:5],
    }


# ---------------------------------------------------------------------------
# Test 5.2A: Boundary-Chained Cipher "Un-Chaining" Test
# ---------------------------------------------------------------------------

def make_boundary_chained_cipher(words: Sequence[str], seed: int = 42) -> List[str]:
    """
    Planted invertible positive control:
    Encrypts each plaintext word x_t into a Voynich-like ciphertext word:
      w_t = prefix_table[prev_last_char, class(x_t)] + core(x_t) + suffix(x_t)
    where prefix_table couples prev_last_char -> first_char(w_t) strongly (MI ~ 0.25 bits),
    fracturing each plaintext word into ~6 boundary-conditioned spellings, yet is 100% invertible
    because the decoder knows prev_last_char!
    """
    rng = random.Random(seed)
    # 6 boundary-coupled prefix pools, keyed by prev_last_char bucket
    buckets = ["y", "n", "r", "l", "s", "o"]
    # Prefix choices per (prev_bucket, sub_choice): disjoint per sub_choice? No, even simpler:
    # Each prev_bucket maps to a distinct prefix string (e.g. 'qo', 'ch', 'sh', 'ok', 'ot', 'da')
    # with probabilistic dependence on prev_last_char + word hash!
    pref_by_state = {
        "y": ["qo", "qok", "ch"],
        "n": ["d", "da", "ch"],
        "r": ["a", "al", "ar"],
        "l": ["k", "ok", "sh"],
        "s": ["a", "o", "sh"],
        "o": ["l", "r", "k"],
    }
    endings = ["y", "n", "r", "l", "s", "o"]
    # Assign every unique plaintext word a deterministic (core, ending)
    w_map: Dict[str, Tuple[str, str, int]] = {}
    for idx, w in enumerate(sorted(set(words))):
        end = endings[idx % len(endings)]
        sub = (idx // len(endings)) % 3
        w_map[w] = (w, end, sub)

    out = []
    prev_end = "y"
    for w in words:
        core, end, sub = w_map[w]
        pref = pref_by_state[prev_end][sub]
        out.append(f"{pref}{core}{end}")
        prev_end = end
    return out


def unchaining_test(
    words: Sequence[str],
    seg_map: Dict[str, Tuple[str, str, str]],
    name: str,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Test whether:
      1. last_char(w_{t-1}) couples only to Prefix_t, or also to Core_t and Suffix_t.
      2. Stripping the boundary-coupled Prefix (evaluating Core+Suffix, and Core-only,
         and stripping the first 1-2 boundary-coupled characters!) unlocks hidden word-level
         syntax (I_CV(K=32) and delta_local) compared against random prefix/suffix stripping!
    """
    sub = list(words[:25000])
    last_ch = [sub[i][-1] for i in range(len(sub) - 1)]
    next_p = [seg_map[sub[i + 1]][0] for i in range(len(sub) - 1)]
    next_c = [seg_map[sub[i + 1]][1] for i in range(len(sub) - 1)]
    next_s = [seg_map[sub[i + 1]][2] for i in range(len(sub) - 1)]
    next_fc = [sub[i + 1][0] for i in range(len(sub) - 1)]

    # Cap cores for stable MI
    top_c = {c for c, _ in Counter(next_c).most_common(120)}
    next_c_cap = [c if c in top_c else "<RARE>" for c in next_c]

    mi_lc_fc, _ = mutual_info_corrected(last_ch, next_fc, n_perm=15, seed=seed)
    mi_lc_p, _ = mutual_info_corrected(last_ch, next_p, n_perm=15, seed=seed)
    mi_lc_c, _ = mutual_info_corrected(last_ch, next_c_cap, n_perm=15, seed=seed)
    mi_lc_s, _ = mutual_info_corrected(last_ch, next_s, n_perm=15, seed=seed)

    # Evaluate syntax on:
    #   (a) raw words
    #   (b) un-chained: strip MDL Prefix -> C + S
    #   (c) un-chained: strip first 2 chars if len > 3 (or 1 char if len > 2)
    #   (d) control: strip MDL Suffix -> P + C (NOT boundary-coupled to prev_last_char!)
    #   (e) Core-only -> C
    def _eval(seq: List[str]) -> Dict[str, float]:
        od = order_damage_word_level(seq, block_size=250, n_shuffles=3, seed=seed)
        cvm = cv_cluster_bigram_mi(seq, ks=(16, 32), block_size=500, seed=seed)
        return {
            "V": len(set(seq)),
            "delta_local": od["delta_local"],
            "mi_K16": cvm["mi_K16"],
            "mi_K32": cvm["mi_K32"],
        }

    cs_words = [seg_map[w][1] + seg_map[w][2] for w in sub]
    pc_words = [seg_map[w][0] + seg_map[w][1] for w in sub]
    c_words = [seg_map[w][1] for w in sub]
    strip_head = [w[2:] if len(w) > 3 else (w[1:] if len(w) > 1 else w) for w in sub]

    ev_raw = _eval(sub)
    ev_cs = _eval(cs_words)
    ev_pc = _eval(pc_words)
    ev_c = _eval(c_words)
    ev_hd = _eval(strip_head)

    return {
        "name": name,
        "MI_lastCh_to_firstCh": round(mi_lc_fc, 4),
        "MI_lastCh_to_P": round(mi_lc_p, 4),
        "MI_lastCh_to_C": round(mi_lc_c, 4),
        "MI_lastCh_to_S": round(mi_lc_s, 4),
        "raw": ev_raw,
        "unchain_strip_P_CS": ev_cs,
        "unchain_strip_head": ev_hd,
        "ctrl_strip_S_PC": ev_pc,
        "core_only_C": ev_c,
        "gain_I32_strip_P": round(ev_cs["mi_K32"] - ev_raw["mi_K32"], 4),
        "gain_dLoc_strip_P": round(ev_cs["delta_local"] - ev_raw["delta_local"], 4),
    }


# ---------------------------------------------------------------------------
# Test 5.2B: Steganographic / Free-Choice Carrier Channel Test
# ---------------------------------------------------------------------------

def lzma_bpt_symbols(seq: Sequence[str]) -> float:
    alph = sorted(set(seq))
    s2i = {s: i for i, s in enumerate(alph)}
    raw = bytes(s2i[s] for s in seq)
    comp = lzma.compress(raw, preset=6)
    return (len(comp) * 8.0) / max(1, len(seq))


def extract_free_choice_channels(pages: List[Tuple[str, str, List[List[str]]]]) -> Dict[str, List[List[str]]]:
    """
    Extract 6 free-choice symbol streams grouped by page (so within-page shuffles
    control strictly for hand, section, and page-level marginal drift!):
      1. gallows: every k, t, p, f occurrence -> {'k','t','p','f'}
      2. gallows_kt: every k, t occurrence -> {'k','t'} (pure binary channel!)
      3. bench: every ch, sh occurrence -> {'ch','sh'} (pure binary channel!)
      4. liquid: every l, r occurrence -> {'l','r'} (pure binary channel!)
      5. e_run: every maximal run of 'e' -> {'e1','e2','e3+'}
      6. i_run: every maximal run of 'i' -> {'i1','i2','i3+'}
      7. qo_flag: every word -> {'qo','no'}
    """
    channels: Dict[str, List[List[str]]] = {
        "gallows_ktpf": [],
        "gallows_kt": [],
        "bench_ch_sh": [],
        "liquid_l_r": [],
        "e_run_len": [],
        "i_run_len": [],
        "qo_prefix": [],
    }
    for _, _, lines in pages:
        ws = [w for ln in lines for w in ln]
        g4, g2, b2, lr, er, ir, qo = [], [], [], [], [], [], []
        for w in ws:
            qo.append("1" if w.startswith("qo") else "0")
            for ch in w:
                if ch in "ktpf":
                    g4.append(ch)
                if ch in "kt":
                    g2.append(ch)
                if ch in "lr":
                    lr.append(ch)
            for m in re.finditer(r"[cs]h", w):
                b2.append(m.group(0))
            for m in re.finditer(r"e+", w):
                L = len(m.group(0))
                er.append("1" if L == 1 else ("2" if L == 2 else "3"))
            for m in re.finditer(r"i+", w):
                L = len(m.group(0))
                ir.append("1" if L == 1 else ("2" if L == 2 else "3"))
        channels["gallows_ktpf"].append(g4)
        channels["gallows_kt"].append(g2)
        channels["bench_ch_sh"].append(b2)
        channels["liquid_l_r"].append(lr)
        channels["e_run_len"].append(er)
        channels["i_run_len"].append(ir)
        channels["qo_prefix"].append(qo)
    return channels


def make_baconian_latin_control(latin_words: Sequence[str], page_lengths: Sequence[int]) -> List[List[str]]:
    """
    Planted positive control: encode real medieval Latin characters into a 2-symbol
    Baconian / 5-bit fixed-width binary stream (like Bacon's biliteral cipher!)
    chopped into the exact same page lengths as Voynich's `bench_ch_sh` channel!
    """
    stream = "".join(latin_words)
    # Map top 24 Latin letters to 5-bit codes (classic 16th-c Baconian biliteral cipher!)
    alph = [c for c, _ in Counter(stream).most_common(24)]
    c2bits = {c: format(i, "05b") for i, c in enumerate(alph)}
    bits = []
    for ch in stream:
        b = c2bits.get(ch)
        if b is not None:
            bits.extend(list(b))
        if len(bits) >= sum(page_lengths) + 100:
            break
    pages = []
    pos = 0
    for L in page_lengths:
        pages.append(bits[pos : pos + L])
        pos += L
    return pages


def make_4ary_latin_control(latin_words: Sequence[str], page_lengths: Sequence[int]) -> List[List[str]]:
    """
    Planted positive control: encode real medieval Latin letters into a 4-symbol
    base-4 stream (3 trits/quats per char, matching the 4-way gallows {k,t,p,f} channel!).
    """
    stream = "".join(latin_words)
    alph = [c for c, _ in Counter(stream).most_common(16)]
    syms = "ktpf"
    c2q = {c: [syms[i // 4], syms[i % 4]] for i, c in enumerate(alph)}
    out = []
    for ch in stream:
        q = c2q.get(ch)
        if q is not None:
            out.extend(q)
        if len(out) >= sum(page_lengths) + 100:
            break
    pages = []
    pos = 0
    for L in page_lengths:
        pages.append(out[pos : pos + L])
        pos += L
    return pages


def evaluate_stego_channel(
    page_streams: List[List[str]], n_shuffles: int = 30, seed: int = 42
) -> Dict[str, float]:
    """
    Test whether a free-choice channel carries sequential plaintext structure beyond
    within-page marginal frequencies:
      - Delta_stego = bpt(within_page_shuf) - bpt(natural)  (LZMA compressibility gain)
      - z_stego = (bpt_shuf - bpt_nat) / sd(bpt_shuf)
      - lag1/lag2/lag3 MI (corrected against within-page shuffles)
      - h1, h2, h3 vs within-page shuffled h2, h3
    """
    rng = random.Random(seed)
    flat = [x for pg in page_streams for x in pg]
    N = len(flat)
    if N < 200:
        return {"N": N}

    bpt_nat = lzma_bpt_symbols(flat)

    # Entropy rates h1, h2, h3
    def _h123(seq: Sequence[str]) -> Tuple[float, float, float]:
        H1 = mm_entropy(Counter(seq))
        H2 = mm_entropy(Counter(zip(seq[:-1], seq[1:])))
        H3 = mm_entropy(Counter(zip(seq[:-2], seq[1:-1], seq[2:])))
        return H1, H2 - H1, H3 - H2

    h1_nat, h2_nat, h3_nat = _h123(flat)

    # Within-page shuffled nulls
    shuf_bpts = []
    shuf_h2s, shuf_h3s = [], []
    lag_mi_obs = {}
    lag_mi_null = {1: [], 2: [], 3: []}

    def _raw_mi_pages(pgs: List[List[str]], k: int) -> float:
        pairs = Counter()
        ca, cb = Counter(), Counter()
        tot = 0
        for pg in pgs:
            for i in range(len(pg) - k):
                a, b = pg[i], pg[i + k]
                pairs[(a, b)] += 1
                ca[a] += 1
                cb[b] += 1
                tot += 1
        if tot == 0:
            return 0.0
        mi = 0.0
        for (a, b), c in pairs.items():
            p = c / tot
            mi += p * math.log2(p / ((ca[a] / tot) * (cb[b] / tot)))
        return mi

    for k in (1, 2, 3):
        lag_mi_obs[k] = _raw_mi_pages(page_streams, k)

    for _ in range(n_shuffles):
        sh_pgs = []
        for pg in page_streams:
            s = list(pg)
            rng.shuffle(s)
            sh_pgs.append(s)
        sh_flat = [x for pg in sh_pgs for x in pg]
        shuf_bpts.append(lzma_bpt_symbols(sh_flat))
        _, sh2, sh3 = _h123(sh_flat)
        shuf_h2s.append(sh2)
        shuf_h3s.append(sh3)
        for k in (1, 2, 3):
            lag_mi_null[k].append(_raw_mi_pages(sh_pgs, k))

    mu_bpt = float(np.mean(shuf_bpts))
    sd_bpt = float(np.std(shuf_bpts, ddof=1))
    delta_stego = mu_bpt - bpt_nat
    z_stego = delta_stego / max(1e-9, sd_bpt)

    return {
        "N": N,
        "h1": round(h1_nat, 4),
        "h2_obs": round(h2_nat, 4),
        "h2_shuf": round(float(np.mean(shuf_h2s)), 4),
        "h3_obs": round(h3_nat, 4),
        "h3_shuf": round(float(np.mean(shuf_h3s)), 4),
        "bpt_nat": round(bpt_nat, 4),
        "bpt_shuf": round(mu_bpt, 4),
        "Delta_stego": round(delta_stego, 4),
        "z_stego": round(z_stego, 2),
        "MI_lag1_excess": round(lag_mi_obs[1] - float(np.mean(lag_mi_null[1])), 4),
        "MI_lag2_excess": round(lag_mi_obs[2] - float(np.mean(lag_mi_null[2])), 4),
        "MI_lag3_excess": round(lag_mi_obs[3] - float(np.mean(lag_mi_null[3])), 4),
    }


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading Voynich ZL3b and comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_folios]
    vms_pages = [p for p in vms_pages if p[2]]
    vms_pages_A = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_folios if f.language == "A"]
    vms_pages_A = [p for p in vms_pages_A if p[2]]
    vms_pages_B = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_folios if f.language == "B"]
    vms_pages_B = [p for p in vms_pages_B if p[2]]

    zl_all = [w for _, _, lns in vms_pages for ln in lns for w in ln]
    zl_B = [w for _, _, lns in vms_pages_B for ln in lns for w in ln]
    corpora = load_comparison_corpora(min_tokens=15000)

    results = {}

    # --- TEST 5.1: Lag-1..10 Profile & Spectral Anatomy of k2 > k1 ---
    print()
    print("=== TEST 5.1: Lag-1..10 Orthographic Profile & Spectral Period-2 Anatomy ===")
    t51 = {}
    for nm, pgs in [("VMS:ZL_all", vms_pages), ("VMS:ZL_A", vms_pages_A), ("VMS:ZL_B", vms_pages_B)]:
        r = lag_profile_and_spectrum(pgs, max_lag=10, n_shuffles=25, seed=42)
        t51[nm] = r
        print(f"  [{nm}] cluster16 min_real_eig={r['cluster16_min_real_eig']:+.4f} | firstChar min_real_eig={r['firstChar_min_real_eig']:+.4f}")
        print(f"    {'Lag':>4s} | {'nonid_d':>8s} | {'diff_d':>8s} | {'z_nonid':>8s} | {'exact_r':>8s} | {'z_exact':>8s} | {'w/in_ln':>8s}")
        for k in range(1, 11):
            lk = r["lags"][f"k{k}"]
            wl = f"{lk['within_line_dist']:.4f}" if lk["within_line_dist"] is not None else "   -    "
            print(
                f"    k={k:2d} | {lk['nonid_dist']:8.4f} | {lk['diff_dist']:+8.4f} | {lk['z_nonid']:+8.2f} | "
                f"{lk['exact_rate']:8.4f} | {lk['z_exact']:+8.2f} | {wl:>8s}"
            )
    results["test_5_1_period2"] = t51

    # --- TEST 5.2A: Boundary-Chained Cipher Un-Chaining Test ---
    print()
    print("=== TEST 5.2A: Boundary-Chained Cipher 'Un-Chaining' Test ===")
    lat_w = corpora["med:lat_med_herbal"][1][:25000]
    eng_w = corpora["genre:eng_simples"][1][:25000]
    lat_chain = make_boundary_chained_cipher(lat_w, seed=42)
    eng_chain = make_boundary_chained_cipher(eng_w, seed=42)

    t52a = {}
    for nm, wlist in [
        ("VMS:ZL_all", zl_all),
        ("VMS:ZL_B", zl_B),
        ("CTRL:Chained_Latin", lat_chain),
        ("CTRL:Chained_EngSimples", eng_chain),
    ]:
        smap = fit_mdl_slots(wlist[:25000], max_affix=3, n_iter=8, seed=42)
        r = unchaining_test(wlist[:25000], smap, nm, seed=42)
        t52a[nm] = r
        print(
            f"  {nm:24s} | MI(lc->fc/P/C/S)={r['MI_lastCh_to_firstCh']:.3f}/{r['MI_lastCh_to_P']:.3f}/"
            f"{r['MI_lastCh_to_C']:.3f}/{r['MI_lastCh_to_S']:.3f}"
        )
        print(
            f"    RAW:       V={r['raw']['V']:5d} dLoc={r['raw']['delta_local']:+.3f} I32={r['raw']['mi_K32']:.3f} | "
            f"STRIP_P(CS): V={r['unchain_strip_P_CS']['V']:5d} dLoc={r['unchain_strip_P_CS']['delta_local']:+.3f} I32={r['unchain_strip_P_CS']['mi_K32']:.3f} "
            f"(gain dLoc={r['gain_dLoc_strip_P']:+.3f}, I32={r['gain_I32_strip_P']:+.3f})"
        )
        print(
            f"    STRIP_HD:  V={r['unchain_strip_head']['V']:5d} dLoc={r['unchain_strip_head']['delta_local']:+.3f} I32={r['unchain_strip_head']['mi_K32']:.3f} | "
            f"CTRL_STRIP_S(PC): V={r['ctrl_strip_S_PC']['V']:5d} dLoc={r['ctrl_strip_S_PC']['delta_local']:+.3f} I32={r['ctrl_strip_S_PC']['mi_K32']:.3f}"
        )
    results["test_5_2a_unchaining"] = t52a

    # --- TEST 5.2B: Steganographic / Free-Choice Carrier Channel Test ---
    print()
    print("=== TEST 5.2B: Steganographic / Free-Choice Carrier Channel Test ===")
    chans = extract_free_choice_channels(vms_pages)
    # Planted Baconian-Latin binary control matched to bench_ch_sh page lengths,
    # and 4-ary Latin control matched to gallows_ktpf page lengths!
    chans["CTRL:Baconian_Latin_2ary"] = make_baconian_latin_control(lat_w, [len(p) for p in chans["bench_ch_sh"]])
    chans["CTRL:Base4_Latin_4ary"] = make_4ary_latin_control(lat_w, [len(p) for p in chans["gallows_ktpf"]])

    t52b = {}
    for cname, pstreams in chans.items():
        r = evaluate_stego_channel(pstreams, n_shuffles=25, seed=42)
        t52b[cname] = r
        print(
            f"  {cname:25s} | N={r['N']:5d} | h1={r['h1']:.3f} h2={r['h2_obs']:.3f}(sh {r['h2_shuf']:.3f}) "
            f"h3={r['h3_obs']:.3f}(sh {r['h3_shuf']:.3f}) | "
            f"dStego={r['Delta_stego']:+.4f} (z={r['z_stego']:+6.2f}) | "
            f"MI_lag1/2/3={r['MI_lag1_excess']:+.4f}/{r['MI_lag2_excess']:+.4f}/{r['MI_lag3_excess']:+.4f}"
        )
    results["test_5_2b_stego"] = t52b

    out_path = OUT_DIR / "phase5a_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 5A results to {out_path}")


if __name__ == "__main__":
    main()

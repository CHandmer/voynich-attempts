"""
Phase 1: Splitting-Invariant Fingerprinting & Direct Cipher Falsification
Implements pre-registered Tests 1.1, 1.2, and 1.3 from reports/gemini_plan.md.
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase1_results.json.
"""
from __future__ import annotations

import json
import lzma
import math
import random
import re
import struct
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

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Entropy & Information Utilities
# ---------------------------------------------------------------------------

def mm_entropy(counts: Counter) -> float:
    """Miller-Madow bias-corrected Shannon entropy in bits."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    k_nonzero = sum(1 for v in counts.values() if v > 0)
    h = 0.0
    for v in counts.values():
        if v > 0:
            p = v / total
            h -= p * math.log2(p)
    # Miller-Madow correction: (K - 1) / (2 * N * ln 2)
    return h + (k_nonzero - 1) / (2.0 * total * math.log(2.0))


def char_entropy_rates(words: Sequence[str], sep: str = " ") -> Dict[str, float]:
    """
    Compute h1 = H(X1), h2 = H(X2|X1), h3 = H(X3|X1,X2) with Miller-Madow
    correction on the character stream joined by `sep`.
    """
    stream = sep.join(words)
    n = len(stream)
    if n < 10:
        return {"h1": 0.0, "h2": 0.0, "h3": 0.0, "alphabet": 0, "mean_len": 0.0}
    c1 = Counter(stream)
    c2 = Counter(stream[i : i + 2] for i in range(n - 1))
    c3 = Counter(stream[i : i + 3] for i in range(n - 2))
    H1 = mm_entropy(c1)
    H2 = mm_entropy(c2)
    H3 = mm_entropy(c3)
    mean_len = sum(len(w) for w in words) / max(1, len(words))
    return {
        "h1": round(H1, 4),
        "h2": round(H2 - H1, 4),
        "h3": round(H3 - H2, 4),
        "alphabet": len(c1) - (1 if sep in c1 else 0),
        "mean_len": round(mean_len, 3),
    }


def bpe_merge_words(words: Sequence[str], num_merges: int) -> List[str]:
    """
    Greedy frequency-based BPE glyph merging within words, mapping each merged
    pair to a single private-use unicode glyph so char_entropy_rates treats it as atomic.
    """
    seqs = [list(w) for w in words]
    next_code = 0xE200
    for _ in range(num_merges):
        pair_counts = Counter()
        for seq in seqs:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1
        if not pair_counts:
            break
        best_pair, cnt = pair_counts.most_common(1)[0]
        if cnt < 20:
            break
        new_ch = chr(next_code)
        next_code += 1
        a, b = best_pair
        new_seqs = []
        for seq in seqs:
            out = []
            i = 0
            L = len(seq)
            while i < L:
                if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                    out.append(new_ch)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs
    return ["".join(seq) for seq in seqs]


def word_id_lzma_bpt(word_ids: Sequence[int]) -> float:
    """
    Splitting-invariant LZMA compressed bits per token on 16-bit/32-bit word-ID stream.
    """
    if not word_ids:
        return 0.0
    # Pack as uint16 if vocab < 65535 else uint32 (using uint16 for N<=25000 always fits!)
    fmt = f"<{len(word_ids)}H" if max(word_ids) < 65535 else f"<{len(word_ids)}I"
    raw = struct.pack(fmt, *word_ids)
    comp = lzma.compress(raw, preset=6)
    return (len(comp) * 8.0) / len(word_ids)


def order_damage_word_level(
    words: Sequence[str], block_size: int = 250, n_shuffles: int = 5, seed: int = 42
) -> Dict[str, float]:
    """
    Splitting-invariant word-level LZMA compression in natural order vs:
    - within-block shuffled order (block_size ~ 1 Voynich page ~ 250 words)
    - globally shuffled order
    Delta_local = bpt(within_block_shuf) - bpt(natural)  (>0 means local order helps)
    Delta_global = bpt(global_shuf) - bpt(natural)       (>0 means global + topic order helps)
    """
    rng = random.Random(seed)
    vocab: Dict[str, int] = {}
    ids = []
    # Assign IDs by descending frequency so byte distribution is canonical
    freq = Counter(words)
    for w, _ in freq.most_common():
        vocab[w] = len(vocab)
    ids = [vocab[w] for w in words]

    bpt_nat = word_id_lzma_bpt(ids)

    local_bpts = []
    global_bpts = []
    for _ in range(n_shuffles):
        # Within-block shuffle
        loc = list(ids)
        for start in range(0, len(loc), block_size):
            end = min(len(loc), start + block_size)
            sub = loc[start:end]
            rng.shuffle(sub)
            loc[start:end] = sub
        local_bpts.append(word_id_lzma_bpt(loc))

        # Global shuffle
        glb = list(ids)
        rng.shuffle(glb)
        global_bpts.append(word_id_lzma_bpt(glb))

    bpt_loc = float(np.mean(local_bpts))
    bpt_glb = float(np.mean(global_bpts))
    return {
        "bpt_natural": round(bpt_nat, 4),
        "bpt_block_shuf": round(bpt_loc, 4),
        "bpt_global_shuf": round(bpt_glb, 4),
        "delta_local": round(bpt_loc - bpt_nat, 4),
        "delta_global": round(bpt_glb - bpt_nat, 4),
        "delta_topic": round(bpt_glb - bpt_loc, 4),
    }


def cv_cluster_bigram_mi(
    words: Sequence[str],
    ks: Sequence[int] = (8, 16, 32, 64),
    block_size: int = 500,
    max_vocab: int = 1500,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Cross-validated word-cluster bigram Mutual Information I_CV(C(W_t); C(W_{t+1})).
    Splits stream into alternating blocks of `block_size` tokens:
      - Train split (even blocks): build left+right distributional PPMI matrix
        for top `max_vocab` word types, compute SVD, cluster into K classes.
      - Test split (odd blocks): map words to learned clusters (OOV -> cluster K)
        and compute bias-corrected MI on adjacent pairs strictly inside test blocks.
      - Also reports permutation-baseline-subtracted MI on the test blocks.
    Returns dict of K -> bias-corrected MI (bits), plus top-10 singular value energy.
    """
    rng = random.Random(seed)
    train_blocks: List[List[str]] = []
    test_blocks: List[List[str]] = []
    for idx, start in enumerate(range(0, len(words), block_size)):
        blk = list(words[start : min(len(words), start + block_size)])
        if len(blk) < 10:
            continue
        if idx % 2 == 0:
            train_blocks.append(blk)
        else:
            test_blocks.append(blk)

    train_counts = Counter(w for blk in train_blocks for w in blk)
    top_words = [w for w, _ in train_counts.most_common(max_vocab)]
    w2i = {w: i for i, w in enumerate(top_words)}
    V = len(top_words)
    if V < 80:
        return {f"mi_K{k}": 0.0 for k in ks}

    # Context vocabulary = top 300 words
    ctx_V = min(300, V)
    rows_l, cols_l, vals_l = [], [], []
    rows_r, cols_r, vals_r = [], [], []
    bg_counts = Counter()
    uni_l = Counter()
    uni_r = Counter()
    total_bg = 0
    for blk in train_blocks:
        for i in range(len(blk) - 1):
            a, b = w2i.get(blk[i]), w2i.get(blk[i + 1])
            if a is not None and b is not None:
                bg_counts[(a, b)] += 1
                uni_l[a] += 1
                uni_r[b] += 1
                total_bg += 1

    if total_bg < 100:
        return {f"mi_K{k}": 0.0 for k in ks}

    # Build sparse [V x 2*ctx_V] PPMI feature matrix (right context + left context)
    rows, cols, data = [], [], []
    for (a, b), c in bg_counts.items():
        pmi = math.log2((c * total_bg) / (uni_l[a] * uni_r[b]))
        if pmi > 0:
            if b < ctx_V:
                rows.append(a)
                cols.append(b)
                data.append(pmi)
            if a < ctx_V:
                rows.append(b)
                cols.append(ctx_V + a)
                data.append(pmi)

    if not data:
        return {f"mi_K{k}": 0.0 for k in ks}

    X = csr_matrix((data, (rows, cols)), shape=(V, 2 * ctx_V), dtype=np.float64)
    n_comp = min(32, min(X.shape) - 2)
    try:
        u, s, _ = svds(X, k=n_comp)
        order = np.argsort(-s)
        s = s[order]
        u = u[:, order]
        emb = u * np.sqrt(np.maximum(s, 0.0))[None, :]
        # L2 normalize rows
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms
        sv_top5_ratio = float(np.sum(s[:5] ** 2) / max(1e-12, np.sum(s ** 2)))
    except Exception:
        return {f"mi_K{k}": 0.0 for k in ks}

    out: Dict[str, float] = {"sv_top5_ratio": round(sv_top5_ratio, 4)}

    for K in ks:
        k_eff = min(K, V - 1)
        km = MiniBatchKMeans(n_clusters=k_eff, random_state=seed, n_init=5, batch_size=512)
        labels = km.fit_predict(emb)
        # Map words -> cluster id; OOV -> k_eff
        w2c = {top_words[i]: int(labels[i]) for i in range(V)}

        # Compute MI on held-out test blocks
        def _mi_blocks(blocks: List[List[str]], shuffle: bool = False) -> float:
            c_pair = Counter()
            c_a = Counter()
            c_b = Counter()
            tot = 0
            for blk in blocks:
                seq = [w2c.get(w, k_eff) for w in blk]
                if shuffle:
                    rng.shuffle(seq)
                for i in range(len(seq) - 1):
                    ca, cb = seq[i], seq[i + 1]
                    c_pair[(ca, cb)] += 1
                    c_a[ca] += 1
                    c_b[cb] += 1
                    tot += 1
            if tot == 0:
                return 0.0
            mi = 0.0
            for (ca, cb), cnt in c_pair.items():
                p_ab = cnt / tot
                p_a = c_a[ca] / tot
                p_b = c_b[cb] / tot
                mi += p_ab * math.log2(p_ab / (p_a * p_b))
            return mi

        mi_obs = _mi_blocks(test_blocks, shuffle=False)
        # Subtract permutation baseline on the exact same test blocks (eliminates finite-sample bias!)
        mi_null = float(np.mean([_mi_blocks(test_blocks, shuffle=True) for _ in range(10)]))
        out[f"mi_K{K}"] = round(max(0.0, mi_obs - mi_null), 4)
        out[f"mi_raw_K{K}"] = round(mi_obs, 4)

    return out


def word_level_suite(words: Sequence[str], n_target: int = 25000, seed: int = 42) -> Dict[str, float]:
    """Compute splitting-invariant word-level metrics on a contiguous window of length n_target."""
    sub = list(words[:n_target])
    n = len(sub)
    wc = Counter(sub)
    H_w = mm_entropy(wc)
    ttr = len(wc) / max(1, n)
    hapax_frac = sum(1 for v in wc.values() if v == 1) / max(1, len(wc))
    od = order_damage_word_level(sub, block_size=250, n_shuffles=5, seed=seed)
    cvm = cv_cluster_bigram_mi(sub, ks=(8, 16, 32, 64), block_size=500, seed=seed)
    res = {
        "N": n,
        "V": len(wc),
        "TTR": round(ttr, 4),
        "hapax_frac": round(hapax_frac, 4),
        "H_word": round(H_w, 4),
    }
    res.update(od)
    res.update(cvm)
    return res


def syllabify_european(words: Sequence[str]) -> List[str]:
    """
    Simple orthographic CV/CVC syllabifier for Latin/Italian/German to create
    syllable-spaced positive controls for the syllable-as-word hypothesis.
    """
    vowels = set("aeiouy")
    sylls: List[str] = []
    for w in words:
        if len(w) <= 2:
            sylls.append(w)
            continue
        # Split after each vowel cluster followed by at least one consonant + vowel
        cur = []
        i = 0
        L = len(w)
        while i < L:
            cur.append(w[i])
            if w[i] in vowels:
                # consume remaining adjacent vowels
                while i + 1 < L and w[i + 1] in vowels:
                    i += 1
                    cur.append(w[i])
                # look ahead to see if there is another vowel later
                rem = w[i + 1 :]
                if any(ch in vowels for ch in rem):
                    # count consonants before next vowel
                    c_cnt = 0
                    while c_cnt < len(rem) and rem[c_cnt] not in vowels:
                        c_cnt += 1
                    if c_cnt >= 2:
                        # keep first consonant as coda
                        i += 1
                        cur.append(w[i])
                    sylls.append("".join(cur))
                    cur = []
            i += 1
        if cur:
            if sylls and not any(ch in vowels for ch in cur):
                sylls[-1] += "".join(cur)
            else:
                sylls.append("".join(cur))
    return sylls


# ---------------------------------------------------------------------------
# Test 1.2: Alphabetical-Sort / DAG Precedence Cipher Test
# ---------------------------------------------------------------------------

def dag_precedence_metrics(words: Sequence[str]) -> Dict[str, float]:
    """
    Test whether characters inside words follow a global linear ordering (as in
    letter-sorted / anagrammed transposition ciphers).
    Returns:
      - weighted_rigidity R in [0.5, 1.0]: weighted avg of max(p(a<b), p(b<a))
      - best_order_violation: min feedback-arc violation fraction under a single global glyph order
      - repeat_adj_rate: among all pairs of identical chars inside the same word,
        fraction that are immediately adjacent (1.0 for strictly sorted words!)
      - best_order: top glyphs in the inferred precedence order
    """
    pair_before = Counter()  # (a, b) -> count of a appearing before b inside same word
    repeat_total = 0
    repeat_adj = 0
    glyph_counts = Counter()

    for w in words:
        L = len(w)
        for ch in w:
            glyph_counts[ch] += 1
        # Repeat adjacency: for each occurrence i < j with w[i] == w[j], check if all between are same
        pos_map = defaultdict(list)
        for idx, ch in enumerate(w):
            pos_map[ch].append(idx)
        for ch, idxs in pos_map.items():
            if len(idxs) >= 2:
                for k in range(len(idxs) - 1):
                    repeat_total += 1
                    if idxs[k + 1] == idxs[k] + 1:
                        repeat_adj += 1
        # Distinct-glyph precedence pairs
        for i in range(L):
            ci = w[i]
            for j in range(i + 1, L):
                cj = w[j]
                if ci != cj:
                    pair_before[(ci, cj)] += 1

    # 1. Pairwise weighted rigidity R
    total_pairs = 0
    rigidity_num = 0
    seen = set()
    glyphs = [g for g, _ in glyph_counts.most_common()]
    for (a, b), cab in pair_before.items():
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        cba = pair_before.get((b, a), 0)
        tot = cab + cba
        total_pairs += tot
        rigidity_num += max(cab, cba)

    R = rigidity_num / max(1, total_pairs)

    # 2. Find near-optimal global linear order of glyphs (Borda init + 2-opt/adjacent swaps)
    score = {}
    for g in glyphs:
        wins = sum(pair_before.get((g, h), 0) for h in glyphs if h != g)
        losses = sum(pair_before.get((h, g), 0) for h in glyphs if h != g)
        score[g] = wins / max(1, wins + losses)
    order = sorted(glyphs, key=lambda g: -score[g])

    def _violations(ord_list: List[str]) -> int:
        pos = {g: i for i, g in enumerate(ord_list)}
        v = 0
        for (a, b), c in pair_before.items():
            if pos[a] > pos[b]:
                v += c
        return v

    # Local search (insertion + swap moves) to minimize feedback arc violations
    improved = True
    cur_v = _violations(order)
    passes = 0
    while improved and passes < 30:
        improved = False
        passes += 1
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                a, b = order[i], order[j]
                # Exact delta for adjacent swap only, or full check for small alphabet
                if j == i + 1:
                    delta = pair_before.get((a, b), 0) - pair_before.get((b, a), 0)
                    if delta < 0:
                        order[i], order[j] = order[j], order[i]
                        cur_v += delta
                        improved = True

    # Also do insertion refinement for non-adjacent moves on top 40 glyphs
    if len(order) <= 50:
        for _ in range(5):
            for i in range(len(order)):
                g = order.pop(i)
                best_pos = i
                best_v = _violations(order[:i] + [g] + order[i:])
                for p in range(len(order) + 1):
                    cand = order[:p] + [g] + order[p:]
                    v = _violations(cand)
                    if v < best_v:
                        best_v = v
                        best_pos = p
                order.insert(best_pos, g)
        cur_v = _violations(order)

    viol_rate = cur_v / max(1, total_pairs)
    rep_adj = repeat_adj / max(1, repeat_total)
    return {
        "weighted_rigidity_R": round(R, 4),
        "best_order_violation": round(viol_rate, 4),
        "repeat_adj_rate": round(rep_adj, 4),
        "repeat_pairs": repeat_total,
        "best_order_top15": "".join(order[:15]),
    }


def make_letter_sorted_cipher(words: Sequence[str], noise_rate: float = 0.0, seed: int = 42) -> List[str]:
    """Sort characters alphabetically inside each word, with optional adjacent-swap noise."""
    rng = random.Random(seed)
    out = []
    for w in words:
        chars = sorted(w)
        if noise_rate > 0 and len(chars) >= 2:
            for i in range(len(chars) - 1):
                if rng.random() < noise_rate:
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
        out.append("".join(chars))
    return out


# ---------------------------------------------------------------------------
# Test 1.3: Homophonic Word-for-Letter / Word-for-Bigram Cipher Test
# ---------------------------------------------------------------------------

def make_homophonic_char_cipher(
    plain_words: Sequence[str],
    target_vocab_counts: Counter,
    n_tokens: int = 25000,
    seed: int = 42,
) -> List[str]:
    """
    Planted positive control: encode plaintext characters (including spaces or
    letters-only) as Voynich words via a disjoint homophonic codebook whose
    per-word frequencies match Voynich's exact Zipf distribution as closely as possible.
    """
    rng = random.Random(seed)
    # Build letter stream of length n_tokens
    stream = "".join(plain_words)[:n_tokens]
    ch_counts = Counter(stream)
    # Keep top 26 characters
    chars = [c for c, _ in ch_counts.most_common(26)]
    ch_set = set(chars)
    stream = [c for c in "".join(plain_words) if c in ch_set][:n_tokens]
    ch_counts = Counter(stream)
    total_ch = len(stream)

    # Partition Voynich word types into disjoint buckets proportional to char probabilities
    vms_items = list(target_vocab_counts.most_common())
    total_vms = sum(v for _, v in vms_items)
    # Target cumulative mass per character
    char_targets = {c: (ch_counts[c] / total_ch) * total_vms for c in chars}
    buckets: Dict[str, List[Tuple[str, float]]] = {c: [] for c in chars}
    bucket_mass = {c: 0.0 for c in chars}

    # Greedy bin-packing: assign each Voynich word type to the char with largest deficit
    for w, cnt in vms_items:
        best_c = max(chars, key=lambda c: char_targets[c] - bucket_mass[c])
        buckets[best_c].append((w, float(cnt)))
        bucket_mass[best_c] += cnt

    # Build sampling tables
    samplers: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for c in chars:
        ws = [w for w, _ in buckets[c]]
        ps = np.array([m for _, m in buckets[c]], dtype=np.float64)
        ps /= ps.sum()
        samplers[c] = (ws, ps)

    # Encrypt!
    np_rng = np.random.default_rng(seed)
    cipher_words = []
    for c in stream:
        ws, ps = samplers[c]
        idx = int(np_rng.choice(len(ws), p=ps))
        cipher_words.append(ws[idx])
    return cipher_words


def make_homophonic_bigram_cipher(
    plain_words: Sequence[str],
    target_vocab_counts: Counter,
    n_tokens: int = 25000,
    seed: int = 42,
) -> List[str]:
    """
    Planted positive control: encode non-overlapping plaintext character bigrams
    as Voynich words via a disjoint homophonic codebook.
    """
    raw = "".join(plain_words)
    bgs = [raw[i : i + 2] for i in range(0, len(raw) - 1, 2)]
    bg_counts = Counter(bgs[: n_tokens * 2])
    top_bgs = [b for b, _ in bg_counts.most_common(150)]
    bg_set = set(top_bgs)
    stream = [b for b in bgs if b in bg_set][:n_tokens]
    bg_counts = Counter(stream)
    total_bg = len(stream)

    vms_items = list(target_vocab_counts.most_common())
    total_vms = sum(v for _, v in vms_items)
    bg_targets = {b: (bg_counts[b] / total_bg) * total_vms for b in top_bgs}
    buckets: Dict[str, List[Tuple[str, float]]] = {b: [] for b in top_bgs}
    bucket_mass = {b: 0.0 for b in top_bgs}

    for w, cnt in vms_items:
        best_b = max(top_bgs, key=lambda b: bg_targets[b] - bucket_mass[b])
        buckets[best_b].append((w, float(cnt)))
        bucket_mass[best_b] += cnt

    np_rng = np.random.default_rng(seed)
    samplers = {}
    for b in top_bgs:
        if not buckets[b]:
            buckets[b] = [(f"unk_{b}", 1.0)]
        ws = [w for w, _ in buckets[b]]
        ps = np.array([m for _, m in buckets[b]], dtype=np.float64)
        ps /= ps.sum()
        samplers[b] = (ws, ps)

    out = []
    for b in stream:
        ws, ps = samplers[b]
        out.append(ws[int(np_rng.choice(len(ws), p=ps))])
    return out


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    results = {"test_1_1_glyph": {}, "test_1_1_word": {}, "test_1_2_dag": {}, "test_1_3_homophonic": {}}

    print("Loading Voynich raw transliterations...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_para = [w for f in zl_folios for w in f.paragraph_words()]
    zl_all = [w for f in zl_folios for w in f.all_words()]
    zl_A = [w for f in zl_folios if f.language == "A" for w in f.paragraph_words()]
    zl_B = [w for f in zl_folios if f.language == "B" for w in f.paragraph_words()]
    zl_no_comma = [
        w
        for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt", split_uncertain_space=False)
        for w in f.paragraph_words()
    ]

    gc_folios = parse_ivtff(RAW_DIR / "GC2a-n.txt", alphabet="v101")
    gc_para = [w for f in gc_folios for w in f.paragraph_words()]

    it_para = [w for f in parse_ivtff(RAW_DIR / "IT2a-n.txt") for w in f.paragraph_words()]
    rf_para = [w for f in parse_ivtff(RAW_DIR / "RF1b-e.txt") for w in f.paragraph_words()]
    vt_para = [w for f in parse_ivtff(RAW_DIR / "VT0e-n.txt") for w in f.paragraph_words()]

    # --- TEST 1.1: Glyph-level across transliterations & BPE merges ---
    print(); print("=== TEST 1.1A: Glyph Entropy Rates Across Transliterations & BPE Merges ===")
    vms_streams = {
        "VMS:ZL_para": zl_para,
        "VMS:ZL_all": zl_all,
        "VMS:ZL_A": zl_A,
        "VMS:ZL_B": zl_B,
        "VMS:ZL_no_comma": zl_no_comma,
        "VMS:GC_v101": gc_para,
        "VMS:IT_Takahashi": it_para,
        "VMS:RF1b": rf_para,
        "VMS:VT0e": vt_para,
        "VMS:ZL_BPE10": bpe_merge_words(zl_para, 10),
        "VMS:ZL_BPE20": bpe_merge_words(zl_para, 20),
        "VMS:ZL_BPE40": bpe_merge_words(zl_para, 40),
    }
    for name, wlist in vms_streams.items():
        ce = char_entropy_rates(wlist)
        results["test_1_1_glyph"][name] = ce
        print(
            f"  {name:18s} | alph={ce['alphabet']:3d} | len={ce['mean_len']:.2f} | "
            f"h1={ce['h1']:.3f} | h2={ce['h2']:.3f} | h3={ce['h3']:.3f}"
        )

    # Load comparison corpora
    print(); print("Loading comparison corpora...")
    corpora = load_comparison_corpora(min_tokens=12000)
    print(f"Loaded {len(corpora)} comparison corpora.")

    # Add syllable-spaced positive controls
    for cname, key in [
        ("med:lat_med_herbal", "ctrl:syll_Latin_herbal"),
        ("genre:ita_cucina", "ctrl:syll_Italian_cucina"),
        ("med:gmh", "ctrl:syll_MHG"),
    ]:
        if cname in corpora:
            corpora[key] = ("syllable_ctrl", syllabify_european(corpora[cname][1]))

    # --- TEST 1.1B: Splitting-Invariant Word-Level Metrics (N=25,000 and N=10,000) ---
    print(); print("=== TEST 1.1B: Splitting-Invariant Word-Level Fingerprinting (N=25,000 & N=10,000) ===")
    # Evaluate Voynich variants at N=25000 (and Currier A at N=10000)
    vms_word_targets = [
        ("VMS:ZL_para_25k", zl_para, 25000),
        ("VMS:ZL_no_comma_25k", zl_no_comma, 25000),
        ("VMS:GC_v101_25k", gc_para, 25000),
        ("VMS:IT_Takahashi_25k", it_para, 25000),
        ("VMS:RF1b_25k", rf_para, 25000),
        ("VMS:ZL_A_10k", zl_A, 10000),
        ("VMS:ZL_B_20k", zl_B, 20000),
        ("VMS:ZL_para_10k", zl_para, 10000),
    ]
    for name, wlist, n_tgt in vms_word_targets:
        n_eff = min(n_tgt, len(wlist))
        st = word_level_suite(wlist, n_target=n_eff)
        st["category"] = "VMS"
        results["test_1_1_word"][name] = st
        print(
            f"  {name:22s} | N={st['N']:5d} V={st['V']:5d} Hw={st['H_word']:5.2f} | "
            f"dLoc={st['delta_local']:+.3f} dTop={st['delta_topic']:+.3f} | "
            f"I_CV(K16/32/64)={st['mi_K16']:.3f}/{st['mi_K32']:.3f}/{st['mi_K64']:.3f}"
        )

    # Evaluate comparison corpora (at N=25,000 if available, else N=10,000)
    print(); print("Benchmarking comparison corpora...")
    comp_summary = []
    for name, (cat, wlist) in sorted(corpora.items()):
        # Also record glyph entropy on first 25k words
        ce = char_entropy_rates(wlist[:25000])
        results["test_1_1_glyph"][name] = ce
        n_tgt = 25000 if len(wlist) >= 25000 else 10000
        st = word_level_suite(wlist, n_target=n_tgt)
        st["category"] = cat
        st["h2_char"] = ce["h2"]
        results["test_1_1_word"][name] = st
        comp_summary.append((name, cat, st))

    # Print summary percentiles for natural languages (N=25k only)
    nat_25k = [st for _, cat, st in comp_summary if cat in ("medieval", "genre", "bible") and st["N"] == 25000]
    syll_25k = [(n, st) for n, cat, st in comp_summary if cat == "syllable_ctrl"]
    print(); print(f"Natural language benchmarks (N=25,000, count={len(nat_25k)}):")
    for metric in ["h2_char", "V", "H_word", "delta_local", "delta_topic", "mi_K16", "mi_K32", "mi_K64"]:
        vals = sorted(st[metric] for st in nat_25k)
        p5 = np.percentile(vals, 5)
        med = np.median(vals)
        p95 = np.percentile(vals, 95)
        print(
            f"  {metric:12s} | min={vals[0]:+.4f} p5={p5:+.4f} med={med:+.4f} "
            f"p95={p95:+.4f} max={vals[-1]:+.4f}"
        )

    print(); print("Lowest 6 natural languages by mi_K32 (N=25,000):")
    for name, cat, st in sorted(
        [(n, c, s) for n, c, s in comp_summary if c in ("medieval", "genre", "bible") and s["N"] == 25000],
        key=lambda x: x[2]["mi_K32"],
    )[:6]:
        print(
            f"  {name:26s} | V={st['V']:5d} Hw={st['H_word']:5.2f} | "
            f"dLoc={st['delta_local']:+.3f} dTop={st['delta_topic']:+.3f} | "
            f"I_CV(16/32/64)={st['mi_K16']:.3f}/{st['mi_K32']:.3f}/{st['mi_K64']:.3f} | h2={st['h2_char']:.3f}"
        )

    print(); print("Lowest 6 natural languages by delta_local (N=25,000):")
    for name, cat, st in sorted(
        [(n, c, s) for n, c, s in comp_summary if c in ("medieval", "genre", "bible") and s["N"] == 25000],
        key=lambda x: x[2]["delta_local"],
    )[:6]:
        print(
            f"  {name:26s} | V={st['V']:5d} Hw={st['H_word']:5.2f} | "
            f"dLoc={st['delta_local']:+.3f} dTop={st['delta_topic']:+.3f} | "
            f"I_CV(16/32/64)={st['mi_K16']:.3f}/{st['mi_K32']:.3f}/{st['mi_K64']:.3f}"
        )

    print(); print("Syllable-spaced positive controls:")
    for name, st in syll_25k:
        print(
            f"  {name:26s} | N={st['N']:5d} V={st['V']:5d} Hw={st['H_word']:5.2f} | "
            f"dLoc={st['delta_local']:+.3f} dTop={st['delta_topic']:+.3f} | "
            f"I_CV(16/32/64)={st['mi_K16']:.3f}/{st['mi_K32']:.3f}/{st['mi_K64']:.3f} | h2={st['h2_char']:.3f}"
        )

    # --- TEST 1.2: Alphabetical-Sort / DAG Precedence Cipher Test ---
    print(); print("=== TEST 1.2: Internal Word Transposition / Alphabetical-Sort DAG Test ===")
    dag_targets = {
        "VMS:ZL_para": zl_para,
        "VMS:ZL_A": zl_A,
        "VMS:ZL_B": zl_B,
        "VMS:GC_v101": gc_para,
        "VMS:ZL_BPE20": vms_streams["VMS:ZL_BPE20"],
    }
    for cname in ["med:lat_med_herbal", "genre:ita_cucina", "med:gmh", "med:ara_cla", "med:heb_med", "bible:Vietnamese"]:
        if cname in corpora:
            w = corpora[cname][1][:25000]
            dag_targets[cname] = w
    if "med:lat_med_herbal" in corpora:
        lat_w = corpora["med:lat_med_herbal"][1][:25000]
        dag_targets["ctrl:Latin_sorted_0pct"] = make_letter_sorted_cipher(lat_w, 0.0)
        dag_targets["ctrl:Latin_sorted_5pct"] = make_letter_sorted_cipher(lat_w, 0.05)
        # Also check word-level metrics on letter-sorted Latin!
        st_sort = word_level_suite(dag_targets["ctrl:Latin_sorted_0pct"], n_target=min(25000, len(lat_w)))
        st_sort["category"] = "cipher_ctrl"
        results["test_1_1_word"]["ctrl:Latin_sorted_0pct"] = st_sort
    if "genre:ita_cucina" in corpora:
        ita_w = corpora["genre:ita_cucina"][1][:25000]
        dag_targets["ctrl:Italian_sorted_0pct"] = make_letter_sorted_cipher(ita_w, 0.0)
        dag_targets["ctrl:Italian_sorted_5pct"] = make_letter_sorted_cipher(ita_w, 0.05)

    for name, wlist in dag_targets.items():
        dm = dag_precedence_metrics(wlist)
        ce = char_entropy_rates(wlist)
        dm["h2"] = ce["h2"]
        results["test_1_2_dag"][name] = dm
        print(
            f"  {name:26s} | R={dm['weighted_rigidity_R']:.4f} | "
            f"viol={dm['best_order_violation']:.4f} | rep_adj={dm['repeat_adj_rate']:.4f} | "
            f"h2={dm['h2']:.3f}"
        )

    # --- TEST 1.3: Homophonic Word-for-Letter / Word-for-Bigram Cipher Test ---
    print(); print("=== TEST 1.3: Homophonic Word-for-Letter & Word-for-Bigram Cipher Test ===")
    zl_counts = Counter(zl_para[:25000])
    hom_targets = {"VMS:ZL_para_25k": zl_para[:25000]}
    if "med:lat_med_herbal" in corpora:
        hom_targets["ctrl:HomChar_Latin"] = make_homophonic_char_cipher(corpora["med:lat_med_herbal"][1], zl_counts, 25000, seed=42)
        hom_targets["ctrl:HomBigram_Latin"] = make_homophonic_bigram_cipher(corpora["med:lat_med_herbal"][1], zl_counts, 25000, seed=42)
    if "genre:ita_cucina" in corpora:
        hom_targets["ctrl:HomChar_Italian"] = make_homophonic_char_cipher(corpora["genre:ita_cucina"][1], zl_counts, 25000, seed=43)
        hom_targets["ctrl:HomBigram_Italian"] = make_homophonic_bigram_cipher(corpora["genre:ita_cucina"][1], zl_counts, 25000, seed=43)

    for name, wlist in hom_targets.items():
        st = word_level_suite(wlist, n_target=len(wlist))
        # Also evaluate K=26 specifically as pre-registered
        mi26 = cv_cluster_bigram_mi(wlist, ks=(26,), block_size=500, seed=42)
        st["mi_K26"] = mi26["mi_K26"]
        results["test_1_3_homophonic"][name] = st
        print(
            f"  {name:24s} | V={st['V']:5d} Hw={st['H_word']:5.2f} | "
            f"dLoc={st['delta_local']:+.3f} | "
            f"I_CV(K16/26/64)={st['mi_K16']:.3f}/{st['mi_K26']:.3f}/{st['mi_K64']:.3f} | "
            f"sv5={st['sv_top5_ratio']:.3f}"
        )

    out_path = OUT_DIR / "phase1_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(); print(f"Saved full Phase 1 results to {out_path}")


if __name__ == "__main__":
    main()

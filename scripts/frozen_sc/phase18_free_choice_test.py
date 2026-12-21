"""
Phase 18: Pre-Registered Sharp Prediction Test of the "Free Stochastic Choices" Reading
  - Test 18.1: Exact Lossless Predictive Rank-Stream Residual Compressibility (Delta_resid_LZMA)
      * Maps every held-out character bijectively to its causal predictive rank r_i (0=top1, 1=top2, ...)
      * Evaluates BOTH:
          (a) Our 955-param compact workshop crib + page process (ExactTail4GramModel, 5-fold CV)
          (b) An UNCONSTRAINED Adaptive Char 4-gram (removing any truncation handicap on NLs!)
      * Compresses real_rank_stream vs 5 matched free-choice null draws from the EXACT SAME P_i
        with LZMA (preset=6) & zlib (level=9):
          Delta_resid = mean(LZMA(null_free_ranks)) - LZMA(real_ranks)  [bits/char]
      * Compares Voynich (All, Currier A, Currier B, leaf f116r) vs 6 natural languages vs
        100%-invertible Stateful Latin Cipher control vs Synthetic Free-Choice Voynich control!
  - Test 18.2: Post-Crib Per-Word Surprisal Autocorrelation Spectrum ACF(s_t, k) for k=1..50
               + Omnibus Q(5..30) vs 300 within-folio permutations (controlling for folio mean & line pos!)
  - Test 18.3: Post-Page Long-Range Autocorrelation of Specific Free Fork Channels
               (k/t, ch/sh, e/o, l/r) at lags k = 1, 2, 3, 5, 10, 20, 40 vs 300 within-folio perms!
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase18_results.json.
"""
from __future__ import annotations

import json
import lzma
import math
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, Folio, Locus, load_comparison_corpora, parse_ivtff
from phase5b_compact_models import CompactVoynichModel, build_invertible_stateful_word_cipher
from phase6_compact_collapse import BOS, EOS
from phase8b_final_compact import FinalCompactVoynichModel, folio_regime
from phase10_bpe_and_zodiac import make_nl_pseudo_folios
from phase11b_exact_4gram_breakthrough import ExactTail4GramModel

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Unconstrained Adaptive 4-Gram Predictor (for 100%-fair NL comparison in 18.1!)
# ---------------------------------------------------------------------------

class UnconstrainedAdaptive4Gram:
    """Full unconstrained 4-gram with recursive backoff + causal page-local subword cache."""

    def __init__(self, alphabet: Sequence[str]):
        self.alphabet = list(alphabet)
        self.syms = self.alphabet + [EOS]
        self.c1, self.c2, self.c3, self.c4 = Counter(), Counter(), Counter(), Counter()
        self.x2, self.x3, self.x4 = Counter(), Counter(), Counter()
        self.p1: Dict[str, float] = {}

    def fit(self, train_folios) -> None:
        for f in train_folios:
            for w in f.paragraph_words():
                seq = [BOS, BOS, BOS] + list(w) + [EOS]
                for i in range(3, len(seq)):
                    z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                    self.c1[c] += 1
                    self.c2[(b, c)] += 1; self.x2[b] += 1
                    self.c3[(a, b, c)] += 1; self.x3[(a, b)] += 1
                    self.c4[(z, a, b, c)] += 1; self.x4[(z, a, b)] += 1
        t1 = sum(self.c1.values())
        V = len(self.syms)
        self.p1 = {c: (self.c1[c] + 0.5) / (t1 + 0.5 * V) for c in self.syms}

    def static_dist(self, z: str, a: str, b: str) -> Dict[str, float]:
        n2 = self.x2.get(b, 0)
        n3 = self.x3.get((a, b), 0)
        n4 = self.x4.get((z, a, b), 0)
        out = {}
        for c in self.syms:
            p = self.p1[c]
            if n2 > 0:
                p = (n2 / (n2 + 1.5)) * (self.c2.get((b, c), 0) / n2) + (1.5 / (n2 + 1.5)) * p
            if n3 > 0:
                p = (n3 / (n3 + 2.0)) * (self.c3.get((a, b, c), 0) / n3) + (2.0 / (n3 + 2.0)) * p
            if n4 > 0:
                p = (n4 / (n4 + 2.5)) * (self.c4.get((z, a, b, c), 0) / n4) + (2.5 / (n4 + 2.5)) * p
            out[c] = p
        if z == BOS and a == BOS and b == BOS:
            out[EOS] = 0.0
        s = sum(out.values())
        inv = 1.0 / max(1e-12, s)
        return {c: v * inv for c, v in out.items()}


# ---------------------------------------------------------------------------
# Test 18.1 & 18.2 Core Engine: Lossless Rank Stream + Residual Surprisal
# ---------------------------------------------------------------------------

def extract_post_model_residuals(
    folios: List[Folio],
    alphabet: Sequence[str],
    model_kind: str = "compact_955",
    use_regimes: bool = True,
    n_null_draws: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Strictly 5-fold out-of-fold evaluation extracting:
      1. Exact lossless predictive rank stream (real_ranks: bytearray) + 5 matched free-choice
         null rank streams drawn independently from the EXACT SAME causal P_i at every step!
      2. Per-folio list of (word_surprisal, line_pos_bin) for Test 18.2 ACF!
      3. Per-folio subset slice indices (so we can also slice Currier A, Currier B, and f116r!).
    """
    rng = random.Random(seed)
    np_rngs = [np.random.default_rng(seed + 100 + s) for s in range(n_null_draws)]
    syms = list(alphabet) + [EOS]

    sh_idx = list(range(len(folios)))
    rng.shuffle(sh_idx)
    fold_of = {idx: (pos % 5) for pos, idx in enumerate(sh_idx)}

    # Train 5 out-of-fold models
    models = []
    for fold in range(5):
        tr_f = [folios[i] for i in range(len(folios)) if fold_of[i] != fold]
        if model_kind == "compact_955":
            m = ExactTail4GramModel(alphabet, k_bi=110, k_tri=400, k_4g=260)
            m.fit(tr_f, use_regimes=use_regimes)
            if fold == 0:
                m.verify_normalization()
        else:
            m = UnconstrainedAdaptive4Gram(alphabet)
            m.fit(tr_f)
        models.append(m)

    # Walk folios in natural codex order (each scored strictly by its held-out fold model!)
    real_ranks = bytearray()
    null_ranks = [bytearray() for _ in range(n_null_draws)]
    folio_slices: Dict[str, Tuple[int, int, str]] = {}
    folio_word_surp: Dict[str, List[Tuple[float, str]]] = {}

    tot_bits = 0.0
    tot_chars = 0

    for idx_f, f in enumerate(folios):
        m = models[fold_of[idx_f]]
        reg = folio_regime(f) if use_regimes else "other"
        pg_bi, pg_bi_ctx = Counter(), Counter()
        pg_tri, pg_tri_ctx = Counter(), Counter()
        pg_g4, pg_g4_ctx = Counter(), Counter()

        st_pos = len(real_ranks)
        wsurp_list: List[Tuple[float, str]] = []

        for loc in f.loci:
            if loc.locus_type != "P" or not loc.words:
                continue
            ws = loc.words
            L = len(ws)
            for idx_w, w in enumerate(ws):
                lp = "pstart" if (loc.is_para_start and idx_w == 0) else ("lstart" if idx_w == 0 else ("lend" if idx_w == L - 1 else "mid"))
                u_pos = idx_w / max(1.0, float(L - 1))
                lp_bin = lp if lp != "mid" else f"mid_q{min(3, int(u_pos * 4))}"
                plc = ws[idx_w - 1][-1] if idx_w > 0 else None

                seq = [BOS, BOS, BOS] + list(w) + [EOS]
                w_bits = 0.0
                for i in range(3, len(seq)):
                    z, a, b, tgt = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                    if model_kind == "compact_955":
                        base_d = m.next_char_dist(z, a, b, regime=reg, lp=lp, u_pos=u_pos, prev_last_char=plc)
                    else:
                        base_d = m.static_dist(z, a, b)

                    # Causal page-local subword adaptation (identical normalization over all syms!)
                    pb = pg_bi_ctx.get(b, 0.0)
                    pt = pg_tri_ctx.get((a, b), 0.0)
                    p4 = pg_g4_ctx.get((z, a, b), 0.0)
                    if pt > 0 or pb > 0 or p4 > 0:
                        wb = 1.0
                        wpb = (pb / (pb + 25.0)) * 0.35 if pb > 0 else 0.0
                        wpt = (pt / (pt + 8.0)) * 1.10 if pt > 0 else 0.0
                        wp4 = (p4 / (p4 + 6.0)) * 0.80 if p4 > 0 else 0.0
                        den = wb + wpb + wpt + wp4
                        p_dict = {}
                        for c in syms:
                            v = wb * base_d[c]
                            if pb > 0:
                                v += wpb * (pg_bi.get((b, c), 0.0) / pb)
                            if pt > 0:
                                v += wpt * (pg_tri.get((a, b, c), 0.0) / pt)
                            if p4 > 0:
                                v += wp4 * (pg_g4.get((z, a, b, c), 0.0) / p4)
                            p_dict[c] = v / den
                    else:
                        p_dict = base_d

                    # Exact deterministic descending sort by probability (lossless bijection!)
                    ordered = sorted(p_dict.items(), key=lambda kv: (-kv[1], kv[0]))
                    rank = 0
                    p_tgt = 1e-12
                    for r_idx, (sym, pr) in enumerate(ordered):
                        if sym == tgt:
                            rank = r_idx
                            p_tgt = pr
                            break
                    # Explicit lossless verification on first 200 chars!
                    if tot_chars < 200:
                        assert ordered[rank][0] == tgt
                    real_ranks.append(rank)

                    # Draw 5 independent free-choice null ranks from the EXACT SAME sorted P_i!
                    probs = np.array([pr for _, pr in ordered], dtype=np.float64)
                    probs /= probs.sum()
                    cdf = np.cumsum(probs)
                    for s_i in range(n_null_draws):
                        u = float(np_rngs[s_i].random())
                        nr = int(np.searchsorted(cdf, u))
                        if nr >= len(probs):
                            nr = len(probs) - 1
                        null_ranks[s_i].append(nr)

                    step_b = -math.log2(max(1e-12, p_tgt))
                    w_bits += step_b
                    tot_bits += step_b
                    tot_chars += 1

                wsurp_list.append((w_bits, lp_bin))

                # Strictly CAUSAL update AFTER scoring word w!
                for i in range(3, len(seq)):
                    z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                    pg_bi[(b, c)] += 1.0; pg_bi_ctx[b] += 1.0
                    pg_tri[(a, b, c)] += 1.0; pg_tri_ctx[(a, b)] += 1.0
                    pg_g4[(z, a, b, c)] += 1.0; pg_g4_ctx[(z, a, b)] += 1.0

        folio_slices[f.folio_id] = (st_pos, len(real_ranks), f.language)
        folio_word_surp[f.folio_id] = wsurp_list

    return {
        "model_bpc": round(tot_bits / max(1, tot_chars), 4),
        "n_chars": tot_chars,
        "real_ranks": bytes(real_ranks),
        "null_ranks": [bytes(nr) for nr in null_ranks],
        "folio_slices": folio_slices,
        "folio_word_surp": folio_word_surp,
    }


def eval_rank_stream_compressibility(real_bytes: bytes, null_bytes_list: List[bytes]) -> Dict[str, float]:
    n = max(1, len(real_bytes))
    r_lz = len(lzma.compress(real_bytes, preset=6)) * 8.0 / n
    r_zl = len(zlib.compress(real_bytes, level=9)) * 8.0 / n
    n_lz = [len(lzma.compress(nb, preset=6)) * 8.0 / n for nb in null_bytes_list]
    n_zl = [len(zlib.compress(nb, level=9)) * 8.0 / n for nb in null_bytes_list]
    mu_lz, sd_lz = float(np.mean(n_lz)), float(np.std(n_lz, ddof=1))
    mu_zl = float(np.mean(n_zl))
    delta_lz = mu_lz - r_lz
    delta_zl = mu_zl - r_zl
    z_lz = delta_lz / max(1e-6, sd_lz)
    return {
        "n_chars": n,
        "real_lzma_bpc": round(r_lz, 4),
        "null_lzma_bpc": round(mu_lz, 4),
        "Delta_resid_LZMA": round(delta_lz, 4),
        "z_LZMA": round(z_lz, 2),
        "Delta_resid_zlib": round(delta_zl, 4),
    }


# ---------------------------------------------------------------------------
# Test 18.2: Post-Crib Per-Word Surprisal Autocorrelation (Lags k=1..50)
# ---------------------------------------------------------------------------

def eval_surprisal_acf(
    folio_word_surp: Dict[str, List[Tuple[float, str]]],
    fids: Sequence[str] | None = None,
    n_perm: int = 300,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Mean-center surprisal per folio AND residualize against line-position bin (`lp_bin`),
    then compute exact pooled lag-k autocorrelation across lags k=1..50 + Ljung-Box Q(5..30)
    vs 300 within-folio permutations!
    """
    use_fids = list(fids) if fids is not None else list(folio_word_surp.keys())
    # Estimate global line-pos mean surprisal
    lp_vals: Dict[str, List[float]] = defaultdict(list)
    for fid in use_fids:
        for s, lpb in folio_word_surp[fid]:
            lp_vals[lpb].append(s)
    lp_mean = {k: float(np.mean(v)) for k, v in lp_vals.items()}

    # Build residualized, folio-mean-centered vectors per folio
    vecs = []
    for fid in use_fids:
        arr = np.array([s - lp_mean[lpb] for s, lpb in folio_word_surp[fid]], dtype=np.float64)
        if len(arr) >= 40:
            arr -= arr.mean()
            vecs.append(arr)

    def _acf_lags(v_list: List[np.ndarray], lags: Sequence[int]) -> Dict[int, float]:
        denom = float(sum(np.sum(v * v) for v in v_list))
        out = {}
        for k in lags:
            num = float(sum(np.sum(v[:-k] * v[k:]) for v in v_list if len(v) > k))
            out[k] = num / max(1e-12, denom)
        return out

    lags_all = list(range(1, 51))
    obs_acf = _acf_lags(vecs, lags_all)
    n_tot = sum(len(v) for v in vecs)
    obs_Q_5_30 = n_tot * sum(obs_acf[k] ** 2 for k in range(5, 31))
    obs_mean_abs_5_30 = float(np.mean([abs(obs_acf[k]) for k in range(5, 31)]))

    rng = np.random.default_rng(seed)
    null_Q = np.zeros(n_perm, dtype=np.float64)
    null_ma = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        pvecs = [rng.permutation(v) for v in vecs]
        pacf = _acf_lags(pvecs, range(5, 31))
        null_Q[p] = n_tot * sum(pacf[k] ** 2 for k in range(5, 31))
        null_ma[p] = float(np.mean([abs(pacf[k]) for k in range(5, 31)]))

    p_Q = float((np.sum(null_Q >= obs_Q_5_30) + 1) / (n_perm + 1))
    z_Q = (obs_Q_5_30 - float(null_Q.mean())) / max(1e-9, float(null_Q.std(ddof=1)))

    return {
        "n_folios": len(vecs),
        "n_words": n_tot,
        "ACF_k1": round(obs_acf[1], 4),
        "ACF_k2": round(obs_acf[2], 4),
        "ACF_k3": round(obs_acf[3], 4),
        "ACF_k4": round(obs_acf[4], 4),
        "ACF_k5": round(obs_acf[5], 4),
        "mean_ACF_k6_10": round(float(np.mean([obs_acf[k] for k in range(6, 11)])), 4),
        "mean_ACF_k11_20": round(float(np.mean([obs_acf[k] for k in range(11, 21)])), 4),
        "mean_ACF_k21_50": round(float(np.mean([obs_acf[k] for k in range(21, 51)])), 4),
        "mean_abs_ACF_k5_30": round(obs_mean_abs_5_30, 4),
        "null_mean_abs_k5_30": round(float(null_ma.mean()), 4),
        "Q_5_30": round(obs_Q_5_30, 2),
        "z_Q_5_30": round(z_Q, 2),
        "p_Q_5_30": round(p_Q, 4),
    }


# ---------------------------------------------------------------------------
# Test 18.3: Post-Page Long-Range Autocorrelation of Specific Free Fork Channels
# ---------------------------------------------------------------------------

def eval_free_fork_channels(folios: List[Folio], n_perm: int = 300, seed: int = 42) -> Dict[str, dict]:
    """
    For each binary free fork (k vs t, ch vs sh, e vs o after bench/gallows, l vs r),
    extract binary sequence per folio, subtract exact folio mean (conditioning out the page process!),
    and compute lag-k autocorrelation at k in {1, 2, 3, 5, 10, 20, 40} vs 300 within-folio perms!
    """
    def _extract_k_t(w):
        has_k, has_t = "k" in w, "t" in w
        return 1.0 if (has_k and not has_t) else (0.0 if (has_t and not has_k) else None)

    def _extract_ch_sh(w):
        has_c, has_s = "ch" in w, "sh" in w
        return 1.0 if (has_c and not has_s) else (0.0 if (has_s and not has_c) else None)

    def _extract_e_o(w):
        m = re.search(r"(?:ch|sh|k|t)(e|o)", w)
        if not m:
            return None
        return 1.0 if m.group(1) == "e" else 0.0

    def _extract_l_r(w):
        if w.endswith("l"):
            return 1.0
        if w.endswith("r"):
            return 0.0
        return None

    extractors = {"k_vs_t": _extract_k_t, "ch_vs_sh": _extract_ch_sh, "e_vs_o": _extract_e_o, "l_vs_r_end": _extract_l_r}
    lags = [1, 2, 3, 5, 10, 20, 40]
    rng = np.random.default_rng(seed)
    out = {}

    for cname, fn in extractors.items():
        vecs = []
        for f in folios:
            vals = [fn(w) for w in f.paragraph_words()]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 20:
                arr = np.array(vals, dtype=np.float64)
                arr -= arr.mean()
                if np.sum(arr * arr) > 1e-9:
                    vecs.append(arr)

        denom = float(sum(np.sum(v * v) for v in vecs))
        obs = {k: float(sum(np.sum(v[:-k] * v[k:]) for v in vecs if len(v) > k)) / max(1e-12, denom) for k in lags}
        nulls = {k: np.zeros(n_perm, dtype=np.float64) for k in lags}
        for p in range(n_perm):
            pvecs = [rng.permutation(v) for v in vecs]
            for k in lags:
                nulls[k][p] = float(sum(np.sum(v[:-k] * v[k:]) for v in pvecs if len(v) > k)) / max(1e-12, denom)

        ch_res = {"n_folios": len(vecs), "n_decisions": int(sum(len(v) for v in vecs)), "lags": {}}
        for k in lags:
            mu, sd = float(nulls[k].mean()), float(nulls[k].std(ddof=1))
            z = (obs[k] - mu) / max(1e-9, sd)
            ch_res["lags"][f"k{k}"] = {"r": round(obs[k], 4), "z": round(z, 2)}
        out[cname] = ch_res
    return out


def make_synthetic_free_choice_folios(zl_para: List[Folio], alphabet: Sequence[str], seed: int = 42) -> List[Folio]:
    """Generate a synthetic Voynich corpus using our Phase 8B 556-param free-choice generator."""
    mod = FinalCompactVoynichModel(alphabet, k_tri=250, k_bi=80)
    mod.fit(zl_para)
    sim_pages = mod.generate_final_manuscript(zl_para, seed=seed)
    out = []
    for f, (_, _, sim_lines) in zip(zl_para, sim_pages):
        nf = Folio(folio_id=f.folio_id, meta=dict(f.meta))
        for li, ln in enumerate(sim_lines):
            nf.loci.append(
                Locus(
                    folio=f.folio_id,
                    line_id=str(li + 1),
                    pos_marker="*" if li == 0 else "+",
                    locus_type="P",
                    locus_subtype="P0",
                    is_para_start=(li == 0),
                    is_para_end=(li == len(sim_lines) - 1),
                    words=ln,
                    raw_text="",
                )
            )
        out.append(nf)
    return out


def main() -> None:
    print("Loading Voynich ZL3b and 6 natural-language comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_para = [f for f in zl_folios if f.paragraph_words()]
    vms_alph = sorted(set("".join(w for f in zl_para for w in f.paragraph_words())))
    corpora = load_comparison_corpora(min_tokens=20000)

    # Build Planted Controls:
    # 1. Planted 100%-invertible Stateful Latin Cipher (Voynich surface words carrying real Latin!)
    print("Building Planted Controls (100%-invertible Stateful Latin Cipher & Synthetic Free-Choice Voynich)...")
    vms_all_w = [w for f in zl_para for w in f.paragraph_words()]
    lat_w = corpora["med:lat_med_herbal"][1][:32000]
    cvm = CompactVoynichModel(vms_alph, n_states=12, seed=42)
    cvm.fit(zl_para)
    st_pages, dec_acc = build_invertible_stateful_word_cipher(lat_w, cvm, zl_para, seed=42)
    print(f"  Planted Stateful Latin Cipher verified 100%-invertible decode accuracy = {dec_acc:.4f}")
    st_lat_words = [w for _, _, lns in st_pages for ln in lns for w in ln]
    ctrl_stateful_lat = make_nl_pseudo_folios(st_lat_words, n_folios=190, w_per_folio=165)
    ctrl_free_choice = make_synthetic_free_choice_folios(zl_para, vms_alph, seed=42)

    results = {}

    # --- TEST 18.1 & 18.2: Run BOTH Compact 955-param Crib AND Unconstrained Adaptive 4-Gram! ---
    print()
    print("=== TEST 18.1: Exact Lossless Predictive Rank-Stream Residual Compressibility (Delta_resid_LZMA) ===")
    print("  Evaluating BOTH (a) 955-param Compact Crib+Page AND (b) Unconstrained Adaptive 4-gram (100% fair on NLs!)")
    print()

    datasets = [
        ("VMS:ZL3b_All", zl_para, vms_alph, True),
        ("ctrl:Synthetic_FreeChoice", ctrl_free_choice, vms_alph, True),
        ("ctrl:Stateful_Latin_Cipher", ctrl_stateful_lat, sorted(set("".join(st_lat_words))), False),
    ]
    for ck in ["med:lat_med_herbal", "genre:eng_simples", "bible:Italian", "med:gmh", "med:ara_cla", "med:heb_med"]:
        if ck in corpora:
            nl_f = make_nl_pseudo_folios(corpora[ck][1], n_folios=200, w_per_folio=165)
            nl_a = sorted(set("".join(w for f in nl_f for w in f.paragraph_words())))
            datasets.append((ck, nl_f, nl_a, False))

    t18_1 = {"compact_955": {}, "unconstrained_adapt4": {}}
    t18_2 = {}

    print(f"  {'Corpus':26s} | {'Crib955 bpc':>11s} {'dLZMA(Crib)':>11s} {'z':>6s} | {'Uncon4 bpc':>10s} {'dLZMA(U4)':>10s} {'z':>6s} | {'ACF k1':>6s} {'|k5..30|':>8s} {'Q(5..30) p':>10s}")
    print("  " + "-" * 116)

    for name, flist, alph, use_reg in datasets:
        r_crib = extract_post_model_residuals(flist, alph, model_kind="compact_955", use_regimes=use_reg, n_null_draws=5, seed=42)
        c_crib = eval_rank_stream_compressibility(r_crib["real_ranks"], r_crib["null_ranks"])
        c_crib["model_bpc"] = r_crib["model_bpc"]
        t18_1["compact_955"][name] = c_crib

        r_u4 = extract_post_model_residuals(flist, alph, model_kind="unconstrained_adapt4", use_regimes=False, n_null_draws=5, seed=42)
        c_u4 = eval_rank_stream_compressibility(r_u4["real_ranks"], r_u4["null_ranks"])
        c_u4["model_bpc"] = r_u4["model_bpc"]
        t18_1["unconstrained_adapt4"][name] = c_u4

        acf = eval_surprisal_acf(r_crib["folio_word_surp"], n_perm=300, seed=42)
        t18_2[name] = acf

        print(
            f"  {name:26s} | {c_crib['model_bpc']:11.4f} {c_crib['Delta_resid_LZMA']:+11.4f} {c_crib['z_LZMA']:+6.1f} | "
            f"{c_u4['model_bpc']:10.4f} {c_u4['Delta_resid_LZMA']:+10.4f} {c_u4['z_LZMA']:+6.1f} | "
            f"{acf['ACF_k1']:+6.3f} {acf['mean_abs_ACF_k5_30']:8.4f} {acf['Q_5_30']:6.1f}({acf['p_Q_5_30']:.3f})"
        )

        # For Voynich, also slice Currier A, Currier B, and leaf f116r specifically!
        if name == "VMS:ZL3b_All":
            for sub_nm, pred in [
                ("VMS:Currier_A", lambda fid, lg: lg == "A"),
                ("VMS:Currier_B", lambda fid, lg: lg == "B"),
                ("VMS:leaf_f116r", lambda fid, lg: fid == "f116r"),
            ]:
                # Concatenate byte slices for matching folios
                sub_fids = [fid for fid, (_, _, lg) in r_crib["folio_slices"].items() if pred(fid, lg)]
                rb_c = b"".join(r_crib["real_ranks"][r_crib["folio_slices"][fid][0] : r_crib["folio_slices"][fid][1]] for fid in sub_fids)
                nb_c = [b"".join(nr[r_crib["folio_slices"][fid][0] : r_crib["folio_slices"][fid][1]] for fid in sub_fids) for nr in r_crib["null_ranks"]]
                cc_s = eval_rank_stream_compressibility(rb_c, nb_c)
                rb_u = b"".join(r_u4["real_ranks"][r_u4["folio_slices"][fid][0] : r_u4["folio_slices"][fid][1]] for fid in sub_fids)
                nb_u = [b"".join(nr[r_u4["folio_slices"][fid][0] : r_u4["folio_slices"][fid][1]] for fid in sub_fids) for nr in r_u4["null_ranks"]]
                cu_s = eval_rank_stream_compressibility(rb_u, nb_u)
                t18_1["compact_955"][sub_nm] = cc_s
                t18_1["unconstrained_adapt4"][sub_nm] = cu_s
                acf_s = eval_surprisal_acf(r_crib["folio_word_surp"], fids=sub_fids, n_perm=300, seed=42)
                t18_2[sub_nm] = acf_s
                print(
                    f"    -> {sub_nm:21s} | {'(slice)':>11s} {cc_s['Delta_resid_LZMA']:+11.4f} {cc_s['z_LZMA']:+6.1f} | "
                    f"{'(slice)':>10s} {cu_s['Delta_resid_LZMA']:+10.4f} {cu_s['z_LZMA']:+6.1f} | "
                    f"{acf_s['ACF_k1']:+6.3f} {acf_s['mean_abs_ACF_k5_30']:8.4f} {acf_s['Q_5_30']:6.1f}({acf_s['p_Q_5_30']:.3f})"
                )

    results["test_18_1_rank_compressibility"] = t18_1
    results["test_18_2_surprisal_acf"] = t18_2

    # --- TEST 18.3: Post-Page Long-Range Autocorrelation of Specific Free Fork Channels ---
    print()
    print("=== TEST 18.3: Post-Page Long-Range Autocorrelation of Binary Free Fork Channels (k=1..40) ===")
    t18_3 = eval_free_fork_channels(zl_para, n_perm=300, seed=42)
    results["test_18_3_free_fork_acf"] = t18_3
    for ch, d in t18_3.items():
        lg = d["lags"]
        s = " | ".join(f"{k}:{lg[k]['r']:+.4f}(z={lg[k]['z']:+5.1f})" for k in ["k1", "k2", "k3", "k5", "k10", "k20", "k40"])
        print(f"  {ch:11s} (n={d['n_decisions']:5d}) | {s}")

    out_path = OUT_DIR / "phase18_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 18 results to {out_path}")


if __name__ == "__main__":
    main()

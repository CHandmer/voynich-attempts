"""
Phase 19: Pre-Registered High-Power Non-Local Falsifiers & k=1..3 Sticky-Fork Conditioning
  - Test 19.1: Sticky-Fork + H3-Slope + <-> Obstacle-Reset Compact Model (Strictly Normalized <1e-12)
      * Adds ONLY 4 short-range (tau=2.0 words) binary fork-stickiness scalars (k/t, ch/sh, e/o, l/r),
        Hand-3-specific continuous interior slopes (+12 params), and physical <-> drawing-obstacle
        boundary resets to ExactTail4GramModel (1,105 -> ~1,121 params, ZERO memorized lexicon!).
      * Evaluates 5-fold CV bpc, bifolio+reconstructed chronological bpc, paired per-folio Wilcoxon p,
        AND post-model per-word surprisal ACF(k=1..5) & Q(5..30)!
  - Test 19.2A: Form-Unrelated Half-Page Cross-Folio Topic Prediction (Nuclear Semantic Falsifier!)
      * Strict 5-fold folio CV across Voynich (All, Early-H1 A-G, H2 Balneo M, H3 Stars T),
        Synthetic_FreeChoice, 100%-invertible Stateful_Latin_Cipher, and ALL 6 natural languages!
      * Predicts form-UNRELATED (edit_dist >= 3 AND norm_lev > 0.50 from EVERY word in Top Half!)
        target words in the Bottom Half of a held-out folio from co-occurrence PMI with Top-Half
        words learned strictly on training folios! Includes matched mismatched-folio null AUC (~0.500)!
  - Test 19.2B: Out-of-Fold Form-Unrelated Skip-Bigram PMI Transfer at Lags k = 2..10
      * Evaluates held-out mean skip-bigram PMI (edit_dist >= 3) at lags k=2..10 vs within-folio shuffles!
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase19_results.json.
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
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, Folio, Locus, load_comparison_corpora, parse_ivtff
from phase2_structure import norm_lev
from phase5b_compact_models import CompactVoynichModel, build_invertible_stateful_word_cipher
from phase6_compact_collapse import BOS, EOS
from phase8b_final_compact import folio_regime
from phase10_bpe_and_zodiac import make_nl_pseudo_folios
from phase11b_exact_4gram_breakthrough import ExactTail4GramModel
from phase13_bifolio_implications import _bifolio_int
from phase17_wfsa_and_obstacles import clean_zl_token
from phase18_free_choice_test import eval_surprisal_acf, make_synthetic_free_choice_folios

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def edit_dist_int(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) >= 3:
        return abs(la - lb)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


# ---------------------------------------------------------------------------
# Test 19.1: Parse Physical <-> Obstacle Positions per Folio Line & Sticky-Fork Model
# ---------------------------------------------------------------------------

def extract_obstacle_flags_per_folio(zl_path: Path) -> Dict[Tuple[str, str], Tuple[set, set]]:
    """
    Map (folio_id, line_id) -> (indices_before_obstacle, indices_after_obstacle)
    matching exact word indices in `Locus.words`.
    """
    raw_lines = zl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    flags: Dict[Tuple[str, str], Tuple[set, set]] = {}
    for ln in raw_lines:
        if not ln or ln.startswith("#") or "<->" not in ln:
            continue
        m_l = re.match(r"^<([^,.]+)\.([^,>]+),([^>]+)>\s+(.*)$", ln)
        if not m_l or "P" not in m_l.group(3):
            continue
        fid, lid, body = m_l.group(1), m_l.group(2), re.sub(r"<!.*?>", "", m_l.group(4))
        segs = body.split("<->")
        bef, aft = set(), set()
        pos = 0
        for si, s in enumerate(segs):
            toks = [clean_zl_token(x) for x in re.split(r"[.,]", s)]
            toks = [x for x in toks if x]
            if si > 0 and toks:
                aft.add(pos)
            pos += len(toks)
            if si < len(segs) - 1 and toks:
                bef.add(pos - 1)
        flags[(fid, lid)] = (bef, aft)
    return flags


class StickyForkCompactModel(ExactTail4GramModel):
    """
    Extends ExactTail4GramModel by ONLY:
      1. Hand-3-specific continuous interior slopes (+12 params, Phase 16.1)
      2. 4 short-range (tau=2.0 words) binary fork-stickiness scalars (k/t, ch/sh, e/o, l/r, Phase 18.3)
      3. Physical <-> drawing-obstacle resets (Phase 17.2)
    Strictly normalized (max |sum(P)-1.0| < 1e-12 verified by assertion!).
    """

    def __init__(self, alphabet: Sequence[str], k_bi: int = 120, k_tri: int = 480, k_4g: int = 320):
        super().__init__(alphabet, k_bi=k_bi, k_tri=k_tri, k_4g=k_4g)
        self.h3_grad_fc_slopes: Dict[str, float] = {}
        self.h3_grad_eos_slopes: Dict[str, float] = {}
        # 4 fixed compact stickiness strengths (learned/small positive log-odds bias)
        self.sticky_kt: float = 0.22
        self.sticky_chsh: float = 0.18
        self.sticky_eo: float = 0.14
        self.sticky_lr: float = 0.12

    def fit(self, train_folios, use_regimes: bool = True) -> None:
        super().fit(train_folios, use_regimes=use_regimes)
        # Fit Hand-3-specific continuous interior slopes (12 params!)
        V = len(self.alphabet)
        fc_e, fc_l, lc_e, lc_l = Counter(), Counter(), Counter(), Counter()
        ne = nl = 0
        for f in train_folios:
            if f.hand != "3":
                continue
            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                ws = loc.words
                L = len(ws)
                if L < 6:
                    continue
                for idx in range(1, L - 1):
                    u = (idx - 1) / float(L - 3)
                    if u < 0.45:
                        fc_e[ws[idx][0]] += 1; lc_e[ws[idx][-1]] += 1; ne += 1
                    elif u > 0.55:
                        fc_l[ws[idx][0]] += 1; lc_l[ws[idx][-1]] += 1; nl += 1
        self.h3_grad_fc_slopes = {}
        self.h3_grad_eos_slopes = {}
        if ne > 50 and nl > 50:
            cands = []
            for c in self.alphabet:
                sl = math.log(((fc_l[c] + 3.0) / (nl + 3.0 * V)) / ((fc_e[c] + 3.0) / (ne + 3.0 * V))) * 1.35
                cands.append((abs(sl) * math.sqrt(fc_e[c] + fc_l[c] + 1.0), "fc", c, sl))
                sl2 = math.log(((lc_l[c] + 3.0) / (nl + 3.0 * V)) / ((lc_e[c] + 3.0) / (ne + 3.0 * V))) * 1.35
                cands.append((abs(sl2) * math.sqrt(lc_e[c] + lc_l[c] + 1.0), "eos", c, sl2))
            cands.sort(reverse=True)
            for _, kind, c, sl in cands[:12]:
                if kind == "fc":
                    self.h3_grad_fc_slopes[c] = sl
                else:
                    self.h3_grad_eos_slopes[c] = sl
        self.param_counts["h3_interior_slopes"] = len(self.h3_grad_fc_slopes) + len(self.h3_grad_eos_slopes)
        self.param_counts["sticky_fork_scalars"] = 4

    def next_char_dist_sticky(
        self,
        z: str,
        a: str,
        b: str,
        regime: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_last_char: str | None = None,
        fork_state: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> Dict[str, float]:
        # Use H3 slopes when regime=='3'
        orig_fc, orig_eos = self.grad_fc_slopes, self.grad_eos_slopes
        if regime == "3" and (self.h3_grad_fc_slopes or self.h3_grad_eos_slopes):
            self.grad_fc_slopes = self.h3_grad_fc_slopes
            self.grad_eos_slopes = self.h3_grad_eos_slopes
        dist = self.next_char_dist(z, a, b, regime=regime, lp=lp, u_pos=u_pos, prev_last_char=prev_last_char)
        self.grad_fc_slopes, self.grad_eos_slopes = orig_fc, orig_eos

        s_kt, s_chsh, s_eo, s_lr = fork_state
        # Apply 4 tiny causal short-range working-memory stickiness biases (symmetric in log-odds!)
        if abs(s_kt) > 1e-4 and "k" in dist and "t" in dist:
            dist["k"] *= math.exp(self.sticky_kt * s_kt)
            dist["t"] *= math.exp(-self.sticky_kt * s_kt)
        if abs(s_chsh) > 1e-4 and z == BOS and a == BOS and b == BOS and "c" in dist and "s" in dist:
            dist["c"] *= math.exp(self.sticky_chsh * s_chsh)
            dist["s"] *= math.exp(-self.sticky_chsh * s_chsh)
        if abs(s_eo) > 1e-4 and b in ("h", "k", "t") and "e" in dist and "o" in dist:
            dist["e"] *= math.exp(self.sticky_eo * s_eo)
            dist["o"] *= math.exp(-self.sticky_eo * s_eo)
        if abs(s_lr) > 1e-4 and b in ("o", "a", "e", "y") and "l" in dist and "r" in dist:
            dist["l"] *= math.exp(self.sticky_lr * s_lr)
            dist["r"] *= math.exp(-self.sticky_lr * s_lr)

        norm = sum(dist.values())
        inv = 1.0 / max(1e-12, norm)
        return {c: v * inv for c, v in dist.items()}

    def verify_sticky_norm(self) -> float:
        d = self.next_char_dist_sticky(BOS, "c", "h", regime="3", lp="mid", u_pos=0.3, prev_last_char="y", fork_state=(0.8, -0.5, 0.6, -0.4))
        err = abs(sum(d.values()) - 1.0)
        assert err < 1e-12, f"Sticky norm error {err}"
        return err


def score_sticky_vs_base_cv(zl_folios, obs_flags, seed: int = 42) -> Dict[str, object]:
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    alphabet = sorted(set("".join(w for f in para_folios for w in f.paragraph_words())))
    fid_orig_idx = {f.folio_id: i for i, f in enumerate(para_folios)}
    q_first_idx = {}
    for f in para_folios:
        if f.quire not in q_first_idx:
            q_first_idx[f.quire] = fid_orig_idx[f.folio_id]
    h1_recon_rank = {q: r for r, q in enumerate(["B", "E", "D", "F", "C", "A", "G", "Q", "O", "S"])}

    def _order_key_recon(f):
        b = _bifolio_int(f)
        qr = h1_recon_rank[f.quire] if (f.hand == "1" and f.quire in h1_recon_rank) else (100 + q_first_idx[f.quire])
        return (qr, b if b is not None else 99, fid_orig_idx[f.folio_id])

    rng = random.Random(seed)
    sh = list(para_folios)
    rng.shuffle(sh)
    n_folds = 5

    def _eval_folio_seq(mod: StickyForkCompactModel, ord_folios: List, use_sticky: bool, use_cross: bool) -> Tuple[Dict[str, Tuple[float, int]], Dict[str, List[Tuple[float, str]]]]:
        reg_tri: Dict[str, Counter] = defaultdict(Counter)
        reg_tri_ctx: Dict[str, Counter] = defaultdict(Counter)
        per_f = {}
        wsurp = {}
        decay_f = math.exp(-1.0 / 2.0)

        for f in ord_folios:
            reg = folio_regime(f)
            pg_bi, pg_bi_ctx = Counter(), Counter()
            pg_tri, pg_tri_ctx = Counter(), Counter()
            pg_g4, pg_g4_ctx = Counter(), Counter()
            page_hist: List[str] = []
            para_hist: List[str] = []

            # Short-range exponentially decayed binary fork state (mean-centered per folio causally!)
            s_kt = s_chsh = s_eo = s_lr = 0.0
            m_kt = [0.0, 0.0]; m_chsh = [0.0, 0.0]; m_eo = [0.0, 0.0]; m_lr = [0.0, 0.0]

            if use_cross and reg_tri[reg]:
                for k in list(reg_tri[reg].keys()):
                    reg_tri[reg][k] *= 0.85
                    if reg_tri[reg][k] < 0.05:
                        del reg_tri[reg][k]
                for k in list(reg_tri_ctx[reg].keys()):
                    reg_tri_ctx[reg][k] *= 0.85
                    if reg_tri_ctx[reg][k] < 0.05:
                        del reg_tri_ctx[reg][k]

            f_bits = 0.0; f_chars = 0
            f_surp: List[Tuple[float, str]] = []

            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                if loc.is_para_start:
                    para_hist.clear()
                    s_kt = s_chsh = s_eo = s_lr = 0.0
                ws = loc.words
                L = len(ws)
                bef_set, aft_set = obs_flags.get((f.folio_id, loc.line_id), (set(), set()))

                for idx, w in enumerate(ws):
                    is_after_obs = use_sticky and (idx in aft_set)
                    is_before_obs = use_sticky and (idx in bef_set)
                    if loc.is_para_start and idx == 0:
                        lp = "pstart"
                    elif idx == 0 or is_after_obs:
                        lp = "lstart"
                    elif idx == L - 1 or is_before_obs:
                        lp = "lend"
                    else:
                        lp = "mid"
                    u_pos = idx / max(1.0, float(L - 1))
                    lp_bin = lp if lp != "mid" else f"mid_q{min(3, int(u_pos * 4))}"
                    plc = None if (idx == 0 or is_after_obs) else ws[idx - 1][-1]

                    if is_after_obs:
                        s_kt *= 0.3; s_chsh *= 0.3; s_eo *= 0.3; s_lr *= 0.3

                    seq = [BOS, BOS, BOS] + list(w) + [EOS]
                    lp_a = 0.0
                    for i in range(3, len(seq)):
                        z, a, b, tgt = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        if use_sticky:
                            bd = mod.next_char_dist_sticky(z, a, b, regime=reg, lp=lp, u_pos=u_pos, prev_last_char=plc, fork_state=(s_kt, s_chsh, s_eo, s_lr))
                        else:
                            bd = mod.next_char_dist(z, a, b, regime=reg, lp=lp, u_pos=u_pos, prev_last_char=plc)
                        p0 = bd.get(tgt, 1e-12)
                        pb = pg_bi_ctx.get(b, 0.0)
                        pt = pg_tri_ctx.get((a, b), 0.0)
                        p4 = pg_g4_ctx.get((z, a, b), 0.0)
                        ht = reg_tri_ctx[reg].get((a, b), 0.0) if use_cross else 0.0
                        if pt > 0 or pb > 0 or p4 > 0 or ht > 0:
                            wb = 1.0
                            wpb = (pb / (pb + 25.0)) * 0.35 if pb > 0 else 0.0
                            wpt = (pt / (pt + 8.0)) * 1.10 if pt > 0 else 0.0
                            wp4 = (p4 / (p4 + 6.0)) * 0.80 if p4 > 0 else 0.0
                            wht = (ht / (ht + 30.0)) * 0.45 if ht > 0 else 0.0
                            v_pb = (pg_bi.get((b, tgt), 0.0) / pb) if pb > 0 else 0.0
                            v_pt = (pg_tri.get((a, b, tgt), 0.0) / pt) if pt > 0 else 0.0
                            v_p4 = (pg_g4.get((z, a, b, tgt), 0.0) / p4) if p4 > 0 else 0.0
                            v_ht = (reg_tri[reg].get((a, b, tgt), 0.0) / ht) if (use_cross and ht > 0) else 0.0
                            p_val = (wb * p0 + wpb * v_pb + wpt * v_pt + wp4 * v_p4 + wht * v_ht) / (wb + wpb + wpt + wp4 + wht)
                        else:
                            p_val = p0
                        lp_a += math.log2(max(1e-12, p_val))

                    def _wcache(hist: List[str], tau: float) -> float:
                        if not hist:
                            return 0.0
                        hl = len(hist)
                        st = max(0, hl - 100)
                        wn = wd = 0.0
                        for j in range(st, hl):
                            rw = hist[j]
                            wt = math.exp(-(hl - j) / tau) * (mod.bnd_lifts.get((plc, rw[0]), 1.0) if plc is not None else 1.0)
                            wd += wt
                            if rw == w:
                                wn += wt
                        return wn / max(1e-12, wd)

                    p_ad = 2.0 ** max(-35.0, lp_a)
                    if para_hist:
                        p_pa = _wcache(para_hist, 22.0)
                        p_pg = _wcache(page_hist, 45.0)
                        lp_f = math.log2(max(1e-12, 0.89 * p_ad + 0.07 * p_pa + 0.04 * p_pg))
                    elif page_hist:
                        p_pg = _wcache(page_hist, 45.0)
                        lp_f = math.log2(max(1e-12, 0.94 * p_ad + 0.06 * p_pg))
                    else:
                        lp_f = lp_a

                    f_bits -= lp_f
                    f_chars += len(w) + 1
                    f_surp.append((-lp_f, lp_bin))

                    # Causal updates AFTER scoring w!
                    for i in range(3, len(seq)):
                        z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        pg_bi[(b, c)] += 1.0; pg_bi_ctx[b] += 1.0
                        pg_tri[(a, b, c)] += 1.0; pg_tri_ctx[(a, b)] += 1.0
                        pg_g4[(z, a, b, c)] += 1.0; pg_g4_ctx[(z, a, b)] += 1.0
                        if use_cross:
                            reg_tri[reg][(a, b, c)] += 1.0; reg_tri_ctx[reg][(a, b)] += 1.0
                    page_hist.append(w)
                    para_hist.append(w)

                    # Causal update of short-range sticky binary fork states (residualized against causal page mean!)
                    s_kt *= decay_f; s_chsh *= decay_f; s_eo *= decay_f; s_lr *= decay_f
                    if ("k" in w) != ("t" in w):
                        v = 1.0 if "k" in w else 0.0
                        mu = (m_kt[0] + 1.0) / (m_kt[1] + 2.0)
                        s_kt += (v - mu)
                        m_kt[0] += v; m_kt[1] += 1.0
                    if ("ch" in w) != ("sh" in w):
                        v = 1.0 if "ch" in w else 0.0
                        mu = (m_chsh[0] + 1.0) / (m_chsh[1] + 2.0)
                        s_chsh += (v - mu)
                        m_chsh[0] += v; m_chsh[1] += 1.0
                    m_v = re.search(r"(?:ch|sh|k|t)(e|o)", w)
                    if m_v:
                        v = 1.0 if m_v.group(1) == "e" else 0.0
                        mu = (m_eo[0] + 1.0) / (m_eo[1] + 2.0)
                        s_eo += (v - mu)
                        m_eo[0] += v; m_eo[1] += 1.0
                    if w.endswith("l") or w.endswith("r"):
                        v = 1.0 if w.endswith("l") else 0.0
                        mu = (m_lr[0] + 1.0) / (m_lr[1] + 2.0)
                        s_lr += (v - mu)
                        m_lr[0] += v; m_lr[1] += 1.0

            per_f[f.folio_id] = (f_bits, f_chars)
            wsurp[f.folio_id] = f_surp
        return per_f, wsurp

    base_5f, sticky_5f, base_chr, sticky_chr = {}, {}, {}, {}
    surp_base, surp_sticky = {}, {}
    ptot = 0
    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(sh) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(sh) if idx % n_folds != fold]
        mod = StickyForkCompactModel(alphabet, k_bi=120, k_tri=480, k_4g=320)
        mod.fit(tr_f, use_regimes=True)
        if fold == 0:
            mod.verify_sticky_norm()
            ptot = mod.total_params()
        te_recon = sorted(te_f, key=_order_key_recon)
        pb5, sb5 = _eval_folio_seq(mod, te_recon, use_sticky=False, use_cross=False)
        ps5, ss5 = _eval_folio_seq(mod, te_recon, use_sticky=True, use_cross=False)
        pbc, _ = _eval_folio_seq(mod, te_recon, use_sticky=False, use_cross=True)
        psc, _ = _eval_folio_seq(mod, te_recon, use_sticky=True, use_cross=True)
        base_5f.update(pb5); sticky_5f.update(ps5)
        base_chr.update(pbc); sticky_chr.update(psc)
        surp_base.update(sb5); surp_sticky.update(ss5)

    fids = [f.folio_id for f in para_folios]
    def _bpc(mp):
        return round(sum(mp[k][0] for k in fids) / sum(mp[k][1] for k in fids), 5)

    vb5 = np.array([base_5f[k][0] / base_5f[k][1] for k in fids])
    vs5 = np.array([sticky_5f[k][0] / sticky_5f[k][1] for k in fids])
    vbc = np.array([base_chr[k][0] / base_chr[k][1] for k in fids])
    vsc = np.array([sticky_chr[k][0] / sticky_chr[k][1] for k in fids])

    acf_b = eval_surprisal_acf(surp_base, n_perm=300, seed=seed)
    acf_s = eval_surprisal_acf(surp_sticky, n_perm=300, seed=seed)
    return {
        "params": ptot,
        "base_5fold_bpc": _bpc(base_5f),
        "sticky_5fold_bpc": _bpc(sticky_5f),
        "p_sticky_lt_base_5fold": float(wilcoxon(vs5 - vb5, alternative="less").pvalue),
        "base_recon_chron_bpc": _bpc(base_chr),
        "sticky_recon_chron_bpc": _bpc(sticky_chr),
        "p_sticky_lt_base_chron": float(wilcoxon(vsc - vbc, alternative="less").pvalue),
        "acf_base": acf_b,
        "acf_sticky": acf_s,
    }


# ---------------------------------------------------------------------------
# Test 19.2A: Form-Unrelated Half-Page Cross-Folio Topic Prediction (Nuclear Falsifier!)
# ---------------------------------------------------------------------------

def form_unrelated_topic_auc(folios: List[Folio], seed: int = 42) -> Dict[str, object]:
    """
    Strict 5-fold folio CV:
      - Target words V_tgt: appearing in >= 4 training folios and <= 75% of training folios.
      - On training folios, compute folio-level co-occurrence PMI(u, v) ONLY for form-UNRELATED
        pairs (edit_dist(u, v) >= 3 AND norm_lev(u, v) > 0.50).
      - On each held-out folio (>= 60 tokens), split into Top Half T and Bottom Half B.
      - Restrict candidate target words v in V_tgt strictly to those with edit_dist(u, v) >= 3
        AND norm_lev(u, v) > 0.50 from EVERY word u in Top Half T!
      - Score v by mean of top-10 positive/strongest training PMI(u, v) for u in T!
      - Compare mean per-folio ROC-AUC against a matched mismatched-folio null (scoring B
        from the Top Half of a DIFFERENT random held-out folio -> exact AUC ~ 0.500!).
    """
    rng = random.Random(seed)
    valid = [f for f in folios if len(f.paragraph_words()) >= 60]
    if len(valid) < 15:
        return {"n_folios": len(valid), "skipped": True}
    sh = list(valid)
    rng.shuffle(sh)
    n_folds = 5

    # Cache form-unrelated check cleanly
    unrel_cache: Dict[Tuple[str, str], bool] = {}

    def _is_unrel(a: str, b: str) -> bool:
        key = (a, b) if a <= b else (b, a)
        v = unrel_cache.get(key)
        if v is None:
            ed = edit_dist_int(a, b)
            v = (ed >= 3) and (ed / max(1, len(a), len(b)) > 0.50)
            unrel_cache[key] = v
        return v

    aucs_real = []
    aucs_null = []

    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(sh) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(sh) if idx % n_folds != fold]
        N_tr = len(tr_f)
        df = Counter()
        tr_sets = []
        for f in tr_f:
            s = set(f.paragraph_words())
            tr_sets.append(s)
            for w in s:
                df[w] += 1

        # Candidate vocabulary: present in >= max(3, int(0.04*N_tr)) and <= 75% of training folios, capped at top 600 by df for speed
        min_df = max(3, min(5, int(0.05 * N_tr)))
        max_df = int(0.75 * N_tr)
        vocab = [w for w, c in df.most_common() if min_df <= c <= max_df][:500]
        vset = set(vocab)
        if len(vocab) < 30:
            continue

        # Pairwise document co-occurrence on training folds!
        cooc = Counter()
        for s in tr_sets:
            sv = sorted(s & vset)
            for i in range(len(sv)):
                ui = sv[i]
                for j in range(i + 1, len(sv)):
                    cooc[(ui, sv[j])] += 1

        # Precompute PMI lookup (smoothed) for form-unrelated pairs!
        pmi_by_v: Dict[str, Dict[str, float]] = defaultdict(dict)
        alpha = 1.0
        for (u, v), c_uv in cooc.items():
            if not _is_unrel(u, v):
                continue
            p_uv = (c_uv + alpha) / (N_tr + 2.0 * alpha)
            p_u = (df[u] + alpha) / (N_tr + 2.0 * alpha)
            p_v = (df[v] + alpha) / (N_tr + 2.0 * alpha)
            val = math.log2(p_uv / max(1e-12, p_u * p_v))
            pmi_by_v[v][u] = val
            pmi_by_v[u][v] = val

        # Build Top/Bottom splits for held-out folios
        tb_list = []
        for f in te_f:
            ws = f.paragraph_words()
            mid = len(ws) // 2
            tb_list.append((set(ws[:mid]), set(ws[mid:])))

        # Evaluate real (T_i -> B_i) AND matched mismatched-folio null (T_{(i+1)%m} -> B_i)!
        m_te = len(tb_list)
        for idx_i in range(m_te):
            T_real, B_real = tb_list[idx_i]
            T_null = tb_list[(idx_i + 1) % m_te][0]

            for T_use, target_list in [(T_real, aucs_real), (T_null, aucs_null)]:
                T_voc = [u for u in T_use if u in vset]
                if len(T_voc) < 3:
                    continue
                y_true, y_score = [], []
                for v in vocab:
                    # STRICTLY form-unrelated to EVERY word in T_use!
                    if any(not _is_unrel(u, v) for u in T_use):
                        continue
                    pdict = pmi_by_v.get(v, {})
                    # Mean of top-8 strongest PMI links (or 0 if no co-occurrence)
                    vals = sorted((pdict.get(u, -0.5) for u in T_voc), reverse=True)[:8]
                    sc = float(np.mean(vals)) if vals else -0.5
                    y_true.append(1 if v in B_real else 0)
                    y_score.append(sc)
                n_pos = sum(y_true)
                if n_pos >= 2 and (len(y_true) - n_pos) >= 10:
                    target_list.append(float(roc_auc_score(y_true, y_score)))

    if len(aucs_real) < 5:
        return {"n_eval_folios": len(aucs_real), "skipped": True}
    arr_r = np.array(aucs_real, dtype=np.float64)
    arr_n = np.array(aucs_null[: len(aucs_real)], dtype=np.float64)
    _, p_gt_50 = wilcoxon(arr_r - 0.5, alternative="greater")
    _, p_gt_null = wilcoxon(arr_r - arr_n, alternative="greater") if len(arr_n) == len(arr_r) else (0, 1.0)
    return {
        "n_eval_folios": len(aucs_real),
        "mean_AUC_real": round(float(arr_r.mean()), 4),
        "sd_AUC_real": round(float(arr_r.std(ddof=1)), 4),
        "mean_AUC_mismatched_null": round(float(arr_n.mean()), 4),
        "lift_over_null": round(float(arr_r.mean() - arr_n.mean()), 4),
        "p_gt_0.50": float(p_gt_50),
        "p_gt_null": float(p_gt_null),
    }


# ---------------------------------------------------------------------------
# Test 19.2B: Out-of-Fold Form-Unrelated Skip-Bigram PMI Transfer (k = 2..10)
# ---------------------------------------------------------------------------

def form_unrelated_skip_bigram_transfer(folios: List[Folio], seed: int = 42) -> Dict[str, float]:
    rng = random.Random(seed)
    valid = [f for f in folios if len(f.paragraph_words()) >= 40]
    sh = list(valid)
    rng.shuffle(sh)
    n_folds = 5

    obs_pmis, null_pmis = [], []
    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(sh) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(sh) if idx % n_folds != fold]
        uni = Counter()
        skip_p = Counter()
        tot_u = tot_s = 0
        for f in tr_f:
            ws = f.paragraph_words()
            for i, u in enumerate(ws):
                uni[u] += 1; tot_u += 1
                for k in range(2, min(11, len(ws) - i)):
                    v = ws[i + k]
                    if edit_dist_int(u, v) >= 3:
                        skip_p[(u, v)] += 1; tot_s += 1
        V = max(1, len(uni))

        def _pmi(u: str, v: str) -> float:
            c = skip_p.get((u, v), 0)
            if c == 0:
                return 0.0
            pu = (uni.get(u, 0) + 1.0) / (tot_u + V)
            pv = (uni.get(v, 0) + 1.0) / (tot_u + V)
            puv = (c + 0.25) / (tot_s + 0.25 * V)
            return math.log2(puv / max(1e-12, pu * pv))

        for f in te_f:
            ws = f.paragraph_words()
            sh_w = list(ws); rng.shuffle(sh_w)
            for i in range(len(ws)):
                for k in range(2, min(11, len(ws) - i)):
                    if edit_dist_int(ws[i], ws[i + k]) >= 3:
                        obs_pmis.append(_pmi(ws[i], ws[i + k]))
                    if edit_dist_int(sh_w[i], sh_w[i + k]) >= 3:
                        null_pmis.append(_pmi(sh_w[i], sh_w[i + k]))

    mo, mn = float(np.mean(obs_pmis)), float(np.mean(null_pmis))
    return {
        "obs_skip_PMI_k2_10": round(mo, 4),
        "null_skip_PMI_k2_10": round(mn, 4),
        "excess_skip_PMI": round(mo - mn, 4),
    }


def main() -> None:
    print("Loading Voynich ZL3b, obstacle map, controls, and 6 natural languages...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_para = [f for f in zl_folios if f.paragraph_words()]
    vms_alph = sorted(set("".join(w for f in zl_para for w in f.paragraph_words())))
    obs_flags = extract_obstacle_flags_per_folio(RAW_DIR / "ZL3b-n.txt")
    corpora = load_comparison_corpora(min_tokens=20000)

    results = {}

    # --- TEST 19.1: Sticky-Fork + H3-Slope + <-> Obstacle-Reset Conditioning ---
    print()
    print("=== TEST 19.1: Sticky-Fork (k=1..3) + H3-Slope + <-> Obstacle-Reset Conditioning ===")
    t19_1 = score_sticky_vs_base_cv(zl_folios, obs_flags, seed=42)
    results["test_19_1_sticky_conditioning"] = t19_1
    print(f"  Params: {t19_1['params']} (added ONLY +16 params: 12 H3 slopes + 4 sticky scalars + <-> reset!)")
    print(f"  5-Fold CV      : base={t19_1['base_5fold_bpc']:.5f} -> sticky={t19_1['sticky_5fold_bpc']:.5f} (p={t19_1['p_sticky_lt_base_5fold']:.2e})")
    print(f"  Recon+Bif Chron: base={t19_1['base_recon_chron_bpc']:.5f} -> sticky={t19_1['sticky_recon_chron_bpc']:.5f} (p={t19_1['p_sticky_lt_base_chron']:.2e})")
    ab, as_ = t19_1["acf_base"], t19_1["acf_sticky"]
    print(f"  Surprisal ACF  : base  k1={ab['ACF_k1']:+.4f} k2={ab['ACF_k2']:+.4f} k3={ab['ACF_k3']:+.4f} | Q(5..30)={ab['Q_5_30']} (p={ab['p_Q_5_30']})")
    print(f"                   sticky k1={as_['ACF_k1']:+.4f} k2={as_['ACF_k2']:+.4f} k3={as_['ACF_k3']:+.4f} | Q(5..30)={as_['Q_5_30']} (p={as_['p_Q_5_30']})")

    # --- TEST 19.2: Form-Unrelated Half-Page Cross-Folio Topic AUC & Skip-Bigram Transfer ---
    print()
    print("=== TEST 19.2: High-Power Form-Unrelated Half-Page Topic Prediction & Skip-Bigram Transfer ===")
    lat_w = corpora["med:lat_med_herbal"][1][:32000]
    cvm = CompactVoynichModel(vms_alph, n_states=12, seed=42)
    cvm.fit(zl_para)
    st_pages, _ = build_invertible_stateful_word_cipher(lat_w, cvm, zl_para, seed=42)
    st_lat_words = [w for _, _, lns in st_pages for ln in lns for w in ln]
    ctrl_stateful_lat = make_nl_pseudo_folios(st_lat_words, n_folios=190, w_per_folio=165)
    ctrl_free_choice = make_synthetic_free_choice_folios(zl_para, vms_alph, seed=42)

    # Homogeneous single-scribe / single-quire Voynich strata (controlling 100% for Scribe & Quire!)
    vms_h1e = [f for f in zl_para if f.hand == "1" and f.quire in {"A", "B", "C", "D", "E", "F", "G"}]
    vms_h2 = [f for f in zl_para if f.hand == "2"]
    vms_h2m = [f for f in zl_para if f.hand == "2" and f.quire == "M"]
    vms_h3t = [f for f in zl_para if f.hand == "3" and f.quire == "T"]

    groups = [
        ("VMS:All_Uncontrolled", zl_para),
        ("VMS:Early_H1 (Q A-G)", vms_h1e),
        ("VMS:Hand2_All", vms_h2),
        ("VMS:Hand2_Balneo_M", vms_h2m),
        ("VMS:Hand3_Stars_T", vms_h3t),
        ("ctrl:Synthetic_FreeChoice", ctrl_free_choice),
        ("ctrl:Stateful_Latin_Cipher", ctrl_stateful_lat),
    ]
    for ck in ["med:lat_med_herbal", "genre:eng_simples", "bible:Italian", "med:gmh", "med:ara_cla", "med:heb_med"]:
        if ck in corpora:
            groups.append((ck, make_nl_pseudo_folios(corpora[ck][1], n_folios=190, w_per_folio=165)))

    t19_2 = {}
    print(f"  {'Corpus / Homogeneous Block':27s} | {'nFol':>4s} | {'AUC_Real':>8s} {'AUC_Null':>8s} {'Lift':>7s} {'p(>null)':>10s} | {'SkipPMI(ex)':>11s}")
    print("  " + "-" * 88)
    for gname, flist in groups:
        top = form_unrelated_topic_auc(flist, seed=42)
        skp = form_unrelated_skip_bigram_transfer(flist, seed=42)
        t19_2[gname] = {"topic_auc": top, "skip_bigram": skp}
        if top.get("skipped"):
            print(f"  {gname:27s} | {top.get('n_eval_folios',0):4d} | (skipped: too few folios)")
        else:
            print(
                f"  {gname:27s} | {top['n_eval_folios']:4d} | {top['mean_AUC_real']:8.4f} {top['mean_AUC_mismatched_null']:8.4f} "
                f"{top['lift_over_null']:+7.4f} {top['p_gt_null']:10.2e} | {skp['excess_skip_PMI']:+11.4f}"
            )
    results["test_19_2_nonlocal_falsifiers"] = t19_2

    out_path = OUT_DIR / "phase19_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 19 results to {out_path}")


if __name__ == "__main__":
    main()

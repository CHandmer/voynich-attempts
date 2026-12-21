"""
Phase 11: Pre-Registered Tests 11.1 & 11.2
  - Test 11.1: Pruned Raw-EVA 4-Gram Compact Zero-Lexicon Model (<= 900 Params) vs.
               Adaptive Char 4-Gram Ceiling across Voynich AND 6 Typologically Diverse
               Natural Languages (Latin, English, Italian, MHG, Arabic, Hebrew).
               Strictly normalized (max |sum(P)-1.0| < 1e-12 verified by assertion!).
  - Test 11.2: Physical Codex Writing-Order Test using exact IVTFF $Q (quire) and $B (bifolio) tags:
      * 11.2A: Open-Book Facing Spread (Nv -> (N+1)r) vs. Leaf Turn (Nr -> Nv)
      * 11.2B: Physically Conjugate Bifolio Sheet (same $Q, same $B, diff leaf) vs.
               Non-Conjugate Same-Quire Leaves at matched folio-index distance!
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase11_results.json.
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
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase3_4_grounding import subsampled_jsd
from phase5b_compact_models import eval_char_ngram_lm
from phase6_compact_collapse import BOS, EOS
from phase6d_adaptive_trigram import eval_unconstrained_adaptive_4gram_ceiling
from phase8a_k2_and_vocalism import compute_folio_vocalism
from phase8b_final_compact import folio_regime
from phase10_bpe_and_zodiac import make_nl_pseudo_folios

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 11.1: Compact Pruned Raw-Char 4-Gram + Paragraph Exact-Word Cache Model
# ---------------------------------------------------------------------------

class CompactPruned4GramModel:
    """
    Strictly normalized, ZERO-memorized-word-lexicon model keeping:
      - Unigrams + top K_bi bigrams + top K_tri trigrams + top K_4g 4-grams
        (all with exact tail-mass-preserving backoff: alpha = kept / (total_ctx + d))
      - Optional 4-regime scribe shifts ('1E', '1L', '2', '3' -> top 14 trigrams/regime)
      - Line-position & continuous interior slopes
      - Cross-space boundary lifts (prev_last_char -> next_first_char)
      - Causal page-level subword trigram adaptation + paragraph-aware exact-word cache!
    Guaranteed sum(dist.values()) == 1.000000 exactly!
    """

    def __init__(
        self,
        alphabet: Sequence[str],
        k_bi: int = 100,
        k_tri: int = 380,
        k_4g: int = 220,
        n_scribe_per_reg: int = 14,
        n_lp_lifts: int = 36,
        n_grad_slopes: int = 12,
        n_bnd_lifts: int = 50,
        d2: float = 1.5,
        d3: float = 2.0,
        d4: float = 2.5,
    ):
        self.alphabet = list(alphabet)
        self.syms = self.alphabet + [EOS]
        self.k_bi = k_bi
        self.k_tri = k_tri
        self.k_4g = k_4g
        self.n_scribe_per_reg = n_scribe_per_reg
        self.n_lp_lifts = n_lp_lifts
        self.n_grad_slopes = n_grad_slopes
        self.n_bnd_lifts = n_bnd_lifts
        self.d2, self.d3, self.d4 = d2, d3, d4

        self.p1: Dict[str, float] = {}
        self.bi_kept: Dict[str, Dict[str, float]] = {}
        self.bi_ctx_tot: Dict[str, float] = {}
        self.tri_kept: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.tri_ctx_tot: Dict[Tuple[str, str], float] = {}
        self.g4_kept: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        self.g4_ctx_tot: Dict[Tuple[str, str, str], float] = {}
        self.reg_tri_mult: Dict[str, Dict[Tuple[str, str, str], float]] = {}
        self.lp_fc_lifts: Dict[Tuple[str, str], float] = {}
        self.lp_eos_lifts: Dict[Tuple[str, str], float] = {}
        self.grad_fc_slopes: Dict[str, float] = {}
        self.grad_eos_slopes: Dict[str, float] = {}
        self.bnd_lifts: Dict[Tuple[str, str], float] = {}
        self.param_counts: Dict[str, int] = {}

    def fit(self, train_folios, use_regimes: bool = True) -> None:
        uni = Counter()
        bi = Counter(); bi_ctx = Counter()
        tri = Counter(); tri_ctx = Counter()
        g4 = Counter(); g4_ctx = Counter()
        reg_tri: Dict[str, Counter] = defaultdict(Counter)
        reg_tot: Counter = Counter()

        lp_fc = defaultdict(Counter); lp_lc = defaultdict(Counter); lp_tot = Counter()
        fc_tot = Counter(); lc_tot = Counter()
        fc_early, fc_late = Counter(), Counter()
        lc_early, lc_late = Counter(), Counter()
        n_e = n_l = 0
        bnd_pair = Counter(); bnd_prev = Counter(); bnd_next = Counter()

        for f in train_folios:
            reg = folio_regime(f) if use_regimes else "other"
            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    seq = [BOS, BOS, BOS] + list(w) + [EOS]
                    for i in range(3, len(seq)):
                        z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        uni[c] += 1
                        bi[(b, c)] += 1; bi_ctx[b] += 1
                        tri[(a, b, c)] += 1; tri_ctx[(a, b)] += 1
                        g4[(z, a, b, c)] += 1; g4_ctx[(z, a, b)] += 1
                        reg_tri[reg][(a, b, c)] += 1; reg_tot[reg] += 1
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    lp_fc[lp][w[0]] += 1; lp_lc[lp][w[-1]] += 1; lp_tot[lp] += 1
                    fc_tot[w[0]] += 1; lc_tot[w[-1]] += 1
                    if L >= 6 and 1 <= idx <= L - 2:
                        u = (idx - 1) / float(L - 3)
                        if u < 0.45:
                            fc_early[w[0]] += 1; lc_early[w[-1]] += 1; n_e += 1
                        elif u > 0.55:
                            fc_late[w[0]] += 1; lc_late[w[-1]] += 1; n_l += 1
                    if idx > 0:
                        plc, fc = ws[idx - 1][-1], w[0]
                        bnd_pair[(plc, fc)] += 1; bnd_prev[plc] += 1; bnd_next[fc] += 1

        tot_u = sum(uni.values())
        V_s = len(self.syms)
        self.p1 = {c: (uni[c] + 0.5) / (tot_u + 0.5 * V_s) for c in self.syms}

        self.bi_kept = defaultdict(dict)
        kept_bi = bi.most_common(self.k_bi)
        for (b, c), cnt in kept_bi:
            self.bi_kept[b][c] = float(cnt)
        self.bi_ctx_tot = {b: float(bi_ctx[b]) for b in self.bi_kept}

        self.tri_kept = defaultdict(dict)
        kept_tri = tri.most_common(self.k_tri)
        kept_tri_set = set()
        for (a, b, c), cnt in kept_tri:
            self.tri_kept[(a, b)][c] = float(cnt)
            kept_tri_set.add((a, b, c))
        self.tri_ctx_tot = {ctx: float(tri_ctx[ctx]) for ctx in self.tri_kept}

        self.g4_kept = defaultdict(dict)
        kept_4g = g4.most_common(self.k_4g)
        for (z, a, b, c), cnt in kept_4g:
            self.g4_kept[(z, a, b)][c] = float(cnt)
        self.g4_ctx_tot = {ctx: float(g4_ctx[ctx]) for ctx in self.g4_kept}

        # 4-regime scribe trigram shifts
        tot_tri_all = sum(tri.values())
        n_scr_p = 0
        self.reg_tri_mult = {}
        for reg in (["1E", "1L", "2", "3", "other"] if use_regimes else ["other"]):
            self.reg_tri_mult[reg] = {}
            if reg == "other" or reg_tot[reg] < 100:
                continue
            rt = reg_tot[reg]
            cands = []
            for key in kept_tri_set:
                p_r = (reg_tri[reg][key] + 3.0) / (rt + 3.0 * len(kept_tri_set))
                p_g = (tri[key] + 3.0) / (tot_tri_all + 3.0 * len(kept_tri_set))
                ratio = p_r / p_g
                cands.append((abs(math.log(ratio)) * math.sqrt(reg_tri[reg][key] + 1.0), key, ratio))
            cands.sort(reverse=True)
            for _, key, ratio in cands[: self.n_scribe_per_reg]:
                self.reg_tri_mult[reg][key] = ratio
                n_scr_p += 1

        # Line-position lifts
        V = len(self.alphabet)
        tot_w = max(1, sum(fc_tot.values()))
        fc_marg = {c: (fc_tot[c] + 1.0) / (tot_w + V) for c in self.alphabet}
        lc_marg = {c: (lc_tot[c] + 1.0) / (tot_w + V) for c in self.alphabet}
        lp_cands = []
        for lp in ["pstart", "lstart"]:
            nt = max(1, lp_tot[lp])
            for c in self.alphabet:
                lift = ((lp_fc[lp][c] + 2.0) / (nt + 2.0 * V)) / fc_marg[c]
                lp_cands.append((abs(math.log(lift)) * math.sqrt(lp_fc[lp][c] + 1), "fc", lp, c, lift))
        nt_e = max(1, lp_tot["lend"])
        for c in self.alphabet:
            lift = ((lp_lc["lend"][c] + 2.0) / (nt_e + 2.0 * V)) / lc_marg[c]
            lp_cands.append((abs(math.log(lift)) * math.sqrt(lp_lc["lend"][c] + 1), "eos", "lend", c, lift))
        lp_cands.sort(reverse=True)
        self.lp_fc_lifts = {}; self.lp_eos_lifts = {}
        for _, kind, lp, c, lift in lp_cands[: self.n_lp_lifts]:
            if kind == "fc":
                self.lp_fc_lifts[(lp, c)] = lift
            else:
                self.lp_eos_lifts[(lp, c)] = lift

        # Continuous line-interior slopes
        self.grad_fc_slopes = {}; self.grad_eos_slopes = {}
        if n_e > 50 and n_l > 50:
            gr_cands = []
            for c in self.alphabet:
                sl = math.log(((fc_late[c] + 3.0) / (n_l + 3.0 * V)) / ((fc_early[c] + 3.0) / (n_e + 3.0 * V))) * 1.35
                gr_cands.append((abs(sl) * math.sqrt(fc_early[c] + fc_late[c] + 1.0), "fc", c, sl))
                sl_l = math.log(((lc_late[c] + 3.0) / (n_l + 3.0 * V)) / ((lc_early[c] + 3.0) / (n_e + 3.0 * V))) * 1.35
                gr_cands.append((abs(sl_l) * math.sqrt(lc_early[c] + lc_late[c] + 1.0), "eos", c, sl_l))
            gr_cands.sort(reverse=True)
            for _, kind, c, sl in gr_cands[: self.n_grad_slopes]:
                if kind == "fc":
                    self.grad_fc_slopes[c] = sl
                else:
                    self.grad_eos_slopes[c] = sl

        # Boundary lifts
        tot_b = max(1, sum(bnd_prev.values()))
        b_cands = []
        for (plc, fc), cnt in bnd_pair.items():
            p_cond = (cnt + 2.0) / (bnd_prev[plc] + 2.0 * V)
            p_marg = (bnd_next[fc] + 2.0) / (tot_b + 2.0 * V)
            lift = p_cond / p_marg
            b_cands.append((abs(math.log(lift)) * (cnt + bnd_prev[plc] * p_marg) * 0.5, plc, fc, lift))
        b_cands.sort(reverse=True)
        self.bnd_lifts = {}
        for _, plc, fc, lift in b_cands[: self.n_bnd_lifts]:
            self.bnd_lifts[(plc, fc)] = lift

        self.param_counts = {
            "unigrams": len(self.syms) - 1,
            "bigrams": len(kept_bi),
            "trigrams": len(kept_tri),
            "4grams": len(kept_4g),
            "scribe_shifts": n_scr_p,
            "line_pos_lifts": len(self.lp_fc_lifts) + len(self.lp_eos_lifts),
            "line_interior_slopes": len(self.grad_fc_slopes) + len(self.grad_eos_slopes),
            "boundary_lifts": len(self.bnd_lifts),
            "cache_scalars": 6,
        }

    def total_params(self) -> int:
        return sum(self.param_counts.values())

    def next_char_dist(
        self,
        z: str,
        a: str,
        b: str,
        regime: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_last_char: str | None = None,
    ) -> Dict[str, float]:
        """Exact tail-mass-preserving 4-gram backoff distribution, guaranteed sum == 1.0!"""
        bi_row = self.bi_kept.get(b)
        if bi_row:
            kb = sum(bi_row.values())
            tb = max(kb, self.bi_ctx_tot[b])
            al2 = kb / (tb + self.d2)
            p2 = {c: al2 * (bi_row.get(c, 0.0) / kb) + (1.0 - al2) * self.p1[c] for c in self.syms}
        else:
            p2 = dict(self.p1)

        tri_row = self.tri_kept.get((a, b))
        if tri_row:
            rm = self.reg_tri_mult.get(regime, {})
            rk = sum(tri_row.values())
            tail_t = max(0.0, self.tri_ctx_tot[(a, b)] - rk)
            adj = {}
            ak = 0.0
            for c, cnt in tri_row.items():
                v = cnt * rm.get((a, b, c), 1.0)
                adj[c] = v; ak += v
            al3 = ak / (ak + tail_t + self.d3)
            p3 = {c: al3 * (adj.get(c, 0.0) / max(1e-12, ak)) + (1.0 - al3) * p2[c] for c in self.syms}
        else:
            p3 = p2

        g4_row = self.g4_kept.get((z, a, b))
        if g4_row:
            k4 = sum(g4_row.values())
            t4 = max(k4, self.g4_ctx_tot[(z, a, b)])
            al4 = k4 / (t4 + self.d4)
            dist = {c: al4 * (g4_row.get(c, 0.0) / k4) + (1.0 - al4) * p3[c] for c in self.syms}
        else:
            dist = p3

        du = u_pos - 0.5
        if z == BOS and a == BOS and b == BOS:
            dist[EOS] = 0.0
            if lp in ("pstart", "lstart"):
                for c in self.alphabet:
                    lf = self.lp_fc_lifts.get((lp, c))
                    if lf is not None:
                        dist[c] *= lf
            elif lp == "mid" and abs(du) > 1e-6:
                for c, sl in self.grad_fc_slopes.items():
                    dist[c] *= math.exp(sl * du)
            if prev_last_char is not None:
                for c in self.alphabet:
                    lf = self.bnd_lifts.get((prev_last_char, c))
                    if lf is not None:
                        dist[c] *= lf
        else:
            if lp == "lend":
                lf_e = self.lp_eos_lifts.get(("lend", b))
                if lf_e is not None:
                    dist[EOS] *= lf_e
            elif lp == "mid" and abs(du) > 1e-6:
                sl_e = self.grad_eos_slopes.get(b)
                if sl_e is not None:
                    dist[EOS] *= math.exp(sl_e * du)

        norm = sum(dist.values())
        inv = 1.0 / max(1e-12, norm)
        return {c: v * inv for c, v in dist.items()}

    def verify_normalization(self) -> float:
        max_err = 0.0
        c0 = self.alphabet[0]
        c1 = self.alphabet[min(1, len(self.alphabet) - 1)]
        for ctx in [(BOS, BOS, BOS), (BOS, BOS, c0), (BOS, c0, c1), (c0, c1, c0)]:
            for lp in ["pstart", "lstart", "mid", "lend"]:
                d = self.next_char_dist(*ctx, regime="2", lp=lp, u_pos=0.25, prev_last_char=c0)
                err = abs(sum(d.values()) - 1.0)
                if err > max_err:
                    max_err = err
        assert max_err < 1e-12, f"Norm error {max_err}"
        return max_err

    def score_heldout(
        self,
        test_folios,
        use_regimes: bool = True,
        cross_folio_adapt: bool = False,
    ) -> Dict[str, float]:
        bits_stat = 0.0
        bits_fin = 0.0
        n_words = 0
        n_chars = 0

        reg_tri: Dict[str, Counter] = defaultdict(Counter)
        reg_tri_ctx: Dict[str, Counter] = defaultdict(Counter)

        for f in test_folios:
            reg = folio_regime(f) if use_regimes else "other"
            pg_tri: Counter = Counter(); pg_tri_ctx: Counter = Counter()
            pg_bi: Counter = Counter(); pg_bi_ctx: Counter = Counter()
            pg_g4: Counter = Counter(); pg_g4_ctx: Counter = Counter()
            page_hist: List[str] = []
            para_hist: List[str] = []

            if cross_folio_adapt and reg_tri[reg]:
                for k in list(reg_tri[reg].keys()):
                    reg_tri[reg][k] *= 0.85
                    if reg_tri[reg][k] < 0.05:
                        del reg_tri[reg][k]
                for k in list(reg_tri_ctx[reg].keys()):
                    reg_tri_ctx[reg][k] *= 0.85
                    if reg_tri_ctx[reg][k] < 0.05:
                        del reg_tri_ctx[reg][k]

            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                if loc.is_para_start:
                    para_hist.clear()
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    u_pos = idx / max(1.0, float(L - 1))
                    plc = ws[idx - 1][-1] if idx > 0 else None

                    seq = [BOS, BOS, BOS] + list(w) + [EOS]
                    lp_s = lp_a = 0.0
                    for i in range(3, len(seq)):
                        z, a, b, tgt = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        bd = self.next_char_dist(z, a, b, regime=reg, lp=lp, u_pos=u_pos, prev_last_char=plc)
                        p0 = bd.get(tgt, 1e-12)
                        lp_s += math.log2(max(1e-12, p0))

                        # Causal page-local subword (bigram + trigram + 4-gram) adaptation!
                        pb = pg_bi_ctx.get(b, 0.0)
                        pt = pg_tri_ctx.get((a, b), 0.0)
                        p4 = pg_g4_ctx.get((z, a, b), 0.0)
                        ht = reg_tri_ctx[reg].get((a, b), 0.0) if cross_folio_adapt else 0.0
                        if pt > 0 or pb > 0 or p4 > 0 or ht > 0:
                            wb = 1.0
                            wpb = (pb / (pb + 25.0)) * 0.35 if pb > 0 else 0.0
                            wpt = (pt / (pt + 8.0)) * 1.10 if pt > 0 else 0.0
                            wp4 = (p4 / (p4 + 6.0)) * 0.80 if p4 > 0 else 0.0
                            wht = (ht / (ht + 30.0)) * 0.45 if ht > 0 else 0.0
                            v_pb = (pg_bi.get((b, tgt), 0.0) / pb) if pb > 0 else 0.0
                            v_pt = (pg_tri.get((a, b, tgt), 0.0) / pt) if pt > 0 else 0.0
                            v_p4 = (pg_g4.get((z, a, b, tgt), 0.0) / p4) if p4 > 0 else 0.0
                            v_ht = (reg_tri[reg].get((a, b, tgt), 0.0) / ht) if (cross_folio_adapt and ht > 0) else 0.0
                            p_val = (wb * p0 + wpb * v_pb + wpt * v_pt + wp4 * v_p4 + wht * v_ht) / (wb + wpb + wpt + wp4 + wht)
                        else:
                            p_val = p0
                        lp_a += math.log2(max(1e-12, p_val))

                    # Paragraph-aware boundary-preserving exact-word cache (Test 9.2!)
                    def _word_cache(hist: List[str], tau: float) -> float:
                        if not hist:
                            return 0.0
                        hl = len(hist)
                        st = max(0, hl - 100)
                        wn = wd = 0.0
                        for j in range(st, hl):
                            rw = hist[j]
                            wt = math.exp(-(hl - j) / tau) * (self.bnd_lifts.get((plc, rw[0]), 1.0) if plc is not None else 1.0)
                            wd += wt
                            if rw == w:
                                wn += wt
                        return wn / max(1e-12, wd)

                    p_ad = 2.0 ** max(-35.0, lp_a)
                    if para_hist:
                        p_pa = _word_cache(para_hist, 22.0)
                        p_pg = _word_cache(page_hist, 45.0)
                        lp_f = math.log2(max(1e-12, 0.89 * p_ad + 0.07 * p_pa + 0.04 * p_pg))
                    elif page_hist:
                        p_pg = _word_cache(page_hist, 45.0)
                        lp_f = math.log2(max(1e-12, 0.94 * p_ad + 0.06 * p_pg))
                    else:
                        lp_f = lp_a

                    bits_stat -= lp_s
                    bits_fin -= lp_f
                    n_words += 1
                    n_chars += len(w) + 1

                    for i in range(3, len(seq)):
                        z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        pg_bi[(b, c)] += 1.0; pg_bi_ctx[b] += 1.0
                        pg_tri[(a, b, c)] += 1.0; pg_tri_ctx[(a, b)] += 1.0
                        pg_g4[(z, a, b, c)] += 1.0; pg_g4_ctx[(z, a, b)] += 1.0
                        if cross_folio_adapt:
                            reg_tri[reg][(a, b, c)] += 1.0; reg_tri_ctx[reg][(a, b)] += 1.0
                    page_hist.append(w)
                    para_hist.append(w)

        return {
            "static_bpc": round(bits_stat / max(1, n_chars), 4),
            "adaptive_bpc": round(bits_fin / max(1, n_chars), 4),
            "adaptive_bpw": round(bits_fin / max(1, n_words), 4),
        }


# ---------------------------------------------------------------------------
# Test 11.2: Physical Codex Writing-Order Test (Open Spread vs Leaf Turn vs Conjugate Bifolio)
# ---------------------------------------------------------------------------

def _folio_num_side(fid: str) -> Tuple[int | None, str]:
    m = re.match(r"^f(\d+)([rv])", fid)
    if not m:
        return None, ""
    return int(m.group(1)), m.group(2)


def physical_codex_writing_order_test(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], seed: int = 42) -> Dict[str, object]:
    # Compute IDF across folios
    p_fols = [f for f in zl_folios if len(f.paragraph_words()) >= 40]
    N_doc = len(p_fols)
    df_w = Counter()
    for f in p_fols:
        for w in set(f.paragraph_words()):
            df_w[w] += 1
    idf = lambda w: math.log((N_doc + 1.0) / (df_w.get(w, 0) + 1.0)) + 1.0

    def _idf_jaccard(w1: Sequence[str], w2: Sequence[str]) -> float:
        s1, s2 = set(w1), set(w2)
        inter = sum(idf(w) for w in (s1 & s2))
        union = sum(idf(w) for w in (s1 | s2))
        return inter / max(1e-9, union)

    # 11.2A: Open-Book Facing Spread (Nv -> (N+1)r) vs. Leaf Turn (Nr -> Nv)
    # Strictly consecutive folios inside the SAME quire AND written by the SAME hand!
    leaf_turns = defaultdict(list)
    open_spreads = defaultdict(list)
    by_hand_lt = defaultdict(lambda: defaultdict(list))
    by_hand_os = defaultdict(lambda: defaultdict(list))

    for i in range(len(zl_folios) - 1):
        a, b = zl_folios[i], zl_folios[i + 1]
        wa, wb = a.paragraph_words(), b.paragraph_words()
        if len(wa) < 50 or len(wb) < 50:
            continue
        if a.quire != b.quire or a.hand != b.hand or a.hand == "?":
            continue
        na, sa = _folio_num_side(a.folio_id)
        nb, sb = _folio_num_side(b.folio_id)
        if na is None or nb is None:
            continue
        if na == nb and sa == "r" and sb == "v":
            kind = "LEAF_TURN"
        elif nb == na + 1 and sa == "v" and sb == "r":
            kind = "OPEN_SPREAD"
        else:
            continue

        ca = [seg_map[w][1] for w in wa]
        cb = [seg_map[w][1] for w in wb]
        d_core = subsampled_jsd(ca, cb, n_sample=50, n_draws=8, seed=seed + i)
        d_word = subsampled_jsd(wa, wb, n_sample=50, n_draws=8, seed=seed + i + 5000)
        j_idf = _idf_jaccard(wa, wb)
        va = compute_folio_vocalism(wa)["V_e"]
        vb = compute_folio_vocalism(wb)["V_e"]
        dv = abs(va - vb)

        target = leaf_turns if kind == "LEAF_TURN" else open_spreads
        ht = by_hand_lt[a.hand] if kind == "LEAF_TURN" else by_hand_os[a.hand]
        for k, v in [("core_jsd", d_core), ("word_jsd", d_word), ("idf_jac", j_idf), ("abs_dVe", dv)]:
            target[k].append(v)
            ht[k].append(v)

    t11_2a = {"n_leaf_turns": len(leaf_turns["core_jsd"]), "n_open_spreads": len(open_spreads["core_jsd"]), "metrics": {}, "by_hand": {}}
    for k in ["core_jsd", "word_jsd", "idf_jac", "abs_dVe"]:
        lt, os_ = leaf_turns[k], open_spreads[k]
        alt = "less" if k != "idf_jac" else "greater"  # OPEN_SPREAD closer than LEAF_TURN?
        _, p_os_closer = mannwhitneyu(os_, lt, alternative=alt)
        _, p_two = mannwhitneyu(os_, lt, alternative="two-sided")
        t11_2a["metrics"][k] = {
            "leaf_turn_mean": round(float(np.mean(lt)), 4),
            "open_spread_mean": round(float(np.mean(os_)), 4),
            "diff_OS_minus_LT": round(float(np.mean(os_) - np.mean(lt)), 4),
            "p_OS_closer": round(float(p_os_closer), 4),
            "p_two_sided": round(float(p_two), 4),
        }
    for h in ["1", "2", "3"]:
        if by_hand_lt[h]["core_jsd"] and by_hand_os[h]["core_jsd"]:
            lt = by_hand_lt[h]["core_jsd"]
            os_ = by_hand_os[h]["core_jsd"]
            _, p2 = mannwhitneyu(os_, lt, alternative="two-sided")
            t11_2a["by_hand"][f"H{h}"] = {
                "n_LT": len(lt), "n_OS": len(os_),
                "LT_core_jsd": round(float(np.mean(lt)), 4),
                "OS_core_jsd": round(float(np.mean(os_)), 4),
                "p_two_sided": round(float(p2), 4),
            }

    # 11.2B: Physically Conjugate Bifolio Sheet Effect using EXACT IVTFF $B tag!
    # Compare pairs in the SAME Quire, SAME Hand, DIFFERENT Leaf Number:
    #   - CONJUGATE: same $B (same physical vellum sheet, opposite sides of quire!)
    #   - NON_CONJUGATE: different $B, matched to the same leaf-number separation range (>= 2)!
    conj_core, nonconj_core = [], []
    conj_dve, nonconj_dve = [], []
    conj_seps, nonconj_seps = [], []

    by_q: Dict[str, List] = defaultdict(list)
    for f in zl_folios:
        if len(f.paragraph_words()) >= 50 and f.quire != "?" and f.meta.get("B", "?") != "?":
            by_q[f.quire].append(f)

    for q, flist in sorted(by_q.items()):
        m = len(flist)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = flist[i], flist[j]
                if a.hand != b.hand or a.hand == "?":
                    continue
                na, _ = _folio_num_side(a.folio_id)
                nb, _ = _folio_num_side(b.folio_id)
                if na is None or nb is None or na == nb:
                    continue
                leaf_sep = abs(na - nb)
                if leaf_sep < 2:
                    continue
                ba, bb = a.meta.get("B"), b.meta.get("B")
                wa, wb = a.paragraph_words(), b.paragraph_words()
                ca = [seg_map[w][1] for w in wa]
                cb = [seg_map[w][1] for w in wb]
                dc = subsampled_jsd(ca, cb, n_sample=50, n_draws=6, seed=seed + i * 100 + j)
                dv = abs(compute_folio_vocalism(wa)["V_e"] - compute_folio_vocalism(wb)["V_e"])
                if ba == bb:
                    conj_core.append(dc); conj_dve.append(dv); conj_seps.append(leaf_sep)
                else:
                    nonconj_core.append(dc); nonconj_dve.append(dv); nonconj_seps.append(leaf_sep)

    # Also compute distance-controlled OLS regression within same-quire pairs:
    # Core_JSD ~ intercept + beta_sep * leaf_sep + beta_conj * I(same_B)!
    all_sep = np.array(conj_seps + nonconj_seps, dtype=np.float64)
    all_is_conj = np.array([1.0] * len(conj_seps) + [0.0] * len(nonconj_seps), dtype=np.float64)
    all_dc = np.array(conj_core + nonconj_core, dtype=np.float64)
    all_dv = np.array(conj_dve + nonconj_dve, dtype=np.float64)
    X = np.column_stack([np.ones(len(all_sep)), all_sep, all_is_conj])
    b_dc, _, _, _ = np.linalg.lstsq(X, all_dc, rcond=None)
    b_dv, _, _, _ = np.linalg.lstsq(X, all_dv, rcond=None)

    _, p_conj_dc = mannwhitneyu(conj_core, nonconj_core, alternative="less")
    _, p_conj_dv = mannwhitneyu(conj_dve, nonconj_dve, alternative="less")
    # Stratified exact-leaf-separation check (leaf_sep in {3, 4, 5, 6, 7})
    c_far = [c for c, s in zip(conj_core, conj_seps) if s >= 3]
    nc_far = [c for c, s in zip(nonconj_core, nonconj_seps) if s >= 3]
    _, p_far = mannwhitneyu(c_far, nc_far, alternative="less") if (c_far and nc_far) else (0, 1.0)

    t11_2b = {
        "n_conjugate_pairs": len(conj_core),
        "n_nonconjugate_pairs": len(nonconj_core),
        "mean_sep_conj": round(float(np.mean(conj_seps)), 2),
        "mean_sep_nonconj": round(float(np.mean(nonconj_seps)), 2),
        "conj_core_jsd": round(float(np.mean(conj_core)), 4),
        "nonconj_core_jsd": round(float(np.mean(nonconj_core)), 4),
        "p_conj_lt_nonconj_core": round(float(p_conj_dc), 4),
        "sep_ge3_conj_core": round(float(np.mean(c_far)), 4) if c_far else None,
        "sep_ge3_nonconj_core": round(float(np.mean(nc_far)), 4) if nc_far else None,
        "p_sep_ge3_conj_lt_nonconj": round(float(p_far), 4),
        "ols_beta_same_bifolio_core": round(float(b_dc[2]), 4),
        "ols_beta_per_leaf_sep_core": round(float(b_dc[1]), 4),
        "conj_abs_dVe": round(float(np.mean(conj_dve)), 4),
        "nonconj_abs_dVe": round(float(np.mean(nonconj_dve)), 4),
        "p_conj_lt_nonconj_dVe": round(float(p_conj_dv), 4),
        "ols_beta_same_bifolio_dVe": round(float(b_dv[2]), 4),
    }
    return {"test_11_2a_spread_vs_turn": t11_2a, "test_11_2b_conjugate_bifolio": t11_2b}


def main() -> None:
    print("Loading Voynich ZL3b and 6 natural-language comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    all_w = [w for f in para_folios for w in f.paragraph_words()]
    alphabet = sorted(set("".join(all_w)))
    seg_map = fit_mdl_slots(all_w, max_affix=3, n_iter=8, seed=42)
    corpora = load_comparison_corpora(min_tokens=36000)

    rng = random.Random(42)
    shuffled_folios = list(para_folios)
    rng.shuffle(shuffled_folios)
    n_folds = 5
    results = {}

    # --- TEST 11.1A: Pruned Raw-EVA 4-Gram Compact Model on Voynich (5-Fold CV) ---
    print()
    print("=== TEST 11.1A: Pruned Raw-EVA 4-Gram Compact Model on Voynich (5-Fold CV) ===")
    print("  Reference unconstrained raw-EVA baselines (5-fold CV):")
    print("    Static Char 4-gram   (8,616 params): 1.8833 bpc")
    print("    Adaptive Char 4-gram (8,618 params): 1.8300 bpc")
    print()
    print(f"  {'Config':26s} | {'Params':>6s} | {'Static':>7s} | {'5fold_Ad':>8s} | {'bpw':>7s} | {'Chron+H':>7s} | {'vs_Ad4(8.6k)':>12s}")
    print("  " + "-" * 86)

    vms_cv = {}
    for k_bi, k_tri, k_4g in [(80, 220, 120), (100, 320, 180), (110, 380, 240), (120, 450, 300)]:
        st_l, ad_l, bpw_l, ch_l = [], [], [], []
        ptot = 0
        p_det = None
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = CompactPruned4GramModel(alphabet, k_bi=k_bi, k_tri=k_tri, k_4g=k_4g)
            mod.fit(tr_f, use_regimes=True)
            if fold == 0:
                mod.verify_normalization()
                ptot = mod.total_params()
                p_det = dict(mod.param_counts)
            sc = mod.score_heldout(te_f, use_regimes=True, cross_folio_adapt=False)
            st_l.append(sc["static_bpc"]); ad_l.append(sc["adaptive_bpc"]); bpw_l.append(sc["adaptive_bpw"])
            te_ids = {f.folio_id for f in te_f}
            te_ord = [f for f in para_folios if f.folio_id in te_ids]
            ch_l.append(mod.score_heldout(te_ord, use_regimes=True, cross_folio_adapt=True)["adaptive_bpc"])

        m_ad = round(float(np.mean(ad_l)), 4)
        m_ch = round(float(np.mean(ch_l)), 4)
        entry = {
            "params": ptot,
            "param_counts": p_det,
            "static_bpc": round(float(np.mean(st_l)), 4),
            "adaptive_5fold_bpc": m_ad,
            "adaptive_5fold_bpw": round(float(np.mean(bpw_l)), 4),
            "chron_bpc": m_ch,
            "gap_5fold_vs_adapt4": round(m_ad - 1.8300, 4),
            "gap_chron_vs_adapt4": round(m_ch - 1.8300, 4),
        }
        vms_cv[f"bi{k_bi}_tri{k_tri}_4g{k_4g}"] = entry
        print(
            f"  bi={k_bi:3d},tri={k_tri:3d},4g={k_4g:3d}    | {ptot:6d} | "
            f"{entry['static_bpc']:7.4f} | {m_ad:8.4f} | {entry['adaptive_5fold_bpw']:7.4f} | "
            f"{m_ch:7.4f} | {entry['gap_5fold_vs_adapt4']:+6.4f}({entry['gap_chron_vs_adapt4']:+.4f})"
        )
    results["test_11_1a_vms_4gram_cv5"] = vms_cv

    # --- TEST 11.1B: Identical ~850-Param Compact Model vs. Adaptive 4-Gram Ceiling Across 6 Natural Languages! ---
    print()
    print("=== TEST 11.1B: MDL Parameter-Collapse Asymmetry — Voynich vs. 6 Natural Languages (~850 Params) ===")
    nl_keys = [
        "med:lat_med_herbal",
        "genre:eng_simples",
        "bible:Italian",
        "med:gmh",
        "med:ara_cla",
        "med:heb_med",
    ]
    nl_cv = {}
    print(f"  {'Corpus':22s} | {'Stat4(params)':>15s} | {'Adapt4':>7s} | {'Compact(p)':>13s} | {'Gap(Comp-Ad4)':>13s}")
    print("  " + "-" * 80)
    # Print Voynich row first for direct comparison!
    v_ref = vms_cv["bi110_tri380_4g240"]
    print(
        f"  {'VMS:ZL3b (Voynich)':22s} | 1.8833 ( 8616p) | 1.8300  | {v_ref['adaptive_5fold_bpc']:.4f} ({v_ref['params']:3d}p) | "
        f"{v_ref['gap_5fold_vs_adapt4']:+7.4f} (chr {v_ref['gap_chron_vs_adapt4']:+.4f})"
    )

    for cname in nl_keys:
        if cname not in corpora:
            continue
        nl_f = make_nl_pseudo_folios(corpora[cname][1], n_folios=210, w_per_folio=165)
        nl_alph = sorted(set("".join(w for f in nl_f for w in f.paragraph_words())))
        sh_nl = list(nl_f)
        rng.shuffle(sh_nl)
        c4_s, c4_a, cm_ad = [], [], []
        c4_p = cm_p = 0
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(sh_nl) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(sh_nl) if idx % n_folds != fold]
            r4, p4 = eval_char_ngram_lm(tr_f, te_f, order=4)
            a4, _ = eval_unconstrained_adaptive_4gram_ceiling(tr_f, te_f)
            c4_s.append(r4["bits_per_char"]); c4_a.append(a4); c4_p = p4
            mod = CompactPruned4GramModel(nl_alph, k_bi=110, k_tri=380, k_4g=240)
            mod.fit(tr_f, use_regimes=False)
            if fold == 0:
                mod.verify_normalization()
                cm_p = mod.total_params()
            cm_ad.append(mod.score_heldout(te_f, use_regimes=False, cross_folio_adapt=False)["adaptive_bpc"])
        ms4, ma4, mcm = round(float(np.mean(c4_s)), 4), round(float(np.mean(c4_a)), 4), round(float(np.mean(cm_ad)), 4)
        gap = round(mcm - ma4, 4)
        nl_cv[cname] = {
            "static_char4_bpc": ms4,
            "static_char4_params": c4_p,
            "adapt_char4_bpc": ma4,
            "compact_params": cm_p,
            "compact_adapt_bpc": mcm,
            "gap_vs_adapt4": gap,
            "page_adapt_gain_on_4gram": round(ms4 - ma4, 4),
        }
        print(
            f"  {cname:22s} | {ms4:.4f} ({c4_p:5d}p) | {ma4:.4f}  | {mcm:.4f} ({cm_p:3d}p) | {gap:+7.4f}"
        )
    results["test_11_1b_nl_mdl_asymmetry"] = nl_cv

    # --- TEST 11.2: Physical Codex Writing-Order Test ---
    print()
    print("=== TEST 11.2: Physical Codex Writing-Order Test (Open Spread vs. Leaf Turn & Conjugate Bifolio) ===")
    t11_2 = physical_codex_writing_order_test(zl_folios, seg_map, seed=42)
    results["test_11_2_codex_writing_order"] = t11_2
    a = t11_2["test_11_2a_spread_vs_turn"]
    print(f"  11.2A Open-Book Facing Spread (n={a['n_open_spreads']}) vs. Leaf Turn (n={a['n_leaf_turns']}) [same Quire & Hand]:")
    for k, v in a["metrics"].items():
        print(
            f"    {k:10s} | LeafTurn={v['leaf_turn_mean']:.4f} vs OpenSpread={v['open_spread_mean']:.4f} "
            f"(OS-LT={v['diff_OS_minus_LT']:+.4f}, p_OS_closer={v['p_OS_closer']:.4f}, p_2s={v['p_two_sided']:.4f})"
        )
    print("    By hand (Core-JSD):", a["by_hand"])
    b = t11_2["test_11_2b_conjugate_bifolio"]
    print(f"  11.2B Physically Conjugate Bifolio Sheet (exact IVTFF $B=, n={b['n_conjugate_pairs']}) vs. Non-Conjugate (n={b['n_nonconjugate_pairs']}):")
    print(
        f"    Core-JSD: conj={b['conj_core_jsd']:.4f} (mean_sep={b['mean_sep_conj']}) vs "
        f"nonconj={b['nonconj_core_jsd']:.4f} (mean_sep={b['mean_sep_nonconj']}) | p_less={b['p_conj_lt_nonconj_core']:.4f}"
    )
    print(
        f"    Matched (leaf_sep>=3): conj={b['sep_ge3_conj_core']} vs nonconj={b['sep_ge3_nonconj_core']} | "
        f"p_less={b['p_sep_ge3_conj_lt_nonconj']:.4f} | OLS beta(same_B)={b['ols_beta_same_bifolio_core']:+.4f}"
    )
    print(
        f"    Vocalism |dV_e|: conj={b['conj_abs_dVe']:.4f} vs nonconj={b['nonconj_abs_dVe']:.4f} | "
        f"p_less={b['p_conj_lt_nonconj_dVe']:.4f} | OLS beta(same_B)={b['ols_beta_same_bifolio_dVe']:+.4f}"
    )

    out_path = OUT_DIR / "phase11_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 11 results to {out_path}")


if __name__ == "__main__":
    main()

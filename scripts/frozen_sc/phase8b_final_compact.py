"""
Phase 8B (Test 8.3):
  1. Direct verification of Test 8.2's codicological finding: within Late Hand 1
     (Quires O, Q, S), test Herbal ($I=H) vs Pharma ($I=P) Core-JSD (confirming zero
     section difference once the H1_Early vs H1_Late quire epoch is controlled!).
  2. Fold the two exact compact mechanisms discovered in Phase 8A into our zero-lexicon
     model (`FinalCompactVoynichModel`, ~545 params at Ktri=250, ~935 params at Ktri=600):
       - Split Hand 1 into its two empirically discovered quire epochs (`1E`: Quires A-G,
         `1L`: Quires O-S -> +16 trigram shift params),
       - Add lag-1 bench (`ch/sh`) dissimilation + 2-char `(prev_first_ch, prev_last_ch) -> next_first_ch`
         shape-coupling lifts (+20 params) that Test 8.1 proved explain 101% of Currier B's k2-k1
         oscillation and 100% of micro-gap-cleaned I_CV(K=32)!
  3. Verify exact probability normalization (`max |sum(P)-1.0| < 1e-12`), evaluate strict
     5-fold held-out folio cross-entropy (vs 8,616-param Char 4-gram and 8,618-param
     adaptive 4-gram ceiling), and run full 24-metric de novo generation fidelity (3 seeds)
     + Currier-B k1..k6 zigzag check!
CPU-only, saves to data/collab/gemini/phase8b_results.json.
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
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase3_4_grounding import subsampled_jsd
from phase6_compact_collapse import BOS, EOS, battery_20
from phase7b_unified_generator import UnifiedCompactVoynichModel
from phase8a_k2_and_vocalism import eval_lag1_8_and_icv

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def folio_regime(f) -> str:
    """
    Compact 5-regime scribal key:
      '1E' = Early Hand 1 (Quires A-G)
      '1L' = Late Hand 1 (Quires O, Q, S — the high-V_eo epoch discovered in Test 8.2!)
      '2'  = Hand 2
      '3'  = Hand 3
      'other' = Hands 4, 5, unknown
    """
    if f.hand == "1":
        return "1L" if f.quire in {"O", "P", "Q", "R", "S"} else "1E"
    if f.hand in {"2", "3"}:
        return f.hand
    return "other"


class FinalCompactVoynichModel(UnifiedCompactVoynichModel):
    """
    Adds ONLY the two compact mechanisms discovered in Phase 8A:
      1. 4-regime scribe adaptation ('1E', '1L', '2', '3' -> 64 trigram shift params)
      2. Compact 20-param shape-transition lifts `(prev_first_ch_grp, prev_last_ch) -> next_first_ch`
         + 1 scalar bench (`ch/sh`) lag-1 dissimilation factor!
    Still ZERO memorized word lexicon, ZERO per-folio stored params, exact sum(P)==1.0!
    """

    def __init__(
        self,
        alphabet: Sequence[str],
        k_tri: int = 250,
        k_bi: int = 80,
        n_scribe_per_hand: int = 16,
        n_lp_lifts: int = 44,
        n_grad_slopes: int = 12,
        n_bnd_lifts: int = 50,
        n_shape2_lifts: int = 20,
    ):
        super().__init__(
            alphabet=alphabet,
            k_tri=k_tri,
            k_bi=k_bi,
            n_scribe_per_hand=n_scribe_per_hand,
            n_lp_lifts=n_lp_lifts,
            n_grad_slopes=n_grad_slopes,
            n_bnd_lifts=n_bnd_lifts,
        )
        self.n_shape2_lifts = n_shape2_lifts
        self.shape2_lifts: Dict[Tuple[str, str, str], float] = {}  # (prev_fc_grp, prev_lc, next_fc) -> lift
        self.bench_dissim_lift: float = 0.85

    @staticmethod
    def _fc_grp(ch: str) -> str:
        if ch in ("q", "c", "s", "o", "d"):
            return ch
        return "X"

    def fit(self, train_folios) -> None:
        # Temporarily map hand to regime via a lightweight proxy so parent learns 1E/1L/2/3 cleanly
        uni = Counter()
        bi = Counter(); bi_ctx = Counter()
        tri = Counter(); tri_ctx = Counter()
        reg_tri: Dict[str, Counter] = defaultdict(Counter)
        reg_tot: Counter = Counter()

        lp_fc = defaultdict(Counter); lp_lc = defaultdict(Counter); lp_tot = Counter()
        fc_tot = Counter(); lc_tot = Counter()
        bnd_pair = Counter(); bnd_prev = Counter(); bnd_next = Counter()
        sh2_pair = Counter(); sh2_prev = Counter()
        fc_early, fc_late = Counter(), Counter()
        lc_early, lc_late = Counter(), Counter()
        n_e = n_l = 0

        for f in train_folios:
            reg = folio_regime(f)
            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    seq = [BOS, BOS] + list(w) + [EOS]
                    for i in range(2, len(seq)):
                        a, b, c = seq[i - 2], seq[i - 1], seq[i]
                        uni[c] += 1
                        bi[(b, c)] += 1; bi_ctx[b] += 1
                        tri[(a, b, c)] += 1; tri_ctx[(a, b)] += 1
                        reg_tri[reg][(a, b, c)] += 1
                        reg_tot[reg] += 1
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
                        pw = ws[idx - 1]
                        plc, fc = pw[-1], w[0]
                        bnd_pair[(plc, fc)] += 1; bnd_prev[plc] += 1; bnd_next[fc] += 1
                        fg = self._fc_grp(pw[0])
                        sh2_pair[(fg, plc, fc)] += 1; sh2_prev[(fg, plc)] += 1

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

        # 4-regime scribe trigram shifts ('1E', '1L', '2', '3')
        tot_tri_all = sum(tri.values())
        n_scr_p = 0
        self.hand_tri_mult = {}
        for reg in ["1E", "1L", "2", "3", "other"]:
            self.hand_tri_mult[reg] = {}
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
            for _, key, ratio in cands[: self.n_scribe_per_hand]:
                self.hand_tri_mult[reg][key] = ratio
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
        self.lp_fc_lifts = {}
        self.lp_eos_lifts = {}
        for _, kind, lp, c, lift in lp_cands[: self.n_lp_lifts]:
            if kind == "fc":
                self.lp_fc_lifts[(lp, c)] = lift
            else:
                self.lp_eos_lifts[(lp, c)] = lift

        # Continuous line-interior slopes
        gr_cands = []
        for c in self.alphabet:
            sl = math.log(((fc_late[c] + 3.0) / (n_l + 3.0 * V)) / ((fc_early[c] + 3.0) / (n_e + 3.0 * V))) * 1.35
            gr_cands.append((abs(sl) * math.sqrt(fc_early[c] + fc_late[c] + 1.0), "fc", c, sl))
            sl_l = math.log(((lc_late[c] + 3.0) / (n_l + 3.0 * V)) / ((lc_early[c] + 3.0) / (n_e + 3.0 * V))) * 1.35
            gr_cands.append((abs(sl_l) * math.sqrt(lc_early[c] + lc_late[c] + 1.0), "eos", c, sl_l))
        gr_cands.sort(reverse=True)
        self.grad_fc_slopes = {}
        self.grad_eos_slopes = {}
        for _, kind, c, sl in gr_cands[: self.n_grad_slopes]:
            if kind == "fc":
                self.grad_fc_slopes[c] = sl
            else:
                self.grad_eos_slopes[c] = sl

        # 1st-order boundary lifts (prev_lc -> next_fc)
        tot_b = max(1, sum(bnd_prev.values()))
        b_cands = []
        p_fc_given_lc: Dict[Tuple[str, str], float] = {}
        for (plc, fc), cnt in bnd_pair.items():
            p_cond = (cnt + 2.0) / (bnd_prev[plc] + 2.0 * V)
            p_marg = (bnd_next[fc] + 2.0) / (tot_b + 2.0 * V)
            p_fc_given_lc[(plc, fc)] = p_cond
            lift = p_cond / p_marg
            b_cands.append((abs(math.log(lift)) * (cnt + bnd_prev[plc] * p_marg) * 0.5, plc, fc, lift))
        b_cands.sort(reverse=True)
        self.bnd_lifts = {}
        for _, plc, fc, lift in b_cands[: self.n_bnd_lifts]:
            self.bnd_lifts[(plc, fc)] = lift

        # 2nd-order shape residual lifts: P(next_fc | prev_fc_grp, prev_lc) / P(next_fc | prev_lc)!
        sh2_cands = []
        for (fg, plc, fc), cnt in sh2_pair.items():
            if sh2_prev[(fg, plc)] < 40:
                continue
            p_sh2 = (cnt + 3.0) / (sh2_prev[(fg, plc)] + 3.0 * V)
            p_base = p_fc_given_lc.get((plc, fc), fc_marg[fc])
            lift = p_sh2 / max(1e-6, p_base)
            sc = abs(math.log(lift)) * math.sqrt(cnt + 1.0)
            sh2_cands.append((sc, fg, plc, fc, lift))
        sh2_cands.sort(reverse=True)
        self.shape2_lifts = {}
        for _, fg, plc, fc, lift in sh2_cands[: self.n_shape2_lifts]:
            self.shape2_lifts[(fg, plc, fc)] = lift

        self.param_counts = {
            "unigrams": len(self.syms) - 1,
            "bigrams": len(kept_bi),
            "trigrams": len(kept_tri),
            "scribe_4regime_shifts": n_scr_p,
            "line_pos_lifts": len(self.lp_fc_lifts) + len(self.lp_eos_lifts),
            "line_interior_slopes": len(self.grad_fc_slopes) + len(self.grad_eos_slopes),
            "boundary_lifts": len(self.bnd_lifts),
            "shape2_rhythmic_lifts": len(self.shape2_lifts) + 1,  # +1 for bench dissimilation
            "cache_drift_gap_temp": 10,
        }

    def next_char_dist_final(
        self,
        a: str,
        b: str,
        regime: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_word: str | None = None,
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
        temp: float = 1.0,
    ) -> Dict[str, float]:
        plc = prev_word[-1] if prev_word else None
        dist = self.next_char_dist_grad(
            a, b, hand=regime, lp=lp, u_pos=u_pos, prev_last_char=plc, drift_mult=drift_mult, temp=1.0
        )
        if a == BOS and b == BOS and prev_word is not None:
            fg = self._fc_grp(prev_word[0])
            for c in self.alphabet:
                lf2 = self.shape2_lifts.get((fg, plc, c))
                if lf2 is not None:
                    dist[c] *= lf2
            # Lag-1 bench (ch/sh) dissimilation discovered in Test 8.1C!
            if prev_word.startswith("ch") or prev_word.startswith("sh"):
                dist["c"] *= self.bench_dissim_lift
                dist["s"] *= self.bench_dissim_lift
        if temp != 1.0:
            inv_t = 1.0 / temp
            for c in dist:
                if dist[c] > 0:
                    dist[c] = dist[c] ** inv_t
        z = sum(dist.values())
        inv_z = 1.0 / max(1e-12, z)
        return {c: v * inv_z for c, v in dist.items()}

    def verify_final_normalization(self) -> float:
        max_err = 0.0
        for a, b in [(BOS, BOS), ("c", "h"), ("e", "d")]:
            for pw in [None, "chedy", "qokain", "daiin", "shedy"]:
                d = self.next_char_dist_final(a, b, regime="2", lp="mid", u_pos=0.3, prev_word=pw, temp=1.08)
                err = abs(sum(d.values()) - 1.0)
                if err > max_err:
                    max_err = err
        assert max_err < 1e-12, f"Norm error {max_err}"
        return max_err

    def score_heldout_final(
        self,
        test_folios,
        eta_tri: float = 12.0,
        eta_bi: float = 4.0,
        lam_ex: float = 0.08,
        lam_vln: float = 0.02,
        tau: float = 35.0,
        cross_folio_hand_adapt: bool = False,
    ) -> Dict[str, float]:
        bits_stat = 0.0
        bits_fin = 0.0
        n_words = 0
        n_chars = 0
        reg_tri: Dict[str, Counter] = defaultdict(Counter)
        reg_tri_ctx: Dict[str, Counter] = defaultdict(Counter)

        for f in test_folios:
            reg = folio_regime(f)
            pg_tri: Counter = Counter(); pg_tri_ctx: Counter = Counter()
            pg_bi: Counter = Counter(); pg_bi_ctx: Counter = Counter()
            page_hist: List[str] = []
            prev_line: List[str] = []

            if cross_folio_hand_adapt and reg_tri[reg]:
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
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    u_pos = idx / max(1.0, float(L - 1))
                    pw = ws[idx - 1] if idx > 0 else None
                    plc = pw[-1] if pw else None

                    seq = [BOS, BOS] + list(w) + [EOS]
                    lp_s = lp_a = 0.0
                    for i in range(2, len(seq)):
                        a, b, tgt = seq[i - 2], seq[i - 1], seq[i]
                        bd = self.next_char_dist_final(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_word=pw, temp=1.0)
                        p0 = bd.get(tgt, 1e-12)
                        lp_s += math.log2(max(1e-12, p0))

                        pt = pg_tri_ctx.get((a, b), 0.0)
                        pb = pg_bi_ctx.get(b, 0.0)
                        ht = reg_tri_ctx[reg].get((a, b), 0.0) if cross_folio_hand_adapt else 0.0
                        if pt > 0 or pb > 0 or ht > 0:
                            wb = 1.0
                            wpb = (pb / (pb + 25.0)) * (eta_bi / 10.0) if pb > 0 else 0.0
                            wpt = (pt / (pt + 8.0)) * (eta_tri / 10.0) if pt > 0 else 0.0
                            wht = (ht / (ht + 30.0)) * 0.45 if ht > 0 else 0.0
                            p_b = (pg_bi.get((b, tgt), 0.0) / pb) if pb > 0 else 0.0
                            p_t = (pg_tri.get((a, b, tgt), 0.0) / pt) if pt > 0 else 0.0
                            p_h = (reg_tri[reg].get((a, b, tgt), 0.0) / ht) if (cross_folio_hand_adapt and ht > 0) else 0.0
                            p_val = (wb * p0 + wpb * p_b + wpt * p_t + wht * p_h) / (wb + wpb + wpt + wht)
                        else:
                            p_val = p0
                        lp_a += math.log2(max(1e-12, p_val))

                    p_ad = 2.0 ** max(-35.0, lp_a)
                    if page_hist:
                        hl = len(page_hist)
                        st_i = max(0, hl - 120)
                        w_num = w_den = 0.0
                        for j in range(st_i, hl):
                            rw = page_hist[j]
                            wt = math.exp(-(hl - j) / tau) * (self.bnd_lifts.get((plc, rw[0]), 1.0) if plc is not None else 1.0)
                            w_den += wt
                            if rw == w:
                                w_num += wt
                        p_ex = w_num / max(1e-12, w_den)
                        vc = [prev_line[j] for j in (idx - 1, idx, idx + 1) if 0 <= j < len(prev_line)]
                        p_vln = (sum(1 for vw in vc if vw == w) / len(vc)) if vc else 0.0
                        p_fin = (1.0 - lam_ex - lam_vln) * p_ad + lam_ex * p_ex + lam_vln * p_vln
                        lp_f = math.log2(max(1e-12, p_fin))
                    else:
                        lp_f = lp_a

                    bits_stat -= lp_s
                    bits_fin -= lp_f
                    n_words += 1
                    n_chars += len(w) + 1

                    for i in range(2, len(seq)):
                        a, b, c = seq[i - 2], seq[i - 1], seq[i]
                        pg_tri[(a, b, c)] += 1.0; pg_tri_ctx[(a, b)] += 1.0
                        pg_bi[(b, c)] += 1.0; pg_bi_ctx[b] += 1.0
                        if cross_folio_hand_adapt:
                            reg_tri[reg][(a, b, c)] += 1.0; reg_tri_ctx[reg][(a, b)] += 1.0
                    page_hist.append(w)
                prev_line = ws

        return {
            "static_bpc": round(bits_stat / max(1, n_chars), 4),
            "adaptive_bpc": round(bits_fin / max(1, n_chars), 4),
            "adaptive_bpw": round(bits_fin / max(1, n_words), 4),
        }

    def generate_final_manuscript(
        self,
        template_folios,
        copy_prob: float = 0.44,
        mutate_prob: float = 0.76,
        window: int = 28,
        vline_boost: float = 0.10,
        lag1_exact_avoid: float = 0.40,
        drift_rho: float = 0.988,
        drift_sd: float = 0.14,
        temp: float = 1.08,
        p_gap_aiin: float = 0.14,
        p_gap_ol: float = 0.06,
        p_gap_lk: float = 0.08,
        seed: int = 42,
    ) -> List[Tuple[str, str, List[List[str]]]]:
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        all_tri_keys = [(a, b, c) for (a, b), row in self.tri_kept.items() for c in row]
        reg_drift_log = {r: np.zeros(len(all_tri_keys), dtype=np.float64) for r in ["1E", "1L", "2", "3", "other"]}

        def _sample_w(reg, lp, u_pos, pw, dmult) -> str:
            a, b = BOS, BOS
            chars = []
            for _ in range(11):
                d = self.next_char_dist_final(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_word=pw, drift_mult=dmult, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars) if chars else self.alphabet[0]

        def _sample_tail(pref, reg, lp, u_pos, dmult) -> str:
            chars = list(pref)
            a = BOS if len(chars) < 2 else chars[-2]
            b = BOS if len(chars) < 1 else chars[-1]
            for _ in range(max(1, 11 - len(chars))):
                d = self.next_char_dist_final(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_word=None, drift_mult=dmult, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars)

        def _mutate(w, reg, lp, u_pos, pw, dmult) -> str:
            L = len(w)
            if L <= 2:
                return _sample_w(reg, lp, u_pos, pw, dmult)
            r = rng.random()
            if r < 0.55:
                cut = rng.randint(max(1, L // 2), L - 1)
                c = _sample_tail(w[:cut], reg, lp, u_pos, dmult)
                if c and c != w:
                    return c
            elif r < 0.90:
                fresh = _sample_w(reg, lp, u_pos, pw, dmult)
                cf = min(len(fresh), rng.randint(1, 2))
                cw = min(L - 1, rng.randint(1, 2))
                c = fresh[:cf] + w[cw:]
                if c != w and len(c) >= 2 and c[cf] in self.bi_kept.get(c[cf - 1], {}):
                    return c
            return _sample_tail(w[: max(1, L - 2)], reg, lp, u_pos, dmult)

        def _maybe_micro_gap(w: str) -> List[str]:
            for suf in ("aiin", "ain"):
                if len(w) > len(suf) and w.endswith(suf):
                    pre = w[: -len(suf)]
                    if pre in ("d", "s", "r", "or", "ar") and rng.random() < p_gap_aiin:
                        return [pre, suf]
            if w in ("ol", "or") and rng.random() < p_gap_ol:
                return [w[0], w[1]]
            if len(w) >= 4 and w.startswith("lk") and rng.random() < p_gap_lk:
                return ["l", w[1:]]
            return [w]

        sim_pages = []
        for f in template_folios:
            lines = [loc for loc in f.loci if loc.locus_type == "P" and loc.words]
            if not lines:
                continue
            reg = folio_regime(f)
            reg_drift_log[reg] = drift_rho * reg_drift_log[reg] + np_rng.normal(0.0, drift_sd, size=len(all_tri_keys))
            np.clip(reg_drift_log[reg], -1.7, 1.7, out=reg_drift_log[reg])
            dmult = {k: math.exp(float(v)) for k, v in zip(all_tri_keys, reg_drift_log[reg])}

            history: List[str] = []
            prev_line: List[str] = []
            sim_lines: List[List[str]] = []

            for loc in lines:
                L = len(loc.words)
                cur_ln: List[str] = []
                prev_word = None
                for idx in range(L):
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    u_pos = idx / max(1.0, float(L - 1))
                    plc = prev_word[-1] if prev_word is not None else None
                    fg = self._fc_grp(prev_word[0]) if prev_word is not None else None

                    cands = []
                    wts = []
                    for _ in range(12):
                        u = rng.random()
                        if prev_line and idx < len(prev_line) and u < vline_boost:
                            w0 = prev_line[idx]
                            wc = _mutate(w0, reg, lp, u_pos, prev_word, dmult) if rng.random() < mutate_prob else w0
                            need_bnd = True
                        elif len(history) >= 3 and u < vline_boost + copy_prob:
                            w0 = rng.choice(history[-window:])
                            wc = _mutate(w0, reg, lp, u_pos, prev_word, dmult) if rng.random() < mutate_prob else w0
                            need_bnd = True
                        else:
                            wc = _sample_w(reg, lp, u_pos, prev_word, dmult)
                            need_bnd = False

                        if need_bnd:
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 1.4)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.8 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                                * (self.shape2_lifts.get((fg, plc, wc[0]), 1.0) if (fg is not None and plc is not None) else 1.0)
                            )
                        else:
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 0.5)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.4 if lp == "lend" else 1.0)
                            )

                        # Lag-1 bench (ch/sh) dissimilation + exact repeat avoidance!
                        if prev_word is not None:
                            if wc == prev_word:
                                wt *= lag1_exact_avoid
                            if (prev_word.startswith("ch") or prev_word.startswith("sh")) and (wc.startswith("ch") or wc.startswith("sh")):
                                wt *= 0.72
                        cands.append(wc)
                        wts.append(max(1e-6, wt))

                    w_arr = np.array(wts, dtype=np.float64)
                    w_arr /= w_arr.sum()
                    pick = cands[int(np_rng.choice(len(cands), p=w_arr))]
                    emitted = _maybe_micro_gap(pick)
                    cur_ln.extend(emitted)
                    history.append(pick)
                    prev_word = emitted[-1]
                sim_lines.append(cur_ln)
                prev_line = cur_ln
            sim_pages.append((f.folio_id, f.section, sim_lines))

        return sim_pages


def main() -> None:
    print("Loading Voynich ZL3b...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    all_w = [w for f in para_folios for w in f.paragraph_words()]
    alphabet = sorted(set("".join(all_w)))
    seg_map = fit_mdl_slots(all_w, max_affix=3, n_iter=8, seed=42)

    results = {}

    # --- PART 1: Verify ZERO Herbal vs Pharma Core-JSD difference within Late Hand 1 (Quires O, Q, S)! ---
    print()
    print("=== CHECK 8.2-FOLLOWUP: Herbal vs. Pharma Core-JSD Strictly Within Late Hand 1 (Quires O, Q, S) ===")
    late_h1 = [
        (f.folio_id, f.section, f.quire, [seg_map[w][1] for w in f.paragraph_words()])
        for f in para_folios
        if folio_regime(f) == "1L" and f.section in {"H", "P"} and len(f.paragraph_words()) >= 50
    ]
    same_sec, diff_sec = [], []
    for i in range(len(late_h1)):
        for j in range(i + 1, len(late_h1)):
            d = subsampled_jsd(late_h1[i][3], late_h1[j][3], n_sample=50, n_draws=6, seed=42 + i * 100 + j)
            if late_h1[i][1] == late_h1[j][1]:
                same_sec.append(d)
            else:
                diff_sec.append(d)
    _, p_late = mannwhitneyu(diff_sec, same_sec, alternative="greater")
    results["late_H1_herbal_vs_pharma"] = {
        "n_folios": len(late_h1),
        "sections": dict(Counter(x[1] for x in late_h1)),
        "mean_same_sec": round(float(np.mean(same_sec)), 4),
        "mean_diff_sec": round(float(np.mean(diff_sec)), 4),
        "gap": round(float(np.mean(diff_sec) - np.mean(same_sec)), 4),
        "p_greater": float(p_late),
    }
    print(
        f"  Late H1 (Quires O,Q,S; {dict(Counter(x[1] for x in late_h1))}): "
        f"same_sec={np.mean(same_sec):.4f} vs diff_sec={np.mean(diff_sec):.4f} | "
        f"gap={np.mean(diff_sec)-np.mean(same_sec):+.4f} (p={p_late:.4f})"
    )

    # --- PART 2: Strict 5-Fold Held-Out Folio CV with 4-Regime Scribe + 2nd-Order Shape Lifts ---
    print()
    print("=== TEST 8.3A: Strict 5-Fold Held-Out Folio CV (Final Compact Zero-Lexicon Model) ===")
    rng = random.Random(42)
    shuffled_folios = list(para_folios)
    rng.shuffle(shuffled_folios)
    n_folds = 5
    cv_res = {}
    for k_tri, k_bi in [(250, 80), (350, 100), (600, 120)]:
        st_l, ad_l, bpw_l, ch_l = [], [], [], []
        ptot = 0
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = FinalCompactVoynichModel(alphabet, k_tri=k_tri, k_bi=k_bi)
            mod.fit(tr_f)
            if fold == 0:
                mod.verify_final_normalization()
                ptot = mod.total_params() + 2
            sc = mod.score_heldout_final(te_f, cross_folio_hand_adapt=False)
            st_l.append(sc["static_bpc"]); ad_l.append(sc["adaptive_bpc"]); bpw_l.append(sc["adaptive_bpw"])
            te_ids = {f.folio_id for f in te_f}
            te_ord = [f for f in para_folios if f.folio_id in te_ids]
            ch_l.append(mod.score_heldout_final(te_ord, cross_folio_hand_adapt=True)["adaptive_bpc"])
        entry = {
            "params": ptot,
            "static_bpc": round(float(np.mean(st_l)), 4),
            "adaptive_5fold_bpc": round(float(np.mean(ad_l)), 4),
            "adaptive_5fold_bpw": round(float(np.mean(bpw_l)), 4),
            "chron_hand_adapt_bpc": round(float(np.mean(ch_l)), 4),
        }
        cv_res[f"Ktri{k_tri}_Kbi{k_bi}"] = entry
        print(
            f"  Ktri={k_tri:3d},Kbi={k_bi:3d} ({ptot:3d} params) | static={entry['static_bpc']:.4f} | "
            f"5fold_adapt={entry['adaptive_5fold_bpc']:.4f} ({entry['adaptive_5fold_bpw']:.2f} bpw) | "
            f"chron={entry['chron_hand_adapt_bpc']:.4f}"
        )
    results["test_8_3a_cv5"] = cv_res

    # --- PART 3: 24-Metric De Novo Generation Fidelity (3 Seeds, ZERO Memorized Words!) + Currier-B k1..k6 Check ---
    print()
    print("=== TEST 8.3B: 24-Metric De Novo Fidelity & Currier-B Even/Odd Check (~556 Params, ZERO Memorized Words) ===")
    full_mod = FinalCompactVoynichModel(alphabet, k_tri=250, k_bi=80)
    full_mod.fit(para_folios)
    max_err = full_mod.verify_final_normalization()
    print(f"  Normalization verified: max |sum(P)-1| = {max_err:.2e} | Total params = {full_mod.total_params()} ({full_mod.param_counts})")

    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    vms_meta = [(f.folio_id, f.section, f.hand, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    real_bat = battery_20(vms_pages, vms_meta, seed=42)

    sim_bats = []
    b_zigzags = []
    for sd in (42, 43, 44):
        sp = full_mod.generate_final_manuscript(para_folios, seed=sd)
        sp_meta = [(f.folio_id, f.section, f.hand, sp[i][2]) for i, f in enumerate(para_folios)]
        sim_bats.append(battery_20(sp, sp_meta, seed=sd))
        # Check Currier-B subset specifically!
        sp_B = [sp[i] for i, f in enumerate(para_folios) if f.language == "B"]
        b_zigzags.append(eval_lag1_8_and_icv(sp_B, n_shuffles=15, seed=sd))

    sim_mean = {k: round(float(np.mean([b[k] for b in sim_bats])), 5) for k in real_bat}
    sim_sd = {k: round(float(np.std([b[k] for b in sim_bats], ddof=1)), 5) for k in real_bat}
    results["test_8_3b_fidelity"] = {
        "total_params": full_mod.total_params(),
        "param_counts": full_mod.param_counts,
        "real_VMS": real_bat,
        "final_sim_mean": sim_mean,
        "final_sim_sd": sim_sd,
        "sim_CurrierB_seed42": b_zigzags[0],
    }

    print(f"  {'Metric':18s} | {'Real VMS':>11s} | {'Final Sim (~556p, mean +- sd)':>31s}")
    print("  " + "-" * 67)
    for k in real_bat:
        print(f"  {k:18s} | {real_bat[k]:11.4f} | {sim_mean[k]:11.4f} +- {sim_sd[k]:.4f}")

    bz = b_zigzags[0]["lags"]
    print()
    print(
        f"  Sim Currier-B subset (seed 42): I32={b_zigzags[0]['I_CV_K32']:.3f} | "
        f"k1={bz['k1']['diff']:+.4f} k2={bz['k2']['diff']:+.4f} k3={bz['k3']['diff']:+.4f} "
        f"k4={bz['k4']['diff']:+.4f} k5={bz['k5']['diff']:+.4f} k6={bz['k6']['diff']:+.4f} | "
        f"k2-k1={b_zigzags[0]['k2_minus_k1']:+.4f}"
    )

    out_path = OUT_DIR / "phase8b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 8B results to {out_path}")


if __name__ == "__main__":
    main()

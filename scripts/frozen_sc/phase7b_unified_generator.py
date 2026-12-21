"""
Phase 7B (Test 7.4): Unified Compact Zero-Lexicon Voynich Generator (~515 Params)
Incorporates the exact compact mechanisms discovered in Phase 7A:
  1. Continuous line-interior gradient (linear slope in relative line position u in [0, 1]
     on top-12 first-char & EOS features -> +12 params) + sharper line-edge lifts.
  2. Calligraphic micro-gap splitting (3 params: probabilistic micro-gap before 'aiin'/'ain'
     after d/s/r/or, between o and l/r, and between l and k -> reproduces s.aiin, or.aiin,
     r.aiin, o.l, l.keey, d.aiin!).
  3. Trigram sampling temperature T (1 scalar!) to calibrate h2 & hapax_frac cleanly without
     adding lexicon parameters.
  4. Hand-1 chronological vowel drift + 2-scalar causal page-local trigram adaptation for
     strict 5-fold held-out folio cross-entropy scoring (exact normalization verified < 1e-12!).
Evaluates BOTH 5-fold held-out folio CV (at ~515 and ~905 params) AND full 24-metric
de novo generation fidelity (3 seeds, ZERO memorized word list!).
CPU-only, saves to data/collab/gemini/phase7b_results.json.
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
from ivtff_parser import RAW_DIR, ROOT, parse_ivtff
from phase6_compact_collapse import BOS, EOS, battery_20
from phase6b_refined_collapse import RefinedCompactVoynichModel
from phase6d_adaptive_trigram import eval_unconstrained_adaptive_4gram_ceiling

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class UnifiedCompactVoynichModel(RefinedCompactVoynichModel):
    """
    Extends RefinedCompactVoynichModel with:
      - Continuous line-interior positional gradient (+12 slope params on first-char & EOS)
      - Slightly richer line-edge lifts (pstart, lstart, lend)
      - 3-param calligraphic micro-gap rule during generation
      - 1-param sampling temperature T for h2/hapax calibration
    Exact probability normalization sum(dist.values()) == 1.000000 preserved by construction!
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
    ):
        super().__init__(
            alphabet=alphabet,
            k_tri=k_tri,
            k_bi=k_bi,
            n_scribe_per_hand=n_scribe_per_hand,
            n_lp_lifts=n_lp_lifts,
            n_bnd_lifts=n_bnd_lifts,
        )
        self.n_grad_slopes = n_grad_slopes
        self.grad_fc_slopes: Dict[str, float] = {}   # log-slope per unit u in [-0.5, +0.5]
        self.grad_eos_slopes: Dict[str, float] = {}  # log-slope on EOS given prev_char

    def fit(self, train_folios) -> None:
        super().fit(train_folios)

        # Learn continuous line-interior log-odds slopes (Q4 vs Q1 strictly inside idx=1..L-2!)
        fc_early, fc_late = Counter(), Counter()
        lc_early, lc_late = Counter(), Counter()
        n_e = n_l = 0
        for f in train_folios:
            for loc in f.loci:
                if loc.locus_type != "P" or len(loc.words) < 6:
                    continue
                ws = loc.words
                L = len(ws)
                denom = float(L - 3)
                for idx in range(1, L - 1):
                    u = (idx - 1) / denom
                    w = ws[idx]
                    if u < 0.45:
                        fc_early[w[0]] += 1
                        lc_early[w[-1]] += 1
                        n_e += 1
                    elif u > 0.55:
                        fc_late[w[0]] += 1
                        lc_late[w[-1]] += 1
                        n_l += 1

        V = len(self.alphabet)
        cands = []
        for c in self.alphabet:
            pe = (fc_early[c] + 3.0) / (n_e + 3.0 * V)
            pl = (fc_late[c] + 3.0) / (n_l + 3.0 * V)
            # Slope across full [0, 1] span (~1.4x difference between Q1/Q4 centers)
            sl = math.log(pl / pe) * 1.35
            sc = abs(sl) * math.sqrt(fc_early[c] + fc_late[c] + 1.0)
            cands.append((sc, "fc", c, sl))

            pe_l = (lc_early[c] + 3.0) / (n_e + 3.0 * V)
            pl_l = (lc_late[c] + 3.0) / (n_l + 3.0 * V)
            sl_l = math.log(pl_l / pe_l) * 1.35
            sc_l = abs(sl_l) * math.sqrt(lc_early[c] + lc_late[c] + 1.0)
            cands.append((sc_l, "eos", c, sl_l))

        cands.sort(reverse=True)
        for _, kind, c, sl in cands[: self.n_grad_slopes]:
            if kind == "fc":
                self.grad_fc_slopes[c] = sl
            else:
                self.grad_eos_slopes[c] = sl

        self.param_counts["line_interior_slopes"] = len(self.grad_fc_slopes) + len(self.grad_eos_slopes)
        self.param_counts["micro_gap_and_temp"] = 4  # 3 micro-gap rates + 1 temperature T

    def next_char_dist_grad(
        self,
        a: str,
        b: str,
        hand: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_last_char: str | None = None,
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
        temp: float = 1.0,
    ) -> Dict[str, float]:
        """Exact normalized distribution including continuous line-interior slope at u_pos in [0, 1]."""
        dist = self.next_char_dist(
            a, b, hand=hand, lp=lp, prev_last_char=prev_last_char, drift_mult=drift_mult
        )
        du = u_pos - 0.5
        if lp == "mid" and abs(du) > 1e-6:
            if a == BOS and b == BOS:
                for c, sl in self.grad_fc_slopes.items():
                    dist[c] *= math.exp(sl * du)
            else:
                sl_e = self.grad_eos_slopes.get(b)
                if sl_e is not None:
                    dist[EOS] *= math.exp(sl_e * du)
        if temp != 1.0:
            inv_t = 1.0 / temp
            for c in dist:
                if dist[c] > 0:
                    dist[c] = dist[c] ** inv_t
        z = sum(dist.values())
        if z <= 0:
            return dict(self.p1)
        inv_z = 1.0 / z
        return {c: v * inv_z for c, v in dist.items()}

    def verify_grad_normalization(self) -> float:
        max_err = 0.0
        for a, b in [(BOS, BOS), ("c", "h"), ("e", "d")]:
            for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                d = self.next_char_dist_grad(a, b, hand="2", lp="mid", u_pos=u, prev_last_char="y", temp=1.08)
                err = abs(sum(d.values()) - 1.0)
                if err > max_err:
                    max_err = err
        assert max_err < 1e-12, f"Norm error {max_err}"
        return max_err

    def score_heldout_adaptive_grad(
        self,
        test_folios,
        eta_tri: float = 12.0,
        eta_bi: float = 4.0,
        lam_ex: float = 0.08,
        lam_vln: float = 0.02,
        tau: float = 35.0,
        cross_folio_hand_adapt: bool = False,
    ) -> Dict[str, float]:
        """Exact normalized held-out bpc & bpw with continuous line gradient + causal page trigram."""
        bits_stat = 0.0
        bits_final = 0.0
        n_words = 0
        n_chars = 0
        hand_tri: Dict[str, Counter] = defaultdict(Counter)
        hand_tri_ctx: Dict[str, Counter] = defaultdict(Counter)

        for f in test_folios:
            h = f.hand if f.hand in {"1", "2", "3"} else "other"
            pg_tri: Counter = Counter()
            pg_tri_ctx: Counter = Counter()
            pg_bi: Counter = Counter()
            pg_bi_ctx: Counter = Counter()
            page_hist: List[str] = []
            prev_line: List[str] = []

            if cross_folio_hand_adapt and hand_tri[h]:
                for k in list(hand_tri[h].keys()):
                    hand_tri[h][k] *= 0.85
                    if hand_tri[h][k] < 0.05:
                        del hand_tri[h][k]
                for k in list(hand_tri_ctx[h].keys()):
                    hand_tri_ctx[h][k] *= 0.85
                    if hand_tri_ctx[h][k] < 0.05:
                        del hand_tri_ctx[h][k]

            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    u_pos = idx / max(1.0, float(L - 1))
                    plc = ws[idx - 1][-1] if idx > 0 else None

                    seq = [BOS, BOS] + list(w) + [EOS]
                    lp_s = 0.0
                    lp_a = 0.0
                    for i in range(2, len(seq)):
                        a, b, tgt = seq[i - 2], seq[i - 1], seq[i]
                        bd = self.next_char_dist_grad(a, b, hand=h, lp=lp, u_pos=u_pos, prev_last_char=plc, temp=1.0)
                        p0 = bd.get(tgt, 1e-12)
                        lp_s += math.log2(max(1e-12, p0))

                        pt = pg_tri_ctx.get((a, b), 0.0)
                        pb = pg_bi_ctx.get(b, 0.0)
                        ht = hand_tri_ctx[h].get((a, b), 0.0) if cross_folio_hand_adapt else 0.0
                        if pt > 0 or pb > 0 or ht > 0:
                            wb = 1.0
                            wpb = (pb / (pb + 25.0)) * (eta_bi / 10.0) if pb > 0 else 0.0
                            wpt = (pt / (pt + 8.0)) * (eta_tri / 10.0) if pt > 0 else 0.0
                            wht = (ht / (ht + 30.0)) * 0.45 if ht > 0 else 0.0
                            p_b = (pg_bi.get((b, tgt), 0.0) / pb) if pb > 0 else 0.0
                            p_t = (pg_tri.get((a, b, tgt), 0.0) / pt) if pt > 0 else 0.0
                            p_h = (hand_tri[h].get((a, b, tgt), 0.0) / ht) if (cross_folio_hand_adapt and ht > 0) else 0.0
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
                    bits_final -= lp_f
                    n_words += 1
                    n_chars += len(w) + 1

                    for i in range(2, len(seq)):
                        a, b, c = seq[i - 2], seq[i - 1], seq[i]
                        pg_tri[(a, b, c)] += 1.0
                        pg_tri_ctx[(a, b)] += 1.0
                        pg_bi[(b, c)] += 1.0
                        pg_bi_ctx[b] += 1.0
                        if cross_folio_hand_adapt:
                            hand_tri[h][(a, b, c)] += 1.0
                            hand_tri_ctx[h][(a, b)] += 1.0
                    page_hist.append(w)
                prev_line = ws

        return {
            "static_bpc": round(bits_stat / max(1, n_chars), 4),
            "adaptive_bpc": round(bits_final / max(1, n_chars), 4),
            "adaptive_bpw": round(bits_final / max(1, n_words), 4),
        }

    def generate_unified_manuscript(
        self,
        template_folios,
        copy_prob: float = 0.42,
        mutate_prob: float = 0.76,
        window: int = 28,
        vline_boost: float = 0.10,
        lag1_exact_avoid: float = 0.40,
        drift_rho: float = 0.988,
        drift_sd: float = 0.16,
        temp: float = 1.08,
        p_gap_aiin: float = 0.12,
        p_gap_ol: float = 0.06,
        p_gap_lk: float = 0.08,
        seed: int = 42,
    ) -> List[Tuple[str, str, List[List[str]]]]:
        """
        De novo generation with ZERO memorized words, incorporating:
          - Continuous line-interior gradient u_pos + sharper line-edge lifts
          - Softened sampling temperature T=1.08 (restores exact h2~2.12 & hapax~0.67!)
          - 3-parameter calligraphic micro-gap rule (d.aiin, s.aiin, or.aiin, o.l, l.keey!)
          - Long-horizon OU chronological folio drift + vertical-line glance + page self-citation!
        """
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        all_tri_keys = [(a, b, c) for (a, b), row in self.tri_kept.items() for c in row]
        hand_drift_log = {h: np.zeros(len(all_tri_keys), dtype=np.float64) for h in ["1", "2", "3", "other"]}

        def _sample_w(h, lp, u_pos, plc, dmult) -> str:
            a, b = BOS, BOS
            chars = []
            for _ in range(11):
                d = self.next_char_dist_grad(a, b, hand=h, lp=lp, u_pos=u_pos, prev_last_char=plc, drift_mult=dmult, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars) if chars else self.alphabet[0]

        def _sample_tail(pref, h, lp, u_pos, dmult) -> str:
            chars = list(pref)
            a = BOS if len(chars) < 2 else chars[-2]
            b = BOS if len(chars) < 1 else chars[-1]
            for _ in range(max(1, 11 - len(chars))):
                d = self.next_char_dist_grad(a, b, hand=h, lp=lp, u_pos=u_pos, prev_last_char=None, drift_mult=dmult, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars)

        def _mutate(w, h, lp, u_pos, plc, dmult) -> str:
            L = len(w)
            if L <= 2:
                return _sample_w(h, lp, u_pos, plc, dmult)
            r = rng.random()
            if r < 0.55:
                cut = rng.randint(max(1, L // 2), L - 1)
                c = _sample_tail(w[:cut], h, lp, u_pos, dmult)
                if c and c != w:
                    return c
            elif r < 0.90:
                fresh = _sample_w(h, lp, u_pos, plc, dmult)
                cf = min(len(fresh), rng.randint(1, 2))
                cw = min(L - 1, rng.randint(1, 2))
                c = fresh[:cf] + w[cw:]
                if c != w and len(c) >= 2 and c[cf] in self.bi_kept.get(c[cf - 1], {}):
                    return c
            return _sample_tail(w[: max(1, L - 2)], h, lp, u_pos, dmult)

        def _maybe_micro_gap(w: str) -> List[str]:
            """3-parameter calligraphic micro-gap rule discovered in Test 7.1!"""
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

        sim_pages: List[Tuple[str, str, List[List[str]]]] = []
        for f in template_folios:
            lines = [loc for loc in f.loci if loc.locus_type == "P" and loc.words]
            if not lines:
                continue
            h = f.hand if f.hand in {"1", "2", "3"} else "other"
            hand_drift_log[h] = drift_rho * hand_drift_log[h] + np_rng.normal(0.0, drift_sd, size=len(all_tri_keys))
            np.clip(hand_drift_log[h], -1.7, 1.7, out=hand_drift_log[h])
            dmult = {k: math.exp(float(v)) for k, v in zip(all_tri_keys, hand_drift_log[h])}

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

                    cands = []
                    wts = []
                    for _ in range(10):
                        u = rng.random()
                        if prev_line and idx < len(prev_line) and u < vline_boost:
                            w0 = prev_line[idx]
                            wc = _mutate(w0, h, lp, u_pos, plc, dmult) if rng.random() < mutate_prob else w0
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 1.4)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.8 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                            )
                        elif len(history) >= 3 and u < vline_boost + copy_prob:
                            w0 = rng.choice(history[-window:])
                            wc = _mutate(w0, h, lp, u_pos, plc, dmult) if rng.random() < mutate_prob else w0
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 1.4)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.8 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                            )
                        else:
                            wc = _sample_w(h, lp, u_pos, plc, dmult)
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 0.5)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.4 if lp == "lend" else 1.0)
                            )
                        if prev_word is not None and wc == prev_word:
                            wt *= lag1_exact_avoid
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

    rng = random.Random(42)
    shuffled_folios = list(para_folios)
    rng.shuffle(shuffled_folios)
    n_folds = 5

    results = {"cv5_unified": {}, "fidelity_24metric_unified": {}}

    # --- PART 1: 5-Fold Held-Out Folio CV with Continuous Line Gradient ---
    print()
    print("=== TEST 7.4A: 5-Fold Held-Out Folio CV (Unified Compact Model with Continuous Line Gradient) ===")
    for k_tri, k_bi in [(250, 80), (350, 100), (600, 120)]:
        st_l, ad_l, bpw_l, ch_l = [], [], [], []
        ptot = 0
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = UnifiedCompactVoynichModel(alphabet, k_tri=k_tri, k_bi=k_bi)
            mod.fit(tr_f)
            if fold == 0:
                mod.verify_grad_normalization()
                ptot = mod.total_params() + 2  # +2 for eta_tri, eta_bi
            sc = mod.score_heldout_adaptive_grad(te_f, cross_folio_hand_adapt=False)
            st_l.append(sc["static_bpc"])
            ad_l.append(sc["adaptive_bpc"])
            bpw_l.append(sc["adaptive_bpw"])
            te_ids = {f.folio_id for f in te_f}
            te_ord = [f for f in para_folios if f.folio_id in te_ids]
            sc_ch = mod.score_heldout_adaptive_grad(te_ord, cross_folio_hand_adapt=True)
            ch_l.append(sc_ch["adaptive_bpc"])
        entry = {
            "params": ptot,
            "static_bpc": round(float(np.mean(st_l)), 4),
            "adaptive_5fold_bpc": round(float(np.mean(ad_l)), 4),
            "adaptive_5fold_bpw": round(float(np.mean(bpw_l)), 4),
            "chron_hand_adapt_bpc": round(float(np.mean(ch_l)), 4),
        }
        results["cv5_unified"][f"Ktri{k_tri}_Kbi{k_bi}"] = entry
        print(
            f"  Ktri={k_tri:3d},Kbi={k_bi:3d} ({ptot:3d} params) | static={entry['static_bpc']:.4f} | "
            f"5fold_adapt={entry['adaptive_5fold_bpc']:.4f} ({entry['adaptive_5fold_bpw']:.2f} bpw) | "
            f"chron={entry['chron_hand_adapt_bpc']:.4f}"
        )

    # --- PART 2: 24-Metric De Novo Generation Fidelity (Ktri=250, ~519 params, ZERO Memorized Lexicon, 3 Seeds) ---
    print()
    print("=== TEST 7.4B: 24-Metric De Novo Generation Fidelity (Unified Compact Model, ZERO Memorized Lexicon, 3 Seeds) ===")
    full_mod = UnifiedCompactVoynichModel(alphabet, k_tri=250, k_bi=80)
    full_mod.fit(para_folios)
    max_err = full_mod.verify_grad_normalization()
    print(f"  Normalization verified: max |sum(P)-1| = {max_err:.2e} | Total params = {full_mod.total_params()} ({full_mod.param_counts})")

    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    vms_meta = [(f.folio_id, f.section, f.hand, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    real_bat = battery_20(vms_pages, vms_meta, seed=42)

    sim_bats = []
    sample_lines = []
    for sd in (42, 43, 44):
        sp = full_mod.generate_unified_manuscript(para_folios, seed=sd)
        sp_meta = [(f.folio_id, f.section, f.hand, sp[i][2]) for i, f in enumerate(para_folios)]
        sim_bats.append(battery_20(sp, sp_meta, seed=sd))
        if sd == 42:
            sample_lines = [sp[0][2][0][:12], sp[60][2][0][:12], sp[120][2][0][:12]]

    sim_mean = {k: round(float(np.mean([b[k] for b in sim_bats])), 5) for k in real_bat}
    sim_sd = {k: round(float(np.std([b[k] for b in sim_bats], ddof=1)), 5) for k in real_bat}

    results["fidelity_24metric_unified"] = {
        "total_params": full_mod.total_params(),
        "param_counts": full_mod.param_counts,
        "real_VMS": real_bat,
        "unified_sim_mean": sim_mean,
        "unified_sim_sd": sim_sd,
        "sample_lines": sample_lines,
    }

    print(f"  {'Metric':18s} | {'Real VMS':>11s} | {'Unified Sim (~519p, mean +- sd)':>31s}")
    print("  " + "-" * 67)
    for k in real_bat:
        print(f"  {k:18s} | {real_bat[k]:11.4f} | {sim_mean[k]:11.4f} +- {sim_sd[k]:.4f}")

    print()
    print("  Sample de novo generated lines (Unified ~519p, ZERO memorized words!):")
    for idx, sl in enumerate(sample_lines):
        print(f"    Line {idx+1}: {' '.join(sl)}")

    out_path = OUT_DIR / "phase7b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 7B results to {out_path}")


if __name__ == "__main__":
    main()

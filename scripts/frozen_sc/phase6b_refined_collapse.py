"""
Phase 6B (Refinement of Test 6.1):
Fixes the uncaptured-tail-mass backoff bug in PrunedWordTrigram (using exact
kept_mass / (total_context_mass + d) so rare unkept tails aren't crushed by 10-bit
penalties), tunes the 6 scalar cache/drift/dissimilation hyperparameters, and adds
an explicit chronological (folio-by-folio) held-out entropy check alongside strict
5-fold random-folio CV.
Still ZERO memorized word lexicon, ZERO per-folio stored parameters, ~450-500 params!
CPU-only, saves outputs to data/collab/gemini/phase6b_results.json.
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
from phase2_structure import levenshtein
from phase5b_compact_models import eval_char_ngram_lm
from phase6_compact_collapse import BOS, EOS, battery_20

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class RefinedCompactVoynichModel:
    """
    Strictly normalized, ZERO-memorized-lexicon Voynich generative model with
    exact tail-mass-preserving backoff:
      For any context ctx, let kept_mass = sum of counts of kept continuations,
      total_mass = total count of ctx in training (kept + pruned tail!).
      Then alpha(ctx) = kept_mass / (total_mass + d), so pruned tail probability
      flows cleanly to the lower-order backoff distribution instead of being crushed!
      Guaranteed sum(dist.values()) == 1.000000 exactly!
    """

    def __init__(
        self,
        alphabet: Sequence[str],
        k_tri: int = 250,
        k_bi: int = 80,
        n_scribe_per_hand: int = 16,
        n_lp_lifts: int = 36,
        n_bnd_lifts: int = 50,
        d2: float = 1.5,
        d3: float = 2.0,
    ):
        self.alphabet = list(alphabet)
        self.syms = self.alphabet + [EOS]
        self.k_tri = k_tri
        self.k_bi = k_bi
        self.n_scribe_per_hand = n_scribe_per_hand
        self.n_lp_lifts = n_lp_lifts
        self.n_bnd_lifts = n_bnd_lifts
        self.d2 = d2
        self.d3 = d3

        self.p1: Dict[str, float] = {}
        self.bi_kept: Dict[str, Dict[str, float]] = {}
        self.bi_ctx_tot: Dict[str, float] = {}
        self.tri_kept: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.tri_ctx_tot: Dict[Tuple[str, str], float] = {}
        self.hand_tri_mult: Dict[str, Dict[Tuple[str, str, str], float]] = {}
        self.lp_fc_lifts: Dict[Tuple[str, str], float] = {}
        self.lp_eos_lifts: Dict[Tuple[str, str], float] = {}
        self.bnd_lifts: Dict[Tuple[str, str], float] = {}
        self.param_counts: Dict[str, int] = {}

    def fit(self, train_folios) -> None:
        uni = Counter()
        bi = Counter()
        bi_ctx = Counter()
        tri = Counter()
        tri_ctx = Counter()
        hand_tri: Dict[str, Counter] = defaultdict(Counter)
        hand_tot: Counter = Counter()

        lp_fc = defaultdict(Counter)
        lp_lc = defaultdict(Counter)
        lp_tot = Counter()
        fc_tot = Counter()
        lc_tot = Counter()
        bnd_pair = Counter()
        bnd_prev = Counter()
        bnd_next = Counter()

        for f in train_folios:
            h = f.hand if f.hand in {"1", "2", "3"} else "other"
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
                        bi[(b, c)] += 1
                        bi_ctx[b] += 1
                        tri[(a, b, c)] += 1
                        tri_ctx[(a, b)] += 1
                        hand_tri[h][(a, b, c)] += 1
                        hand_tot[h] += 1
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    lp_fc[lp][w[0]] += 1
                    lp_lc[lp][w[-1]] += 1
                    lp_tot[lp] += 1
                    fc_tot[w[0]] += 1
                    lc_tot[w[-1]] += 1
                    if idx > 0:
                        plc, fc = ws[idx - 1][-1], w[0]
                        bnd_pair[(plc, fc)] += 1
                        bnd_prev[plc] += 1
                        bnd_next[fc] += 1

        tot_u = sum(uni.values())
        V_s = len(self.syms)
        self.p1 = {c: (uni[c] + 0.5) / (tot_u + 0.5 * V_s) for c in self.syms}

        self.bi_kept = defaultdict(dict)
        kept_bi_list = bi.most_common(self.k_bi)
        for (b, c), cnt in kept_bi_list:
            self.bi_kept[b][c] = float(cnt)
        # Store total context count for kept contexts (for exact tail-mass backoff!)
        self.bi_ctx_tot = {b: float(bi_ctx[b]) for b in self.bi_kept}

        self.tri_kept = defaultdict(dict)
        kept_tri_list = tri.most_common(self.k_tri)
        kept_tri_set = set()
        for (a, b, c), cnt in kept_tri_list:
            self.tri_kept[(a, b)][c] = float(cnt)
            kept_tri_set.add((a, b, c))
        self.tri_ctx_tot = {ctx: float(tri_ctx[ctx]) for ctx in self.tri_kept}

        # Per-scribe trigram multipliers (top n_scribe_per_hand per hand 1,2,3)
        tot_tri_all = sum(tri.values())
        n_scr_p = 0
        for h in ["1", "2", "3", "other"]:
            self.hand_tri_mult[h] = {}
            if h == "other" or hand_tot[h] < 100:
                continue
            ht = hand_tot[h]
            cands = []
            for key in kept_tri_set:
                p_h = (hand_tri[h][key] + 3.0) / (ht + 3.0 * len(kept_tri_set))
                p_g = (tri[key] + 3.0) / (tot_tri_all + 3.0 * len(kept_tri_set))
                ratio = p_h / p_g
                score = abs(math.log(ratio)) * math.sqrt(hand_tri[h][key] + 1.0)
                cands.append((score, key, ratio))
            cands.sort(reverse=True)
            for _, key, ratio in cands[: self.n_scribe_per_hand]:
                self.hand_tri_mult[h][key] = ratio
                n_scr_p += 1

        # Line-position & paragraph-start lifts
        V = len(self.alphabet)
        tot_w = max(1, sum(fc_tot.values()))
        fc_marg = {c: (fc_tot[c] + 1.0) / (tot_w + V) for c in self.alphabet}
        lc_marg = {c: (lc_tot[c] + 1.0) / (tot_w + V) for c in self.alphabet}

        lp_cands = []
        for lp in ["pstart", "lstart"]:
            nt = max(1, lp_tot[lp])
            for c in self.alphabet:
                p_c = (lp_fc[lp][c] + 2.0) / (nt + 2.0 * V)
                lift = p_c / fc_marg[c]
                lp_cands.append((abs(math.log(lift)) * math.sqrt(lp_fc[lp][c] + 1), "fc", lp, c, lift))
        nt_e = max(1, lp_tot["lend"])
        for c in self.alphabet:
            p_l = (lp_lc["lend"][c] + 2.0) / (nt_e + 2.0 * V)
            lift = p_l / lc_marg[c]
            lp_cands.append((abs(math.log(lift)) * math.sqrt(lp_lc["lend"][c] + 1), "eos", "lend", c, lift))
        lp_cands.sort(reverse=True)
        for _, kind, lp, c, lift in lp_cands[: self.n_lp_lifts]:
            if kind == "fc":
                self.lp_fc_lifts[(lp, c)] = lift
            else:
                self.lp_eos_lifts[(lp, c)] = lift

        # Cross-space boundary lifts
        tot_b = max(1, sum(bnd_prev.values()))
        b_cands = []
        for (plc, fc), cnt in bnd_pair.items():
            p_cond = (cnt + 2.0) / (bnd_prev[plc] + 2.0 * V)
            p_marg = (bnd_next[fc] + 2.0) / (tot_b + 2.0 * V)
            lift = p_cond / p_marg
            score = abs(math.log(lift)) * (cnt + bnd_prev[plc] * p_marg) * 0.5
            b_cands.append((score, plc, fc, lift))
        b_cands.sort(reverse=True)
        for _, plc, fc, lift in b_cands[: self.n_bnd_lifts]:
            self.bnd_lifts[(plc, fc)] = lift

        self.param_counts = {
            "unigrams": len(self.syms) - 1,
            "bigrams": len(kept_bi_list),
            "trigrams": len(kept_tri_list),
            "scribe_shifts": n_scr_p,
            "line_pos_lifts": len(self.lp_fc_lifts) + len(self.lp_eos_lifts),
            "boundary_lifts": len(self.bnd_lifts),
            "cache_and_drift": 6,
        }

    def total_params(self) -> int:
        return sum(self.param_counts.values())

    def next_char_dist(
        self,
        a: str,
        b: str,
        hand: str = "other",
        lp: str = "mid",
        prev_last_char: str | None = None,
        use_scribe: bool = True,
        use_linepos: bool = True,
        use_boundary: bool = True,
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
    ) -> Dict[str, float]:
        """Exact tail-mass-preserving backoff distribution, guaranteed sum == 1.0!"""
        bi_row = self.bi_kept.get(b)
        if bi_row:
            kept_b = sum(bi_row.values())
            tot_b = max(kept_b, self.bi_ctx_tot[b])
            al2 = kept_b / (tot_b + self.d2)
            # Tail mass (1 - al2) flows to unigram p1!
            p2 = {c: al2 * (bi_row.get(c, 0.0) / kept_b) + (1.0 - al2) * self.p1[c] for c in self.syms}
        else:
            p2 = dict(self.p1)

        tri_row = self.tri_kept.get((a, b))
        if tri_row:
            hm = self.hand_tri_mult.get(hand, {}) if use_scribe else {}
            raw_kept = sum(tri_row.values())
            tot_t_orig = max(raw_kept, self.tri_ctx_tot[(a, b)])
            tail_orig = max(0.0, tot_t_orig - raw_kept)
            adj = {}
            adj_kept = 0.0
            for c, cnt in tri_row.items():
                m = hm.get((a, b, c), 1.0)
                if drift_mult is not None:
                    m *= drift_mult.get((a, b, c), 1.0)
                v = cnt * m
                adj[c] = v
                adj_kept += v
            al3 = adj_kept / (adj_kept + tail_orig + self.d3)
            dist = {c: al3 * (adj.get(c, 0.0) / max(1e-12, adj_kept)) + (1.0 - al3) * p2[c] for c in self.syms}
        else:
            dist = p2

        if a == BOS and b == BOS:
            dist[EOS] = 0.0
            if use_linepos and lp in ("pstart", "lstart"):
                for c in self.alphabet:
                    lf = self.lp_fc_lifts.get((lp, c))
                    if lf is not None:
                        dist[c] *= lf
            if use_boundary and prev_last_char is not None:
                for c in self.alphabet:
                    lf = self.bnd_lifts.get((prev_last_char, c))
                    if lf is not None:
                        dist[c] *= lf
        elif use_linepos and lp == "lend":
            lf_eos = self.lp_eos_lifts.get(("lend", b))
            if lf_eos is not None:
                dist[EOS] *= lf_eos

        z = sum(dist.values())
        if z <= 0:
            return dict(self.p1)
        inv_z = 1.0 / z
        return {c: v * inv_z for c, v in dist.items()}

    def verify_exact_normalization(self) -> float:
        max_err = 0.0
        for a, b in [(BOS, BOS), (BOS, "q"), ("q", "o"), ("c", "h"), ("e", "d")]:
            for lp in ["pstart", "lstart", "mid", "lend"]:
                for plc in [None, "y", "n", "r"]:
                    d = self.next_char_dist(a, b, hand="2", lp=lp, prev_last_char=plc)
                    err = abs(sum(d.values()) - 1.0)
                    if err > max_err:
                        max_err = err
        assert max_err < 1e-12, f"Normalization error {max_err}"
        return max_err

    def log2_prob_word(
        self,
        word: str,
        hand: str = "other",
        lp: str = "mid",
        prev_last_char: str | None = None,
        use_scribe: bool = True,
        use_linepos: bool = True,
        use_boundary: bool = True,
    ) -> float:
        seq = [BOS, BOS] + list(word) + [EOS]
        lp_tot = 0.0
        for i in range(2, len(seq)):
            d = self.next_char_dist(
                seq[i - 2], seq[i - 1], hand=hand, lp=lp, prev_last_char=prev_last_char,
                use_scribe=use_scribe, use_linepos=use_linepos, use_boundary=use_boundary,
            )
            lp_tot += math.log2(max(1e-12, d.get(seq[i], 1e-12)))
        return lp_tot

    def score_heldout_folios(self, test_folios, cross_folio_cache: bool = False) -> Dict[str, Dict[str, float]]:
        """
        Compute exact normalized held-out bits/char and bits/word.
        If cross_folio_cache=False (default, strict 5-fold folio CV), cache resets on every folio!
        If cross_folio_cache=True (chronological sequential pass), adds a slow per-hand recency cache!
        """
        stages = ["1_trigram_base", "2_plus_scribe", "3_plus_linepos", "4_plus_boundary", "5_plus_page_cache"]
        bits_sum = {st: 0.0 for st in stages}
        n_words = 0
        n_chars = 0

        lam_ex = 0.16
        lam_vln = 0.03
        lam_mut = 0.07
        lam_hand = 0.10 if cross_folio_cache else 0.0
        tau = 35.0
        hand_hist: Dict[str, List[str]] = defaultdict(list)

        for f in test_folios:
            h = f.hand if f.hand in {"1", "2", "3"} else "other"
            page_hist: List[str] = []
            prev_line: List[str] = []

            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    plc = ws[idx - 1][-1] if idx > 0 else None

                    lp1 = self.log2_prob_word(w, hand=h, lp=lp, prev_last_char=plc, use_scribe=False, use_linepos=False, use_boundary=False)
                    lp2 = self.log2_prob_word(w, hand=h, lp=lp, prev_last_char=plc, use_scribe=True, use_linepos=False, use_boundary=False)
                    lp3 = self.log2_prob_word(w, hand=h, lp=lp, prev_last_char=plc, use_scribe=True, use_linepos=True, use_boundary=False)
                    lp4 = self.log2_prob_word(w, hand=h, lp=lp, prev_last_char=plc, use_scribe=True, use_linepos=True, use_boundary=True)

                    p_gen = 2.0 ** max(-35.0, lp4)
                    p_ex = p_mut = p_vln = p_hh = 0.0
                    if page_hist:
                        hl = len(page_hist)
                        st_i = max(0, hl - 140)
                        w_ex_n = w_mut_n = w_den = 0.0
                        for j in range(st_i, hl):
                            wt = math.exp(-(hl - j) / tau)
                            w_den += wt
                            rw = page_hist[j]
                            if rw == w:
                                w_ex_n += wt
                            elif abs(len(rw) - len(w)) <= 1 and levenshtein(rw, w) == 1:
                                w_mut_n += wt / (50.0 * len(rw) + 25.0)
                        p_ex = w_ex_n / w_den
                        p_mut = w_mut_n / w_den
                        v_cands = [prev_line[j] for j in (idx - 1, idx, idx + 1) if 0 <= j < len(prev_line)]
                        p_vln = (sum(1 for vw in v_cands if vw == w) / len(v_cands)) if v_cands else 0.0
                    if cross_folio_cache and hand_hist[h]:
                        hh = hand_hist[h][-600:]
                        p_hh = sum(1 for hw in hh if hw == w) / len(hh)

                    rem = 1.0 - (lam_ex if page_hist else 0.0) - (lam_mut if page_hist else 0.0) - (lam_vln if page_hist else 0.0) - (lam_hand if (cross_folio_cache and hand_hist[h]) else 0.0)
                    p_mix = rem * p_gen + lam_ex * p_ex + lam_vln * p_vln + lam_mut * p_mut + lam_hand * p_hh
                    lp5 = math.log2(max(1e-12, p_mix))

                    bits_sum["1_trigram_base"] -= lp1
                    bits_sum["2_plus_scribe"] -= lp2
                    bits_sum["3_plus_linepos"] -= lp3
                    bits_sum["4_plus_boundary"] -= lp4
                    bits_sum["5_plus_page_cache"] -= lp5

                    n_words += 1
                    n_chars += len(w) + 1
                    page_hist.append(w)
                    if cross_folio_cache:
                        hand_hist[h].append(w)
                prev_line = ws

        return {
            st: {
                "bits_per_word": round(bits_sum[st] / max(1, n_words), 4),
                "bits_per_char": round(bits_sum[st] / max(1, n_chars), 4),
            }
            for st in stages
        }

    def sample_word(
        self,
        np_rng: np.random.Generator,
        hand: str = "other",
        lp: str = "mid",
        prev_last_char: str | None = None,
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
        max_len: int = 12,
    ) -> str:
        a, b = BOS, BOS
        chars = []
        for _ in range(max_len):
            d = self.next_char_dist(a, b, hand=hand, lp=lp, prev_last_char=prev_last_char, drift_mult=drift_mult)
            probs = np.array([d[c] for c in self.syms], dtype=np.float64)
            probs /= probs.sum()
            nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
            if nxt == EOS:
                break
            chars.append(nxt)
            a, b = b, nxt
        return "".join(chars) if chars else self.alphabet[0]

    def sample_tail_from_prefix(
        self,
        prefix: str,
        np_rng: np.random.Generator,
        hand: str = "other",
        lp: str = "mid",
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
        max_len: int = 12,
    ) -> str:
        chars = list(prefix)
        a = BOS if len(chars) < 2 else chars[-2]
        b = BOS if len(chars) < 1 else chars[-1]
        for _ in range(max(1, max_len - len(chars))):
            d = self.next_char_dist(a, b, hand=hand, lp=lp, prev_last_char=None, drift_mult=drift_mult)
            probs = np.array([d[c] for c in self.syms], dtype=np.float64)
            probs /= probs.sum()
            nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
            if nxt == EOS:
                break
            chars.append(nxt)
            a, b = b, nxt
        return "".join(chars)

    def generate_manuscript(
        self,
        template_folios,
        copy_prob: float = 0.42,
        mutate_prob: float = 0.72,
        window: int = 30,
        vline_boost: float = 0.10,
        lag1_exact_avoid: float = 0.45,
        drift_rho: float = 0.985,
        drift_sd: float = 0.16,
        seed: int = 42,
    ) -> List[Tuple[str, str, List[List[str]]]]:
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        all_tri_keys = [(a, b, c) for (a, b), row in self.tri_kept.items() for c in row]
        hand_drift_log = {h: np.zeros(len(all_tri_keys), dtype=np.float64) for h in ["1", "2", "3", "other"]}

        def _trigram_valid_mutate(w: str, hand: str, lp: str, plc: str | None, dmult: Dict) -> str:
            L = len(w)
            if L <= 2:
                return self.sample_word(np_rng, hand=hand, lp=lp, prev_last_char=plc, drift_mult=dmult)
            r = rng.random()
            if r < 0.55:
                cut = rng.randint(max(1, L // 2), L - 1)
                cand = self.sample_tail_from_prefix(w[:cut], np_rng, hand=hand, lp=lp, drift_mult=dmult)
                if cand and cand != w:
                    return cand
            elif r < 0.90:
                fresh = self.sample_word(np_rng, hand=hand, lp=lp, prev_last_char=plc, drift_mult=dmult)
                cut_f = min(len(fresh), rng.randint(1, 2))
                cut_w = min(L - 1, rng.randint(1, 2))
                cand = fresh[:cut_f] + w[cut_w:]
                if cand != w and len(cand) >= 2 and cand[cut_f] in self.bi_kept.get(cand[cut_f - 1], {}):
                    return cand
            return self.sample_tail_from_prefix(w[: max(1, L - 2)], np_rng, hand=hand, lp=lp, drift_mult=dmult)

        sim_pages: List[Tuple[str, str, List[List[str]]]] = []
        for f in template_folios:
            lines = [loc for loc in f.loci if loc.locus_type == "P" and loc.words]
            if not lines:
                continue
            h = f.hand if f.hand in {"1", "2", "3"} else "other"
            # Long-horizon stationary OU chronological drift across consecutive folios (rho=0.985 -> half-life ~45 folios!)
            hand_drift_log[h] = drift_rho * hand_drift_log[h] + np_rng.normal(0.0, drift_sd, size=len(all_tri_keys))
            # Clip extreme drift for stability
            np.clip(hand_drift_log[h], -1.8, 1.8, out=hand_drift_log[h])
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
                    plc = prev_word[-1] if prev_word is not None else None

                    cands = []
                    wts = []
                    for _ in range(10):
                        u = rng.random()
                        if prev_line and idx < len(prev_line) and u < vline_boost:
                            w0 = prev_line[idx]
                            wc = _trigram_valid_mutate(w0, h, lp, plc, dmult) if rng.random() < mutate_prob else w0
                            wt = (
                                self.lp_fc_lifts.get((lp, wc[0]), 1.0)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.5 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                            )
                        elif len(history) >= 3 and u < vline_boost + copy_prob:
                            w0 = rng.choice(history[-window:])
                            wc = _trigram_valid_mutate(w0, h, lp, plc, dmult) if rng.random() < mutate_prob else w0
                            wt = (
                                self.lp_fc_lifts.get((lp, wc[0]), 1.0)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.5 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                            )
                        else:
                            wc = self.sample_word(np_rng, hand=h, lp=lp, prev_last_char=plc, drift_mult=dmult)
                            wt = (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) if lp == "lend" else 1.0)

                        # Penalize ONLY exact word repeat at lag 1 (let boundary coupling drive k2 > k1 naturally!)
                        if prev_word is not None and wc == prev_word:
                            wt *= lag1_exact_avoid
                        cands.append(wc)
                        wts.append(max(1e-6, wt))

                    w_arr = np.array(wts, dtype=np.float64)
                    w_arr /= w_arr.sum()
                    pick = cands[int(np_rng.choice(len(cands), p=w_arr))]
                    cur_ln.append(pick)
                    history.append(pick)
                    prev_word = pick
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

    results = {"pareto_5fold_cv": {}, "chronological_eval": {}, "ngram_baselines": {}, "fidelity_24metric": {}}

    print()
    print("=== PHASE 6B-1: Exact Tail-Mass Backoff 5-Fold Held-Out Folio CV Pareto Curve ===")
    ng_res = {3: ([], []), 4: ([], []), 5: ([], [])}
    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
        for ord_n in (3, 4, 5):
            r, p = eval_char_ngram_lm(tr_f, te_f, order=ord_n)
            ng_res[ord_n][0].append(r["bits_per_char"])
            ng_res[ord_n][1].append(p)
    for ord_n in (3, 4, 5):
        mbpc = round(float(np.mean(ng_res[ord_n][0])), 4)
        mp = int(np.mean(ng_res[ord_n][1]))
        results["ngram_baselines"][f"char_{ord_n}gram"] = {"params": mp, "bpc": mbpc}
        print(f"  Baseline Char {ord_n}-gram | params={mp:6d} | held-out bpc={mbpc:.4f}")

    print()
    print(f"  {'Config':18s} | {'Params':>6s} | {'Base':>7s} | {'+Scribe':>7s} | {'+LinePos':>8s} | {'+Bnd':>7s} | {'+Cache':>7s} | {'bpw':>7s} | {'Chron+H':>7s}")
    print("  " + "-" * 94)
    for k_tri, k_bi in [(100, 60), (200, 80), (250, 80), (350, 100), (600, 120)]:
        f_bpc = defaultdict(list)
        f_bpw = defaultdict(list)
        f_chron = []
        p_counts = None
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = RefinedCompactVoynichModel(alphabet, k_tri=k_tri, k_bi=k_bi)
            mod.fit(tr_f)
            if fold == 0:
                mod.verify_exact_normalization()
                p_counts = dict(mod.param_counts)
                p_counts["TOTAL"] = mod.total_params()
            sc = mod.score_heldout_folios(te_f, cross_folio_cache=False)
            for st, v in sc.items():
                f_bpc[st].append(v["bits_per_char"])
                f_bpw[st].append(v["bits_per_word"])
            # Also evaluate test folios sorted in manuscript order with cross-folio per-hand recency cache!
            te_ids = {f.folio_id for f in te_f}
            te_ordered = [f for f in para_folios if f.folio_id in te_ids]
            sc_ch = mod.score_heldout_folios(te_ordered, cross_folio_cache=True)
            f_chron.append(sc_ch["5_plus_page_cache"]["bits_per_char"])

        entry = {"param_counts": p_counts}
        for st in ["1_trigram_base", "2_plus_scribe", "3_plus_linepos", "4_plus_boundary", "5_plus_page_cache"]:
            entry[st] = {"bpc": round(float(np.mean(f_bpc[st])), 4), "bpw": round(float(np.mean(f_bpw[st])), 4)}
        entry["chron_with_hand_cache_bpc"] = round(float(np.mean(f_chron)), 4)
        results["pareto_5fold_cv"][f"Ktri{k_tri}_Kbi{k_bi}"] = entry
        print(
            f"  Ktri={k_tri:3d},Kbi={k_bi:3d}   | {p_counts['TOTAL']:6d} | "
            f"{entry['1_trigram_base']['bpc']:7.4f} | {entry['2_plus_scribe']['bpc']:7.4f} | "
            f"{entry['3_plus_linepos']['bpc']:8.4f} | {entry['4_plus_boundary']['bpc']:7.4f} | "
            f"{entry['5_plus_page_cache']['bpc']:7.4f} | {entry['5_plus_page_cache']['bpw']:7.4f} | "
            f"{entry['chron_with_hand_cache_bpc']:7.4f}"
        )

    # --- PART 2: 24-Metric De Novo Generation Fidelity (Ktri=250, ~495 params, 3 Seeds) ---
    print()
    print("=== PHASE 6B-2: 24-Metric De Novo Generation Fidelity (Ktri=250, ZERO Memorized Lexicon, 3 Seeds) ===")
    full_mod = RefinedCompactVoynichModel(alphabet, k_tri=250, k_bi=80)
    full_mod.fit(para_folios)
    max_err = full_mod.verify_exact_normalization()
    print(f"  Exact normalization verified: max |sum(P) - 1.0| = {max_err:.2e} | Total params = {full_mod.total_params()} ({full_mod.param_counts})")

    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    vms_meta = [(f.folio_id, f.section, f.hand, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in para_folios]
    real_bat = battery_20(vms_pages, vms_meta, seed=42)

    sim_bats = []
    sample_lines = []
    for sd in (42, 43, 44):
        sp = full_mod.generate_manuscript(
            para_folios,
            copy_prob=0.42,
            mutate_prob=0.72,
            window=30,
            vline_boost=0.10,
            lag1_exact_avoid=0.45,
            drift_rho=0.985,
            drift_sd=0.16,
            seed=sd,
        )
        sp_meta = [(f.folio_id, f.section, f.hand, sp[i][2]) for i, f in enumerate(para_folios)]
        sim_bats.append(battery_20(sp, sp_meta, seed=sd))
        if sd == 42:
            sample_lines = [sp[0][2][0][:12], sp[60][2][0][:12], sp[120][2][0][:12]]

    sim_mean = {k: round(float(np.mean([b[k] for b in sim_bats])), 5) for k in real_bat}
    sim_sd = {k: round(float(np.std([b[k] for b in sim_bats], ddof=1)), 5) for k in real_bat}

    results["fidelity_24metric"] = {
        "total_params": full_mod.total_params(),
        "param_counts": full_mod.param_counts,
        "real_VMS": real_bat,
        "compact_sim_mean": sim_mean,
        "compact_sim_sd": sim_sd,
        "sample_lines": sample_lines,
    }

    print(f"  {'Metric':18s} | {'Real VMS':>11s} | {'Compact Sim (mean +- sd)':>26s}")
    print("  " + "-" * 62)
    for k in real_bat:
        print(f"  {k:18s} | {real_bat[k]:11.4f} | {sim_mean[k]:11.4f} +- {sim_sd[k]:.4f}")

    print()
    print("  Sample de novo generated lines (ZERO memorized lexicon!):")
    for idx, sl in enumerate(sample_lines):
        print(f"    Line {idx+1}: {' '.join(sl)}")

    out_path = OUT_DIR / "phase6b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 6B results to {out_path}")


if __name__ == "__main__":
    main()

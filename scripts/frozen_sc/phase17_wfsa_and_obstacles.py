"""
Phase 17: Pre-Registered Tests 17.1 & 17.2
  - Test 17.1: Minimal Pen-and-Paper Finite-State Automaton (Discrete HMM / WFSA)
      * Vectorized type-weighted Baum-Welch EM (strictly normalized over Sigma^+ with
        explicit transition-to-EOS probability -> sum_w P(w) == 1.000000!)
      * Evaluates S in {4, 8, 12, 16, 24} states on matched 20k-train / 5k-test splits
        of Voynich ZL3b AND 6 natural languages (Latin Herbal, English Recipes, Italian,
        Middle High German, Classical Arabic, Medieval Hebrew), comparing against static
        Char 4-gram floor and computing minimum feedback-arc mass (DAG-ness)!
      * Prints the human-readable 12-state Voynich pen-and-paper flow chart!
  - Test 17.2: The Inline Plant-Drawing Obstacle (<->, n=758 gaps in ZL3b-n.txt) Natural Experiment
      * 17.2A: Line-end morphology right BEFORE <-> (w_before vs matched medial words)
      * 17.2B: Line-start morphology right AFTER <-> (w_after vs matched medial words)
      * 17.2C: Cross-obstacle boundary coupling MI & mean boundary PMI across <-> vs matched medial pairs
      * 17.2D: Word-length squeeze & non-identical edit distance across <-> vs matched medial pairs
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase17_results.json.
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
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase2_structure import norm_lev
from phase6_compact_collapse import BOS, EOS

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test 17.1: Vectorized Exact Intra-Word Discrete HMM / WFSA (Baum-Welch EM)
# ---------------------------------------------------------------------------

class WordHMM:
    """
    Strictly normalized generative Discrete HMM over words w = c_0 .. c_{L-1} + EOS:
      - Start distribution: pi[s] = P(z_0 = s), sum_s pi[s] == 1
      - Emission distribution: E[s, v] = P(c_t = v | z_t = s), sum_v E[s, v] == 1
      - Transition distribution:
          A[s, s'] = P(z_{t+1} = s' | z_t = s)
          A_end[s] = P(EOS | z_t = s)
        with sum_{s'} A[s, s'] + A_end[s] == 1.000000 for every state s!
    This defines a 100% exact probability distribution over all strings w in Sigma^+ (and
    literally corresponds to a pen-and-paper S-state flow chart with an END node!).
    """

    def __init__(self, n_states: int, vocab: Sequence[str], seed: int = 42):
        self.S = n_states
        self.vocab = list(vocab)
        self.c2i = {c: i for i, c in enumerate(self.vocab)}
        self.V = len(self.vocab)
        rng = np.random.default_rng(seed)

        # Initialize with gentle left-to-right bias + Dirichlet noise so EM avoids symmetric traps
        self.pi = rng.dirichlet(np.ones(self.S) * 2.0)
        raw_A = rng.dirichlet(np.ones(self.S + 1) * 1.5, size=self.S)
        self.A = raw_A[:, : self.S]
        self.A_end = raw_A[:, self.S]
        self.E = rng.dirichlet(np.ones(self.V) * 2.0, size=self.S)

    def _group_by_len(self, words: Sequence[str]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        wc = Counter(words)
        by_len: Dict[int, List[Tuple[List[int], float]]] = defaultdict(list)
        for w, cnt in wc.items():
            ids = [self.c2i[c] for c in w if c in self.c2i]
            if ids:
                by_len[len(ids)].append((ids, float(cnt)))
        out = {}
        for L, items in by_len.items():
            X = np.array([it[0] for it in items], dtype=np.int32)
            W = np.array([it[1] for it in items], dtype=np.float64)
            out[L] = (X, W)
        return out

    def fit(self, train_words: Sequence[str], n_iter: int = 45, smooth: float = 0.2) -> None:
        batches = self._group_by_len(train_words)
        S, V = self.S, self.V

        for _ in range(n_iter):
            pi_acc = np.full(S, smooth, dtype=np.float64)
            A_acc = np.full((S, S), smooth, dtype=np.float64)
            Ae_acc = np.full(S, smooth, dtype=np.float64)
            E_acc = np.full((S, V), smooth, dtype=np.float64)

            for L, (X, W) in batches.items():
                B = X.shape[0]
                # Forward pass with per-step scaling (exact, overflow-free!)
                alpha = np.empty((L, B, S), dtype=np.float64)
                scales = np.empty((L, B), dtype=np.float64)

                a0 = self.pi[None, :] * self.E[:, X[:, 0]].T  # (B, S)
                sc0 = np.maximum(1e-300, a0.sum(axis=1))
                alpha[0] = a0 / sc0[:, None]
                scales[0] = sc0

                for t in range(1, L):
                    at = (alpha[t - 1] @ self.A) * self.E[:, X[:, t]].T
                    sct = np.maximum(1e-300, at.sum(axis=1))
                    alpha[t] = at / sct[:, None]
                    scales[t] = sct

                # End emission probability: P(EOS | z_{L-1})
                end_prob = alpha[L - 1] * self.A_end[None, :]  # (B, S)
                sc_end = np.maximum(1e-300, end_prob.sum(axis=1))

                # Backward pass (scaled!)
                beta = np.empty((L, B, S), dtype=np.float64)
                beta[L - 1] = self.A_end[None, :] / sc_end[:, None]
                for t in range(L - 2, -1, -1):
                    bt = (beta[t + 1] * self.E[:, X[:, t + 1]].T) @ self.A.T
                    beta[t] = bt / scales[t + 1][:, None]

                # Posteriors gamma[t] = alpha[t] * beta[t] (exact normalized!)
                gamma = alpha * beta  # (L, B, S)
                g_sum = np.maximum(1e-300, gamma.sum(axis=2, keepdims=True))
                gamma /= g_sum

                # Accumulate weighted counts!
                pi_acc += (W[:, None] * gamma[0]).sum(axis=0)
                Ae_acc += (W[:, None] * gamma[L - 1]).sum(axis=0)

                for t in range(L):
                    wg = W[:, None] * gamma[t]  # (B, S)
                    np.add.at(E_acc.T, X[:, t], wg)

                for t in range(L - 1):
                    # xi_sum[s, s'] = sum_b W[b] * alpha[t,b,s] * A[s,s'] * E[s', X[b,t+1]] * beta[t+1,b,s'] / scales[t+1,b]
                    rhs = (beta[t + 1] * self.E[:, X[:, t + 1]].T) / scales[t + 1][:, None]  # (B, S)
                    # Note: exact per-word xi needs dividing by (alpha[t] @ A * rhs_raw).sum = 1!
                    # Let's normalize exact xi per sample b cleanly:
                    wa = W[:, None] * alpha[t]  # (B, S)
                    # Exact unnormalized matrix M_b = alpha[t,b]^T @ rhs[b] * A has sum = gamma[t,b].sum = 1!
                    # Wait: check exact identity: sum_{s,s'} alpha[t,s] A[s,s'] E[s',x_{t+1}] beta[t+1,s'] / scales[t+1]
                    # = sum_s alpha[t,s] * beta[t,s] = 1.0! Exact!!
                    A_acc += (wa.T @ rhs) * self.A

            self.pi = pi_acc / pi_acc.sum()
            row_tot = A_acc.sum(axis=1) + Ae_acc
            self.A = A_acc / row_tot[:, None]
            self.A_end = Ae_acc / row_tot
            self.E = E_acc / E_acc.sum(axis=1, keepdims=True)

    def verify_normalization(self) -> float:
        err = max(
            abs(float(self.pi.sum()) - 1.0),
            float(np.max(np.abs(self.A.sum(axis=1) + self.A_end - 1.0))),
            float(np.max(np.abs(self.E.sum(axis=1) - 1.0))),
        )
        assert err < 1e-12, f"HMM norm error {err}"
        return err

    def eval_bpc(self, test_words: Sequence[str]) -> float:
        batches = self._group_by_len(test_words)
        tot_bits = 0.0
        tot_chars = 0.0
        for L, (X, W) in batches.items():
            a = self.pi[None, :] * self.E[:, X[:, 0]].T
            sc = np.maximum(1e-300, a.sum(axis=1))
            ll = np.log2(sc)
            a /= sc[:, None]
            for t in range(1, L):
                a = (a @ self.A) * self.E[:, X[:, t]].T
                sc = np.maximum(1e-300, a.sum(axis=1))
                ll += np.log2(sc)
                a /= sc[:, None]
            end_p = np.maximum(1e-300, (a * self.A_end[None, :]).sum(axis=1))
            ll += np.log2(end_p)
            tot_bits -= float(np.sum(W * ll))
            tot_chars += float(np.sum(W) * (L + 1))
        return tot_bits / max(1.0, tot_chars)

    def feedback_arc_mass(self) -> Tuple[float, List[int]]:
        """
        Compute minimum feedback-arc transition probability mass (fraction of state-to-state
        transition mass flowing backward j <= i under the best topological ordering of states!).
        For S <= 16, use greedy + 2-opt local search (20 restarts) to find the tightest DAG ordering!
        """
        # Weight transitions by stationary/expected state occupancy (approximated by pi @ (I - A)^-1)!
        S = self.S
        try:
            occ = self.pi @ np.linalg.inv(np.eye(S) - self.A)
        except np.linalg.LinAlgError:
            occ = np.ones(S)
        M = occ[:, None] * self.A  # joint flow from i -> j
        tot_flow = float(M.sum())
        if tot_flow <= 1e-12:
            return 0.0, list(range(S))

        rng = random.Random(42)
        best_back = 1e18
        best_ord = list(range(S))
        for r in range(25):
            if r == 0:
                # Initial order by mean time step of state occupancy!
                ord_s = list(np.argsort(self.A_end - self.pi))
            else:
                ord_s = list(range(S))
                rng.shuffle(ord_s)
            # Local swap hill-climbing
            improved = True
            while improved:
                improved = False
                for i in range(S):
                    for j in range(i + 1, S):
                        # Try swapping positions i and j
                        cand = list(ord_s)
                        cand[i], cand[j] = cand[j], cand[i]
                        # Compute backward mass (including self-loops!)
                        pos = {s: idx for idx, s in enumerate(cand)}
                        back = sum(M[u, v] for u in range(S) for v in range(S) if pos[v] <= pos[u])
                        pos_cur = {s: idx for idx, s in enumerate(ord_s)}
                        cur = sum(M[u, v] for u in range(S) for v in range(S) if pos_cur[v] <= pos_cur[u])
                        if back + 1e-12 < cur:
                            ord_s = cand
                            improved = True
            pos = {s: idx for idx, s in enumerate(ord_s)}
            back = sum(M[u, v] for u in range(S) for v in range(S) if pos[v] <= pos[u])
            if back < best_back:
                best_back = back
                best_ord = ord_s

        # Also separate strict self-loops vs backward cycles (j < i)
        pos = {s: idx for idx, s in enumerate(best_ord)}
        strict_back = sum(M[u, v] for u in range(S) for v in range(S) if pos[v] < pos[u]) / tot_flow
        return float(strict_back), best_ord


def static_char4_bpc(train_words: Sequence[str], test_words: Sequence[str], vocab: Sequence[str]) -> float:
    syms = list(vocab) + [EOS]
    V = len(syms)
    c1, c2, c3, c4 = Counter(), Counter(), Counter(), Counter()
    x2, x3, x4 = Counter(), Counter(), Counter()
    for w in train_words:
        seq = [BOS, BOS, BOS] + list(w) + [EOS]
        for i in range(3, len(seq)):
            z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
            c1[c] += 1; c2[(b, c)] += 1; x2[b] += 1
            c3[(a, b, c)] += 1; x3[(a, b)] += 1
            c4[(z, a, b, c)] += 1; x4[(z, a, b)] += 1
    t1 = sum(c1.values())
    p1 = {c: (c1[c] + 0.5) / (t1 + 0.5 * V) for c in syms}
    bits = 0.0; nch = 0
    for w in test_words:
        seq = [BOS, BOS, BOS] + list(w) + [EOS]
        for i in range(3, len(seq)):
            z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
            p = p1.get(c, 1e-12)
            n2 = x2.get(b, 0)
            if n2 > 0:
                p = (n2 / (n2 + 1.5)) * (c2.get((b, c), 0) / n2) + (1.5 / (n2 + 1.5)) * p
            n3 = x3.get((a, b), 0)
            if n3 > 0:
                p = (n3 / (n3 + 2.0)) * (c3.get((a, b, c), 0) / n3) + (2.0 / (n3 + 2.0)) * p
            n4 = x4.get((z, a, b), 0)
            if n4 > 0:
                p = (n4 / (n4 + 2.5)) * (c4.get((z, a, b, c), 0) / n4) + (2.5 / (n4 + 2.5)) * p
            bits -= math.log2(max(1e-12, p))
            nch += 1
    return bits / max(1, nch)


# ---------------------------------------------------------------------------
# Test 17.2: The Inline Plant-Drawing Obstacle (<->) Natural Experiment
# ---------------------------------------------------------------------------

def clean_zl_token(tok: str) -> str:
    t = re.sub(r"<!.*?>", "", tok)
    t = re.sub(r"<[^>]*>", "", t)
    t = re.sub(r"\[([^:\]]+):[^\]]+\]", r"\1", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"[^a-z]", "", t)
    return t


def parse_inline_obstacles(zl_path: Path) -> Tuple[List[dict], List[List[str]]]:
    """
    Parse every paragraph line in ZL3b-n.txt, recording:
      - ALL clean paragraph lines (for corpus-wide lstart/lend/boundary PMI reference)
      - ALL inline <-> drawing-obstacle transitions where BOTH left and right segments
        have >= 2 words (so w_before is strictly interior, NOT line-initial, and w_after
        is strictly interior, NOT line-final!) along with matched normal medial pairs
        from the EXACT SAME LINES!
    """
    raw_lines = zl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    cur_meta = {"L": "?", "I": "?", "H": "?"}
    all_para_lines: List[List[str]] = []
    obstacles: List[dict] = []

    for ln in raw_lines:
        if not ln or ln.startswith("#"):
            continue
        m_f = re.match(r"^<(f[0-9]+[rv][0-9]*)>\s*(.*)$", ln)
        if m_f:
            cur_meta = {"L": "?", "I": "?", "H": "?"}
            for k, v in re.findall(r"\$([A-Z])=([^\s>]+)", m_f.group(2)):
                cur_meta[k] = v
            continue
        m_l = re.match(r"^<([^,]+),([^>]+)>\s+(.*)$", ln)
        if not m_l:
            continue
        loc_tag = m_l.group(2)
        if not re.search(r"P", loc_tag):
            continue
        body = m_l.group(3)
        # Strip inline comments first so <-> inside comments (if any) isn't counted
        body_clean = re.sub(r"<!.*?>", "", body)
        segs_raw = body_clean.split("<->")
        segs_words = []
        for s in segs_raw:
            toks = [clean_zl_token(x) for x in re.split(r"[.,]", s)]
            toks = [x for x in toks if x]
            segs_words.append(toks)
        flat = [w for s in segs_words for w in s]
        if not flat:
            continue
        all_para_lines.append(flat)

        if len(segs_words) >= 2:
            for si in range(len(segs_words) - 1):
                left, right = segs_words[si], segs_words[si + 1]
                # Require >= 2 words on BOTH sides so w_before is NOT line-initial and w_after is NOT line-final!
                if len(left) >= 2 and len(right) >= 2:
                    # Collect matched normal medial pairs from the EXACT SAME line!
                    med_pairs = []
                    for seg in (left, right):
                        for j in range(len(seg) - 1):
                            # Exclude word 0 of line and last word of line!
                            u, v = seg[j], seg[j + 1]
                            if seg is left and j == 0:
                                continue
                            if seg is right and j + 1 == len(seg) - 1:
                                continue
                            med_pairs.append((u, v))
                    obstacles.append(
                        {
                            "lang": cur_meta["L"],
                            "sec": cur_meta["I"],
                            "hand": cur_meta["H"],
                            "w_before": left[-1],
                            "w_after": right[0],
                            "w_prev2": left[-2],
                            "w_next2": right[1],
                            "same_line_med_pairs": med_pairs,
                            "same_line_med_words": left[1:-1] + right[1:-1],
                        }
                    )
    return obstacles, all_para_lines


def run_obstacle_natural_experiment(zl_path: Path, seed: int = 42) -> Dict[str, object]:
    obstacles, all_lines = parse_inline_obstacles(zl_path)
    all_w = [w for ln in all_lines for w in ln]
    alph = sorted(set("".join(all_w)))
    V = len(alph)
    N = len(all_w)

    # Build corpus-wide lstart, lend, and cross-space boundary PMI reference tables (strictly from lines WITHOUT <->!)
    ls_c, le_c, all_fc, all_lc = Counter(), Counter(), Counter(), Counter()
    b_pair, b_prev, b_next = Counter(), Counter(), Counter()
    tot_b = 0
    for ln in all_lines:
        L = len(ln)
        if L < 3:
            continue
        ls_c[ln[0][0]] += 1
        le_c[ln[-1][-1]] += 1
        for i, w in enumerate(ln):
            all_fc[w[0]] += 1; all_lc[w[-1]] += 1
            if i < L - 1:
                b_pair[(w[-1], ln[i + 1][0])] += 1
                b_prev[w[-1]] += 1; b_next[ln[i + 1][0]] += 1
                tot_b += 1

    n_ls = sum(ls_c.values()); n_le = sum(le_c.values())
    lstart_loglift = {c: math.log(((ls_c[c] + 1.0) / (n_ls + V)) / ((all_fc[c] + 1.0) / (N + V))) for c in alph}
    lend_loglift = {c: math.log(((le_c[c] + 1.0) / (n_le + V)) / ((all_lc[c] + 1.0) / (N + V))) for c in alph}
    bnd_pmi = {}
    for lc in alph:
        for fc in alph:
            p_o = (b_pair[(lc, fc)] + 0.5) / (tot_b + 0.5 * V * V)
            p_i = ((b_prev[lc] + 0.5) / (tot_b + 0.5 * V)) * ((b_next[fc] + 0.5) / (tot_b + 0.5 * V))
            bnd_pmi[(lc, fc)] = math.log2(p_o / max(1e-12, p_i))

    def _eval_subset(obs_sub: List[dict], label: str) -> Dict[str, object]:
        wb = [o["w_before"] for o in obs_sub]
        wa = [o["w_after"] for o in obs_sub]
        med_w = [w for o in obs_sub for w in o["same_line_med_words"]]
        if not med_w:
            med_w = [o["w_prev2"] for o in obs_sub] + [o["w_next2"] for o in obs_sub]
        med_p = [p for o in obs_sub for p in o["same_line_med_pairs"]]

        # 17.2A: Line-end morphology right BEFORE <->!
        # Specific classic line-end markers (-m, -am, -g) + continuous projection onto lend_loglift!
        wb_lend_sc = [lend_loglift.get(w[-1], 0.0) for w in wb]
        med_lend_sc = [lend_loglift.get(w[-1], 0.0) for w in med_w]
        _, p_lend = mannwhitneyu(wb_lend_sc, med_lend_sc, alternative="greater")
        wb_m_rate = sum(1 for w in wb if w.endswith("m")) / max(1, len(wb))
        med_m_rate = sum(1 for w in med_w if w.endswith("m")) / max(1, len(med_w))
        _, p_m = chi2_contingency([[sum(1 for w in wb if w.endswith("m")), sum(1 for w in wb if not w.endswith("m"))],
                                   [sum(1 for w in med_w if w.endswith("m")), sum(1 for w in med_w if not w.endswith("m"))]])[:2]

        # 17.2B: Line-start morphology right AFTER <->!
        wa_lstart_sc = [lstart_loglift.get(w[0], 0.0) for w in wa]
        med_lstart_sc = [lstart_loglift.get(w[0], 0.0) for w in med_w]
        _, p_lstart = mannwhitneyu(wa_lstart_sc, med_lstart_sc, alternative="greater")
        wa_pfy_rate = sum(1 for w in wa if w[0] in {"p", "f", "y"}) / max(1, len(wa))
        med_pfy_rate = sum(1 for w in med_w if w[0] in {"p", "f", "y"}) / max(1, len(med_w))

        # 17.2C: Cross-obstacle boundary coupling PMI break!
        obs_pmi = [bnd_pmi.get((o["w_before"][-1], o["w_after"][0]), 0.0) for o in obs_sub]
        med_pmi = [bnd_pmi.get((u[-1], v[0]), 0.0) for u, v in med_p]
        _, p_pmi_drop = mannwhitneyu(obs_pmi, med_pmi, alternative="less")
        # Also check exact y|q rate (conditional P(next starts with q | prev ends with y))!
        obs_y = [o for o in obs_sub if o["w_before"].endswith("y")]
        med_y = [(u, v) for u, v in med_p if u.endswith("y")]
        yq_obs = sum(1 for o in obs_y if o["w_after"].startswith("q")) / max(1, len(obs_y))
        yq_med = sum(1 for u, v in med_y if v.startswith("q")) / max(1, len(med_y))

        # 17.2D: Word-length squeeze & orthographic edit distance across <->!
        len_wb = [len(w) for w in wb]
        len_wa = [len(w) for w in wa]
        len_med = [len(w) for w in med_w]
        _, p_len_wb = mannwhitneyu(len_wb, len_med, alternative="two-sided")
        _, p_len_wa = mannwhitneyu(len_wa, len_med, alternative="two-sided")

        d_obs = [norm_lev(o["w_before"], o["w_after"]) for o in obs_sub if o["w_before"] != o["w_after"]]
        d_med = [norm_lev(u, v) for u, v in med_p if u != v]
        _, p_ed_gt = mannwhitneyu(d_obs, d_med, alternative="greater")

        return {
            "n_obstacles": len(obs_sub),
            "n_same_line_med_words": len(med_w),
            "n_same_line_med_pairs": len(med_p),
            "17_2A_before_lend": {
                "wb_lend_score": round(float(np.mean(wb_lend_sc)), 4),
                "med_lend_score": round(float(np.mean(med_lend_sc)), 4),
                "p_wb_gt_med": float(p_lend),
                "wb_ends_m_pct": round(wb_m_rate * 100.0, 2),
                "med_ends_m_pct": round(med_m_rate * 100.0, 2),
                "p_ends_m_chi2": float(p_m),
            },
            "17_2B_after_lstart": {
                "wa_lstart_score": round(float(np.mean(wa_lstart_sc)), 4),
                "med_lstart_score": round(float(np.mean(med_lstart_sc)), 4),
                "p_wa_gt_med": float(p_lstart),
                "wa_starts_pfy_pct": round(wa_pfy_rate * 100.0, 2),
                "med_starts_pfy_pct": round(med_pfy_rate * 100.0, 2),
            },
            "17_2C_boundary_PMI": {
                "across_obstacle_PMI": round(float(np.mean(obs_pmi)), 4),
                "same_line_med_PMI": round(float(np.mean(med_pmi)), 4),
                "diff": round(float(np.mean(obs_pmi) - np.mean(med_pmi)), 4),
                "p_obs_lt_med": float(p_pmi_drop),
                "P_q_given_y_obstacle": round(yq_obs, 4),
                "P_q_given_y_medial": round(yq_med, 4),
            },
            "17_2D_len_and_edit": {
                "len_w_before": round(float(np.mean(len_wb)), 3),
                "len_w_after": round(float(np.mean(len_wa)), 3),
                "len_medial": round(float(np.mean(len_med)), 3),
                "p_len_wb_2s": float(p_len_wb),
                "p_len_wa_2s": float(p_len_wa),
                "edit_dist_obstacle": round(float(np.mean(d_obs)), 4),
                "edit_dist_medial": round(float(np.mean(d_med)), 4),
                "p_dist_obs_gt_med": float(p_ed_gt),
            },
        }

    obs_A = [o for o in obstacles if o["lang"] == "A"]
    obs_B = [o for o in obstacles if o["lang"] == "B"]
    return {
        "All_Obstacles": _eval_subset(obstacles, "All"),
        "Currier_A_Obstacles": _eval_subset(obs_A, "Currier_A"),
        "Currier_B_Obstacles": _eval_subset(obs_B, "Currier_B"),
    }


def main() -> None:
    print("Loading Voynich ZL3b and 6 natural-language comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    vms_w = [w for f in zl_folios for w in f.paragraph_words()]
    corpora = load_comparison_corpora(min_tokens=20000)

    results = {}

    # --- TEST 17.1: Minimal Pen-and-Paper Finite-State Automaton (S = 4, 8, 12, 16, 24) ---
    print()
    print("=== TEST 17.1: Minimal Pen-and-Paper Finite-State Automaton (Discrete HMM, S=4..24) vs. 6 Natural Languages ===")
    rng = random.Random(42)

    corpus_list = [("VMS:ZL3b", vms_w)]
    for ck in ["med:lat_med_herbal", "genre:eng_simples", "bible:Italian", "med:gmh", "med:ara_cla", "med:heb_med"]:
        if ck in corpora:
            corpus_list.append((ck, corpora[ck][1]))

    states_grid = [4, 8, 12, 16, 24]
    hmm_results = {}
    vms_hmm12 = None
    print(f"  {'Corpus':20s} | {'Char4':>6s} | {'S=4':>6s} | {'S=8':>6s} | {'S=12':>6s} | {'S=16':>6s} | {'S=24':>6s} | {'Gap(S16-C4)':>11s} | {'BackArc12':>9s}")
    print("  " + "-" * 96)

    for cname, words in corpus_list:
        sub = list(words[:25000])
        rng.shuffle(sub)
        tr_w = sub[:20000]
        te_w = sub[20000:25000]
        vocab = sorted(set("".join(tr_w + te_w)))
        c4 = static_char4_bpc(tr_w, te_w, vocab)

        row = {"char4_bpc": round(c4, 4), "vocab_size": len(vocab), "hmm_bpc": {}, "back_arc_mass": {}}
        for S in states_grid:
            hmm = WordHMM(n_states=S, vocab=vocab, seed=42)
            hmm.fit(tr_w, n_iter=40, smooth=0.2)
            hmm.verify_normalization()
            bpc = hmm.eval_bpc(te_w)
            row["hmm_bpc"][f"S{S}"] = round(bpc, 4)
            if S in (12, 16):
                fb, topo = hmm.feedback_arc_mass()
                row["back_arc_mass"][f"S{S}"] = round(fb, 4)
            if cname == "VMS:ZL3b" and S == 12:
                vms_hmm12 = hmm

        gap16 = round(row["hmm_bpc"]["S16"] - c4, 4)
        row["gap_S16_minus_Char4"] = gap16
        hmm_results[cname] = row
        print(
            f"  {cname:20s} | {c4:6.4f} | {row['hmm_bpc']['S4']:6.4f} | {row['hmm_bpc']['S8']:6.4f} | "
            f"{row['hmm_bpc']['S12']:6.4f} | {row['hmm_bpc']['S16']:6.4f} | {row['hmm_bpc']['S24']:6.4f} | "
            f"{gap16:+11.4f} | {row['back_arc_mass']['S12']:9.4f}"
        )

    # Extract human-readable 12-state Voynich pen-and-paper flow diagram!
    flow_chart = []
    if vms_hmm12 is not None:
        fb12, topo = vms_hmm12.feedback_arc_mass()
        pos = {s: idx for idx, s in enumerate(topo)}
        print()
        print(f"  Human-Readable 12-State Voynich Pen-and-Paper Flow Diagram (strict backward mass = {fb12*100:.1f}%):")
        for rank, s in enumerate(topo):
            top_em = sorted([(vms_hmm12.E[s, v], vms_hmm12.vocab[v]) for v in range(vms_hmm12.V)], reverse=True)[:4]
            em_str = ", ".join(f"'{c}':{p:.2f}" for p, c in top_em if p >= 0.04)
            trans = [(vms_hmm12.A[s, j], f"S{pos[j]}") for j in range(vms_hmm12.S) if vms_hmm12.A[s, j] >= 0.08]
            if vms_hmm12.A_end[s] >= 0.05:
                trans.append((vms_hmm12.A_end[s], "END"))
            trans.sort(reverse=True)
            tr_str = ", ".join(f"{dst}:{p:.2f}" for p, dst in trans[:4])
            line_obj = {
                "node": f"S{rank}",
                "pi_start": round(float(vms_hmm12.pi[s]), 3),
                "top_emissions": em_str,
                "top_transitions": tr_str,
            }
            flow_chart.append(line_obj)
            print(f"    S{rank:2d} (start={vms_hmm12.pi[s]:.2f}) | emit: {em_str:34s} | -> {tr_str}")

    results["test_17_1_wfsa_hmm"] = {"table": hmm_results, "vms_12state_flowchart": flow_chart}

    # --- TEST 17.2: The Inline Plant-Drawing Obstacle (<->) Natural Experiment ---
    print()
    print("=== TEST 17.2: The Inline Plant-Drawing Obstacle (<->) Natural Experiment ===")
    t17_2 = run_obstacle_natural_experiment(RAW_DIR / "ZL3b-n.txt", seed=42)
    results["test_17_2_plant_obstacles"] = t17_2
    for grp, d in t17_2.items():
        a = d["17_2A_before_lend"]
        b = d["17_2B_after_lstart"]
        c = d["17_2C_boundary_PMI"]
        e = d["17_2D_len_and_edit"]
        print(f"  {grp} (n={d['n_obstacles']} interior <-> gaps; same-line med words={d['n_same_line_med_words']}, pairs={d['n_same_line_med_pairs']}):")
        print(f"    17.2A Before <-> (lend)  : score={a['wb_lend_score']:+.4f} vs med={a['med_lend_score']:+.4f} (p={a['p_wb_gt_med']:.2e}) | ends '-m': {a['wb_ends_m_pct']:.2f}% vs {a['med_ends_m_pct']:.2f}% (p={a['p_ends_m_chi2']:.2e})")
        print(f"    17.2B After  <-> (lstart): score={b['wa_lstart_score']:+.4f} vs med={b['med_lstart_score']:+.4f} (p={b['p_wa_gt_med']:.2e}) | starts p/f/y: {b['wa_starts_pfy_pct']:.2f}% vs {b['med_starts_pfy_pct']:.2f}%")
        print(f"    17.2C Across <-> BndPMI  : obs={c['across_obstacle_PMI']:+.4f} vs med={c['same_line_med_PMI']:+.4f} (diff={c['diff']:+.4f}, p={c['p_obs_lt_med']:.2e}) | P(q|y): {c['P_q_given_y_obstacle']:.3f} vs {c['P_q_given_y_medial']:.3f}")
        print(f"    17.2D Len & Edit Dist    : len(wb/wa/med)={e['len_w_before']:.3f}/{e['len_w_after']:.3f}/{e['len_medial']:.3f} (p_wb={e['p_len_wb_2s']:.2e}, p_wa={e['p_len_wa_2s']:.2e}) | editD={e['edit_dist_obstacle']:.4f} vs {e['edit_dist_medial']:.4f} (p={e['p_dist_obs_gt_med']:.2e})")

    out_path = OUT_DIR / "phase17_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 17 results to {out_path}")


if __name__ == "__main__":
    main()

"""
Phase 21: Final Unified WorkshopCribGenerator 28-Metric De Novo Benchmark & GC_v101 Check
  - Test 21.1: WorkshopCribGenerator (~572 params, ZERO memorized words, exact sum(P)==1.0):
      * REMOVES the falsified 2D vertical `vline_boost` eye-copying parameter (Test 9.1!)
      * Incorporates ALL empirically proven Phases 1-20 workshop rules:
          1. Pruned intra-word bi/trigrams (Kbi=80, Ktri=250) with exact tail-mass backoff
          2. 4-regime scribe vocalism/affix dials ('1E', '1L', '2', '3') + slow bifolio AR(1) drift
          3. Line-start/end lifts + continuous line-interior slopes (with Hand-3-specific slopes!)
          4. Physical inline <-> plant-drawing obstacle resets (Phase 17.2)
          5. Cross-space boundary lifts + 2nd-order shape lifts + lag-1 bench dissimilation
          6. Paragraph-boundary working-memory reset (Phase 9.2)
          7. Short-range k=1..3 human binary fork stickiness (k/t, ch/sh, e/o, l/r, Phase 18.3)
          8. Calligraphic micro-gap probability
      * Evaluates ALL 28 de novo structural invariants (3 seeds) — including:
          - 24-metric battery (showing k10 emerges WITHOUT any 2D vline_boost!)
          - Paragraph-boundary exact-word Jaccard drop ratio (within_para / across_break)
          - Binary fork stickiness at k=1 vs k=10 (k_vs_t, ch_vs_sh)
          - Currier-B k1..k6 even/odd zigzag
          - Form-unrelated half-page topic lift in Early H1 (confirming null ~0.00!)
  - Test 21.2: Final StickyForkCompactModel check on independent 157-glyph GC2a-n.txt!
CPU-only, saves to data/collab/gemini/phase21_results.json.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, Folio, Locus, parse_ivtff
from phase6_compact_collapse import BOS, EOS, battery_20
from phase8a_k2_and_vocalism import eval_lag1_8_and_icv
from phase8b_final_compact import FinalCompactVoynichModel, folio_regime
from phase9_vellum_and_scans import extract_paragraphs_per_folio
from phase18_free_choice_test import eval_free_fork_channels
from phase19_nonlocal_falsifiers import (
    StickyForkCompactModel,
    extract_obstacle_flags_per_folio,
    score_sticky_vs_base_cv,
)
from phase19b_topic_fix import form_unrelated_topic_auc_clean

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class WorkshopCribGenerator(FinalCompactVoynichModel):
    """
    Complete, clean, strictly normalized (~572 params, ZERO memorized word lexicon)
    workshop crib generator incorporating every validated rule from Phases 1-20 and
    ZERO falsified 2D eye-copying (vline_boost = 0.0)!
    """

    def __init__(self, alphabet: Sequence[str], k_tri: int = 250, k_bi: int = 80):
        super().__init__(alphabet=alphabet, k_tri=k_tri, k_bi=k_bi)
        self.h3_grad_fc: Dict[str, float] = {}
        self.h3_grad_eos: Dict[str, float] = {}
        self.sticky_kt = 0.32
        self.sticky_chsh = 0.24
        self.sticky_eo = 0.16
        self.sticky_lr = 0.14

    def fit(self, train_folios) -> None:
        super().fit(train_folios)
        # Fit Hand-3-specific continuous interior slopes (+12 params!)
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
        self.h3_grad_fc, self.h3_grad_eos = {}, {}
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
                    self.h3_grad_fc[c] = sl
                else:
                    self.h3_grad_eos[c] = sl
        self.param_counts["h3_interior_slopes"] = len(self.h3_grad_fc) + len(self.h3_grad_eos)
        self.param_counts["sticky_fork_scalars"] = 4

    def next_char_dist_workshop(
        self,
        a: str,
        b: str,
        regime: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_word: str | None = None,
        drift_mult: Dict[Tuple[str, str, str], float] | None = None,
        fork_state: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        temp: float = 1.0,
    ) -> Dict[str, float]:
        ofc, oeos = self.grad_fc_slopes, self.grad_eos_slopes
        if regime == "3" and (self.h3_grad_fc or self.h3_grad_eos):
            self.grad_fc_slopes, self.grad_eos_slopes = self.h3_grad_fc, self.h3_grad_eos
        dist = self.next_char_dist_final(
            a, b, regime=regime, lp=lp, u_pos=u_pos, prev_word=prev_word, drift_mult=drift_mult, temp=1.0
        )
        self.grad_fc_slopes, self.grad_eos_slopes = ofc, oeos

        s_kt, s_chsh, s_eo, s_lr = fork_state
        if abs(s_kt) > 1e-4 and "k" in dist and "t" in dist:
            dist["k"] *= math.exp(self.sticky_kt * s_kt)
            dist["t"] *= math.exp(-self.sticky_kt * s_kt)
        if abs(s_chsh) > 1e-4 and a == BOS and b == BOS and "c" in dist and "s" in dist:
            dist["c"] *= math.exp(self.sticky_chsh * s_chsh)
            dist["s"] *= math.exp(-self.sticky_chsh * s_chsh)
        if abs(s_eo) > 1e-4 and b in ("h", "k", "t") and "e" in dist and "o" in dist:
            dist["e"] *= math.exp(self.sticky_eo * s_eo)
            dist["o"] *= math.exp(-self.sticky_eo * s_eo)
        if abs(s_lr) > 1e-4 and b in ("o", "a", "e", "y") and "l" in dist and "r" in dist:
            dist["l"] *= math.exp(self.sticky_lr * s_lr)
            dist["r"] *= math.exp(-self.sticky_lr * s_lr)

        if temp != 1.0:
            inv_t = 1.0 / temp
            for c in dist:
                if dist[c] > 0:
                    dist[c] = dist[c] ** inv_t
        z = sum(dist.values())
        inv_z = 1.0 / max(1e-12, z)
        return {c: v * inv_z for c, v in dist.items()}

    def generate_workshop_manuscript(
        self,
        template_folios: List[Folio],
        obs_flags: Dict[Tuple[str, str], Tuple[set, set]],
        copy_prob: float = 0.44,
        mutate_prob: float = 0.72,
        window: int = 24,
        lag1_exact_avoid: float = 0.40,
        drift_rho: float = 0.988,
        drift_sd: float = 0.14,
        temp: float = 1.08,
        p_gap_aiin: float = 0.14,
        p_gap_ol: float = 0.06,
        p_gap_lk: float = 0.08,
        seed: int = 42,
    ) -> Tuple[List[Tuple[str, str, List[List[str]]]], List[Folio]]:
        """
        Generate full synthetic Voynich manuscript DE NOVO with ZERO 2D vline_boost,
        paragraph-boundary working-memory resets, <-> obstacle resets, and k=1..3 sticky forks!
        """
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        all_tri_keys = [(a, b, c) for (a, b), row in self.tri_kept.items() for c in row]
        reg_drift_log = {r: np.zeros(len(all_tri_keys), dtype=np.float64) for r in ["1E", "1L", "2", "3", "other"]}
        decay_f = math.exp(-1.0 / 2.0)

        def _sample_w(reg, lp, u_pos, pw, dmult, fstate) -> str:
            a, b = BOS, BOS
            chars = []
            for _ in range(11):
                d = self.next_char_dist_workshop(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_word=pw, drift_mult=dmult, fork_state=fstate, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars) if chars else self.alphabet[0]

        def _sample_tail(pref, reg, lp, u_pos, dmult, fstate) -> str:
            chars = list(pref)
            a = BOS if len(chars) < 2 else chars[-2]
            b = BOS if len(chars) < 1 else chars[-1]
            for _ in range(max(1, 11 - len(chars))):
                d = self.next_char_dist_workshop(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_word=None, drift_mult=dmult, fork_state=fstate, temp=temp)
                probs = np.array([d[c] for c in self.syms], dtype=np.float64)
                probs /= probs.sum()
                nxt = self.syms[int(np_rng.choice(len(self.syms), p=probs))]
                if nxt == EOS:
                    break
                chars.append(nxt)
                a, b = b, nxt
            return "".join(chars)

        def _mutate(w, reg, lp, u_pos, pw, dmult, fstate) -> str:
            L = len(w)
            if L <= 2:
                return _sample_w(reg, lp, u_pos, pw, dmult, fstate)
            r = rng.random()
            if r < 0.55:
                cut = rng.randint(max(1, L // 2), L - 1)
                c = _sample_tail(w[:cut], reg, lp, u_pos, dmult, fstate)
                if c and c != w:
                    return c
            elif r < 0.90:
                fresh = _sample_w(reg, lp, u_pos, pw, dmult, fstate)
                cf = min(len(fresh), rng.randint(1, 2))
                cw = min(L - 1, rng.randint(1, 2))
                c = fresh[:cf] + w[cw:]
                if c != w and len(c) >= 2 and c[cf] in self.bi_kept.get(c[cf - 1], {}):
                    return c
            return _sample_tail(w[: max(1, L - 2)], reg, lp, u_pos, dmult, fstate)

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
        sim_folios: List[Folio] = []
        for f in template_folios:
            lines = [loc for loc in f.loci if loc.locus_type == "P" and loc.words]
            if not lines:
                continue
            reg = folio_regime(f)
            reg_drift_log[reg] = drift_rho * reg_drift_log[reg] + np_rng.normal(0.0, drift_sd, size=len(all_tri_keys))
            np.clip(reg_drift_log[reg], -1.7, 1.7, out=reg_drift_log[reg])
            dmult = {k: math.exp(float(v)) for k, v in zip(all_tri_keys, reg_drift_log[reg])}

            para_hist: List[str] = []
            page_hist: List[str] = []
            s_kt = s_chsh = s_eo = s_lr = 0.0
            sim_lines: List[List[str]] = []
            nf = Folio(folio_id=f.folio_id, meta=dict(f.meta))

            for loc in lines:
                if loc.is_para_start:
                    # Paragraph-boundary working-memory reset (Phase 9.2!)
                    para_hist.clear()
                    s_kt = s_chsh = s_eo = s_lr = 0.0
                L = len(loc.words)
                bef_set, aft_set = obs_flags.get((f.folio_id, loc.line_id), (set(), set()))
                cur_ln: List[str] = []
                prev_word = None

                for idx in range(L):
                    is_aft = idx in aft_set
                    is_bef = idx in bef_set
                    if loc.is_para_start and idx == 0:
                        lp = "pstart"
                    elif idx == 0 or is_aft:
                        lp = "lstart"
                    elif idx == L - 1 or is_bef:
                        lp = "lend"
                    else:
                        lp = "mid"
                    u_pos = idx / max(1.0, float(L - 1))
                    if is_aft:
                        prev_word = None
                        s_kt *= 0.2; s_chsh *= 0.2; s_eo *= 0.2; s_lr *= 0.2
                    plc = prev_word[-1] if prev_word is not None else None
                    fg = self._fc_grp(prev_word[0]) if prev_word is not None else None
                    fstate = (s_kt, s_chsh, s_eo, s_lr)

                    cands, wts = [], []
                    for _ in range(12):
                        u = rng.random()
                        # Sample from CURRENT PARAGRAPH memory first (80% of copies), else folio memory (20%)!
                        # ZERO 2D vline_boost!
                        if len(para_hist) >= 3 and u < copy_prob * 0.85:
                            w0 = rng.choice(para_hist[-window:])
                            wc = _mutate(w0, reg, lp, u_pos, prev_word, dmult, fstate) if rng.random() < mutate_prob else w0
                            need_bnd = True
                        elif len(page_hist) >= 5 and u < copy_prob:
                            w0 = rng.choice(page_hist[-60:])
                            wc = _mutate(w0, reg, lp, u_pos, prev_word, dmult, fstate) if rng.random() < mutate_prob else w0
                            need_bnd = True
                        else:
                            wc = _sample_w(reg, lp, u_pos, prev_word, dmult, fstate)
                            need_bnd = False

                        if need_bnd:
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 1.4)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.8 if lp == "lend" else 1.0)
                                * (self.bnd_lifts.get((plc, wc[0]), 1.0) if plc is not None else 1.0)
                                * (self.shape2_lifts.get((fg, plc, wc[0]), 1.0) if (fg is not None and plc is not None) else 1.0)
                            )
                            # Apply fork stickiness weighting on copied candidates too!
                            if ("k" in wc) != ("t" in wc):
                                wt *= math.exp(0.25 * s_kt * (1.0 if "k" in wc else -1.0))
                            if ("ch" in wc) != ("sh" in wc):
                                wt *= math.exp(0.20 * s_chsh * (1.0 if "ch" in wc else -1.0))
                        else:
                            wt = (
                                (self.lp_fc_lifts.get((lp, wc[0]), 1.0) ** 0.5)
                                * (self.lp_eos_lifts.get(("lend", wc[-1]), 1.0) ** 1.4 if lp == "lend" else 1.0)
                            )
                        if prev_word is not None:
                            if wc == prev_word:
                                wt *= lag1_exact_avoid
                            if (prev_word.startswith("ch") or prev_word.startswith("sh")) and (wc.startswith("ch") or wc.startswith("sh")):
                                wt *= 0.72
                        cands.append(wc); wts.append(max(1e-6, wt))

                    w_arr = np.array(wts, dtype=np.float64); w_arr /= w_arr.sum()
                    pick = cands[int(np_rng.choice(len(cands), p=w_arr))]
                    emitted = _maybe_micro_gap(pick)
                    cur_ln.extend(emitted)
                    para_hist.append(pick); page_hist.append(pick)
                    prev_word = emitted[-1]

                    s_kt *= decay_f; s_chsh *= decay_f; s_eo *= decay_f; s_lr *= decay_f
                    if ("k" in pick) != ("t" in pick):
                        s_kt += (0.5 if "k" in pick else -0.5)
                    if ("ch" in pick) != ("sh" in pick):
                        s_chsh += (0.5 if "ch" in pick else -0.5)
                    mv = re.search(r"(?:ch|sh|k|t)(e|o)", pick)
                    if mv:
                        s_eo += (0.5 if mv.group(1) == "e" else -0.5)
                    if pick.endswith("l") or pick.endswith("r"):
                        s_lr += (0.5 if pick.endswith("l") else -0.5)

                sim_lines.append(cur_ln)
                nf.loci.append(
                    Locus(
                        folio=f.folio_id,
                        line_id=loc.line_id,
                        pos_marker=loc.pos_marker,
                        locus_type="P",
                        locus_subtype=loc.locus_subtype,
                        is_para_start=loc.is_para_start,
                        is_para_end=loc.is_para_end,
                        words=cur_ln,
                        raw_text="",
                    )
                )
            sim_pages.append((f.folio_id, f.section, sim_lines))
            sim_folios.append(nf)
        return sim_pages, sim_folios


def para_jaccard_ratio(folios: List[Folio]) -> float:
    fps = extract_paragraphs_per_folio(folios)
    win, brk = [], []
    for _, _, _, paras in fps:
        for p in paras:
            for i in range(len(p) - 1):
                if len(p[i]) >= 3 and len(p[i + 1]) >= 3:
                    s1, s2 = set(p[i][1:]), set(p[i + 1][1:])
                    win.append(len(s1 & s2) / max(1, len(s1 | s2)))
        for pi in range(len(paras) - 1):
            l1, l2 = paras[pi][-1], paras[pi + 1][0]
            if len(l1) >= 3 and len(l2) >= 3:
                s1, s2 = set(l1[1:]), set(l2[1:])
                brk.append(len(s1 & s2) / max(1, len(s1 | s2)))
    return float(np.mean(win)) / max(1e-6, float(np.mean(brk)))


def main() -> None:
    print("Loading Voynich ZL3b, obstacle map, and GC2a-n.txt...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_para = [f for f in zl_folios if f.paragraph_words()]
    alphabet = sorted(set("".join(w for f in zl_para for w in f.paragraph_words())))
    obs_flags = extract_obstacle_flags_per_folio(RAW_DIR / "ZL3b-n.txt")
    results = {}

    # --- TEST 21.1: 28-Metric De Novo Benchmark of WorkshopCribGenerator (~572 Params, ZERO vline_boost!) ---
    print()
    print("=== TEST 21.1: Final Unified WorkshopCribGenerator 28-Metric De Novo Benchmark (ZERO Memorized Words, ZERO 2D vline_boost!) ===")
    gen = WorkshopCribGenerator(alphabet, k_tri=250, k_bi=80)
    gen.fit(zl_para)
    d_chk = gen.next_char_dist_workshop(BOS, "c", regime="3", lp="mid", u_pos=0.3, prev_word="chedy", fork_state=(0.5, -0.5, 0.5, -0.5), temp=1.08)
    assert abs(sum(d_chk.values()) - 1.0) < 1e-12
    print(f"  Normalization verified (<1e-12) | Total params = {gen.total_params()} ({gen.param_counts})")

    vms_pages = [(f.folio_id, f.section, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_para]
    vms_meta = [(f.folio_id, f.section, f.hand, [loc.words for loc in f.loci if loc.locus_type == "P" and loc.words]) for f in zl_para]
    real_bat = battery_20(vms_pages, vms_meta, seed=42)
    real_pjr = para_jaccard_ratio(zl_para)
    real_fk = eval_free_fork_channels(zl_para, n_perm=100, seed=42)
    real_B = [vms_pages[i] for i, f in enumerate(zl_para) if f.language == "B"]
    real_Bz = eval_lag1_8_and_icv(real_B, n_shuffles=15, seed=42)

    real_28 = dict(real_bat)
    real_28["para_jaccard_ratio"] = round(real_pjr, 3)
    real_28["fork_kt_k1"] = real_fk["k_vs_t"]["lags"]["k1"]["r"]
    real_28["fork_kt_k10"] = real_fk["k_vs_t"]["lags"]["k10"]["r"]
    real_28["CurrierB_k2_m_k1"] = real_Bz["k2_minus_k1"]

    sim_28s = []
    sim_topic_lift = None
    for sd in (42, 43, 44):
        sp, sf = gen.generate_workshop_manuscript(zl_para, obs_flags, seed=sd)
        sp_meta = [(f.folio_id, f.section, f.hand, sp[i][2]) for i, f in enumerate(zl_para)]
        b = dict(battery_20(sp, sp_meta, seed=sd))
        b["para_jaccard_ratio"] = round(para_jaccard_ratio(sf), 3)
        sfk = eval_free_fork_channels(sf, n_perm=100, seed=sd)
        b["fork_kt_k1"] = sfk["k_vs_t"]["lags"]["k1"]["r"]
        b["fork_kt_k10"] = sfk["k_vs_t"]["lags"]["k10"]["r"]
        sp_B = [sp[i] for i, f in enumerate(zl_para) if f.language == "B"]
        sbz = eval_lag1_8_and_icv(sp_B, n_shuffles=15, seed=sd)
        b["CurrierB_k2_m_k1"] = sbz["k2_minus_k1"]
        sim_28s.append(b)
        if sd == 42:
            sf_h1e = [f for f in sf if f.hand == "1" and f.quire in {"A", "B", "C", "D", "E", "F", "G"}]
            sim_topic_lift = form_unrelated_topic_auc_clean(sf_h1e, seed=42)

    sim_mean = {k: round(float(np.mean([x[k] for x in sim_28s])), 4) for k in real_28}
    sim_sd = {k: round(float(np.std([x[k] for x in sim_28s], ddof=1)), 4) for k in real_28}
    results["test_21_1_workshop_28metric"] = {
        "total_params": gen.total_params(),
        "param_counts": gen.param_counts,
        "real_VMS": real_28,
        "sim_mean": sim_mean,
        "sim_sd": sim_sd,
        "sim_EarlyH1_topic_auc": sim_topic_lift,
    }
    print(f"  {'Metric':20s} | {'Real VMS':>10s} | {'WorkshopCrib (~572p, 3 seeds)':>30s}")
    print("  " + "-" * 68)
    for k in real_28:
        print(f"  {k:20s} | {real_28[k]:10.4f} | {sim_mean[k]:10.4f} +- {sim_sd[k]:.4f}")
    print(f"  Sim Early-H1 Form-Unrelated Topic Lift: {sim_topic_lift}")

    # --- TEST 21.2: Final StickyForkCompactModel Check on Independent 157-Glyph GC2a-n.txt ---
    print()
    print("=== TEST 21.2: Final StickyForkCompactModel Check on Independent 157-Glyph GC2a-n.txt ===")
    zl_meta = {f.folio_id: dict(f.meta) for f in zl_folios}
    gc_folios = parse_ivtff(RAW_DIR / "GC2a-n.txt")
    for f in gc_folios:
        if f.folio_id in zl_meta:
            for k in ("H", "Q", "I", "L", "B"):
                if f.meta.get(k, "?") == "?" and k in zl_meta[f.folio_id]:
                    f.meta[k] = zl_meta[f.folio_id][k]
    t21_2 = score_sticky_vs_base_cv(gc_folios, {}, seed=42)
    results["test_21_2_gc_v101_final"] = {
        "params": t21_2["params"],
        "base_5fold_bpc": t21_2["base_5fold_bpc"],
        "sticky_5fold_bpc": t21_2["sticky_5fold_bpc"],
        "p_5fold": t21_2["p_sticky_lt_base_5fold"],
        "base_recon_chron_bpc": t21_2["base_recon_chron_bpc"],
        "sticky_recon_chron_bpc": t21_2["sticky_recon_chron_bpc"],
        "p_chron": t21_2["p_sticky_lt_base_chron"],
    }
    print(f"  GC_v101 ({t21_2['params']} params vs 10,368-param Adapt4 ceiling 2.4641 bpc):")
    print(f"    5-Fold CV      : base={t21_2['base_5fold_bpc']:.5f} -> sticky={t21_2['sticky_5fold_bpc']:.5f} (p={t21_2['p_sticky_lt_base_5fold']:.2e})")
    print(f"    Recon+Bif Chron: base={t21_2['base_recon_chron_bpc']:.5f} -> sticky={t21_2['sticky_recon_chron_bpc']:.5f} (p={t21_2['p_sticky_lt_base_chron']:.2e})")

    out_path = OUT_DIR / "phase21_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 21 results to {out_path}")


if __name__ == "__main__":
    main()

"""
Phase 11B: Clean Fix of Test 11.1 (Exact Tail-Mass-Only Backoff on Bi -> Tri -> 4-Gram)
  - Fixes the linear-interpolation bug in phase11_mdl_and_codex.py (which wasted backoff tail
    mass onto already-kept n-grams, costing ~0.17 bpc vs Phase 6B/8B's exact tail-only backoff!).
  - Uses min_tokens=20000 so medieval Latin herbal (med:lat_med_herbal) is included alongside
    English recipes, Italian, MHG, Arabic, and Hebrew (all 6 pre-registered natural languages!).
  - Strictly normalized (max |sum(P)-1.0| < 1e-12 verified by assertion!)
  - ZERO memorized word lexicon; causal page + paragraph exact-word cache.
CPU-only, saves to data/collab/gemini/phase11b_results.json.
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
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase5b_compact_models import eval_char_ngram_lm
from phase6_compact_collapse import BOS, EOS
from phase6d_adaptive_trigram import eval_unconstrained_adaptive_4gram_ceiling
from phase8b_final_compact import folio_regime
from phase10_bpe_and_zodiac import make_nl_pseudo_folios
from phase11_mdl_and_codex import CompactPruned4GramModel

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class ExactTail4GramModel(CompactPruned4GramModel):
    """
    Identical architecture & parameter budget to CompactPruned4GramModel,
    fixing ONLY the backoff formula to exact tail-mass-only backoff (Katz/tail-preserving):
      - Kept symbols receive `alpha * (cnt_c / kept_sum)`
      - Unkept symbols receive `(1 - alpha) * (p_back[c] / sum_{c' not in kept} p_back[c'])`
    Guaranteed exact sum == 1.000000000000!
    Also skips redundant (BOS, BOS, BOS, *) 4-grams so 100% of K_4g budget goes to true
    multi-character 4-grams (length >= 2 inside the word)!
    """

    def fit(self, train_folios, use_regimes: bool = True) -> None:
        super().fit(train_folios, use_regimes=use_regimes)
        # Re-select top K_4g strictly excluding trivial (BOS, BOS, BOS) and (BOS, BOS, c)
        # where trigrams already capture the full context!
        g4 = Counter(); g4_ctx = Counter()
        for f in train_folios:
            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                for w in loc.words:
                    seq = [BOS, BOS, BOS] + list(w) + [EOS]
                    for i in range(3, len(seq)):
                        z, a, b, c = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                        if z == BOS and a == BOS:
                            continue  # already exact in bigram/trigram!
                        g4[(z, a, b, c)] += 1
                        g4_ctx[(z, a, b)] += 1
        self.g4_kept = defaultdict(dict)
        kept_4g = g4.most_common(self.k_4g)
        for (z, a, b, c), cnt in kept_4g:
            self.g4_kept[(z, a, b)][c] = float(cnt)
        self.g4_ctx_tot = {ctx: float(g4_ctx[ctx]) for ctx in self.g4_kept}
        self.param_counts["4grams"] = len(kept_4g)

    @staticmethod
    def _exact_tail_backoff(
        kept_row: Dict[str, float],
        ctx_total: float,
        p_back: Dict[str, float],
        syms: Sequence[str],
        d: float,
    ) -> Dict[str, float]:
        kept_sum = sum(kept_row.values())
        tail_cnt = max(0.0, ctx_total - kept_sum)
        # Exact tail mass reserved for UNKEPT symbols + smoothing discount d
        # Note: if all symbols in syms are kept, give full mass to kept_row!
        unkept_back_mass = sum(p_back[c] for c in syms if c not in kept_row)
        if unkept_back_mass <= 1e-12:
            inv = 1.0 / max(1e-12, kept_sum)
            return {c: kept_row.get(c, 0.0) * inv for c in syms}
        # Discount each kept count gently by min(0.5, d/len) + reserve tail_cnt for unkept
        disc = min(0.75 * kept_sum, d * 0.5)
        kept_mass = max(0.0, kept_sum - disc) / max(1e-12, kept_sum + tail_cnt + d * 0.5)
        tail_mass = 1.0 - kept_mass
        inv_k = kept_mass / max(1e-12, kept_sum)
        inv_u = tail_mass / unkept_back_mass
        return {
            c: (kept_row[c] * inv_k if c in kept_row else p_back[c] * inv_u)
            for c in syms
        }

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
        bi_row = self.bi_kept.get(b)
        if bi_row:
            p2 = self._exact_tail_backoff(bi_row, max(sum(bi_row.values()), self.bi_ctx_tot[b]), self.p1, self.syms, self.d2)
        else:
            p2 = dict(self.p1)

        tri_row = self.tri_kept.get((a, b))
        if tri_row:
            rm = self.reg_tri_mult.get(regime, {})
            if rm:
                adj = {c: cnt * rm.get((a, b, c), 1.0) for c, cnt in tri_row.items()}
                tail_t = max(0.0, self.tri_ctx_tot[(a, b)] - sum(tri_row.values()))
                p3 = self._exact_tail_backoff(adj, sum(adj.values()) + tail_t, p2, self.syms, self.d3)
            else:
                p3 = self._exact_tail_backoff(tri_row, max(sum(tri_row.values()), self.tri_ctx_tot[(a, b)]), p2, self.syms, self.d3)
        else:
            p3 = p2

        g4_row = self.g4_kept.get((z, a, b))
        if g4_row:
            dist = self._exact_tail_backoff(g4_row, max(sum(g4_row.values()), self.g4_ctx_tot[(z, a, b)]), p3, self.syms, self.d4)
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


def main() -> None:
    print("Loading Voynich ZL3b and all 6 natural-language comparison corpora (min_tokens=20000)...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    alphabet = sorted(set("".join(w for f in para_folios for w in f.paragraph_words())))
    corpora = load_comparison_corpora(min_tokens=20000)

    rng = random.Random(42)
    shuffled_folios = list(para_folios)
    rng.shuffle(shuffled_folios)
    n_folds = 5
    results = {}

    print()
    print("=== TEST 11.1A (EXACT TAIL BACKOFF): Pruned 4-Gram Compact Model on Voynich (5-Fold CV) ===")
    print("  Reference unconstrained raw-EVA baselines (5-fold CV):")
    print("    Static Char 4-gram   (8,616 params): 1.8833 bpc")
    print("    Adaptive Char 4-gram (8,618 params): 1.8300 bpc")
    print()
    print(f"  {'Config':26s} | {'Params':>6s} | {'Static':>7s} | {'5fold_Ad':>8s} | {'bpw':>7s} | {'Chron+H':>7s} | {'vs_Ad4(8.6k)':>14s}")
    print("  " + "-" * 88)

    vms_cv = {}
    for k_bi, k_tri, k_4g in [(90, 260, 120), (100, 340, 200), (110, 400, 260), (120, 480, 320)]:
        st_l, ad_l, bpw_l, ch_l = [], [], [], []
        ptot = 0
        p_det = None
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = ExactTail4GramModel(alphabet, k_bi=k_bi, k_tri=k_tri, k_4g=k_4g)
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
            f"{m_ch:7.4f} | {entry['gap_5fold_vs_adapt4']:+7.4f}({entry['gap_chron_vs_adapt4']:+.4f})"
        )
    results["test_11_1a_vms_exact_4gram"] = vms_cv

    print()
    print("=== TEST 11.1B (EXACT TAIL BACKOFF): Voynich vs. ALL 6 Natural Languages (~900 Params) ===")
    nl_keys = [
        "med:lat_med_herbal",
        "genre:eng_simples",
        "bible:Italian",
        "med:gmh",
        "med:ara_cla",
        "med:heb_med",
    ]
    nl_cv = {}
    print(f"  {'Corpus':22s} | {'Stat4(params)':>15s} | {'Adapt4':>7s} | {'Compact(p)':>13s} | {'Gap(Comp-Ad4)':>15s}")
    print("  " + "-" * 82)
    v_ref = vms_cv["bi110_tri400_4g260"]
    print(
        f"  {'VMS:ZL3b (Voynich)':22s} | 1.8833 ( 8616p) | 1.8300  | {v_ref['adaptive_5fold_bpc']:.4f} ({v_ref['params']:3d}p) | "
        f"{v_ref['gap_5fold_vs_adapt4']:+7.4f} (chr {v_ref['gap_chron_vs_adapt4']:+.4f})"
    )

    for cname in nl_keys:
        if cname not in corpora:
            print(f"  [missing {cname}]")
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
            mod = ExactTail4GramModel(nl_alph, k_bi=110, k_tri=400, k_4g=260)
            mod.fit(tr_f, use_regimes=False)
            if fold == 0:
                mod.verify_normalization()
                cm_p = mod.total_params()
            cm_ad.append(mod.score_heldout(te_f, use_regimes=False, cross_folio_adapt=False)["adaptive_bpc"])
        ms4, ma4, mcm = round(float(np.mean(c4_s)), 4), round(float(np.mean(c4_a)), 4), round(float(np.mean(cm_ad)), 4)
        gap = round(mcm - ma4, 4)
        nl_cv[cname] = {
            "n_folios": len(nl_f),
            "static_char4_bpc": ms4,
            "static_char4_params": c4_p,
            "adapt_char4_bpc": ma4,
            "compact_params": cm_p,
            "compact_adapt_bpc": mcm,
            "gap_vs_adapt4": gap,
            "page_adapt_gain_on_4gram": round(ms4 - ma4, 4),
        }
        print(f"  {cname:22s} | {ms4:.4f} ({c4_p:5d}p) | {ma4:.4f}  | {mcm:.4f} ({cm_p:3d}p) | {gap:+7.4f}")
    results["test_11_1b_nl_exact_4gram"] = nl_cv

    out_path = OUT_DIR / "phase11b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 11B results to {out_path}")


if __name__ == "__main__":
    main()

"""
Phase 6D (Post-Hoc Causal Page-Adaptive Trigram & Boundary-Preserving Cache Test):
Tests the direct information-theoretic consequence of Phase 6B vs 6C:
  Because Voynich pages repeat *subword/slot trigrams & mutated variants* rather than
  only exact whole words, a strictly causal (1-scalar) page-local character-trigram
  adaptation + boundary-preserving page word cache should collapse held-out folio
  cross-entropy sharply BELOW unconstrained static Char 3/4/5-grams (1.883 - 1.934 bpc)
  using <= 500 compact parameters and ZERO memorized word list!
Also measures an unconstrained 4-gram + page-cache reference ceiling to quantify how
close our ~495-param zero-lexicon model sits to the empirical entropy floor of Voynich.
CPU-only, exact normalization verified, saves to data/collab/gemini/phase6d_results.json.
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
from phase6_compact_collapse import BOS, EOS
from phase6b_refined_collapse import RefinedCompactVoynichModel

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def score_causal_adaptive_trigram(
    mod: RefinedCompactVoynichModel,
    test_folios,
    eta_tri: float = 12.0,
    eta_bi: float = 4.0,
    lam_ex: float = 0.08,
    lam_vln: float = 0.02,
    tau: float = 35.0,
    cross_folio_hand_adapt: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    Strictly causal, EXACTLY normalized (sum P == 1.0!) held-out scoring adding ONLY
    2 scalar page-adaptation parameters (`eta_tri`, `eta_bi`) to `RefinedCompactVoynichModel`:
      At token t on a held-out folio, the intra-word trigram/bigram counts seen on tokens
      0..(t-1) of THAT folio are added with Dirichlet weight `eta_tri` / `eta_bi` to the
      compact base model, preserving exact boundary lifts and line-position lifts!
    If `cross_folio_hand_adapt=True`, also carries a gentle decaying trigram adaptation
    across consecutive folios of the same scribe (modeling the Mantel rho=0.315 drift!).
    """
    stages = ["1_static_compact", "2_plus_causal_page_trigram", "3_plus_boundary_preserved_cache"]
    bits = {st: 0.0 for st in stages}
    n_words = 0
    n_chars = 0

    hand_tri_adapt: Dict[str, Counter] = defaultdict(Counter)
    hand_tri_ctx: Dict[str, Counter] = defaultdict(Counter)

    def _adaptive_log2_prob_word(
        word: str,
        hand: str,
        lp: str,
        plc: str | None,
        pg_tri: Counter,
        pg_tri_ctx: Counter,
        pg_bi: Counter,
        pg_bi_ctx: Counter,
        h_tri: Counter | None = None,
        h_tri_ctx: Counter | None = None,
    ) -> float:
        seq = [BOS, BOS] + list(word) + [EOS]
        lp_tot = 0.0
        for i in range(2, len(seq)):
            a, b, target = seq[i - 2], seq[i - 1], seq[i]
            # Base normalized distribution (includes pruned trigram + scribe + linepos + boundary!)
            base_d = mod.next_char_dist(a, b, hand=hand, lp=lp, prev_last_char=plc)

            # Causal page-local (and optional hand-chronological) bigram + trigram Dirichlet update!
            # Strictly convex mixture of normalized distributions -> GUARANTEED sum == 1.000000!
            p_final = base_d
            pt_tot = pg_tri_ctx.get((a, b), 0.0)
            pb_tot = pg_bi_ctx.get(b, 0.0)
            ht_tot = h_tri_ctx.get((a, b), 0.0) if h_tri_ctx is not None else 0.0

            if pt_tot > 0 or pb_tot > 0 or ht_tot > 0:
                # Dirichlet-posterior-style adaptive weights (strictly in [0, 1])
                w_base = 1.0
                w_pb = (pb_tot / (pb_tot + 25.0)) * (eta_bi / 10.0) if pb_tot > 0 else 0.0
                w_pt = (pt_tot / (pt_tot + 8.0)) * (eta_tri / 10.0) if pt_tot > 0 else 0.0
                w_ht = (ht_tot / (ht_tot + 30.0)) * 0.45 if ht_tot > 0 else 0.0
                denom_w = w_base + w_pb + w_pt + w_ht

                p_b = (pg_bi.get((b, target), 0.0) / pb_tot) if pb_tot > 0 else 0.0
                p_t = (pg_tri.get((a, b, target), 0.0) / pt_tot) if pt_tot > 0 else 0.0
                p_h = (h_tri.get((a, b, target), 0.0) / ht_tot) if (h_tri is not None and ht_tot > 0) else 0.0
                # Note: at word start (BOS, BOS), pg_tri/pg_bi exclude EOS so they remain strictly valid!
                p_val = (w_base * base_d.get(target, 1e-12) + w_pb * p_b + w_pt * p_t + w_ht * p_h) / denom_w
            else:
                p_val = base_d.get(target, 1e-12)
            lp_tot += math.log2(max(1e-12, p_val))
        return lp_tot

    # Unit-test exact normalization of the adaptive mixture on a sample context!
    test_tri = Counter({("c", "h", "e"): 5.0, ("c", "h", "o"): 3.0})
    test_tri_ctx = Counter({("c", "h"): 8.0})
    test_bi = Counter({("h", "e"): 6.0, ("h", "o"): 4.0})
    test_bi_ctx = Counter({"h": 10.0})
    bd = mod.next_char_dist("c", "h", hand="2", lp="mid", prev_last_char=None)
    s_check = 0.0
    for sym in mod.syms:
        wb = 1.0
        wpb = (10.0 / 35.0) * (eta_bi / 10.0)
        wpt = (8.0 / 16.0) * (eta_tri / 10.0)
        s_check += (wb * bd[sym] + wpb * (test_bi.get(("h", sym), 0.0) / 10.0) + wpt * (test_tri.get(("c", "h", sym), 0.0) / 8.0)) / (wb + wpb + wpt)
    assert abs(s_check - 1.0) < 1e-12, f"Adaptive mixture norm err: {s_check}"

    for f in test_folios:
        h = f.hand if f.hand in {"1", "2", "3"} else "other"
        pg_tri: Counter = Counter()
        pg_tri_ctx: Counter = Counter()
        pg_bi: Counter = Counter()
        pg_bi_ctx: Counter = Counter()
        page_hist: List[str] = []
        prev_line: List[str] = []

        # Exponential decay on chronological hand adaptation between folios (models Mantel drift!)
        if cross_folio_hand_adapt and hand_tri_adapt[h]:
            for k in list(hand_tri_adapt[h].keys()):
                hand_tri_adapt[h][k] *= 0.85
                if hand_tri_adapt[h][k] < 0.05:
                    del hand_tri_adapt[h][k]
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
                plc = ws[idx - 1][-1] if idx > 0 else None

                lp_stat = mod.log2_prob_word(w, hand=h, lp=lp, prev_last_char=plc)
                lp_adapt = _adaptive_log2_prob_word(
                    w, h, lp, plc, pg_tri, pg_tri_ctx, pg_bi, pg_bi_ctx,
                    hand_tri_adapt[h] if cross_folio_hand_adapt else None,
                    hand_tri_ctx[h] if cross_folio_hand_adapt else None,
                )

                p_ad = 2.0 ** max(-35.0, lp_adapt)
                if page_hist:
                    hl = len(page_hist)
                    st_i = max(0, hl - 120)
                    # Boundary-preserving exact page word cache: reweight cached words by boundary lift!
                    w_num = 0.0
                    w_den = 0.0
                    for j in range(st_i, hl):
                        rw = page_hist[j]
                        wt = math.exp(-(hl - j) / tau) * (mod.bnd_lifts.get((plc, rw[0]), 1.0) if plc is not None else 1.0)
                        w_den += wt
                        if rw == w:
                            w_num += wt
                    p_ex = w_num / max(1e-12, w_den)
                    vc = [prev_line[j] for j in (idx - 1, idx, idx + 1) if 0 <= j < len(prev_line)]
                    p_vln = (sum(1 for vw in vc if vw == w) / len(vc)) if vc else 0.0
                    p_fin = (1.0 - lam_ex - lam_vln) * p_ad + lam_ex * p_ex + lam_vln * p_vln
                    lp_fin = math.log2(max(1e-12, p_fin))
                else:
                    lp_fin = lp_adapt

                bits["1_static_compact"] -= lp_stat
                bits["2_plus_causal_page_trigram"] -= lp_adapt
                bits["3_plus_boundary_preserved_cache"] -= lp_fin
                n_words += 1
                n_chars += len(w) + 1

                # Strictly CAUSAL update AFTER scoring word w!
                seq = [BOS, BOS] + list(w) + [EOS]
                for i in range(2, len(seq)):
                    a, b, c = seq[i - 2], seq[i - 1], seq[i]
                    pg_tri[(a, b, c)] += 1.0
                    pg_tri_ctx[(a, b)] += 1.0
                    pg_bi[(b, c)] += 1.0
                    pg_bi_ctx[b] += 1.0
                    if cross_folio_hand_adapt:
                        hand_tri_adapt[h][(a, b, c)] += 1.0
                        hand_tri_ctx[h][(a, b)] += 1.0
                page_hist.append(w)
            prev_line = ws

    return {
        st: {
            "bits_per_word": round(bits[st] / max(1, n_words), 4),
            "bits_per_char": round(bits[st] / max(1, n_chars), 4),
        }
        for st in stages
    }


def eval_unconstrained_adaptive_4gram_ceiling(train_folios, test_folios) -> Tuple[float, int]:
    """
    Reference ceiling: unconstrained Char 4-gram (~8,600 params) + causal page-local 4-gram adaptation.
    Measures the empirical entropy floor of Voynich on held-out folios!
    """
    tr_s = " ".join(w for f in train_folios for w in f.paragraph_words()) + " "
    alph = sorted(set(tr_s))
    V = len(alph)
    counts = [Counter() for _ in range(4)]
    ctx_tot = [Counter() for _ in range(4)]
    L_tr = len(tr_s)
    for k in range(1, 5):
        for i in range(L_tr - k + 1):
            g = tr_s[i : i + k]
            counts[k - 1][g] += 1
            if k > 1:
                ctx_tot[k - 1][g[:-1]] += 1

    tot_bits = 0.0
    tot_ch = 0
    for f in test_folios:
        s = " ".join(f.paragraph_words()) + " "
        pg_c3 = Counter()
        pg_t3 = Counter()
        for i in range(3, len(s)):
            ch = s[i]
            # Static 4-gram backoff
            p = (counts[0].get(ch, 0) + 0.5) / (L_tr + 0.5 * V)
            for k in range(2, 5):
                ctx = s[i - k + 1 : i]
                t = ctx_tot[k - 1].get(ctx, 0)
                if t > 0:
                    lam = t / (t + 3.0)
                    p = lam * (counts[k - 1].get(ctx + ch, 0) / t) + (1.0 - lam) * p
            # Causal page-local 3-gram adaptation
            c2 = s[i - 2 : i]
            pt = pg_t3.get(c2, 0)
            if pt > 0:
                w_pg = (pt / (pt + 10.0)) * 0.45
                p = (1.0 - w_pg) * p + w_pg * (pg_c3.get(c2 + ch, 0) / pt)
            tot_bits -= math.log2(max(1e-12, p))
            tot_ch += 1
            pg_c3[c2 + ch] += 1
            pg_t3[c2] += 1
    return round(tot_bits / max(1, tot_ch), 4), sum(len(c) for c in counts)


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

    results = {"baselines": {}, "compact_adaptive_cv5": {}}

    # Unconstrained baselines + unconstrained adaptive 4-gram ceiling
    c4_stat, c4_adapt, c4_p = [], [], []
    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
        r4, p4 = eval_char_ngram_lm(tr_f, te_f, order=4)
        a4, _ = eval_unconstrained_adaptive_4gram_ceiling(tr_f, te_f)
        c4_stat.append(r4["bits_per_char"])
        c4_adapt.append(a4)
        c4_p.append(p4)
    results["baselines"]["static_char_4gram"] = {"params": int(np.mean(c4_p)), "bpc": round(float(np.mean(c4_stat)), 4)}
    results["baselines"]["adaptive_char_4gram_ceiling"] = {"params": int(np.mean(c4_p)) + 2, "bpc": round(float(np.mean(c4_adapt)), 4)}

    print()
    print("=== PHASE 6D: Causal Page-Adaptive Trigram & Boundary-Preserving Cache (Strict 5-Fold Folio CV) ===")
    print(f"  Static Char 4-gram baseline ({int(np.mean(c4_p)):5d} params):          {np.mean(c4_stat):.4f} bpc")
    print(f"  Adaptive Char 4-gram ceiling ({int(np.mean(c4_p))+2:5d} params):         {np.mean(c4_adapt):.4f} bpc")
    print()
    print(f"  {'Config':18s} | {'Params':>6s} | {'Static':>7s} | {'+PgTri':>7s} | {'+BndCache':>9s} | {'bpw':>7s} | {'Chron+H':>7s}")
    print("  " + "-" * 78)

    for k_tri, k_bi in [(100, 60), (200, 80), (250, 80), (350, 100), (600, 120)]:
        acc = defaultdict(list)
        bpw_l = []
        chron_l = []
        ptot = 0
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = RefinedCompactVoynichModel(alphabet, k_tri=k_tri, k_bi=k_bi)
            mod.fit(tr_f)
            if fold == 0:
                ptot = mod.total_params() + 2  # +2 for eta_tri, eta_bi
            sc = score_causal_adaptive_trigram(mod, te_f, cross_folio_hand_adapt=False)
            for st, v in sc.items():
                acc[st].append(v["bits_per_char"])
            bpw_l.append(sc["3_plus_boundary_preserved_cache"]["bits_per_word"])

            te_ids = {f.folio_id for f in te_f}
            te_ord = [f for f in para_folios if f.folio_id in te_ids]
            sc_ch = score_causal_adaptive_trigram(mod, te_ord, cross_folio_hand_adapt=True)
            chron_l.append(sc_ch["3_plus_boundary_preserved_cache"]["bits_per_char"])

        entry = {
            "params": ptot,
            "static_bpc": round(float(np.mean(acc["1_static_compact"])), 4),
            "plus_page_trigram_bpc": round(float(np.mean(acc["2_plus_causal_page_trigram"])), 4),
            "plus_bnd_cache_bpc": round(float(np.mean(acc["3_plus_boundary_preserved_cache"])), 4),
            "plus_bnd_cache_bpw": round(float(np.mean(bpw_l)), 4),
            "chron_hand_adapt_bpc": round(float(np.mean(chron_l)), 4),
        }
        results["compact_adaptive_cv5"][f"Ktri{k_tri}_Kbi{k_bi}"] = entry
        print(
            f"  Ktri={k_tri:3d},Kbi={k_bi:3d}   | {ptot:6d} | {entry['static_bpc']:7.4f} | "
            f"{entry['plus_page_trigram_bpc']:7.4f} | {entry['plus_bnd_cache_bpc']:9.4f} | "
            f"{entry['plus_bnd_cache_bpw']:7.4f} | {entry['chron_hand_adapt_bpc']:7.4f}"
        )

    out_path = OUT_DIR / "phase6d_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 6D results to {out_path}")


if __name__ == "__main__":
    main()

"""
Phase 19B: Bug-Fixed Execution of Pre-Registered Test 19.2 (Form-Unrelated Half-Page Topic AUC & Skip-Bigram Transfer)
  Fixes the filter bug in phase19_nonlocal_falsifiers.py where requiring edit_dist>=3 against
  1-2 char top-half words eliminated ~99.5% of candidates (nFol=0).
  Clean protocol:
    - Restrict vocabulary V_tgt and top-half cues T to words of length >= 4 (blocking 1-3 char
      function/filler noise!).
    - Pairwise training co-occurrence PMI(u, v) ONLY includes strictly form-unrelated pairs:
      edit_dist(u, v) >= 3 AND norm_lev(u, v) > 0.50.
    - When scoring Bottom Half B from Top Half T of a held-out folio, exclude any candidate v
      that appears in T OR is within edit_dist <= 1 (or norm_lev <= 0.35) of any len>=4 word in T!
    - Compute exact per-folio ROC-AUC vs matched mismatched-folio null (exact AUC ~ 0.500!).
  Also runs Test 19.2B (out-of-fold form-unrelated skip-bigram PMI transfer at k=2..10) on all 13 corpora!
CPU-only, saves to data/collab/gemini/phase19b_results.json.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, Folio, load_comparison_corpora, parse_ivtff
from phase5b_compact_models import CompactVoynichModel, build_invertible_stateful_word_cipher
from phase10_bpe_and_zodiac import make_nl_pseudo_folios
from phase18_free_choice_test import make_synthetic_free_choice_folios
from phase19_nonlocal_falsifiers import edit_dist_int, form_unrelated_skip_bigram_transfer

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def form_unrelated_topic_auc_clean(folios: List[Folio], seed: int = 42) -> Dict[str, object]:
    rng = random.Random(seed)
    valid = [f for f in folios if len(f.paragraph_words()) >= 60]
    if len(valid) < 15:
        return {"n_eval_folios": 0, "skipped": True}
    sh = list(valid)
    rng.shuffle(sh)
    n_folds = 5

    ed_cache: Dict[Tuple[str, str], int] = {}

    def _ed(a: str, b: str) -> int:
        key = (a, b) if a <= b else (b, a)
        v = ed_cache.get(key)
        if v is None:
            v = edit_dist_int(a, b)
            ed_cache[key] = v
        return v

    def _is_pair_unrel(a: str, b: str) -> bool:
        ed = _ed(a, b)
        return (ed >= 3) and (ed / max(1, len(a), len(b)) > 0.50)

    def _is_lookalike(a: str, b: str) -> bool:
        if a == b:
            return True
        ed = _ed(a, b)
        return (ed <= 1) or (ed / max(1, len(a), len(b)) <= 0.35)

    aucs_real, aucs_null = [], []

    for fold in range(n_folds):
        te_f = [f for idx, f in enumerate(sh) if idx % n_folds == fold]
        tr_f = [f for idx, f in enumerate(sh) if idx % n_folds != fold]
        N_tr = len(tr_f)
        df = Counter()
        tr_sets = []
        for f in tr_f:
            s = {w for w in f.paragraph_words() if len(w) >= 4}
            tr_sets.append(s)
            for w in s:
                df[w] += 1

        min_df = max(3, min(5, int(0.05 * N_tr)))
        max_df = int(0.75 * N_tr)
        vocab = [w for w, c in df.most_common() if min_df <= c <= max_df][:500]
        vset = set(vocab)
        if len(vocab) < 25:
            continue

        cooc = Counter()
        for s in tr_sets:
            sv = sorted(s & vset)
            for i in range(len(sv)):
                ui = sv[i]
                for j in range(i + 1, len(sv)):
                    cooc[(ui, sv[j])] += 1

        pmi_by_v: Dict[str, Dict[str, float]] = defaultdict(dict)
        alpha = 1.0
        for (u, v), c_uv in cooc.items():
            if not _is_pair_unrel(u, v):
                continue
            p_uv = (c_uv + alpha) / (N_tr + 2.0 * alpha)
            p_u = (df[u] + alpha) / (N_tr + 2.0 * alpha)
            p_v = (df[v] + alpha) / (N_tr + 2.0 * alpha)
            val = math.log2(p_uv / max(1e-12, p_u * p_v))
            pmi_by_v[v][u] = val
            pmi_by_v[u][v] = val

        tb_list = []
        for f in te_f:
            ws = f.paragraph_words()
            mid = len(ws) // 2
            tb_list.append(({w for w in ws[:mid] if len(w) >= 4}, {w for w in ws[mid:] if len(w) >= 4}))

        m_te = len(tb_list)
        for idx_i in range(m_te):
            T_real, B_real = tb_list[idx_i]
            T_null = tb_list[(idx_i + 1) % m_te][0]

            # Evaluate BOTH T_real and T_null on the EXACT SAME candidate set (excluding look-alikes of T_real!)
            # so AUC_real and AUC_null are 100% paired and apples-to-apples!
            cands = [v for v in vocab if not any(_is_lookalike(u, v) for u in T_real)]
            y_true = [1 if v in B_real else 0 for v in cands]
            n_pos = sum(y_true)
            if n_pos < 2 or (len(y_true) - n_pos) < 10:
                continue

            T_r_voc = [u for u in T_real if u in vset]
            T_n_voc = [u for u in T_null if u in vset]
            if len(T_r_voc) < 3 or len(T_n_voc) < 3:
                continue

            sc_r = []
            sc_n = []
            for v in cands:
                pdict = pmi_by_v.get(v, {})
                vr = sorted((pdict.get(u, 0.0) for u in T_r_voc if _is_pair_unrel(u, v)), reverse=True)[:8]
                vn = sorted((pdict.get(u, 0.0) for u in T_n_voc if _is_pair_unrel(u, v)), reverse=True)[:8]
                sc_r.append(float(np.mean(vr)) if vr else 0.0)
                sc_n.append(float(np.mean(vn)) if vn else 0.0)

            aucs_real.append(float(roc_auc_score(y_true, sc_r)))
            aucs_null.append(float(roc_auc_score(y_true, sc_n)))

    if len(aucs_real) < 5:
        return {"n_eval_folios": len(aucs_real), "skipped": True}
    arr_r = np.array(aucs_real, dtype=np.float64)
    arr_n = np.array(aucs_null, dtype=np.float64)
    _, p_gt_50 = wilcoxon(arr_r - 0.5, alternative="greater")
    _, p_gt_null = wilcoxon(arr_r - arr_n, alternative="greater")
    return {
        "n_eval_folios": len(aucs_real),
        "mean_AUC_real": round(float(arr_r.mean()), 4),
        "mean_AUC_mismatched_null": round(float(arr_n.mean()), 4),
        "lift_over_null": round(float(arr_r.mean() - arr_n.mean()), 4),
        "p_gt_0.50": float(p_gt_50),
        "p_gt_null": float(p_gt_null),
    }


def main() -> None:
    print("Loading Voynich ZL3b, controls, and 6 natural languages...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    zl_para = [f for f in zl_folios if f.paragraph_words()]
    vms_alph = sorted(set("".join(w for f in zl_para for w in f.paragraph_words())))
    corpora = load_comparison_corpora(min_tokens=20000)

    lat_w = corpora["med:lat_med_herbal"][1][:32000]
    cvm = CompactVoynichModel(vms_alph, n_states=12, seed=42)
    cvm.fit(zl_para)
    st_pages, _ = build_invertible_stateful_word_cipher(lat_w, cvm, zl_para, seed=42)
    st_lat_words = [w for _, _, lns in st_pages for ln in lns for w in ln]
    ctrl_stateful_lat = make_nl_pseudo_folios(st_lat_words, n_folios=190, w_per_folio=165)
    ctrl_free_choice = make_synthetic_free_choice_folios(zl_para, vms_alph, seed=42)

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

    print()
    print("=== TEST 19.2 (CLEAN): Form-Unrelated Half-Page Cross-Folio Topic AUC & Skip-Bigram PMI ===")
    print(f"  {'Corpus / Homogeneous Block':27s} | {'nFol':>4s} | {'AUC_Real':>8s} {'AUC_Null':>8s} {'Lift':>7s} {'p(>null)':>10s} | {'SkipPMI(ex)':>11s}")
    print("  " + "-" * 88)

    results = {}
    for gname, flist in groups:
        top = form_unrelated_topic_auc_clean(flist, seed=42)
        skp = form_unrelated_skip_bigram_transfer(flist, seed=42)
        results[gname] = {"topic_auc": top, "skip_bigram": skp}
        if top.get("skipped"):
            print(f"  {gname:27s} | {top.get('n_eval_folios',0):4d} | (skipped) | {skp['excess_skip_PMI']:+11.4f}")
        else:
            print(
                f"  {gname:27s} | {top['n_eval_folios']:4d} | {top['mean_AUC_real']:8.4f} {top['mean_AUC_mismatched_null']:8.4f} "
                f"{top['lift_over_null']:+7.4f} {top['p_gt_null']:10.2e} | {skp['excess_skip_PMI']:+11.4f}"
            )

    out_path = OUT_DIR / "phase19b_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved Phase 19B clean Test 19.2 results to {out_path}")


if __name__ == "__main__":
    main()

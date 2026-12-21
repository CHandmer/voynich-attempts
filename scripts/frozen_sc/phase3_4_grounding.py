"""
Phases 3 & 4:
  - Test 3.1: Unsupervised Herbal-A <-> Herbal-B Transducer vs. cross-language & same-language controls
  - Test 3.2: Scribe ($H) vs. Section ($I) JSD Variance Decomposition (affixes vs. MDL core stems)
  - Test 4.1: Direct Visual/Physical Semantic Grounding — Label-to-Body (exact & core-stem)
              + Pharma-Label to Herbal-First-Word enrichment with strict permutation tests
  - Post-hoc diagnostic: Decomposing S_{t-1} -> P_t boundary coupling (last-char->first-char vs. whole-word)
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase3_4_results.json.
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
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ivtff_parser import RAW_DIR, ROOT, load_comparison_corpora, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import cond_mi_corrected, mutual_info_corrected

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def weighted_cosine(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return num / max(1e-12, n1 * n2)


def jsd_counters(c1: Counter, c2: Counter) -> float:
    keys = list(set(c1.keys()) | set(c2.keys()))
    if not keys:
        return 0.0
    v1 = np.array([c1.get(k, 0) for k in keys], dtype=np.float64)
    v2 = np.array([c2.get(k, 0) for k in keys], dtype=np.float64)
    s1, s2 = v1.sum(), v2.sum()
    if s1 == 0 or s2 == 0:
        return 1.0
    v1 /= s1
    v2 /= s2
    return float(jensenshannon(v1, v2, base=2.0) ** 2)  # JSD in bits in [0, 1]


def subsampled_jsd(seq1: Sequence[str], seq2: Sequence[str], n_sample: int = 80, n_draws: int = 8, seed: int = 42) -> float:
    """Length-controlled JSD averaged over random subsamples of size n_sample."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_draws):
        s1 = rng.sample(seq1, n_sample) if len(seq1) >= n_sample else list(seq1)
        s2 = rng.sample(seq2, n_sample) if len(seq2) >= n_sample else list(seq2)
        vals.append(jsd_counters(Counter(s1), Counter(s2)))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Test 3.1: Unsupervised Herbal-A <-> Herbal-B Transducer
# ---------------------------------------------------------------------------

def learn_suffix_and_char_transducer(
    words_A: Sequence[str], words_B: Sequence[str], max_rules: int = 12
) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """
    Learn a compact transducer T: A -> B strictly from training streams:
      1. Best 1-to-1 character alignment via positional + bigram context similarity
         (Hungarian assignment, keeping only swaps that improve token-weighted overlap!).
      2. Greedy top suffix rewrite rules (suffixes of length 1..3) maximizing
         token-weighted cosine overlap with B on training data!
    """
    cA = Counter(words_A)
    cB = Counter(words_B)

    # Step 1: Greedy suffix rewrite rules (up to max_rules, length 1..3)
    # Candidate suffixes from top-30 A suffixes -> top-30 B suffixes
    sufA = Counter()
    sufB = Counter()
    for w, cnt in cA.items():
        for L in (1, 2, 3):
            if len(w) > L:
                sufA[w[-L:]] += cnt
    for w, cnt in cB.items():
        for L in (1, 2, 3):
            if len(w) > L:
                sufB[w[-L:]] += cnt

    top_sA = [s for s, _ in sufA.most_common(30)]
    top_sB = [s for s, _ in sufB.most_common(30)]

    cur_words = list(words_A)
    base_cos = weighted_cosine(Counter(cur_words), cB)
    rules: List[Tuple[str, str]] = []
    used_src = set()

    for _ in range(max_rules):
        best_gain = 0.002
        best_rule = None
        cur_c = Counter(cur_words)
        cur_cos = weighted_cosine(cur_c, cB)
        for sa in top_sA:
            if sa in used_src:
                continue
            for sb in top_sB:
                if sa == sb:
                    continue
                # Fast evaluation on Counter keys
                new_c = Counter()
                for w, cnt in cur_c.items():
                    if len(w) > len(sa) and w.endswith(sa):
                        new_c[w[: -len(sa)] + sb] += cnt
                    else:
                        new_c[w] += cnt
                g = weighted_cosine(new_c, cB) - cur_cos
                if g > best_gain:
                    best_gain = g
                    best_rule = (sa, sb)
        if best_rule is None:
            break
        sa, sb = best_rule
        rules.append((sa, sb))
        used_src.add(sa)
        cur_words = [
            (w[: -len(sa)] + sb) if (len(w) > len(sa) and w.endswith(sa)) else w
            for w in cur_words
        ]

    # Step 2: Check single-character global substitutions (greedy, up to 4 swaps)
    chA = [c for c, _ in Counter("".join(cur_words)).most_common(20)]
    chB = [c for c, _ in Counter("".join(words_B)).most_common(20)]
    char_map: Dict[str, str] = {}
    for _ in range(4):
        cur_c = Counter(cur_words)
        cur_cos = weighted_cosine(cur_c, cB)
        best_gain = 0.003
        best_pair = None
        for ca in chA:
            if ca in char_map:
                continue
            for cb in chB:
                if ca == cb:
                    continue
                new_c = Counter()
                for w, cnt in cur_c.items():
                    new_c[w.replace(ca, cb)] += cnt
                g = weighted_cosine(new_c, cB) - cur_cos
                if g > best_gain:
                    best_gain = g
                    best_pair = (ca, cb)
        if best_pair is None:
            break
        ca, cb = best_pair
        char_map[ca] = cb
        cur_words = [w.replace(ca, cb) for w in cur_words]

    return char_map, rules


def apply_transducer(words: Sequence[str], char_map: Dict[str, str], rules: List[Tuple[str, str]]) -> List[str]:
    out = list(words)
    for sa, sb in rules:
        out = [(w[: -len(sa)] + sb) if (len(w) > len(sa) and w.endswith(sa)) else w for w in out]
    for ca, cb in char_map.items():
        out = [w.replace(ca, cb) for w in out]
    return out


def eval_pair_transduction(
    name: str,
    train_A: Sequence[str],
    test_A: Sequence[str],
    train_B: Sequence[str],
    test_B: Sequence[str],
) -> Dict[str, object]:
    """Train transducer on train_A -> train_B and evaluate strictly on held-out test_A vs test_B."""
    raw_cos = weighted_cosine(Counter(test_A), Counter(test_B))
    char_map, rules = learn_suffix_and_char_transducer(train_A, train_B, max_rules=10)
    trans_test_A = apply_transducer(test_A, char_map, rules)
    trans_cos = weighted_cosine(Counter(trans_test_A), Counter(test_B))

    # Top-200 vocabulary overlap (token mass of test_A covered by test_B's vocabulary)
    vB = set(test_B)
    raw_cov = sum(1 for w in test_A if w in vB) / max(1, len(test_A))
    trans_cov = sum(1 for w in trans_test_A if w in vB) / max(1, len(trans_test_A))

    # Cross-entropy of smoothed unigram B model evaluated on test_A vs trans_test_A
    cB_tr = Counter(train_B)
    tot_B = sum(cB_tr.values())
    V_B = len(cB_tr)

    def _xent(seq: Sequence[str]) -> float:
        if not seq:
            return 0.0
        # Add-0.5 smoothing with OOV bucket
        denom = tot_B + 0.5 * (V_B + 500)
        return float(np.mean([-math.log2((cB_tr.get(w, 0) + 0.5) / denom) for w in seq]))

    raw_xent = _xent(test_A)
    trans_xent = _xent(trans_test_A)
    self_xent = _xent(test_B)

    return {
        "pair": name,
        "raw_cos": round(raw_cos, 4),
        "trans_cos": round(trans_cos, 4),
        "cos_gain": round(trans_cos - raw_cos, 4),
        "raw_cov": round(raw_cov, 4),
        "trans_cov": round(trans_cov, 4),
        "raw_xent": round(raw_xent, 3),
        "trans_xent": round(trans_xent, 3),
        "self_B_xent": round(self_xent, 3),
        "suffix_rules": rules,
        "char_map": char_map,
    }


# ---------------------------------------------------------------------------
# Test 3.2: Scribe ($H) vs. Section ($I) Variance Decomposition
# ---------------------------------------------------------------------------

def scribe_vs_section_decomposition(
    zl_folios, seg_map: Dict[str, Tuple[str, str, str]], min_tokens: int = 80, seed: int = 42
) -> Dict[str, object]:
    """
    Compute pairwise folio-to-folio length-controlled JSD across 4 cells:
      (same_H, same_I), (same_H, diff_I), (diff_H, same_I), (diff_H, diff_I)
    separately for:
      1. Whole words
      2. MDL Affixes (Prefixes + Suffixes)
      3. MDL Core stems (C)
      4. Single EVA characters
    """
    valid = []
    for f in zl_folios:
        ws = f.paragraph_words()
        if len(ws) >= min_tokens and f.hand in {"1", "2", "3", "4", "5"} and f.section != "?":
            ps = [seg_map[w][0] for w in ws]
            cs = [seg_map[w][1] for w in ws]
            ss = [seg_map[w][2] for w in ws]
            aff = [f"P:{p}" for p in ps] + [f"S:{s}" for s in ss]
            chars = list("".join(ws))
            valid.append(
                {
                    "fid": f.folio_id,
                    "H": f.hand,
                    "I": f.section,
                    "L": f.language,
                    "words": ws,
                    "cores": cs,
                    "affixes": aff,
                    "chars": chars,
                }
            )

    # Record cross-tab of (Hand, Section) folio counts
    cross = Counter((v["H"], v["I"]) for v in valid)

    cells = {
        feat: {"sameH_sameI": [], "sameH_diffI": [], "diffH_sameI": [], "diffH_diffI": []}
        for feat in ["words", "cores", "affixes", "chars"]
    }
    # Also specifically track within-Herbal (H1 vs H2/H3/H5) and within-Hand2 (Herbal vs Balneo)
    specific_contrasts = defaultdict(list)

    n = len(valid)
    for i in range(n):
        a = valid[i]
        for j in range(i + 1, n):
            b = valid[j]
            same_H = a["H"] == b["H"]
            same_I = a["I"] == b["I"]
            cell = (
                "sameH_sameI"
                if (same_H and same_I)
                else ("sameH_diffI" if same_H else ("diffH_sameI" if same_I else "diffH_diffI"))
            )
            s_seed = seed + i * 1000 + j
            for feat, nsamp in [("words", 80), ("cores", 80), ("affixes", 160), ("chars", 300)]:
                d = subsampled_jsd(a[feat], b[feat], n_sample=nsamp, n_draws=5, seed=s_seed)
                cells[feat][cell].append(d)
                if feat == "cores":
                    if a["I"] == "H" and b["I"] == "H" and a["L"] != b["L"] and a["L"] in {"A", "B"} and b["L"] in {"A", "B"}:
                        specific_contrasts["Herbal_A_vs_Herbal_B_cores"].append(d)
                    if a["H"] == "2" and b["H"] == "2" and {a["I"], b["I"]} == {"H", "B"}:
                        specific_contrasts["Hand2_Herbal_vs_Balneo_cores"].append(d)
                    if a["H"] == "1" and b["H"] == "1" and {a["I"], b["I"]} == {"H", "P"}:
                        specific_contrasts["Hand1_Herbal_vs_Pharma_cores"].append(d)
                    if a["H"] == "3" and b["H"] == "3" and {a["I"], b["I"]} == {"H", "S"}:
                        specific_contrasts["Hand3_Herbal_vs_Stars_cores"].append(d)

    summary = {"n_folios": n, "hand_section_counts": {f"H{h}_I{s}": c for (h, s), c in sorted(cross.items())}, "features": {}}
    for feat, cdict in cells.items():
        fsum = {}
        for cname, vals in cdict.items():
            fsum[cname] = {
                "n_pairs": len(vals),
                "mean": round(float(np.mean(vals)), 4) if vals else None,
                "std": round(float(np.std(vals)), 4) if vals else None,
            }
        # Mann-Whitney test: sameH_diffI vs diffH_sameI (does Scribe beat Section or Section beat Scribe?)
        if cdict["sameH_diffI"] and cdict["diffH_sameI"]:
            u_stat, p_val = mannwhitneyu(cdict["sameH_diffI"], cdict["diffH_sameI"], alternative="two-sided")
            fsum["p_sameHdiffI_vs_diffHsameI"] = float(p_val)
            fsum["scribe_effect_within_sec"] = round(
                fsum["diffH_sameI"]["mean"] - fsum["sameH_sameI"]["mean"], 4
            )
            fsum["section_effect_within_scribe"] = round(
                fsum["sameH_diffI"]["mean"] - fsum["sameH_sameI"]["mean"], 4
            )
        summary["features"][feat] = fsum

    summary["specific_core_contrasts"] = {
        k: {"n_pairs": len(v), "mean_jsd": round(float(np.mean(v)), 4)} for k, v in specific_contrasts.items()
    }
    return summary


# ---------------------------------------------------------------------------
# Test 4.1: Label-to-Body Semantic Grounding (Exact & Core-Stem)
# ---------------------------------------------------------------------------

def label_to_body_grounding(
    zl_folios, seg_map: Dict[str, Tuple[str, str, str]], n_perm: int = 1000, seed: int = 42
) -> Dict[str, object]:
    """
    Test 4.1A: For folios containing BOTH labels (L*) and body text (P*), test whether
    label words AND label MDL core stems occur in that folio's own body text more than
    expected under within-(Section, Language) folio permutations (both unweighted & IDF-weighted).
    Test 4.1B: Test whether Pharmaceutical labels ($I=P) are enriched in Herbal body text,
    high-IDF Herbal words, and Herbal folio-first / paragraph-first words.
    """
    rng = random.Random(seed)

    # Compute document frequency (across all folios with paragraph text) for IDF
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    N_doc = len(para_folios)
    df_word = Counter()
    df_core = Counter()
    for f in para_folios:
        ws = set(f.paragraph_words())
        cs = {seg_map[w][1] for w in ws if w in seg_map}
        for w in ws:
            df_word[w] += 1
        for c in cs:
            df_core[c] += 1

    def _idf_w(w: str) -> float:
        return math.log((N_doc + 1.0) / (df_word.get(w, 0) + 1.0)) + 1.0

    def _idf_c(c: str) -> float:
        return math.log((N_doc + 1.0) / (df_core.get(c, 0) + 1.0)) + 1.0

    # Collect folios with both labels and body paragraphs
    both = []
    for f in zl_folios:
        lw = f.label_words()
        pw = f.paragraph_words()
        if lw and pw:
            both.append(
                {
                    "fid": f.folio_id,
                    "sec": f.section,
                    "lang": f.language,
                    "hand": f.hand,
                    "lbl_w": lw,
                    "lbl_c": [seg_map[w][1] for w in lw if w in seg_map],
                    "body_w_set": set(pw),
                    "body_c_set": {seg_map[w][1] for w in pw if w in seg_map},
                }
            )

    # Group folios by (section, language) stratum for strict permutation null
    strata: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, item in enumerate(both):
        strata[(item["sec"], item["lang"])].append(idx)

    # Only include strata with >= 2 folios so permutation is non-trivial!
    valid_indices = [i for st in strata.values() if len(st) >= 2 for i in st]
    valid_strata = {k: v for k, v in strata.items() if len(v) >= 2}

    def _score_matching(perm_map: Dict[int, int]) -> Tuple[float, float, float, float]:
        # Returns (exact_unw, exact_idf, core_unw, core_idf)
        ew_num = ew_den = 0.0
        ei_num = ei_den = 0.0
        cw_num = cw_den = 0.0
        ci_num = ci_den = 0.0
        for i in valid_indices:
            j = perm_map[i]
            lbl_w = both[i]["lbl_w"]
            lbl_c = both[i]["lbl_c"]
            bw = both[j]["body_w_set"]
            bc = both[j]["body_c_set"]
            for w in lbl_w:
                iw = _idf_w(w)
                ew_den += 1.0
                ei_den += iw
                if w in bw:
                    ew_num += 1.0
                    ei_num += iw
            for c in lbl_c:
                ic = _idf_c(c)
                cw_den += 1.0
                ci_den += ic
                if c in bc:
                    cw_num += 1.0
                    ci_num += ic
        return (
            ew_num / max(1.0, ew_den),
            ei_num / max(1.0, ei_den),
            cw_num / max(1.0, cw_den),
            ci_num / max(1.0, ci_den),
        )

    id_map = {i: i for i in valid_indices}
    obs = _score_matching(id_map)

    nulls = [[], [], [], []]
    for _ in range(n_perm):
        pmap = {}
        for st_idxs in valid_strata.values():
            shuf = list(st_idxs)
            rng.shuffle(shuf)
            for a, b in zip(st_idxs, shuf):
                pmap[a] = b
        sc = _score_matching(pmap)
        for k in range(4):
            nulls[k].append(sc[k])

    names = ["exact_unweighted", "exact_idf", "core_unweighted", "core_idf"]
    res_41a = {
        "n_folios_with_both": len(both),
        "n_folios_in_valid_strata": len(valid_indices),
        "strata_sizes": {f"{s}_{l}": len(v) for (s, l), v in sorted(valid_strata.items())},
        "metrics": {},
    }
    for k, nm in enumerate(names):
        arr = np.array(nulls[k], dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1))
        z = (obs[k] - mu) / max(1e-9, sd)
        p = float((np.sum(arr >= obs[k]) + 1) / (n_perm + 1))
        res_41a["metrics"][nm] = {
            "obs": round(obs[k], 4),
            "null_mean": round(mu, 4),
            "null_sd": round(sd, 4),
            "z": round(z, 2),
            "p_one_sided": round(p, 4),
        }

    # Also break down exact_idf by section!
    by_sec = {}
    for (sec, lang), st_idxs in sorted(valid_strata.items()):
        # Score within this stratum alone
        def _st_score(mp):
            num = den = 0.0
            for i in st_idxs:
                bw = both[mp[i]]["body_w_set"]
                for w in both[i]["lbl_w"]:
                    iw = _idf_w(w)
                    den += iw
                    if w in bw:
                        num += iw
            return num / max(1.0, den)

        o_s = _st_score({i: i for i in st_idxs})
        ns_s = []
        for _ in range(500):
            sh = list(st_idxs)
            rng.shuffle(sh)
            ns_s.append(_st_score(dict(zip(st_idxs, sh))))
        arr = np.array(ns_s)
        by_sec[f"{sec}_{lang}"] = {
            "n_folios": len(st_idxs),
            "n_labels": sum(len(both[i]["lbl_w"]) for i in st_idxs),
            "obs_idf": round(o_s, 4),
            "null_idf": round(float(arr.mean()), 4),
            "z": round((o_s - float(arr.mean())) / max(1e-9, float(arr.std(ddof=1))), 2),
            "p": round(float((np.sum(arr >= o_s) + 1) / 501), 4),
        }
    res_41a["by_stratum"] = by_sec

    # Test 4.1B: Pharma labels ($I=P) -> Herbal folio-first / paragraph-first / Herbal body rare words
    pharma_lbl_w = [w for f in zl_folios if f.section == "P" for w in f.label_words()]
    pharma_lbl_set = set(pharma_lbl_w)
    pharma_lbl_cores = {seg_map[w][1] for w in pharma_lbl_w if w in seg_map}

    herbal_folios = [f for f in zl_folios if f.section == "H" and f.paragraph_words()]
    herbal_A_folios = [f for f in herbal_folios if f.language == "A"]
    herbal_B_folios = [f for f in herbal_folios if f.language == "B"]
    herbal_first_words = [f.paragraph_words()[0] for f in herbal_folios]
    herbal_para_first = [
        loc.words[0] for f in herbal_folios for loc in f.loci if loc.locus_type == "P" and loc.is_para_start and loc.words
    ]
    herbal_other_words = [w for f in herbal_folios for w in f.paragraph_words()[1:]]

    # Compare pharma label hit rate in Herbal folio-first vs Herbal non-first (and vs Balneo/Stars)
    def _hit_rate(seq: Sequence[str], target_set: set) -> float:
        return sum(1 for w in seq if w in target_set) / max(1, len(seq))

    # Also control for Currier A (since Pharma is Currier A!)
    herbal_A_first = [f.paragraph_words()[0] for f in herbal_A_folios]
    herbal_A_other = [w for f in herbal_A_folios for w in f.paragraph_words()[1:]]
    stars_words = [w for f in zl_folios if f.section == "S" for w in f.paragraph_words()]
    balneo_words = [w for f in zl_folios if f.section == "B" for w in f.paragraph_words()]
    pharma_body_words = [w for f in zl_folios if f.section == "P" for w in f.paragraph_words()]

    # Rare-word (df <= 5) pharma label enrichment across sections
    rare_pharma_lbl = {w for w in pharma_lbl_set if df_word.get(w, 0) <= 5}
    res_41b = {
        "n_pharma_label_tokens": len(pharma_lbl_w),
        "n_pharma_label_types": len(pharma_lbl_set),
        "n_rare_pharma_labels_df_le_5": len(rare_pharma_lbl),
        "exact_hit_rate_in": {
            "Herbal_all_folio_first": round(_hit_rate(herbal_first_words, pharma_lbl_set), 4),
            "Herbal_all_para_first": round(_hit_rate(herbal_para_first, pharma_lbl_set), 4),
            "Herbal_all_non_first": round(_hit_rate(herbal_other_words, pharma_lbl_set), 4),
            "Herbal_A_folio_first": round(_hit_rate(herbal_A_first, pharma_lbl_set), 4),
            "Herbal_A_non_first": round(_hit_rate(herbal_A_other, pharma_lbl_set), 4),
            "Pharma_body": round(_hit_rate(pharma_body_words, pharma_lbl_set), 4),
            "Balneo_body": round(_hit_rate(balneo_words, pharma_lbl_set), 4),
            "Stars_body": round(_hit_rate(stars_words, pharma_lbl_set), 4),
        },
        "rare_pharma_lbl_type_overlap_with": {
            "Herbal_A_body": len(rare_pharma_lbl & {w for f in herbal_A_folios for w in f.paragraph_words()}),
            "Herbal_B_body": len(rare_pharma_lbl & {w for f in herbal_B_folios for w in f.paragraph_words()}),
            "Pharma_body": len(rare_pharma_lbl & set(pharma_body_words)),
            "Balneo_body": len(rare_pharma_lbl & set(balneo_words)),
            "Stars_body": len(rare_pharma_lbl & set(stars_words)),
        },
    }

    return {"test_4_1a_same_folio": res_41a, "test_4_1b_pharma_to_herbal": res_41b}


# ---------------------------------------------------------------------------
# Post-Hoc Diagnostic: Decomposing S_{t-1} -> P_t Boundary Coupling
# ---------------------------------------------------------------------------

def boundary_coupling_diagnostic(zl_folios, seg_map: Dict[str, Tuple[str, str, str]]) -> Dict[str, object]:
    """
    POST-HOC diagnostic prompted by Test 2.1 finding S_{t-1}->P_t = 0.153 > C->C = 0.133 in Currier B.
    Tests whether cross-word boundary coupling is driven by:
      (a) Single final glyph -> single initial glyph (`last_ch -> first_ch`) across ALL word pairs,
      (b) Specific frequent word pairs (like `ol` + `chedy`, `daiin` + `...`), or
      (c) Residual coupling AFTER conditioning on `last_ch` and `first_ch`!
    """
    out = {}
    for label, lang_filter in [("VMS_all", None), ("VMS_A", "A"), ("VMS_B", "B")]:
        last_ch, first_ch = [], []
        prev_s, next_p = [], []
        prev_w, next_w = [], []
        pair_counts = Counter()
        ch_pair_counts = Counter()
        c_last = Counter()
        c_first = Counter()

        for f in zl_folios:
            if lang_filter is not None and f.language != lang_filter:
                continue
            for loc in f.loci:
                if loc.locus_type != "P" or len(loc.words) < 2:
                    continue
                ws = loc.words
                for i in range(len(ws) - 1):
                    u, v = ws[i], ws[i + 1]
                    lc, fc = u[-1], v[0]
                    last_ch.append(lc)
                    first_ch.append(fc)
                    prev_s.append(seg_map[u][2])
                    next_p.append(seg_map[v][0])
                    prev_w.append(u)
                    next_w.append(v)
                    ch_pair_counts[(lc, fc)] += 1
                    c_last[lc] += 1
                    c_first[fc] += 1
                    pair_counts[(seg_map[u][2], seg_map[v][0])] += 1

        mi_char, _ = mutual_info_corrected(last_ch, first_ch, n_perm=20, seed=42)
        # Also test MI(last_ch(w_{t-1}); first_ch(w_t)) EXCLUDING top-30 most frequent words
        # (checks if boundary coupling holds even on RARE / mid-frequency words!)
        top30 = {w for w, _ in Counter(prev_w + next_w).most_common(30)}
        lc_rare = [lc for lc, u, v in zip(last_ch, prev_w, next_w) if u not in top30 and v not in top30]
        fc_rare = [fc for fc, u, v in zip(first_ch, prev_w, next_w) if u not in top30 and v not in top30]
        mi_char_rare, _ = mutual_info_corrected(lc_rare, fc_rare, n_perm=20, seed=42)

        # Conditional MI of whole-slot (prev_s, next_p) GIVEN (last_ch, first_ch)
        cmi_extra = cond_mi_corrected(
            prev_s, next_p, list(zip(last_ch, first_ch)), n_perm=15, seed=42
        )

        # Top enriched & depleted (last_ch -> first_ch) transitions (PMI)
        tot = len(last_ch)
        pmis = []
        for (lc, fc), cnt in ch_pair_counts.items():
            if cnt >= 30:
                exp = (c_last[lc] * c_first[fc]) / tot
                pmi = math.log2(cnt / max(1e-9, exp))
                pmis.append((round(pmi, 3), lc, fc, cnt, round(exp, 1)))
        pmis.sort(reverse=True)

        out[label] = {
            "n_pairs": tot,
            "MI_lastCh_firstCh": round(mi_char, 4),
            "MI_lastCh_firstCh_excl_top30": round(mi_char_rare, 4),
            "n_pairs_excl_top30": len(lc_rare),
            "CMI_S_P_given_chars": round(cmi_extra, 4),
            "top_enriched_char_gaps": pmis[:10],
            "top_depleted_char_gaps": pmis[-10:],
        }
    return out


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading Voynich ZL3b and fitting Type-Level MDL 3-slot model...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    all_zl_words = [w for f in zl_folios for w in f.all_words()]
    seg_map = fit_mdl_slots(all_zl_words, max_affix=3, n_iter=8, seed=42)

    corpora = load_comparison_corpora(min_tokens=10000)
    results = {}

    # --- TEST 3.1: Unsupervised Herbal-A <-> Herbal-B Transducer ---
    print()
    print("=== TEST 3.1: Unsupervised Herbal-A <-> Herbal-B Transducer ===")
    hA_folios = [f for f in zl_folios if f.section == "H" and f.language == "A" and f.paragraph_words()]
    hB_folios = [f for f in zl_folios if f.section == "H" and f.language == "B" and f.paragraph_words()]
    rng = random.Random(42)
    rng.shuffle(hA_folios)
    rng.shuffle(hB_folios)
    splitA = int(0.6 * len(hA_folios))
    splitB = int(0.6 * len(hB_folios))
    tr_hA = [w for f in hA_folios[:splitA] for w in f.paragraph_words()]
    te_hA = [w for f in hA_folios[splitA:] for w in f.paragraph_words()]
    tr_hB = [w for f in hB_folios[:splitB] for w in f.paragraph_words()]
    te_hB = [w for f in hB_folios[splitB:] for w in f.paragraph_words()]

    # Also test MDL Core-only overlap between Herbal-A and Herbal-B!
    te_hA_cores = [seg_map[w][1] for w in te_hA]
    te_hB_cores = [seg_map[w][1] for w in te_hB]

    t31_pairs = [
        ("VMS:Herbal_A->Herbal_B", tr_hA, te_hA, tr_hB, te_hB),
        ("VMS:Herbal_B->Herbal_A", tr_hB, te_hB, tr_hA, te_hA),
    ]
    # Add within-Herbal-A split & within-Herbal-B split (same-dialect ceiling!)
    t31_pairs.append(("VMS:Herbal_A_self_split", tr_hA, te_hA, tr_hA, tr_hA[len(tr_hA)//2:]))
    # Better: 4-way split for Herbal_A self
    midA = len(te_hA) // 2
    t31_pairs.append(("VMS:Herbal_A1->Herbal_A2", tr_hA[:len(tr_hA)//2], te_hA[:midA], tr_hA[len(tr_hA)//2:], te_hA[midA:]))

    # Add natural-language cross-language & same-language dialect benchmarks (matched to ~5000 train / ~3500 test!)
    def _slice_pair(w1: Sequence[str], w2: Sequence[str], n_tr: int = 5000, n_te: int = 3500):
        return w1[:n_tr], w1[n_tr : n_tr + n_te], w2[:n_tr], w2[n_tr : n_tr + n_te]

    nl_benchmarks = [
        ("NL_same:Latin_herbal->Celsus", "med:lat_med_herbal", "genre:lat_celsus5"),
        ("NL_same:MidEng->Henslow", "med:enm", "genre:enm_henslow"),
        ("NL_same:OldFr->Menagier", "med:fro", "genre:frm_menagier"),
        ("NL_cross:Latin->Italian", "med:lat_med_herbal", "bible:Italian"),
        ("NL_cross:OldFr->Catalan", "med:fro", "genre:cat_coch"),
        ("NL_cross:MHG->MidEng", "med:gmh", "med:enm"),
    ]
    for pname, k1, k2 in nl_benchmarks:
        if k1 in corpora and k2 in corpora:
            tA, eA, tB, eB = _slice_pair(corpora[k1][1], corpora[k2][1])
            t31_pairs.append((pname, tA, eA, tB, eB))

    t31_res = {}
    for pname, trA, teA, trB, teB in t31_pairs:
        if pname == "VMS:Herbal_A_self_split":
            continue
        r = eval_pair_transduction(pname, trA, teA, trB, teB)
        t31_res[pname] = r
        print(
            f"  {pname:30s} | rawCos={r['raw_cos']:.3f} -> transCos={r['trans_cos']:.3f} (gain {r['cos_gain']:+.3f}) | "
            f"cov={r['raw_cov']:.3f}->{r['trans_cov']:.3f} | xent={r['raw_xent']:.2f}->{r['trans_xent']:.2f} (self {r['self_B_xent']:.2f})"
        )
        if pname.startswith("VMS:Herbal_A->"):
            print(f"    Learned suffix rules (A->B): {r['suffix_rules']}")
            print(f"    Learned char map (A->B):     {r['char_map']}")
    t31_res["Herbal_A_vs_B_MDL_core_cosine"] = round(weighted_cosine(Counter(te_hA_cores), Counter(te_hB_cores)), 4)
    print(f"  Herbal-A vs Herbal-B MDL Core-only cosine (untransformed): {t31_res['Herbal_A_vs_B_MDL_core_cosine']:.4f}")
    results["test_3_1_transducer"] = t31_res

    # --- TEST 3.2: Scribe ($H) vs. Section ($I) Variance Decomposition ---
    print()
    print("=== TEST 3.2: Scribe ($H) vs. Section ($I) JSD Variance Decomposition ===")
    t32_res = scribe_vs_section_decomposition(zl_folios, seg_map, min_tokens=80, seed=42)
    results["test_3_2_scribe_vs_section"] = t32_res
    print(f"  Folios with >=80 para tokens and known H, I: {t32_res['n_folios']}")
    print(f"  Hand x Section counts: {t32_res['hand_section_counts']}")
    for feat, fsum in t32_res["features"].items():
        print(
            f"  {feat:8s} | sameH_sameI={fsum['sameH_sameI']['mean']:.4f} (n={fsum['sameH_sameI']['n_pairs']:4d}) | "
            f"sameH_diffI={fsum['sameH_diffI']['mean']:.4f} (n={fsum['sameH_diffI']['n_pairs']:4d}) | "
            f"diffH_sameI={fsum['diffH_sameI']['mean']:.4f} (n={fsum['diffH_sameI']['n_pairs']:4d}) | "
            f"diffH_diffI={fsum['diffH_diffI']['mean']:.4f} | "
            f"scribeEff={fsum['scribe_effect_within_sec']:+.4f} vs secEff={fsum['section_effect_within_scribe']:+.4f} (p={fsum['p_sameHdiffI_vs_diffHsameI']:.2e})"
        )
    print("  Specific Core-stem JSD contrasts:")
    for k, v in t32_res["specific_core_contrasts"].items():
        print(f"    {k:34s}: mean_JSD={v['mean_jsd']:.4f} (n_pairs={v['n_pairs']})")

    # --- TEST 4.1: Direct Visual/Physical Label-to-Body Semantic Grounding ---
    print()
    print("=== TEST 4.1: Label-to-Body Semantic Grounding (Exact & Core-Stem) ===")
    t41_res = label_to_body_grounding(zl_folios, seg_map, n_perm=1000, seed=42)
    results["test_4_1_label_grounding"] = t41_res
    a = t41_res["test_4_1a_same_folio"]
    print(f"  Folios with both labels & body: {a['n_folios_with_both']} (in valid >=2 strata: {a['n_folios_in_valid_strata']})")
    print(f"  Valid strata: {a['strata_sizes']}")
    for nm, m in a["metrics"].items():
        print(
            f"    {nm:18s} | obs={m['obs']:.4f} vs null={m['null_mean']:.4f} +- {m['null_sd']:.4f} | "
            f"z={m['z']:+6.2f} | p={m['p_one_sided']:.4f}"
        )
    print("  By stratum (exact IDF-weighted):")
    for st, sv in a["by_stratum"].items():
        print(
            f"    {st:8s} (folios={sv['n_folios']:2d}, lbls={sv['n_labels']:3d}) | "
            f"obs={sv['obs_idf']:.4f} vs null={sv['null_idf']:.4f} | z={sv['z']:+6.2f} | p={sv['p']:.4f}"
        )
    b = t41_res["test_4_1b_pharma_to_herbal"]
    print(f"  Test 4.1B Pharma labels (tok={b['n_pharma_label_tokens']}, types={b['n_pharma_label_types']}, rare df<=5: {b['n_rare_pharma_labels_df_le_5']}):")
    print("    Exact hit rates:", b["exact_hit_rate_in"])
    print("    Rare pharma label (df<=5) overlap:", b["rare_pharma_lbl_type_overlap_with"])

    # --- POST-HOC DIAGNOSTIC: Cross-Word Boundary Coupling ---
    print()
    print("=== POST-HOC DIAGNOSTIC: Cross-Word Boundary Coupling (Last-Char -> First-Char) ===")
    bc_res = boundary_coupling_diagnostic(zl_folios, seg_map)
    results["posthoc_boundary_coupling"] = bc_res
    for nm, d in bc_res.items():
        print(
            f"  {nm:8s} | n={d['n_pairs']:5d} | MI(lastCh->firstCh)={d['MI_lastCh_firstCh']:.4f} | "
            f"excl_top30={d['MI_lastCh_firstCh_excl_top30']:.4f} (n={d['n_pairs_excl_top30']}) | "
            f"extra CMI(S->P | chars)={d['CMI_S_P_given_chars']:.4f}"
        )
        if nm == "VMS_B":
            print("    VMS_B Top enriched (last->first) PMI:", [(lc, fc, pmi, cnt) for pmi, lc, fc, cnt, _ in d["top_enriched_char_gaps"][:8]])
            print("    VMS_B Top depleted (last->first) PMI:", [(lc, fc, pmi, cnt) for pmi, lc, fc, cnt, _ in d["top_depleted_char_gaps"][-8:]])

    out_path = OUT_DIR / "phase3_4_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 3 & 4 results to {out_path}")


if __name__ == "__main__":
    main()

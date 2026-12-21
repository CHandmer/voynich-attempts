"""
Phase 10: Pre-Registered Tests 10.1 & 10.2
  - Test 10.1: Lossless BPE-20 Atomic-Chunk Bigram/Trigram + Paragraph-Aware Compact Model
      * Strictly normalized (max |sum(P)-1.0| < 1e-12 verified by assertion!)
      * 100% lossless round-trip tokenization ("".join(tok(w)) == w verified on EVERY held-out word!)
      * Tests whether <= 900 parameters (ZERO memorized word lexicon!) BREAK BELOW the
        8,618-param adaptive raw-EVA Char 4-gram ceiling (1.8300 bpc) on strict 5-fold CV!
      * Benchmarks the IDENTICAL compact model on Medieval Latin & English recipes!
  - Test 10.2: Zodiac 360-Nymph Calendar / Ordinal / Cross-Sign Alignment Test ($I=Z, f70v2-f73v)
      * 10.2A: Sequential ring-order progression (adjacent nymphs i, i+1 vs 500 within-ring shuffles)
      * 10.2B: Cross-sign angular alignment (direct index & best cyclic shift vs 500 random permutations)
      * 10.2C: Zodiac lexical specificity vs Currier A/B body text & Herbal/Pharma labels
CPU-only, reproducible RNG seeds, outputs saved to data/collab/gemini/phase10_results.json.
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
from ivtff_parser import RAW_DIR, ROOT, Folio, Locus, load_comparison_corpora, parse_ivtff
from phase2_slots_retest import fit_mdl_slots
from phase2_structure import norm_lev
from phase5b_compact_models import eval_char_ngram_lm
from phase6d_adaptive_trigram import eval_unconstrained_adaptive_4gram_ceiling
from phase8b_final_compact import folio_regime

OUT_DIR = ROOT / "data" / "collab" / "gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOS = "<BOS>"
EOS = "<EOS>"


# ---------------------------------------------------------------------------
# Lossless Deterministic BPE-M Atomic-Chunk Tokenizer
# ---------------------------------------------------------------------------

class DeterministicBPE:
    """
    Learns M ordered merge rules strictly on training words.
    Tokenizes any word deterministically by applying the M merge rules in order.
    Guaranteed 100% lossless: "".join(tokenize(w)) == w for EVERY string w!
    """

    def __init__(self, n_merges: int = 20):
        self.n_merges = n_merges
        self.merges: List[Tuple[str, str]] = []
        self.vocab: List[str] = []
        self._cache: Dict[str, Tuple[str, ...]] = {}

    def fit(self, words: Sequence[str]) -> None:
        wc = Counter(words)
        seqs: Dict[Tuple[str, ...], int] = {tuple(w): cnt for w, cnt in wc.items() if w}
        base_chars = sorted(set("".join(wc.keys())))
        merges: List[Tuple[str, str]] = []

        for _ in range(self.n_merges):
            pair_cnt = Counter()
            for seq, cnt in seqs.items():
                for i in range(len(seq) - 1):
                    pair_cnt[(seq[i], seq[i + 1])] += cnt
            if not pair_cnt:
                break
            best_pair, cnt = pair_cnt.most_common(1)[0]
            if cnt < 25:
                break
            merges.append(best_pair)
            a, b = best_pair
            ab = a + b
            new_seqs: Dict[Tuple[str, ...], int] = {}
            for seq, c in seqs.items():
                out = []
                i = 0
                L = len(seq)
                while i < L:
                    if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                        out.append(ab)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                t = tuple(out)
                new_seqs[t] = new_seqs.get(t, 0) + c
            seqs = new_seqs

        self.merges = merges
        merged_syms = [a + b for a, b in merges]
        self.vocab = sorted(set(base_chars + merged_syms))
        self._cache = {}

    def tokenize(self, word: str) -> Tuple[str, ...]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        seq = list(word)
        for a, b in self.merges:
            if len(seq) < 2:
                break
            ab = a + b
            out = []
            i = 0
            L = len(seq)
            while i < L:
                if i + 1 < L and seq[i] == a and seq[i + 1] == b:
                    out.append(ab)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        t = tuple(seq)
        # Explicit lossless invariant check!
        assert "".join(t) == word, f"Lossless BPE violation: {t} != {word}"
        self._cache[word] = t
        return t


# ---------------------------------------------------------------------------
# Test 10.1: Compact Atomic-Chunk Bigram/Trigram + Paragraph-Aware Model
# ---------------------------------------------------------------------------

class CompactAtomicChunkModel:
    """
    Strictly normalized, 100% lossless, ZERO-memorized-word-lexicon model operating
    over BPE-M atomic Voynich glyphs/chunks (~45 symbols -> 1 chunk bigram spans 4-6 EVA chars!).
    Includes:
      1. BPE-M merge table (M pairs = 2*M ints; counted transparently as M merge params!)
      2. Pruned atomic-chunk unigrams + top K_bi bigrams + top K_tri trigrams (exact tail-mass backoff!)
      3. 4-regime scribe shifts ('1E', '1L', '2', '3' -> top n_scribe chunk bigrams per regime)
      4. Line-position & continuous line-interior slopes on first-chunk & last-chunk EOS
      5. Cross-space boundary lifts: (prev_last_char -> next_first_chunk)
      6. Paragraph-aware causal subword + word cache (higher weight on current paragraph
         vs rest of folio, exploiting Test 9.2's 2.06x paragraph-boundary reset!)
    """

    def __init__(
        self,
        n_bpe: int = 20,
        k_bi: int = 250,
        k_tri: int = 200,
        n_scribe_per_reg: int = 16,
        n_lp_lifts: int = 36,
        n_grad_slopes: int = 12,
        n_bnd_lifts: int = 55,
        d2: float = 1.5,
        d3: float = 2.0,
    ):
        self.n_bpe = n_bpe
        self.k_bi = k_bi
        self.k_tri = k_tri
        self.n_scribe_per_reg = n_scribe_per_reg
        self.n_lp_lifts = n_lp_lifts
        self.n_grad_slopes = n_grad_slopes
        self.n_bnd_lifts = n_bnd_lifts
        self.d2 = d2
        self.d3 = d3

        self.bpe = DeterministicBPE(n_merges=n_bpe)
        self.syms: List[str] = []
        self.p1: Dict[str, float] = {}
        self.bi_kept: Dict[str, Dict[str, float]] = {}
        self.bi_ctx_tot: Dict[str, float] = {}
        self.tri_kept: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.tri_ctx_tot: Dict[Tuple[str, str], float] = {}
        self.reg_bi_mult: Dict[str, Dict[Tuple[str, str], float]] = {}
        self.lp_fc_lifts: Dict[Tuple[str, str], float] = {}
        self.lp_eos_lifts: Dict[Tuple[str, str], float] = {}
        self.grad_fc_slopes: Dict[str, float] = {}
        self.grad_eos_slopes: Dict[str, float] = {}
        self.bnd_lifts: Dict[Tuple[str, str], float] = {}
        self.param_counts: Dict[str, int] = {}

    def fit(self, train_folios, use_regimes: bool = True) -> None:
        all_w = [w for f in train_folios for w in f.paragraph_words()]
        self.bpe.fit(all_w)
        # Ensure all single base chars + merged chunks + EOS are in self.syms
        self.syms = list(self.bpe.vocab) + [EOS]
        V_ch = len(self.bpe.vocab)
        V_s = len(self.syms)

        uni = Counter()
        bi = Counter(); bi_ctx = Counter()
        tri = Counter(); tri_ctx = Counter()
        reg_bi: Dict[str, Counter] = defaultdict(Counter)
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
                    chunks = self.bpe.tokenize(w)
                    seq = [BOS, BOS] + list(chunks) + [EOS]
                    for i in range(2, len(seq)):
                        a, b, c = seq[i - 2], seq[i - 1], seq[i]
                        uni[c] += 1
                        bi[(b, c)] += 1; bi_ctx[b] += 1
                        tri[(a, b, c)] += 1; tri_ctx[(a, b)] += 1
                        reg_bi[reg][(b, c)] += 1; reg_tot[reg] += 1
                    f_ck, l_ck = chunks[0], chunks[-1]
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    lp_fc[lp][f_ck] += 1; lp_lc[lp][l_ck] += 1; lp_tot[lp] += 1
                    fc_tot[f_ck] += 1; lc_tot[l_ck] += 1
                    if L >= 6 and 1 <= idx <= L - 2:
                        u = (idx - 1) / float(L - 3)
                        if u < 0.45:
                            fc_early[f_ck] += 1; lc_early[l_ck] += 1; n_e += 1
                        elif u > 0.55:
                            fc_late[f_ck] += 1; lc_late[l_ck] += 1; n_l += 1
                    if idx > 0:
                        plc = ws[idx - 1][-1]
                        bnd_pair[(plc, f_ck)] += 1; bnd_prev[plc] += 1; bnd_next[f_ck] += 1

        tot_u = sum(uni.values())
        self.p1 = {c: (uni[c] + 0.5) / (tot_u + 0.5 * V_s) for c in self.syms}

        self.bi_kept = defaultdict(dict)
        kept_bi = bi.most_common(self.k_bi)
        kept_bi_set = set()
        for (b, c), cnt in kept_bi:
            self.bi_kept[b][c] = float(cnt)
            kept_bi_set.add((b, c))
        self.bi_ctx_tot = {b: float(bi_ctx[b]) for b in self.bi_kept}

        self.tri_kept = defaultdict(dict)
        kept_tri = tri.most_common(self.k_tri)
        for (a, b, c), cnt in kept_tri:
            self.tri_kept[(a, b)][c] = float(cnt)
        self.tri_ctx_tot = {ctx: float(tri_ctx[ctx]) for ctx in self.tri_kept}

        # 4-regime scribe shifts on kept chunk bigrams!
        tot_bi_all = sum(bi.values())
        n_scr_p = 0
        self.reg_bi_mult = {}
        for reg in (["1E", "1L", "2", "3", "other"] if use_regimes else ["other"]):
            self.reg_bi_mult[reg] = {}
            if reg == "other" or reg_tot[reg] < 100:
                continue
            rt = reg_tot[reg]
            cands = []
            for key in kept_bi_set:
                p_r = (reg_bi[reg][key] + 3.0) / (rt + 3.0 * len(kept_bi_set))
                p_g = (bi[key] + 3.0) / (tot_bi_all + 3.0 * len(kept_bi_set))
                ratio = p_r / p_g
                cands.append((abs(math.log(ratio)) * math.sqrt(reg_bi[reg][key] + 1.0), key, ratio))
            cands.sort(reverse=True)
            for _, key, ratio in cands[: self.n_scribe_per_reg]:
                self.reg_bi_mult[reg][key] = ratio
                n_scr_p += 1

        # Line-position lifts on first_chunk & last_chunk EOS
        tot_w = max(1, sum(fc_tot.values()))
        fc_marg = {c: (fc_tot[c] + 1.0) / (tot_w + V_ch) for c in self.bpe.vocab}
        lc_marg = {c: (lc_tot[c] + 1.0) / (tot_w + V_ch) for c in self.bpe.vocab}
        lp_cands = []
        for lp in ["pstart", "lstart"]:
            nt = max(1, lp_tot[lp])
            for c in self.bpe.vocab:
                lift = ((lp_fc[lp][c] + 2.0) / (nt + 2.0 * V_ch)) / fc_marg[c]
                lp_cands.append((abs(math.log(lift)) * math.sqrt(lp_fc[lp][c] + 1), "fc", lp, c, lift))
        nt_e = max(1, lp_tot["lend"])
        for c in self.bpe.vocab:
            lift = ((lp_lc["lend"][c] + 2.0) / (nt_e + 2.0 * V_ch)) / lc_marg[c]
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
            for c in self.bpe.vocab:
                sl = math.log(((fc_late[c] + 3.0) / (n_l + 3.0 * V_ch)) / ((fc_early[c] + 3.0) / (n_e + 3.0 * V_ch))) * 1.35
                gr_cands.append((abs(sl) * math.sqrt(fc_early[c] + fc_late[c] + 1.0), "fc", c, sl))
                sl_l = math.log(((lc_late[c] + 3.0) / (n_l + 3.0 * V_ch)) / ((lc_early[c] + 3.0) / (n_e + 3.0 * V_ch))) * 1.35
                gr_cands.append((abs(sl_l) * math.sqrt(lc_early[c] + lc_late[c] + 1.0), "eos", c, sl_l))
            gr_cands.sort(reverse=True)
            for _, kind, c, sl in gr_cands[: self.n_grad_slopes]:
                if kind == "fc":
                    self.grad_fc_slopes[c] = sl
                else:
                    self.grad_eos_slopes[c] = sl

        # Cross-space boundary lifts (prev_last_char -> next_first_chunk!)
        tot_b = max(1, sum(bnd_prev.values()))
        b_cands = []
        for (plc, fck), cnt in bnd_pair.items():
            p_cond = (cnt + 2.0) / (bnd_prev[plc] + 2.0 * V_ch)
            p_marg = (bnd_next[fck] + 2.0) / (tot_b + 2.0 * V_ch)
            lift = p_cond / p_marg
            b_cands.append((abs(math.log(lift)) * (cnt + bnd_prev[plc] * p_marg) * 0.5, plc, fck, lift))
        b_cands.sort(reverse=True)
        self.bnd_lifts = {}
        for _, plc, fck, lift in b_cands[: self.n_bnd_lifts]:
            self.bnd_lifts[(plc, fck)] = lift

        self.param_counts = {
            "bpe_merges": len(self.bpe.merges),
            "unigrams": len(self.syms) - 1,
            "chunk_bigrams": len(kept_bi),
            "chunk_trigrams": len(kept_tri),
            "scribe_shifts": n_scr_p,
            "line_pos_lifts": len(self.lp_fc_lifts) + len(self.lp_eos_lifts),
            "line_interior_slopes": len(self.grad_fc_slopes) + len(self.grad_eos_slopes),
            "boundary_lifts": len(self.bnd_lifts),
            "para_cache_scalars": 6,
        }

    def total_params(self) -> int:
        return sum(self.param_counts.values())

    def next_chunk_dist(
        self,
        a: str,
        b: str,
        regime: str = "other",
        lp: str = "mid",
        u_pos: float = 0.5,
        prev_last_char: str | None = None,
    ) -> Dict[str, float]:
        """Exact tail-mass-preserving normalized distribution over next atomic chunk + EOS."""
        bi_row = self.bi_kept.get(b)
        if bi_row:
            rm = self.reg_bi_mult.get(regime, {})
            raw_kb = sum(bi_row.values())
            tail_b = max(0.0, self.bi_ctx_tot[b] - raw_kb)
            adj_b = {}
            adj_kb = 0.0
            for c, cnt in bi_row.items():
                v = cnt * rm.get((b, c), 1.0)
                adj_b[c] = v
                adj_kb += v
            al2 = adj_kb / (adj_kb + tail_b + self.d2)
            p2 = {c: al2 * (adj_b.get(c, 0.0) / max(1e-12, adj_kb)) + (1.0 - al2) * self.p1[c] for c in self.syms}
        else:
            p2 = dict(self.p1)

        tri_row = self.tri_kept.get((a, b))
        if tri_row:
            raw_kt = sum(tri_row.values())
            tail_t = max(0.0, self.tri_ctx_tot[(a, b)] - raw_kt)
            al3 = raw_kt / (raw_kt + tail_t + self.d3)
            dist = {c: al3 * (tri_row.get(c, 0.0) / max(1e-12, raw_kt)) + (1.0 - al3) * p2[c] for c in self.syms}
        else:
            dist = p2

        du = u_pos - 0.5
        if a == BOS and b == BOS:
            dist[EOS] = 0.0
            if lp in ("pstart", "lstart"):
                for c in self.bpe.vocab:
                    lf = self.lp_fc_lifts.get((lp, c))
                    if lf is not None:
                        dist[c] *= lf
            elif lp == "mid" and abs(du) > 1e-6:
                for c, sl in self.grad_fc_slopes.items():
                    dist[c] *= math.exp(sl * du)
            if prev_last_char is not None:
                for c in self.bpe.vocab:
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

        z = sum(dist.values())
        inv_z = 1.0 / max(1e-12, z)
        return {c: v * inv_z for c, v in dist.items()}

    def verify_normalization(self) -> float:
        max_err = 0.0
        sample_ck = self.bpe.vocab[min(5, len(self.bpe.vocab) - 1)]
        for a, b in [(BOS, BOS), (BOS, sample_ck), (sample_ck, sample_ck)]:
            for lp in ["pstart", "lstart", "mid", "lend"]:
                d = self.next_chunk_dist(a, b, regime="2", lp=lp, u_pos=0.25, prev_last_char="y")
                err = abs(sum(d.values()) - 1.0)
                if err > max_err:
                    max_err = err
        assert max_err < 1e-12, f"Chunk norm error {max_err}"
        return max_err

    def score_heldout(
        self,
        test_folios,
        use_regimes: bool = True,
        cross_folio_adapt: bool = False,
    ) -> Dict[str, float]:
        """
        Strictly causal, 100% lossless held-out bits per RAW EVA CHARACTER (`sum(len(w)+1)`),
        combining:
          - Static compact atomic-chunk model
          - Paragraph-aware causal subword chunk-bigram/trigram adaptation (higher weight on
            CURRENT PARAGRAPH vs earlier paragraphs on the same folio -> Test 9.2!)
          - Paragraph-aware boundary-preserving exact-word cache!
        """
        bits_stat = 0.0
        bits_page = 0.0
        bits_para = 0.0
        n_words = 0
        n_raw_chars = 0

        reg_bi: Dict[str, Counter] = defaultdict(Counter)
        reg_bi_ctx: Dict[str, Counter] = defaultdict(Counter)

        for f in test_folios:
            reg = folio_regime(f) if use_regimes else "other"
            # Page-level subword & word caches
            pg_bi: Counter = Counter(); pg_bi_ctx: Counter = Counter()
            pg_tri: Counter = Counter(); pg_tri_ctx: Counter = Counter()
            page_hist: List[str] = []
            # Paragraph-level subword & word caches (reset on every paragraph start!)
            pa_bi: Counter = Counter(); pa_bi_ctx: Counter = Counter()
            pa_tri: Counter = Counter(); pa_tri_ctx: Counter = Counter()
            para_hist: List[str] = []

            if cross_folio_adapt and reg_bi[reg]:
                for k in list(reg_bi[reg].keys()):
                    reg_bi[reg][k] *= 0.85
                    if reg_bi[reg][k] < 0.05:
                        del reg_bi[reg][k]
                for k in list(reg_bi_ctx[reg].keys()):
                    reg_bi_ctx[reg][k] *= 0.85
                    if reg_bi_ctx[reg][k] < 0.05:
                        del reg_bi_ctx[reg][k]

            for loc in f.loci:
                if loc.locus_type != "P" or not loc.words:
                    continue
                if loc.is_para_start:
                    pa_bi.clear(); pa_bi_ctx.clear()
                    pa_tri.clear(); pa_tri_ctx.clear()
                    para_hist.clear()
                ws = loc.words
                L = len(ws)
                for idx, w in enumerate(ws):
                    chunks = self.bpe.tokenize(w)  # verifies "".join(chunks) == w!
                    lp = "pstart" if (loc.is_para_start and idx == 0) else ("lstart" if idx == 0 else ("lend" if idx == L - 1 else "mid"))
                    u_pos = idx / max(1.0, float(L - 1))
                    plc = ws[idx - 1][-1] if idx > 0 else None

                    seq = [BOS, BOS] + list(chunks) + [EOS]
                    lp_s = lp_pg = lp_pa = 0.0
                    for i in range(2, len(seq)):
                        a, b, tgt = seq[i - 2], seq[i - 1], seq[i]
                        bd = self.next_chunk_dist(a, b, regime=reg, lp=lp, u_pos=u_pos, prev_last_char=plc)
                        p0 = bd.get(tgt, 1e-12)
                        lp_s += math.log2(max(1e-12, p0))

                        # Page-only adaptive subword cache
                        pgb = pg_bi_ctx.get(b, 0.0)
                        pgt = pg_tri_ctx.get((a, b), 0.0)
                        hrb = reg_bi_ctx[reg].get(b, 0.0) if cross_folio_adapt else 0.0
                        wb = 1.0
                        w_pgb = (pgb / (pgb + 12.0)) * 0.55 if pgb > 0 else 0.0
                        w_pgt = (pgt / (pgt + 6.0)) * 0.85 if pgt > 0 else 0.0
                        w_hrb = (hrb / (hrb + 25.0)) * 0.40 if hrb > 0 else 0.0
                        p_pgb = (pg_bi.get((b, tgt), 0.0) / pgb) if pgb > 0 else 0.0
                        p_pgt = (pg_tri.get((a, b, tgt), 0.0) / pgt) if pgt > 0 else 0.0
                        p_hrb = (reg_bi[reg].get((b, tgt), 0.0) / hrb) if (cross_folio_adapt and hrb > 0) else 0.0
                        p_val_pg = (wb * p0 + w_pgb * p_pgb + w_pgt * p_pgt + w_hrb * p_hrb) / (wb + w_pgb + w_pgt + w_hrb)
                        lp_pg += math.log2(max(1e-12, p_val_pg))

                        # Paragraph-aware adaptive subword cache (adds current-paragraph boost!)
                        pab = pa_bi_ctx.get(b, 0.0)
                        pat = pa_tri_ctx.get((a, b), 0.0)
                        w_pab = (pab / (pab + 8.0)) * 0.45 if pab > 0 else 0.0
                        w_pat = (pat / (pat + 4.0)) * 0.65 if pat > 0 else 0.0
                        p_pab = (pa_bi.get((b, tgt), 0.0) / pab) if pab > 0 else 0.0
                        p_pat = (pa_tri.get((a, b, tgt), 0.0) / pat) if pat > 0 else 0.0
                        p_val_pa = (
                            wb * p0 + w_pgb * p_pgb + w_pgt * p_pgt + w_hrb * p_hrb + w_pab * p_pab + w_pat * p_pat
                        ) / (wb + w_pgb + w_pgt + w_hrb + w_pab + w_pat)
                        lp_pa += math.log2(max(1e-12, p_val_pa))

                    # Boundary-preserving exact word cache (paragraph + page!)
                    def _bnd_cache_prob(hist: List[str], tau: float) -> float:
                        if not hist:
                            return 0.0
                        hl = len(hist)
                        st = max(0, hl - 100)
                        wn = wd = 0.0
                        for j in range(st, hl):
                            rw = hist[j]
                            fck = self.bpe.tokenize(rw)[0]
                            wt = math.exp(-(hl - j) / tau) * (self.bnd_lifts.get((plc, fck), 1.0) if plc is not None else 1.0)
                            wd += wt
                            if rw == w:
                                wn += wt
                        return wn / max(1e-12, wd)

                    p_pg_ad = 2.0 ** max(-35.0, lp_pg)
                    if page_hist:
                        p_ex_pg = _bnd_cache_prob(page_hist, 35.0)
                        lp_pg_fin = math.log2(max(1e-12, 0.91 * p_pg_ad + 0.09 * p_ex_pg))
                    else:
                        lp_pg_fin = lp_pg

                    p_pa_ad = 2.0 ** max(-35.0, lp_pa)
                    if para_hist:
                        p_ex_pa = _bnd_cache_prob(para_hist, 25.0)
                        p_ex_pg = _bnd_cache_prob(page_hist, 45.0)
                        lp_pa_fin = math.log2(max(1e-12, 0.87 * p_pa_ad + 0.08 * p_ex_pa + 0.05 * p_ex_pg))
                    elif page_hist:
                        p_ex_pg = _bnd_cache_prob(page_hist, 45.0)
                        lp_pa_fin = math.log2(max(1e-12, 0.94 * p_pa_ad + 0.06 * p_ex_pg))
                    else:
                        lp_pa_fin = lp_pa

                    bits_stat -= lp_s
                    bits_page -= lp_pg_fin
                    bits_para -= lp_pa_fin
                    n_words += 1
                    n_raw_chars += len(w) + 1

                    # Strictly CAUSAL update AFTER scoring word w!
                    for i in range(2, len(seq)):
                        a, b, c = seq[i - 2], seq[i - 1], seq[i]
                        pg_bi[(b, c)] += 1.0; pg_bi_ctx[b] += 1.0
                        pg_tri[(a, b, c)] += 1.0; pg_tri_ctx[(a, b)] += 1.0
                        pa_bi[(b, c)] += 1.0; pa_bi_ctx[b] += 1.0
                        pa_tri[(a, b, c)] += 1.0; pa_tri_ctx[(a, b)] += 1.0
                        if cross_folio_adapt:
                            reg_bi[reg][(b, c)] += 1.0; reg_bi_ctx[reg][b] += 1.0
                    page_hist.append(w)
                    para_hist.append(w)

        return {
            "static_bpc": round(bits_stat / max(1, n_raw_chars), 4),
            "page_adapt_bpc": round(bits_page / max(1, n_raw_chars), 4),
            "para_adapt_bpc": round(bits_para / max(1, n_raw_chars), 4),
            "para_adapt_bpw": round(bits_para / max(1, n_words), 4),
        }


def make_nl_pseudo_folios(words: Sequence[str], n_folios: int = 210, w_per_folio: int = 165) -> List[Folio]:
    """Build pseudo-folios matching Voynich's exact token/line/paragraph geometry for fair NL comparison."""
    folios = []
    pos = 0
    for fi in range(n_folios):
        f = Folio(folio_id=f"p{fi}", meta={"H": "1", "I": "H", "Q": "A", "L": "A"})
        chunk = list(words[pos : pos + w_per_folio])
        pos += w_per_folio
        if len(chunk) < 30:
            break
        lines = [chunk[i : i + 9] for i in range(0, len(chunk), 9)]
        for li, ln in enumerate(lines):
            pstart = (li % 6 == 0)
            f.loci.append(
                Locus(
                    folio=f.folio_id,
                    line_id=str(li + 1),
                    pos_marker="*" if pstart else "+",
                    locus_type="P",
                    locus_subtype="P0",
                    is_para_start=pstart,
                    is_para_end=(li % 6 == 5),
                    words=ln,
                    raw_text="",
                )
            )
        folios.append(f)
    return folios


# ---------------------------------------------------------------------------
# Test 10.2: Zodiac 360-Nymph Calendar / Ordinal / Cross-Sign Alignment Test
# ---------------------------------------------------------------------------

def zodiac_nymph_analysis(zl_folios, seg_map: Dict[str, Tuple[str, str, str]], n_perm: int = 500, seed: int = 42) -> Dict[str, object]:
    rng = random.Random(seed)
    z_folios = [f for f in zl_folios if f.section == "Z"]

    # Extract ordered Lz nymph labels per folio (note: some Lz loci have 1 word, a few have 2;
    # keep full locus string joined by '' or first word — check both! Using first word of each Lz locus cleanly represents each nymph!)
    rings_all: List[Tuple[str, List[str]]] = []
    all_lz_words: List[str] = []
    for f in z_folios:
        lbls = [loc.words[0] for loc in f.loci if loc.locus_subtype == "Lz" and loc.words]
        rings_all.append((f.folio_id, lbls))
        for loc in f.loci:
            if loc.locus_subtype == "Lz":
                all_lz_words.extend(loc.words)

    lev_cache: Dict[Tuple[str, str], float] = {}

    def _d(u: str, v: str) -> float:
        key = (u, v) if u <= v else (v, u)
        val = lev_cache.get(key)
        if val is None:
            val = norm_lev(u, v)
            lev_cache[key] = val
        return val

    # --- 10.2A: Sequential Ring-Order Progression (adjacent nymphs i, i+1 modulo ring length!) ---
    def _ring_adj_stats(r_list: List[Tuple[str, List[str]]]) -> Tuple[float, float, float]:
        dists = []
        same_fc = same_lc = tot = 0
        for _, lbls in r_list:
            m = len(lbls)
            if m < 5:
                continue
            for i in range(m):
                a, b = lbls[i], lbls[(i + 1) % m]
                tot += 1
                if a != b:
                    dists.append(_d(a, b))
                if a[0] == b[0]:
                    same_fc += 1
                if a[-1] == b[-1]:
                    same_lc += 1
        return float(np.mean(dists)), same_fc / max(1, tot), same_lc / max(1, tot)

    obs_d, obs_fc, obs_lc = _ring_adj_stats(rings_all)
    null_d, null_fc, null_lc = [], [], []
    for _ in range(n_perm):
        sh = []
        for fid, lbls in rings_all:
            c = list(lbls)
            rng.shuffle(c)
            sh.append((fid, c))
        nd, nfc, nlc = _ring_adj_stats(sh)
        null_d.append(nd); null_fc.append(nfc); null_lc.append(nlc)

    def _z_p(obs_v, arr, lower_is_signal: bool = True):
        a = np.array(arr, dtype=np.float64)
        mu, sd = float(a.mean()), float(a.std(ddof=1))
        z = (obs_v - mu) / max(1e-9, sd)
        p = float((np.sum(a <= obs_v) + 1) / (len(a) + 1)) if lower_is_signal else float((np.sum(a >= obs_v) + 1) / (len(a) + 1))
        return {"obs": round(obs_v, 4), "null_mean": round(mu, 4), "z": round(z, 2), "p": round(p, 4)}

    t10_2a = {
        "n_signs": len(rings_all),
        "n_nymph_loci": sum(len(x[1]) for x in rings_all),
        "adj_nonid_edit_dist": _z_p(obs_d, null_d, lower_is_signal=True),
        "adj_same_first_char": _z_p(obs_fc, null_fc, lower_is_signal=False),
        "adj_same_last_char": _z_p(obs_lc, null_lc, lower_is_signal=False),
    }

    # --- 10.2B: Cross-Sign Angular Alignment (both direct index AND best cyclic phase shift!) ---
    # Group into the 8 full signs (~28-30 nymphs) and 4 half signs (15 nymphs)
    full_signs = [(fid, lbls) for fid, lbls in rings_all if len(lbls) >= 28]
    half_signs = [(fid, lbls) for fid, lbls in rings_all if len(lbls) == 15]

    def _cross_sign_alignment(sign_group: List[Tuple[str, List[str]]], best_cyclic: bool = False) -> Dict[str, object]:
        def _score_group(sg):
            pair_scores = []
            exact_hits = 0
            tot_pos = 0
            for i in range(len(sg)):
                a = sg[i][1]
                for j in range(i + 1, len(sg)):
                    b = sg[j][1]
                    L = min(len(a), len(b))
                    if not best_cyclic:
                        ds = [_d(a[k], b[k]) for k in range(L)]
                        pair_scores.append(float(np.mean(ds)))
                        exact_hits += sum(1 for k in range(L) if a[k] == b[k])
                        tot_pos += L
                    else:
                        # Best cyclic rotation offset of b relative to a
                        best_m = min(float(np.mean([_d(a[k], b[(k + off) % len(b)]) for k in range(L)])) for off in range(len(b)))
                        pair_scores.append(best_m)
            return float(np.mean(pair_scores)), exact_hits / max(1, tot_pos)

        obs_m, obs_ex = _score_group(sign_group)
        null_m = []
        for _ in range(n_perm):
            sh = [(fid, rng.sample(lbls, len(lbls))) for fid, lbls in sign_group]
            nm, _ = _score_group(sh)
            null_m.append(nm)
        res = _z_p(obs_m, null_m, lower_is_signal=True)
        res["exact_pos_match_rate"] = round(obs_ex, 4)
        return res

    t10_2b = {
        "full_signs_28_30_direct": _cross_sign_alignment(full_signs, best_cyclic=False),
        "full_signs_28_30_best_cyclic": _cross_sign_alignment(full_signs, best_cyclic=True),
        "half_signs_15_direct": _cross_sign_alignment(half_signs, best_cyclic=False),
        "half_signs_15_best_cyclic": _cross_sign_alignment(half_signs, best_cyclic=True),
    }

    # --- 10.2C: Zodiac Lexical Specificity & Cross-Sign Repetition ---
    body_A = set(w for f in zl_folios if f.language == "A" for w in f.paragraph_words())
    body_B = set(w for f in zl_folios if f.language == "B" for w in f.paragraph_words())
    body_all = body_A | body_B
    non_z_lbls = set(w for f in zl_folios if f.section != "Z" for w in f.label_words())

    lz_counts = Counter(all_lz_words)
    # Count how many nymph words appear in >= 2 distinct Zodiac signs
    sign_df = Counter()
    for _, lbls in rings_all:
        for w in set(lbls):
            sign_df[w] += 1
    repeated_across_signs = [(w, c) for w, c in sign_df.most_common() if c >= 2]

    t10_2c = {
        "total_Lz_tokens": len(all_lz_words),
        "unique_Lz_types": len(lz_counts),
        "hapax_frac_in_Zodiac": round(sum(1 for v in lz_counts.values() if v == 1) / max(1, len(lz_counts)), 4),
        "frac_Lz_tokens_in_Body_all": round(sum(1 for w in all_lz_words if w in body_all) / max(1, len(all_lz_words)), 4),
        "frac_Lz_tokens_in_Body_A": round(sum(1 for w in all_lz_words if w in body_A) / max(1, len(all_lz_words)), 4),
        "frac_Lz_tokens_in_Body_B": round(sum(1 for w in all_lz_words if w in body_B) / max(1, len(all_lz_words)), 4),
        "frac_Lz_tokens_in_OtherLabels": round(sum(1 for w in all_lz_words if w in non_z_lbls) / max(1, len(all_lz_words)), 4),
        "n_types_in_ge2_signs": len(repeated_across_signs),
        "top_repeated_nymph_words": repeated_across_signs[:12],
    }

    return {"test_10_2a_ring_order": t10_2a, "test_10_2b_cross_sign": t10_2b, "test_10_2c_lexical": t10_2c}


def main() -> None:
    print("Loading Voynich ZL3b and comparison corpora...")
    zl_folios = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    para_folios = [f for f in zl_folios if f.paragraph_words()]
    all_w = [w for f in para_folios for w in f.paragraph_words()]
    seg_map = fit_mdl_slots(all_w, max_affix=3, n_iter=8, seed=42)
    corpora = load_comparison_corpora(min_tokens=36000)

    results = {}

    # --- TEST 10.1: Lossless BPE-20 Atomic-Chunk + Paragraph-Aware Compact Model ---
    print()
    print("=== TEST 10.1A: BPE-20 Atomic-Chunk + Paragraph-Aware Compact Model (Strict 5-Fold CV on Voynich) ===")
    print("  Reference unconstrained raw-EVA baselines (5-fold CV):")
    print("    Static Char 4-gram   (8,616 params): 1.8833 bpc")
    print("    Adaptive Char 4-gram (8,618 params): 1.8300 bpc")
    print()

    rng = random.Random(42)
    shuffled_folios = list(para_folios)
    rng.shuffle(shuffled_folios)
    n_folds = 5

    print(f"  {'Config':24s} | {'Params':>6s} | {'Static':>7s} | {'+PgAdapt':>8s} | {'+ParaAdapt':>10s} | {'bpw':>7s} | {'Chron+H':>7s}")
    print("  " + "-" * 84)
    cv_vms = {}
    for n_bpe, k_bi, k_tri in [
        (20, 150, 100),
        (20, 220, 160),
        (20, 300, 220),
        (25, 380, 300),
        (30, 450, 350),
    ]:
        st_l, pg_l, pa_l, bpw_l, ch_l = [], [], [], [], []
        ptot = 0
        p_detail = None
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(shuffled_folios) if idx % n_folds != fold]
            mod = CompactAtomicChunkModel(n_bpe=n_bpe, k_bi=k_bi, k_tri=k_tri)
            mod.fit(tr_f, use_regimes=True)
            if fold == 0:
                mod.verify_normalization()
                ptot = mod.total_params()
                p_detail = dict(mod.param_counts)
            sc = mod.score_heldout(te_f, use_regimes=True, cross_folio_adapt=False)
            st_l.append(sc["static_bpc"]); pg_l.append(sc["page_adapt_bpc"])
            pa_l.append(sc["para_adapt_bpc"]); bpw_l.append(sc["para_adapt_bpw"])
            te_ids = {f.folio_id for f in te_f}
            te_ord = [f for f in para_folios if f.folio_id in te_ids]
            ch_l.append(mod.score_heldout(te_ord, use_regimes=True, cross_folio_adapt=True)["para_adapt_bpc"])

        entry = {
            "params": ptot,
            "param_counts": p_detail,
            "static_bpc": round(float(np.mean(st_l)), 4),
            "page_adapt_bpc": round(float(np.mean(pg_l)), 4),
            "para_adapt_bpc": round(float(np.mean(pa_l)), 4),
            "para_adapt_bpw": round(float(np.mean(bpw_l)), 4),
            "chron_bpc": round(float(np.mean(ch_l)), 4),
        }
        cv_vms[f"BPE{n_bpe}_bi{k_bi}_tri{k_tri}"] = entry
        print(
            f"  BPE{n_bpe:2d},bi={k_bi:3d},tri={k_tri:3d}   | {ptot:6d} | "
            f"{entry['static_bpc']:7.4f} | {entry['page_adapt_bpc']:8.4f} | "
            f"{entry['para_adapt_bpc']:10.4f} | {entry['para_adapt_bpw']:7.4f} | {entry['chron_bpc']:7.4f}"
        )
    results["test_10_1_vms_bpe_cv5"] = cv_vms

    # --- Benchmark the IDENTICAL BPE-20 compact model vs 4-gram ceiling on Latin & English! ---
    print()
    print("=== TEST 10.1B: Identical Compact BPE-20 Model vs. 4-Gram Ceiling on Natural Languages ===")
    nl_bench = {}
    for cname in ["med:lat_med_herbal", "genre:eng_simples"]:
        if cname not in corpora:
            continue
        nl_f = make_nl_pseudo_folios(corpora[cname][1], n_folios=210, w_per_folio=165)
        sh_nl = list(nl_f)
        rng.shuffle(sh_nl)
        c4_s, c4_a, bpe_s, bpe_pa = [], [], [], []
        c4_p = bpe_p = 0
        for fold in range(n_folds):
            te_f = [f for idx, f in enumerate(sh_nl) if idx % n_folds == fold]
            tr_f = [f for idx, f in enumerate(sh_nl) if idx % n_folds != fold]
            r4, p4 = eval_char_ngram_lm(tr_f, te_f, order=4)
            a4, _ = eval_unconstrained_adaptive_4gram_ceiling(tr_f, te_f)
            c4_s.append(r4["bits_per_char"]); c4_a.append(a4); c4_p = p4
            mod = CompactAtomicChunkModel(n_bpe=20, k_bi=300, k_tri=220)
            mod.fit(tr_f, use_regimes=False)
            bpe_p = mod.total_params()
            sc = mod.score_heldout(te_f, use_regimes=False, cross_folio_adapt=False)
            bpe_s.append(sc["static_bpc"]); bpe_pa.append(sc["para_adapt_bpc"])
        nl_bench[cname] = {
            "static_char4_bpc": round(float(np.mean(c4_s)), 4),
            "static_char4_params": c4_p,
            "adapt_char4_bpc": round(float(np.mean(c4_a)), 4),
            "compact_bpe_params": bpe_p,
            "compact_bpe_static_bpc": round(float(np.mean(bpe_s)), 4),
            "compact_bpe_adapt_bpc": round(float(np.mean(bpe_pa)), 4),
            "gap_vs_adapt4": round(float(np.mean(bpe_pa) - np.mean(c4_a)), 4),
        }
        d = nl_bench[cname]
        print(
            f"  {cname:22s} | Char4({d['static_char4_params']:5d}p)={d['static_char4_bpc']:.4f} "
            f"(adapt={d['adapt_char4_bpc']:.4f}) | CompactBPE({d['compact_bpe_params']:3d}p)="
            f"{d['compact_bpe_adapt_bpc']:.4f} | gap_vs_adapt4={d['gap_vs_adapt4']:+.4f}"
        )
    results["test_10_1_nl_benchmark"] = nl_bench

    # --- TEST 10.2: Zodiac 360-Nymph Calendar / Ordinal / Cross-Sign Alignment ---
    print()
    print("=== TEST 10.2: Zodiac 360-Nymph Calendar / Ordinal / Cross-Sign Alignment Test ($I=Z) ===")
    t10_2 = zodiac_nymph_analysis(zl_folios, seg_map, n_perm=500, seed=42)
    results["test_10_2_zodiac"] = t10_2
    a = t10_2["test_10_2a_ring_order"]
    print(f"  10.2A Ring-Order Progression ({a['n_signs']} signs, {a['n_nymph_loci']} Lz nymphs):")
    print(f"    adj_nonid_edit_dist : {a['adj_nonid_edit_dist']}")
    print(f"    adj_same_first_char : {a['adj_same_first_char']}")
    print(f"    adj_same_last_char  : {a['adj_same_last_char']}")
    print("  10.2B Cross-Sign Angular Alignment:")
    for k, v in t10_2["test_10_2b_cross_sign"].items():
        print(f"    {k:30s}: {v}")
    print("  10.2C Zodiac Lexical Specificity:")
    for k, v in t10_2["test_10_2c_lexical"].items():
        print(f"    {k:30s}: {v}")

    out_path = OUT_DIR / "phase10_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(f"Saved full Phase 10 results to {out_path}")


if __name__ == "__main__":
    main()

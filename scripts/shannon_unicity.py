"""Pre-registered (NOTES 2026-11-23, Shannon): unicity and key equivocation. Arithmetic plus calibration on the existing solvers' objectives.
A: D_eff = (objective of the true key - mean objective of random keys) / N, for homophonic_attack and freq_search planted texts; unicity ratio N*D_eff/H(K);
   random-cipher spurious ceiling mu + sigma*sqrt(2 ln|K|). B: leaf table. C: codebook coverage. -> data/out_shannon_unicity.json"""
import sys, json, math, pathlib, collections
import numpy as np
from scipy.special import gammaln
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
LN2 = math.log(2)
def ceiling(mu, sd, HK): return mu + sd * math.sqrt(2 * HK * LN2)
def homophonic():
    import homophonic_attack as H
    T, herbal = H.lang_texts(); lp, lu = H.lm4(H.letters(T["Latin"])); HL = H.letters(herbal); ST = H.vms_streams(); out = {}
    for S, (tr, te, M) in ST.items():
        N = len(tr) + len(te); ptr, _, xtr, _ = H.plant(np.tile(HL, 1 + N // len(HL)), M, N, 7); n = len(ptr)
        def f(mp):
            plain = mp[ptr].astype(np.int32); cnt = np.bincount(plain, minlength=H.L).astype(float)
            return H.score_all(plain, lp) - 3.0 * n * H.kl(cnt, n, lu)
        true = np.zeros(M, np.int32)
        for s in range(M):
            ls = xtr[ptr == s]; true[s] = np.bincount(ls, minlength=H.L).argmax() if len(ls) else 0
        rng = np.random.default_rng(0); pu = np.exp2(lu); pu /= pu.sum()
        rnd = np.array([f(rng.choice(H.L, M, p=pu).astype(np.int32)) for _ in range(200)]); ft = f(true)
        HK = M * math.log2(26); mu, sd = rnd.mean(), rnd.std(ddof=1); Deff = (ft - mu) / n
        out[S] = dict(M=int(M), N=int(n), HK_bits=HK, f_true=float(ft), mu=float(mu), sd=float(sd), D_eff=float(Deff), ratio=float(n * Deff / HK),
                      U_symbols=float(HK / Deff), ceiling=float(ceiling(mu, sd, HK)), true_above_ceiling=bool(ft > ceiling(mu, sd, HK)))
        print("homophonic", S, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[S].items()}, flush=True)
    return out
def wordmap():
    import freq_align as F, freq_search as FS
    L = F.bible_lines("Latin"); cut = int(0.8 * len(L)); held = L[cut:]; orig = F.bible_lines
    F.bible_lines = lambda lang: L[:cut] if lang == "Latin" else orig(lang); lp, ltop = F.latin_lm(); F.bible_lines = orig
    vms = [l for v in F.OWN.values() for l in v]; NT = sum(map(len, vms))
    def size(lines, nt=NT):
        o, n = [], 0
        for l in lines:
            o.append(l); n += len(l)
            if n >= nt: break
        return o
    bc, bp = F.code(size(held), 3); C = F.M.corpora(10 ** 6); herb = F.chunk(F.GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])); hc, hp = F.code(size(herb), 1)
    HK = float(gammaln(101) / LN2); prev = json.load(open(D / "out_freq_search.json"))["main"]; best = {r["name"]: r["best_obj"] for r in prev}
    sets = [("[planted] held-out Latin Bible", bc, bp, 26), ("[planted] Latin herbal (out of domain)", hc, hp, 26), ("VMS own OCR", vms, None, 26)]
    sets += [(f"[null] VMS within-line shuffle {s}", F.shuf(vms, s), None, 26) for s in range(5)]
    hfa, _, _, _ = F.passages(hc, 6868 * 10 // 8); sets.append(("[freq_align setting] planted Latin herbal, 6.9k-token passages", hfa, hp, None))
    out = {}
    for name, lines, plain, _ in sets:
        if name.startswith("[freq_align"): tr = lines
        else:
            import random
            rng = random.Random(0); idx = list(range(len(lines))); rng.shuffle(idx); tr = [lines[i] for i in sorted(idx[: int(0.8 * len(idx))])]
        top = [w for w, _ in collections.Counter(w for l in tr for w in l).most_common(F.T)]; ix = {w: i for i, w in enumerate(top)}
        N, n = F.counts(tr, ix); pri = np.zeros((F.T, F.T)); ntop = int(N[:F.T, :].sum())
        rng = np.random.default_rng(0); rnd = []
        for _ in range(500):
            q = np.concatenate([rng.permutation(F.T), [F.UNK, F.BOS]]).astype(np.int64); rnd.append(FS.obj(N, lp, pri, q))
        rnd = np.array(rnd); mu, sd = rnd.mean(), rnd.std(ddof=1); ce = ceiling(mu, sd, HK); r = dict(n_tokens=n, n_top100_tokens=ntop, mu=float(mu), sd=float(sd), ceiling=float(ce), HK_bits=HK)
        if plain is not None:
            tq, _ = FS.true_key(ix, plain, ltop, N, lp, pri); ft = FS.obj(N, lp, pri, tq); Deff = (ft - mu) / ntop
            r.update(f_true=float(ft), D_eff_per_top_token=float(Deff), ratio=float(ntop * Deff / HK), true_above_ceiling=bool(ft > ce), true_z=float((ft - mu) / sd))
        if name in best: r.update(best_found=float(best[name]), best_z=float((best[name] - mu) / sd), best_above_ceiling=bool(best[name] > ce), best_gain_bits_over_mu=float(best[name] - mu))
        out[name] = r; print("wordmap", name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return out
def coverage():
    from genre_wordorder import OWN
    toks = [w for v in OWN.values() for l in v for w in l]; c = collections.Counter(toks); n = len(toks)
    cov = {k: float(sum(v for v in c.values() if v >= k) / n) for k in (2, 5, 10, 20)}
    per_page = {k: float(np.median([np.mean([c[w] >= k for l in v for w in l]) for v in OWN.values() if sum(map(len, v)) >= 50])) for k in (2, 5, 10, 20)}
    return dict(tokens=n, types=len(c), hapax_type_share=float(sum(v == 1 for v in c.values()) / len(c)), token_share_types_ge_k=cov, median_page_token_share_ge_k=per_page,
                pages=len(OWN), words_per_page=float(n / len(OWN)))
def table(A, W, Cv):
    """H(K) ranges per leaf, U in VMS words, N/U at MS / section / page scope. D values: per plaintext letter from part A (solver-usable, S2 median)
    and a model-free floor log2 27 - 2.46 (Latin CW coder bits/char, which over-estimates h, so this under-estimates D)."""
    Nms = Cv["tokens"]; Nsec = 5000; Npg = Cv["words_per_page"]
    # DEVIATION (post-run, NOTES): A's D_eff (5.5-7.5 bits/letter) exceeds log2 26, so it is a discrimination, not a redundancy. Letter D range is
    # [log2 26 - solver cross-entropy on the true planted plaintext, model-free floor log2 27 - 2.46]; D_eff is kept as the high end only for the ratio check.
    hp = [r["H"] for r in json.load(open(D / "out_homophonic_attack.json"))["runs"] if r["tag"] == "planted"]
    Dl_solver = float(math.log2(26) - np.mean(hp)); Dl_floor = math.log2(27) - 2.46
    Dw_top = W["[planted] held-out Latin Bible"]["D_eff_per_top_token"]; top_share = W["VMS own OCR"]["n_top100_tokens"] / W["VMS own OCR"]["n_tokens"]
    lg = lambda n: float(gammaln(n + 1) / LN2)
    rows = []
    def add(leaf, key, HK, unit, units_per_word, D, scope):
        lo, hi = HK; Dlo, Dhi = D
        U_hi = hi / (units_per_word[0] * Dlo); U_lo = lo / (units_per_word[1] * Dhi)
        Nsc = dict(MS=Nms, section=Nsec, page=Npg)[scope]
        rows.append(dict(leaf=leaf, key=key, HK_bits=[lo, hi], unit=unit, D_per_unit=[Dlo, Dhi], U_words=[U_lo, U_hi], scope=scope, N_scope=Nsc,
                         N_over_U=[Nsc / U_hi, Nsc / U_lo], undecidable_in_principle=bool(Nsc / U_lo < 1), unknown_if_spans_1=bool(Nsc / U_hi < 1 <= Nsc / U_lo)))
    # RESCALED per the pre-registered sweep (data/out_unicity_sweep.json): the homophonic solver needs N50 = 1,600 symbols for a 376-bit key (S2),
    # i.e. a practical D of 0.235 bits/letter. Range = [practical solver D, model-free Shannon floor].
    SW = json.load(open(D / "out_unicity_sweep.json"))["summary"]; Dl_sweep = SW["S2"]["D_from_sweep"]
    D_letter = (Dl_sweep, Dl_floor)
    add("Letter substitution, one symbol per letter", "26! table", (lg(26), lg(26)), "letter", (3, 6), D_letter, "MS")
    add("Homophonic letter cipher (any of S1-S6)", "M symbols -> 26 letters, M 19-80", (19 * math.log2(26), 80 * math.log2(26)), "letter", (1, 6), D_letter, "MS")
    add("Verbose cipher, one letter per VMS word", "≤ 4,000 word forms -> 26 letters, many-to-one", (26 * math.log2(4000), 4000 * math.log2(26)), "letter", (1, 1), D_letter, "MS")
    add("Verbose cipher, one syllable per VMS word", "syllable table of 300-1,000 entries", (300 * math.log2(4000), 1000 * math.log2(8000)), "syllable (≈ 2.5 letters)", (2.5, 2.5), D_letter, "MS")
    Dw_sweep = lg(100) / SW["bible"]["N50"]          # in-domain word-map N50 (tokens) defines U directly
    add("Codebook, top-100 words only", "100! assignment", (lg(100), lg(100)), "word", (1, 1), (Dw_sweep, Dw_sweep), "MS")
    add("Codebook or nomenclator, full vocabulary", f"{Cv['types']} VMS types -> 20k-50k Latin forms", (Cv["types"] * math.log2(20000), Cv["types"] * math.log2(50000)), "word", (1, 1), (1.0, 6.0), "MS")
    add("Position-dependent key: new substitution per page", "26! per page", (lg(26), lg(26)), "letter", (3, 6), D_letter, "page")
    add("Position-dependent key: new homophonic table per page", "M = 20-80 per page", (20 * math.log2(26), 80 * math.log2(26)), "letter", (1, 6), D_letter, "page")
    add("Position-dependent key: new codebook per section", "≈ 1,500 types per section", (1500 * math.log2(20000), 1500 * math.log2(50000)), "word", (1, 1), (1.0, 6.0), "section")
    add("Read-at-sight key (Casey's prior, my bits figure)", "≤ 500 bits, any mechanism", (50, 500), "letter", (1, 6), D_letter, "MS")
    add("Read-at-sight key applied per page", "≤ 500 bits per page", (50, 500), "letter", (1, 6), D_letter, "page")
    # added after advisor review: sparse messages (one plaintext letter per line, 5.66 words per line) shrink N; the rows above assume >= 1 letter per word
    add("Sparse message, one letter per line, read-at-sight key, whole book", "≤ 500 bits", (50, 500), "letter", (1 / 5.66, 1 / 5.66), D_letter, "MS")
    add("Sparse message, one letter per line, read-at-sight key renewed per page", "≤ 500 bits per page", (50, 500), "letter", (1 / 5.66, 1 / 5.66), D_letter, "page")
    return dict(D_letter_sweep=Dl_sweep, D_word_sweep=Dw_sweep, D_letter_solver=Dl_solver, D_letter_floor=Dl_floor, D_top_token=Dw_top, top100_token_share=top_share, rows=rows)
if __name__ == "__main__":
    Cv = coverage(); print("coverage", Cv, flush=True)
    A = homophonic(); W = wordmap(); Tb = table(A, W, Cv)
    print(f"\nD per letter: log2 26 - solver cross-entropy {Tb['D_letter_solver']:.2f}, model-free floor {Tb['D_letter_floor']:.2f}; D per top-100 token {Tb['D_top_token']:.3f}")
    for r in Tb["rows"]:
        print(f"{r['leaf'][:58]:58s} H(K) {r['HK_bits'][0]:8.0f}-{r['HK_bits'][1]:<8.0f} U {r['U_words'][0]:9.0f}-{r['U_words'][1]:<9.0f} words | {r['scope']:7s} N/U {r['N_over_U'][0]:8.2f}-{r['N_over_U'][1]:<8.2f}"
              + ("  UNDECIDABLE" if r["undecidable_in_principle"] else "  (spans 1)" if r["unknown_if_spans_1"] else ""))
    json.dump(dict(homophonic=A, wordmap=W, coverage=Cv, table=Tb), open(D / "out_shannon_unicity.json", "w"), indent=1, default=float)

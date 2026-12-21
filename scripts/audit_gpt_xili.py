"""Audit of GPT's xili lead (pre-registered NOTES / reports/lead_audit_gpt.md, 2026-11-25). Own code; reads GPT's saved JSON outputs and
site JSON as plain data (no GPT code executed). Term side: PA/PM/PAM triples in the 1,481-term strict lexicon and in random length-matched
pools of glossary vocabulary, and in letter-shuffled lexicons; label side: PA/PM/PAM(/PP) families in the ZL label pool.
-> data/out_audit_gpt_xili.json. python -I."""
import sys, json, re, random, unicodedata, collections
import numpy as np
sys.path[:0] = ["-gemini/collab/gemini"]
from ivtff_parser import RAW_DIR, parse_ivtff
G = "-gpt/"; GO = "data/collab/gpt/"
NPOOL = 2000; VOW = ("", "a", "e", "i", "o", "u")
def norm(w):
    w = w.casefold().replace("æ", "ae").replace("œ", "oe").translate(str.maketrans("jv", "iu"))
    return "".join(c for c in unicodedata.normalize("NFKD", w) if "a" <= c <= "z")
def lexicon():
    a = json.load(open(GO + "gpt_alphita_vocabulary.json")); opts = json.load(open(G + "site/data/plants.json"))["canvases"]; pages = json.load(open(G + "site/data/pages.json"))
    TOK = re.compile(r"[^\W\d_]+"); bound = set()
    for p in pages:
        if p.get("section") != "herbal": continue
        for pl in opts.get(str(p["i"]), {}).get("plants", []):
            for c in pl.get("candidates", []):
                for part in re.split(r"[()]", c["name"]):
                    if TOK.fullmatch(part.strip()): bound.add(norm(part))
    S = set(a["Alphita"]["headwords"]) | set(a["Synonyma"]["headwords"]) | bound
    V = set(a["Alphita"]["all_words"]) | set(a["Synonyma"]["all_words"])
    return S, V
def triples(W):
    """All (P,A,M), distinct nonempty components, with PA, PM, PAM all in W."""
    out = set()
    for pam in W:
        for j in range(2, len(pam)):
            pa, m = pam[:j], pam[j:]
            if pa not in W: continue
            for i in range(1, len(pa)):
                p, a = pa[:i], pa[i:]
                if p + m in W and len({p, a, m}) == 3: out.add((p, a, m))
    return out
def quad(tr, W, vow=VOW): return {t for t in tr if any(t[0] * 2 + e in W for e in vow)}
def fixture():
    W = {"kuna", "kumi", "kunami", "kuku", "x"}; assert triples(W) == {("ku", "na", "mi")} and quad(triples(W), W, ("",)) == {("ku", "na", "mi")}
    import itertools
    lex = {"ab", "aa", "aba", "bb", "abb", "bab"}; roots = {"".join(w) for n in (1, 2) for w in itertools.product("ab", repeat=n)}
    brute = {(p, a, m) for p, a, m in itertools.product(roots, repeat=3) if len({p, a, m}) == 3 and p + a in lex and p + m in lex and p + a + m in lex}
    assert brute == triples(lex), (brute, triples(lex))
if __name__ == "__main__":
    fixture(); S, V = lexicon(); trS = triples(S); qS0 = quad(trS, S, ("",)); qSV = quad(trS, S | V)
    print("S", len(S), "| V", len(V), "| triples in S", sorted(trS), "| PP exact in S", sorted(qS0), "| PP+vowel in S or glossary text", sorted(qSV), flush=True)
    Z = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); L = {w for f in Z for l in f.loci if l.locus_type.startswith("L") and l.words for w in l.words}
    trL = triples(L); qL = quad(trL, L, ("",)); qL_any = {t for t in trL if any(t[0] * 2 + e in L for e in ("", "y", "o", "a"))}
    print("label pool", len(L), "| label families PA/PM/PAM", len(trL), "| with PP", len(qL), sorted(qL)[:20], "| with PP+{y,o,a}", len(qL_any), flush=True)
    # Null 1: random length-matched pools of 1,481 glossary word types
    byL = collections.defaultdict(list)
    for w in sorted(V): byL[len(w)].append(w)
    hist = collections.Counter(len(w) for w in S); rng = random.Random(0); n1 = []
    for _ in range(NPOOL):
        P = set()
        for k, c in hist.items(): P |= set(rng.sample(byL[k], min(c, len(byL[k]))))
        t = triples(P); n1.append((len(t), len(quad(t, P, ("",))), len(quad(t, P | V))))
    n1 = np.array(n1)
    # Null 2: letter-shuffled lexicons (each term's letters permuted), same size and lengths
    n2 = []
    for _ in range(NPOOL):
        P = {"".join(rng.sample(w, len(w))) for w in S}; t = triples(P); n2.append((len(t), len(quad(t, P, ("",))), len(quad(t, P | V))))
    n2 = np.array(n2)
    obs = (len(trS), len(qS0), len(qSV))
    res = {nm: dict(p_ge1_triple=float(np.mean(a[:, 0] >= 1)), mean_triples=float(a[:, 0].mean()), p_ge1_PP_exact=float(np.mean(a[:, 1] >= 1)),
                    p_ge1_PP_vowel=float(np.mean(a[:, 2] >= 1)), p_ge_obs_triples=float(np.mean(a[:, 0] >= obs[0]))) for nm, a in (("glossary pools", n1), ("letter-shuffled", n2))}
    print("observed (triples, PP exact, PP+vowel anywhere in glossary text)", obs, "\nNULLS", json.dumps(res, indent=0), flush=True)
    json.dump(dict(S=len(S), V=len(V), triples_S=sorted(trS), PP_exact=sorted(qS0), PP_vowel=sorted(qSV), labels=len(L), label_families=sorted(trL),
                   label_PP=sorted(qL), label_PP_suffix=sorted(qL_any), nulls=res, observed=obs), open("data/out_audit_gpt_xili.json", "w"), indent=1)

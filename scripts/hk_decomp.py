"""Hauer & Kondrak (2016) language ID by DECOMPOSITION PATTERNS, rebuilt (key-free, anagram-invariant; registered NOTES 2026-12-02 before running).
Their sec. 3.2: each word -> sorted tuple of its letter counts; text -> distribution of tuples; distance = Bhattacharyya distance; nearest
sample = language. On VMS-B (17,597 words, Currier alphabet) they found Hebrew nearest (0.020 vs 0.048 next).
Here: 40 comparison corpora (19 Bibles + 21 medieval/genre), each a 17,597-token sample (first half). Texts scored:
  VMS Currier-B paragraph text (Takahashi), in EVA and in a Currier-like alphabet (cth ckh cph cfh ch sh iii ii ee as single symbols);
  language-free Voynich imitators: Timm-port (3 seeds) and Gemini generator, same two alphabets.
Validity: each corpus's SECOND 17,597-token sample must find itself (or a same-language corpus) nearest; report accuracy (>= 80% needed).
Rule: the Hebrew ID is reproduced if the VMS's nearest corpus is Hebrew (bible:Hebrew, med:heb_med, med:heb_med_pd).
It is attributed to language-free Voynich word shape if the generators ALSO have a Hebrew corpus nearest, or within the top 3.
It is VMS-specific only if VMS ranks Hebrew 1st and every generator ranks Hebrew below 3rd. -> out_hk_decomp.json"""
import sys, re, json, math, pathlib
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from vms.ivtff import parse
from ivtff_parser import load_comparison_corpora
N = 17597; HEB = {"bible:Hebrew", "med:heb_med", "med:heb_med_pd"}
SAME = [{"bible:Hebrew", "med:heb_med", "med:heb_med_pd"}, {"bible:Latin", "med:lat_med_herbal"}, {"bible:Finnish", "med:fin"}, {"bible:English", "med:enm", "genre:eng_simples"},
        {"bible:Greek", "med:grc"}, {"bible:Arabic", "med:ara_cla"}, {"med:cat_med", "genre:cat_coch"}]
def dp(words): return Counter(tuple(sorted(Counter(w).values(), reverse=True)) for w in words if w)
def bd(a, b):
    na, nb = sum(a.values()), sum(b.values()); return -math.log(sum(math.sqrt(a[k] / na * b[k] / nb) for k in a if k in b) or 1e-12)
UNITS = re.compile("cth|ckh|cph|cfh|ch|sh|iii|ii|ee|.")
def currier(w): return tuple(UNITS.findall(w))
def rank(text, refs):
    d = sorted((bd(text, v), k) for k, v in refs.items()); hr = next(i for i, (_, k) in enumerate(d) if k in HEB) + 1
    return dict(nearest=d[0][1], top5=[(k, round(x, 4)) for x, k in d[:5]], hebrew_rank=hr, hebrew_dist=round(next(x for x, k in d if k in HEB), 4))
if __name__ == "__main__":
    C = load_comparison_corpora(min_tokens=20000); refs, second = {}, {}
    for k, (_, toks) in C.items():
        t = [w for w in toks if w]; refs[k] = dp(t[:N]); second[k] = dp(t[N:2 * N]) if len(t) >= 2 * N else dp(t[-N:])
    ok = 0
    for k, v in second.items():
        near = min(refs, key=lambda r: bd(v, refs[r])); ok += near == k or any(k in s and near in s for s in SAME)
    res = dict(validity_accuracy=ok / len(second), validity_pass=ok / len(second) >= 0.8, texts={})
    vms = [w for l in parse(R / "data/raw/IT2a-n.txt") if l.ltype.startswith("P") and l.props.get("L") == "B" for w in l.words if w and "?" not in w][:N]
    timm = [[w for f in [R / f"data/timm_port/page_seed{s}_35k.txt"] for l in open(f) if not l.startswith("#") for w in l.split()][:N] for s in (1, 3, 11)]
    import info_ledger as IL
    gem = [w for _, _, ls in IL.get("gen:Gemini") for ws, _, _ in ls for w in ws][:N]
    texts = {"VMS-B": vms, "Timm seed1": timm[0], "Timm seed3": timm[1], "Timm seed11": timm[2], "Gemini gen": gem}
    for name, ws in texts.items():
        res["texts"][name] = {"n": len(ws), "EVA": rank(dp(ws), refs), "Currier-like": rank(dp([currier(w) for w in ws]), refs)}
    gens = [v for k, v in res["texts"].items() if k != "VMS-B"]
    for a in ("EVA", "Currier-like"):
        v = res["texts"]["VMS-B"][a]; g = [x[a]["hebrew_rank"] for x in gens]
        res[f"verdict_{a}"] = ("not reproduced" if v["hebrew_rank"] != 1 else
                               "VMS-specific" if all(r > 3 for r in g) else
                               "language-free word shape" if any(r <= 3 for r in g) else "mixed")
    print(json.dumps(res, indent=1)); json.dump(res, open(R / "data/out_hk_decomp.json", "w"), indent=1)

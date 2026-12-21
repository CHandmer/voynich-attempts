"""Audit of Gemini Phase 23 (SemCo), pre-registered NOTES 2026-11-25: size-matched natural controls for the VMS within-hand nulls.
Each natural stream is re-paginated to the exact VMS slice page token counts; Gemini's evaluate_semco is used unmodified.
-> data/out_audit_gemini_p23.json. python -I."""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G)]
import phase23_semantic_cooccurrence as P23
from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
def slices():
    zl = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    pg = lambda fs: P23.pages_to_docs([[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in fs])
    m = lambda f, k: f.meta.get(k)
    return {"CurrierA": pg([f for f in zl if f.language == "A"]), "HerbalA_H1": pg([f for f in zl if f.language == "A" and m(f, "I") == "H" and m(f, "H") == "1"]),
            "CurrierB": pg([f for f in zl if f.language == "B"]), "Hand2_B": pg([f for f in zl if f.language == "B" and m(f, "H") == "2"]),
            "Hand3_B": pg([f for f in zl if f.language == "B" and m(f, "H") == "3"])}
def repage(words, lens):
    out, i = [], 0
    for n in lens:
        if i + n > len(words): return None
        out.append(list(words[i:i + n])); i += n
    return out
def job(j): name, docs, seed = j; return name, P23.evaluate_semco(docs, null_seed0=seed)
if __name__ == "__main__":
    V = slices(); nat = {k: list(w) for k, (_, w) in sorted(load_comparison_corpora(min_tokens=20000).items())}
    jobs = [(f"VMS|{s}", d, 7100) for s, d in V.items()]
    for s, d in V.items():
        lens = [len(p) for p in d]; print(s, len(d), "pages", sum(lens), "tokens", flush=True)
        for k, w in nat.items():
            r = repage(w, lens)
            if r: jobs.append((f"{s}|{k}", r, 6000))
    with ProcessPoolExecutor(2) as ex: res = dict(ex.map(job, jobs))
    out = {}
    for s in V:
        nr = {k.split("|", 1)[1]: v for k, v in res.items() if k.startswith(s + "|")}; vm = res[f"VMS|{s}"]
        det = sum(v["detected"] for v in nr.values()); es = sorted(v["E_sem"] for v in nr.values())
        verdict = "informative" if det >= 36 and vm["E_sem"] < es[0] else ("uninformative" if det < 36 else "VMS within natural range")
        out[s] = dict(pages=len(V[s]), tokens=sum(map(len, V[s])), vms=vm, n_nat=len(nr), nat_detected=det, nat_E_min=es[0], nat_E_med=es[len(es) // 2], verdict=verdict, naturals=nr)
        print(f"{s:11s} P={len(V[s]):3d} VMS E={vm['E_sem']:+.3f} (Z {vm['Z_sem']:+.2f}) | naturals det {det}/{len(nr)} E min {es[0]:+.3f} med {es[len(es)//2]:+.3f} -> {verdict}", flush=True)
    json.dump(out, open(R / "data/out_audit_gemini_p23.json", "w"), indent=1, default=float)

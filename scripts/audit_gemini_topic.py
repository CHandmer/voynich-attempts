"""AUDIT (2026-11-23, 10% share): is Gemini's 'form-unrelated topic null inside homogeneous VMS blocks' (collab/gemini phase19b) a power artefact?
Rerun Gemini's own function on its natural-language and cipher controls cut to the VMS block sizes (n folios, words per folio), many offsets.
-> data/collab_audit_gemini_topic.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); sys.path.insert(0, str(G))
OUT = pathlib.Path(__file__).resolve().parents[1] / "data/collab_audit_gemini_topic.json"
def setup():
    global P, CORP, ZL
    import phase19b_topic_fix as P
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    from phase5b_compact_models import CompactVoynichModel, build_invertible_stateful_word_cipher
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    C = load_comparison_corpora(min_tokens=20000); CORP = {k: C[k][1] for k in ["med:lat_med_herbal", "genre:eng_simples", "bible:Italian", "med:gmh", "med:ara_cla", "med:heb_med"] if k in C}
    alph = sorted(set("".join(w for f in ZL for w in f.paragraph_words())))
    cvm = CompactVoynichModel(alph, n_states=12, seed=42); cvm.fit(ZL)
    st, _ = build_invertible_stateful_word_cipher(CORP["med:lat_med_herbal"][:32000], cvm, ZL, seed=42)
    CORP["ctrl:Stateful_Latin_Cipher"] = [w for _, _, lns in st for ln in lns for w in ln]
def job(a):
    name, n, wpf, off = a
    if "P" not in globals(): setup()
    from phase10_bpe_and_zodiac import make_nl_pseudo_folios
    w = CORP[name]; start = (off * n * wpf) % max(1, len(w) - n * wpf)
    r = P.form_unrelated_topic_auc_clean(make_nl_pseudo_folios(w[start:], n_folios=n, w_per_folio=wpf), seed=off)
    return name, n, wpf, off, r
if __name__ == "__main__":
    setup()
    blocks = {"Early_H1": [f for f in ZL if f.hand == "1" and f.quire in set("ABCDEFG")], "Hand2_All": [f for f in ZL if f.hand == "2"],
              "Hand2_Balneo_M": [f for f in ZL if f.hand == "2" and f.quire == "M"], "Hand3_Stars_T": [f for f in ZL if f.hand == "3" and f.quire == "T"]}
    size = {}
    for b, fs in blocks.items():
        v = [f for f in fs if len(f.paragraph_words()) >= 60]; size[b] = (len(v), int(np.mean([len(f.paragraph_words()) for f in v])))
    print("VMS block sizes (folios >= 60 words, mean words/folio):", size, flush=True)
    jobs = [(name, n, wpf, off) for name in CORP for b, (n, wpf) in size.items() for off in range(10)]
    with ProcessPoolExecutor(8, initializer=setup) as ex: res = list(ex.map(job, jobs))
    G19 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "data/collab/gemini/phase19b_results.json"))
    out = {"sizes": size, "rows": []}
    print(f"\n{'control':28s} {'block size':>16s}  lift mean  share p<0.05  (Gemini's VMS block: lift, p)")
    for name in CORP:
        for b, (n, wpf) in size.items():
            rs = [r for nm, nn, ww, o, r in res if nm == name and nn == n and ww == wpf and not r.get("skipped")]
            lifts = [r["lift_over_null"] for r in rs]; ps = [r["p_gt_null"] for r in rs]
            vb = G19["VMS:" + {"Early_H1": "Early_H1 (Q A-G)"}.get(b, b)]["topic_auc"]
            row = dict(control=name, block=b, n_folios=n, words_per_folio=wpf, runs=len(rs), lift_mean=float(np.mean(lifts)) if lifts else None,
                       power=float(np.mean([p < 0.05 for p in ps])) if ps else None, vms_lift=vb.get("lift_over_null"), vms_p=vb.get("p_gt_null"))
            out["rows"].append(row)
            print(f"{name:28s} {b:>16s} ({n:3d}x{wpf:3d})  {row['lift_mean'] if row['lift_mean'] is not None else float('nan'):+.3f}   {row['power'] if row['power'] is not None else float('nan'):.1f} ({len(rs)} runs)   VMS {vb.get('lift_over_null')} p {vb.get('p_gt_null')}", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)

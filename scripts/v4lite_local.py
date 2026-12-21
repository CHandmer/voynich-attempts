"""Post-hoc extension (NOTES 2026-11-22): GA v4-lite family on texts with page-scale vocabulary locality (herbal/recipe/materia medica,
Rgveda, Hebrew). Item texts wrapped at VMS line lengths (fixed seed), real lines otherwise. Same grid, fit/held-out protocol and rule.
-> data/out_v4lite_local.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import v4lite as V, genre_wordorder as GW, multilang_stats as M, ga_scheme as GS, noneu_invariant as NE
from vms.battery_inv import INVU
def flat(pages): return [l for k in sorted(pages, key=lambda x: int(x[1:])) for l in pages[k]]
if __name__ == "__main__":
    C = M.corpora(10 ** 9); src = []
    lat = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])
    src.append(("Latin herbal prose", flat(GW.wrap([lat[i:i + 60] for i in range(0, len(lat), 60)], 0))))
    eng = (D / "corpora/genre/eng_simples.txt").read_text(encoding="utf-8")
    src.append(("English simples (herbal)", flat(GW.wrap([GS.clean(M.norm_words(p)) for p in eng.split("\n\n") if M.norm_words(p)], 0))))
    for mode in ("char", "cedict"):
        _, its = NE.chinese(NE.RAW / "pg26888.txt", mode, False); src.append((f"Bencao beiyao [{mode}]", flat(GW.wrap(its, 0))))
    src.append(("Sanskrit Rgveda", NE.sanskrit_lines(NE.RAW / "sa_Rgveda-edAufrecht.txt")))
    _, heb = NE.plain(NE.MED / "heb_med.txt"); src.append(("Hebrew medieval", flat(GW.wrap(heb, 0))))
    for k, ls in src: print(k, sum(map(len, ls)), "tokens before chunking", flush=True)
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(V.fit_text, src))
    print(f"{'text':26s} {'best (mode,h,r,z)':26s} train held(tokens) " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU) + "  train>=5 pts")
    print(f"{'VMS':63s} " + " ".join(f"{V.REF[k]:7.3f}" for k in INVU))
    for r in sorted(res, key=lambda r: -len(r["held_in"])):
        st = r["held_stats"]; flag = "" if r["held_tokens"] >= 30000 else " (short held-out)"
        print(f"{r['text'][:26]:26s} {str(r['best']):26s} {len(r['train_in'])}/6  {len(r['held_in'])}/6 ({r['held_tokens']}) " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['held_in'] else '*'))[:8].rjust(8) for k in INVU) + f"  {r['n_train_ge5']}{flag}")
    json.dump(res, open(D / "out_v4lite_local.json", "w"), indent=1, default=str)

"""Casey (2026-11-19): could the VMS be a 1500s North American (Mexican) herbal? Cheap test: classical Nahuatl (Brinton's PD editions, 6.8k words;
data/corpora/medieval/nah.txt via tools/nah.py) through the same statistics as the 23 corpora, all cut to an equal N (Nahuatl's size), VMS from
our own OCR. Descriptive. -> data/out_nahuatl_compare.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as M
nah = M.norm_words(open(D / "corpora/medieval/nah.txt", encoding="utf-8").read()); N = len(nah) // 100 * 100
res = {"Nahuatl (classical, Brinton)": M.stats(nah[:N]), "VMS (own OCR)": M.stats(M.vms_words("own")[:N])}
for name, ws in M.corpora(N).items(): res[name] = M.stats(ws[:N])
keys = ["h2", "h2_over_h1", "wlen", "wlen_sd", "hapax", "zipf", "top10", "redup", "alternation_excess", "density"]
lang = {k: v for k, v in res.items() if not k.startswith("VMS")}
summary = {}
for k in keys:
    vals = sorted((v[k], n) for n, v in lang.items()); nah_rank = [n for _, n in vals].index("Nahuatl (classical, Brinton)")
    summary[k] = dict(vms=res["VMS (own OCR)"][k], nahuatl=res["Nahuatl (classical, Brinton)"][k], lang_min=vals[0][0], lang_max=vals[-1][0],
                      nahuatl_rank=f"{nah_rank + 1}/{len(vals)}", vms_inside=vals[0][0] <= res["VMS (own OCR)"][k] <= vals[-1][0])
    print(f"{k:20s} VMS {summary[k]['vms']:8.3f}  Nahuatl {summary[k]['nahuatl']:8.3f} (rank {summary[k]['nahuatl_rank']})  languages {vals[0][0]:.3f}-{vals[-1][0]:.3f}  VMS inside: {summary[k]['vms_inside']}")
json.dump(dict(N=N, summary=summary, all=res), open(D / "out_nahuatl_compare.json", "w"), indent=1)

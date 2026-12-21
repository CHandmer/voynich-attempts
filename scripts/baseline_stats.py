import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vms.ivtff import parse, words
from vms.stats import *
D = pathlib.Path(__file__).resolve().parents[1] / "data"
rows = {}
L = parse(D / "raw/ZL3b-n.txt")
sets = {"VMS-ZL all": words(L), "VMS-ZL CurrierA": words(L, lambda l: l.props.get("L") == "A"),
        "VMS-ZL CurrierB": words(L, lambda l: l.props.get("L") == "B"),
        "VMS-IT all": words(parse(D / "raw/IT2a-n.txt"))}
for k, f in [("Latin Pliny", "pliny_norm.txt"), ("Latin Descartes", "pg23306.txt"), ("Italian Dante", "pg1012.txt"),
             ("German Faust", "pg2229.txt"), ("Spanish Quijote", "pg2000.txt"), ("English KJV", "pg10.txt")]:
    sets[k] = normalize_text(strip_gutenberg(open(D / "corpora" / f, encoding="utf-8", errors="ignore").read()))
N = 38000  # equalize size: first ~38k tokens
for k, w in sets.items():
    w2 = w[:N] if not k.startswith("VMS") else w
    r = {**char_entropies(w2), **word_stats(w2)}
    rows[k] = r
    print(f"{k:18s} tok={r['tokens']:6d} types={r['types']:5d} ttr10k={r['ttr_first10k']:.3f} hapax={r['hapax_frac']:.2f} "
          f"zipf={r['zipf_slope']:.2f} wlen={r['mean_len_tok']:.2f} | A={r['alphabet']:2d} h1={r['h1']:.2f} h2={r['h2']:.2f} h3={r['h3']:.2f}")
json.dump(rows, open(D / "out_baseline_stats.json", "w"), indent=1)

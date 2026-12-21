"""Registered 2026-12-03 (NOTES): W9 + coverage on prose genre texts and Bibles, all under cc.layout. -> reports/w9_genre.json"""
import sys, json, random, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import cc, para_units as P1, w9_cipher_plants as W
out = {}
srcs = {c: R / f"data/corpora/genre/{c}.txt" for c in P1.CTRL}; srcs["spa_old"] = R / "data/corpora/medieval/spa_old.txt"
for c, path in srcs.items():
    words = [w for p in P1.paras(path) for w in p]; out[f"prose:{c}"] = W.score(f"prose:{c}", W.pages(cc.layout(words, 7)))
import info_ledger as IL
for lang in ("Latin", "Italian", "English"):
    try: lat = IL.get(f"wrap:bible:{lang}")
    except Exception as e: print("no bible", lang, e); continue
    words = [P1.fold(w) for _, _, ls in lat for ws, _, _ in ls for w in ws][:35000]
    out[f"bible:{lang}"] = W.score(f"bible:{lang}", W.pages(cc.layout(words, 7)))
json.dump(out, open(R / "reports/w9_genre.json", "w"), indent=1)

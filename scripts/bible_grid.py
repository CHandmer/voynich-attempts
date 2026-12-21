"""Step 2 of the 2026-11-20 pre-registration: both transform grids, unchanged, on one representative per language family not already in the grid
(the estimable member with the lowest h2 in out_bible_families.json). -> data/out_bible_grid.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import transform_grid as TG, transform_grid2 as TG2, bible_families as B
OLD_FAMS = {"Indo-European", "Uralic", "Afro-Asiatic: Semitic"}   # already represented in the grid's 23 corpora (Nahuatl was not in the grid)
def corpus(lang):
    if lang == "Chinese (pinyin, toneless)":
        import re; from pypinyin import lazy_pinyin, Style
        txt = "\n".join(B.verses(B.RAW / "Chinese-tok.xml")); return ["".join(lazy_pinyin(w, style=Style.NORMAL)) for w in txt.split() if re.fullmatch(r"[一-鿿]+", w)]
    return B.words(lang, "\n".join(B.verses(B.RAW / f"{lang}.xml")))
def both(args):
    name, ws = args; return name, TG.run_lang((name, ws))[1], TG2.run_lang((name, ws))[1]
if __name__ == "__main__":
    L = json.load(open(D / "out_bible_families.json"))["langs"]; reps = {}
    for l, r in sorted(L.items(), key=lambda x: x[1]["h2"]):
        if r["estimable"] and r["family"] not in OLD_FAMS and r["family"] not in reps.values() and l != "Chinese-tok": reps[l] = r["family"]
    print(len(reps), "representatives:", reps, flush=True)
    ref, tol, _ = TG.vms_tol(); SC = TG.SCORED
    with ProcessPoolExecutor(16) as ex: out = list(ex.map(both, [(l, corpus(l)) for l in reps]))
    cells = {}
    for lang, g1, g2 in out:
        for g in (g1, g2):
            for tn, v in g.items():
                if tn.startswith("_"): continue
                a, b = TG.score(v["first"], ref, tol), TG.score(v["rep"], ref, tol)
                cells[f"{lang} | {tn}"] = dict(family=reps[lang], first=a, rep=b, passed=bool(a and b and a["n_in"] == len(SC) and b["n_in"] == len(SC)), stats_first=v["first"])
    json.dump(dict(reps=reps, ref=ref, tol=tol, cells=cells), open(D / "out_bible_grid.json", "w"), indent=1, default=float)
    print("cells", len(cells), "PASSES:", [k for k, v in cells.items() if v["passed"]])
    for k, v in sorted(cells.items(), key=lambda kv: (-kv[1]["first"]["n_in"], kv[1]["first"]["mean_abs"]))[:15]:
        print(f"  {k:62s} in {v['first']['n_in']:2d}/20 rep {v['rep']['n_in'] if v['rep'] else '-':>2} misses {[s for s, z in v['first']['dz'].items() if abs(z) > 1]}")
    base = {k.split(' | ')[0]: v['first']['n_in'] for k, v in cells.items() if 'F0 identity' in k}; print("identity n_in:", base)
    best = {}
    for k, v in cells.items(): l = k.split(" | ")[0]; best[l] = max(best.get(l, 0), v["first"]["n_in"])
    print("best per language:", best)
    quad = [k for k, v in cells.items() if all(abs(v["first"]["dz"][s]) <= 1 for s in ("h2", "h2_over_h1", "density", "hapax"))]
    print("post-hoc quartet (h2, h2/h1, density, hapax) cells:", len(quad), quad[:20])

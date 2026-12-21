"""(d) registered 2026-12-11. Six key-invariant statistics on every open Wikipedia vs the VMS (reference and tolerances unchanged from
reports/leviticus_invariant.json). -> reports/wiki_invariant.json"""
import os, sys, re, json, glob, pathlib, unicodedata, collections, statistics
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import genre_wordorder as GW
N = 34985; UNSEG = ("CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")
APO = re.compile(r"(?<=\w)['’](?=\w)")
def toks(p):
    t = unicodedata.normalize("NFC", APO.sub("ʼ", p).lower())
    return "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in t).split()
def unseg_share(paras):
    letters = [c for p in paras[:200] for c in p if unicodedata.category(c)[0] == "L"]
    if not letters: return 0.0
    return sum(any(unicodedata.name(c, "").startswith(u) for u in UNSEG) for c in letters) / len(letters)
def job(f):
    d = json.load(open(f)); db = d["db"]; us = unseg_share(d["paragraphs"])
    meta = dict(name=d.get("name"), unseg_share=round(us, 3), median_article_tokens=float(statistics.median(d["article_tokens"])) if d["article_tokens"] else 0)
    if us > 0.30: return db, dict(meta, excluded="unsegmented script")
    its, n = [], 0
    for p in d["paragraphs"]:
        w = toks(p)
        if not w: continue
        w = w[:N - n]; its.append(w); n += len(w)
        if n >= N: break
    meta["tokens"] = n
    if n < (34985 if os.environ.get("WIKI_DIR") else 30000): return db, dict(meta, excluded=f"too short ({n})")
    rs = [battery_inv(GW.wrap(its, s), seed=s) for s in range(3)]
    return db, dict(meta, stats={k: float(np.nanmean([r[k] for r in rs])) for k in INVU})
if __name__ == "__main__":
    L = json.load(open(R / "reports/leviticus_invariant.json")); ref, tol = L["ref"], L["tol"]
    files = sorted(f for f in glob.glob(str(R / os.environ.get("WIKI_DIR", "data/corpora/wiki_dl") / "*.json")) if not f.endswith("_wikis.json"))
    with ProcessPoolExecutor(2) as ex: out = dict(ex.map(job, files))
    for db, r in out.items():
        if "stats" in r:
            r["inside"] = [k for k in INVU if abs(r["stats"][k] - ref[k]) <= tol[k]]; r["stub_flag"] = r["median_article_tokens"] < 60
            r["dist"] = round(float(np.sqrt(sum(((r["stats"][k] - ref[k]) / tol[k]) ** 2 for k in INVU))), 2)
    sc = {db: r for db, r in out.items() if "stats" in r}
    summ = dict(n_files=len(out), n_scored=len(sc), excluded={db: r["excluded"] for db, r in out.items() if "excluded" in r},
                dist=sorted(collections.Counter(len(r["inside"]) for r in sc.values()).items()), per_stat={k: sum(k in r["inside"] for r in sc.values()) for k in INVU},
                fits=[db for db, r in sc.items() if len(r["inside"]) >= 5], closest=[(db, r["name"], len(r["inside"]), r["dist"], r["stub_flag"]) for db, r in sorted(sc.items(), key=lambda x: x[1]["dist"])[:10]],
                medians={k: float(np.median([r["stats"][k] for r in sc.values()])) for k in INVU})
    json.dump(dict(ref=ref, tol=tol, summary=summ, langs=out), open(R / os.environ.get("WIKI_OUT", "reports/wiki_invariant.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False)[:4000])

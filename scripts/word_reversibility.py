"""Casey 2026-12-18: which languages share the VMS property that word order is weakly directional? Descriptive.
Statistic R2 = (# distinct word bigrams ab, a != b, whose reversal ba also occurs) / (same, mean of 10 shuffles of the words within
172-word chunks). Every text cut to the VMS size (34,863 words; texts shorter than 15,000 words skipped), chunked into 172-word blocks
(the VMS paragraph-text average per page). Also R3 for trigrams. Bible from Matthew 1:1 (scripts/bible_families.py conventions);
genre and medieval corpora as files. -> reports/word_reversibility.json"""
import sys, re, json, random, pathlib, glob
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import bible_families as B, multilang_stats as M
N, CH = 34863, 172
def pairs(docs, n):
    g = set(tuple(d[i:i + n]) for d in docs for i in range(len(d) - n + 1))
    return sum(1 for x in g if x != x[::-1] and x[::-1] in g) / 2
def stat(ws):
    ws = ws[:N]; docs = [ws[i:i + CH] for i in range(0, len(ws), CH)]; rng = random.Random(408)
    o2, o3 = pairs(docs, 2), pairs(docs, 3); s2 = s3 = 0
    for _ in range(10):
        S = [rng.sample(d, len(d)) for d in docs]; s2 += pairs(S, 2) / 10; s3 += pairs(S, 3) / 10
    return dict(n=len(ws), types=len(set(ws)), obs2=o2, null2=s2, R2=o2 / s2, obs3=o3, null3=s3, R3=o3 / s3 if s3 else None)
def bible(lang):
    vs = B.verses(B.RAW / f"{lang}.xml"); return B.words(lang, "\n".join(vs))
def job(item):
    kind, name = item
    try:
        ws = bible(name) if kind == "bible" else M.norm_words(open(name, encoding="utf-8", errors="ignore").read())
        if len(ws) < 15000: return None
        return dict(kind=kind, name=pathlib.Path(name).stem, family=B.FAMOF.get(name, kind), **stat(ws))
    except Exception as e: return dict(kind=kind, name=str(name), error=str(e))
if __name__ == "__main__":
    vms = [w for L in json.load(open(R / "reports/word_palindromes.json")) and [] for w in L]
    exec(open(R / "scripts/word_palindromes.py").read().split("def runs")[0].replace('R = pathlib.Path(__file__).resolve().parents[1]', f'R = pathlib.Path("{R}")'))
    V = [w for Ls in pages.values() for L in Ls for w in L]
    out = [dict(kind="vms", name="VMS (ZL paragraphs)", family="VMS", **stat(V))]
    items = [("bible", l) for l in sorted(pathlib.Path(f).stem for f in glob.glob(str(B.RAW / "*.xml"))) if l not in B.DROP]
    items += [(k, f) for k in ("genre", "medieval") for f in sorted(glob.glob(str(R / f"data/corpora/{k}/*.txt")))]
    items += [("other", f) for f in sorted(glob.glob(str(R / "data/corpora/*.txt")))]
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(job, items):
            if r: out.append(r)
    json.dump(out, open(R / "reports/word_reversibility.json", "w"), indent=1)
    ok = sorted([r for r in out if "R2" in r], key=lambda r: -r["R2"])
    for k, r in enumerate(ok): print(k + 1, r["name"], r["family"], round(r["R2"], 3), None if r["R3"] is None else round(r["R3"], 2), r["types"])

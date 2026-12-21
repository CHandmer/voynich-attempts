"""Word-swap tab (Casey 2026-12-16): f78v scan, ZL transcript, and the transcript with the 100 most frequent VMS words replaced by
English words of the same frequency rank. Output site/data/glossmap.json. A toy for looking, not a decipherment claim."""
import sys, re, json, pathlib
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
PAGE = "f78v"
lines = [l for l in G.parse(R / "data/raw/ZL3b-n.txt")]
wc = Counter(w for l in lines for w in l.words if "?" not in w and "*" not in w)
vtop = [dict(w=w, n=n) for w, n in wc.most_common(100)]
page = [dict(locus=l.locus, type=l.ltype, words=list(l.words)) for l in lines if l.page == PAGE and l.words]
def eng(files):
    c = Counter()
    for f in files:
        t = open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read()
        a = t.find("*** START"); b = t.find("*** END")
        if a >= 0: t = t[t.find("\n", a):b if b > a else None]
        c.update(re.findall(r"[a-z]+(?:'[a-z]+)?", t.lower().replace("’", "'")))
    return c
src = {"general": ("General English prose (History of the English People, Pascal's Pensées, Epictetus; Project Gutenberg translations)", ["pg25261.txt", "pg18269.txt", "pg10661.txt"]),
       "recipes": ("Early-modern English recipes and simples (17th c.)", ["genre/eng_simples.txt"])}
E = {}
for k, (label, fs) in src.items():
    c = eng(fs); E[k] = dict(label=label, words=[dict(w=w, n=n) for w, n in c.most_common(100)], tokens=sum(c.values()))
P = json.load(open(R / "site/data/pages.json")); pi = next(p for p in P if PAGE in p.get("folios", []))
D = dict(page=PAGE, img=f"img/pages/{pi['i']:03d}.jpg", full=f"img/full/{pi['i']:03d}.jpg", section=pi.get("section"), lang=pi.get("lang"), hand=pi.get("hand"),
         lines=page, vms_top=vtop, vms_tokens=sum(wc.values()), english=E,
         note="Rank-for-rank substitution: the k-th most frequent Voynich word (all text in the ZL transcription) is shown as the k-th most frequent English word. It is a starting arrangement to play with, not a reading; frequency rank alone carries almost no meaning.")
json.dump(D, open(R / "site/data/glossmap.json", "w"), indent=1, ensure_ascii=False)
cov = sum(w in {x["w"] for x in vtop} for l in page for w in l["words"]) / sum(len(l["words"]) for l in page)
print(len(page), "lines;", "top-100 coverage on page %.0f%%" % (100 * cov), "| VMS top:", " ".join(x["w"] for x in vtop[:8]), "| EN:", " ".join(x["w"] for x in E["general"]["words"][:8]), "| REC:", " ".join(x["w"] for x in E["recipes"]["words"][:8]))

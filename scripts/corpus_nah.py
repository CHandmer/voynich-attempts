"""Classical Nahuatl from two public-domain Brinton editions (Project Gutenberg #12219 Ancient Nahuatl Poetry, 1890; #14993 Rig Veda
Americanus, 1890), fetched from the PGLAF mirror (gutenberg.org returned 503). The books interleave Nahuatl stanzas with English translation
and notes; a paragraph is kept as Nahuatl if < 3% of its words are common English/Latin/Spanish function words and >= 4% of its words contain 'tl' or 'tz'.
Editorial markers (_Q.n._, _Var._, verse numbers) removed. -> nah.txt"""
import re, pathlib
from collections import Counter
H = pathlib.Path(__file__).resolve().parents[1] / "data/corpora/medieval"   # copy of data/corpora/medieval/tools/nah.py kept in git
STOP = set("the of and to is that it with for as was his be on by this are or not from at which he my thy thee me we you they their our its but have when who what were has had them these those there".split())   # no "in", "a", "i", "ca": also Nahuatl
FOREIGN = set("et est quod non cum per ad de la el los las que en del por con se".split())   # no "y": Nahuatl conjunction
out = []
for f in ("pg12219.txt", "pg14993.txt"):
    t = open(H / "raw/gutenberg" / f, encoding="utf-8", errors="ignore").read()
    a = t.find("*** START"); b = t.find("*** END"); t = t[a: b if b > 0 else None]
    for para in re.split(r"\n\s*\n", t):
        p = re.sub(r"_[^_]{1,12}_", " ", para); p = re.sub(r"^\s*\d+\.\s*", " ", p, flags=re.M); p = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", p)
        ws = re.findall(r"[A-Za-zÀ-ÿ]+", p.lower())
        if len(ws) < 5: continue
        stop = sum(w in STOP or w in FOREIGN for w in ws) / len(ws); tl = sum(("tl" in w or "tz" in w) for w in ws) / len(ws)
        if stop < 0.03 and tl >= 0.04: out.append(" ".join(ws))
open(H / "nah.txt", "w", encoding="utf-8").write("\n\n".join(out) + "\n")
W = " ".join(out).split(); print(len(out), "paragraphs,", len(W), "words; top:", Counter(W).most_common(15))

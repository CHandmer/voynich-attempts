"""Words tab: the 50 commonest words in (1) our own OCR of the VMS, each with three randomly chosen scan crops (any recogniser confidence, so
misreadings show), (2) an equal-length English sample (A Book of Simples, household receipts, late 17th c.), (3) an equal-length Chinese sample
(Xiyouji / Journey to the West, 1592, PG #23962, traditional characters; segmented with jieba on a simplified copy; pinyin by pypinyin; glosses
from CC-CEDICT, hand-shortened for the function words), plus how much of each text the top 50 do not cover. -> site/data/words.json, site/data/words/*.png"""
import sys, json, re, glob, random, pathlib
from collections import Counter, defaultdict
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as MS
IMG = R / "site/data/words"; IMG.mkdir(parents=True, exist_ok=True)
V = MS.vms_words("own")
E = re.findall(r"[a-z]+(?:['’][a-z]+)?", open(D / "corpora/genre/eng_simples.txt", encoding="utf-8").read().lower())
# ---- Chinese
import jieba, opencc
from pypinyin import pinyin, Style
jieba.setLogLevel(60)
raw = open(D / "corpora/zh/pg23962.txt", encoding="utf-8").read()
raw = raw[raw.index("第一回"): raw.index("*** END")]
han = re.compile(r"[㐀-鿿]+"); t2s = opencc.OpenCC("t2s")
Z = []
for run in han.findall(raw):
    s = t2s.convert(run)
    if len(s) != len(run): s = run          # keep spans aligned (t2s is almost always 1:1 per character)
    i = 0
    for w in jieba.cut(s, HMM=True): Z.append((run[i:i + len(w)], w)); i += len(w)
N = min(len(V), len(E), len(Z)); V, E, Z = V[:N], E[:N], Z[:N]
ced = defaultdict(list)
import gzip
for l in gzip.open(D / "corpora/zh/cedict.txt.gz", "rt", encoding="utf-8"):
    m = re.match(r"(\S+) (\S+) \[([^\]]+)\] /(.+)/", l)
    if m: ced[m.group(1)].append(m.group(4)); ced[m.group(2)].append(m.group(4))
FIX = json.load(open(R / "scripts/zh_gloss_fix.json", encoding="utf-8")) if (R / "scripts/zh_gloss_fix.json").exists() else {}
def gloss(trad, simp):
    if trad in FIX: return FIX[trad]
    d = ced.get(trad) or ced.get(simp) or []
    if not d: return ""
    senses = [x for x in d[0].split("/") if not x.startswith(("variant of", "old variant", "surname", "CL:"))]
    return "; ".join(senses[:2])
# ---- VMS word images: ALTO strings by content
OFFSET = 23; inst = defaultdict(list)
for x in sorted(glob.glob(str(D / "glyphs/alto/*.xml"))):
    st = pathlib.Path(x).stem
    for m in re.finditer(r'<String [^>]*CONTENT="([^"]+)" HPOS="(\d+)" VPOS="\d+" WIDTH="(\d+)"[^>]*WC="([\d.]+)"', open(x).read()):
        inst[m.group(1)].append((st, int(m.group(2)), int(m.group(3)), float(m.group(4))))
def crops(w, k=3):
    rng = random.Random(w); c = inst.get(w, []); pick = rng.sample(c, min(k, len(c))); out = []
    for j, (st, hp, wd, wc) in enumerate(pick):
        im = Image.open(D / f"ocr/frags/{st}.png").convert("L"); W, H = im.size
        cr = im.crop((max(0, hp + OFFSET - 28), 0, min(W, hp + wd + OFFSET + 28), H)); s = 56 / H
        cr = cr.resize((max(1, int(cr.size[0] * s)), 56), Image.LANCZOS); fn = f"{len(out_files)}_{j}.png"; cr.save(IMG / fn)
        out.append(dict(img=f"data/words/{fn}", page=st[:3], conf=round(wc, 3)))
    return out
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
def side(ws, name, note):
    c = Counter(ws); top = c.most_common(50); cov = sum(n for _, n in top)
    return dict(name=name, note=note, tokens=len(ws), types=len(c), top=[[w, n, n / len(ws)] for w, n in top],
                uncovered_share=1 - cov / len(ws), uncovered_tokens=len(ws) - cov, unlisted_types=len(c) - 50, hapax=sum(v == 1 for v in c.values()))
for f in glob.glob(str(IMG / "*.png")): pathlib.Path(f).unlink()
out_files = []
sv = side(V, "Voynich (our own OCR, EVA letters)", "Spaces as our recogniser read them; words with an unreadable glyph left out. Each word has three examples chosen at random from all its occurrences, whatever the recogniser's confidence, so misreadings are not hidden.")
for r in sv["top"]:
    ex = crops(r[0]); out_files.append(r[0])
    for e in ex: e["label"] = pages.get(int(e["page"]), {}).get("label", e["page"])
    r.append(ex)
se = side(E, "English (A Book of Simples)", "Household receipts, about half medical and half cookery, late 1600s.")
sz = side([t for t, _ in Z], "Chinese (Journey to the West, 1592)", "Ming-dynasty vernacular novel, original traditional characters. Chinese is written without spaces, so words were split by a segmenter (jieba); a different segmenter would move some counts. Pinyin and short English glosses added.")
simp = {t: s for t, s in Z}
for r in sz["top"]:
    r.append(dict(pinyin=" ".join(p[0] for p in pinyin(simp[r[0]], style=Style.TONE)), en=gloss(r[0], simp[r[0]])))
out = dict(n=N, sides=[sv, se, sz])
json.dump(out, open(R / "site/data/words.json", "w"), indent=1, ensure_ascii=False)
for s in out["sides"]: print(s["name"], s["tokens"], "types", s["types"], f"uncovered {s['uncovered_share']:.1%}", s["uncovered_tokens"], "unlisted", s["unlisted_types"], "hapax", s["hapax"])
for r in sz["top"]: print(r[0], r[1], r[3]["pinyin"], "|", r[3]["en"])

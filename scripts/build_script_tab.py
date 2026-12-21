"""Script tab for the dashboard: for each Voynich glyph (EVA unit), real word images cut from the Beinecke scans by OUR recogniser with the glyph
marked, its frequency and word position in our own OCR, and a plain description. -> site/data/script.json, site/data/script/*.png"""
import re, glob, json, pathlib, random, sys
import numpy as np
from collections import Counter
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = R / "site/data/script"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
OFFSET = 23   # CTC peaks sit ~23 px left of the glyph centre (measured; see glyph_separability.py)
UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh", "q", "o", "a", "i", "n", "r", "l", "s", "d", "y", "e", "k", "t", "p", "f", "m", "g", "x"]
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UNITS:
            if w.startswith(u, i): out.append((u, i, i + len(u))); i += len(u); break
        else: out.append((w[i], i, i + 1)); i += 1
    return out
# ---- stats from our own OCR
import genre_wordorder as GW
tok = Counter(); pos = {u: Counter() for u in UNITS}; nw = 0; nu = 0
for v in GW.OWN.values():
    for l in v:
        for w in l:
            nw += 1; us = units(w)
            for j, (u, _, _) in enumerate(us):
                if u not in pos: continue
                tok[u] += 1; nu += 1
                pos[u]["alone" if len(us) == 1 else "start" if j == 0 else "end" if j == len(us) - 1 else "middle"] += 1
# ---- examples from ALTO strings
strings = []
for x in sorted(glob.glob(str(D / "glyphs/alto/*.xml"))):
    st = pathlib.Path(x).stem; t = open(x).read()
    for m in re.finditer(r'<String [^>]*CONTENT="([^"]+)" HPOS="(\d+)" VPOS="\d+" WIDTH="(\d+)"[^>]*WC="([\d.]+)">(.*?)</String>', t, re.S):
        w, hp, wd, wc, inner = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4)), m.group(5)
        gl = [int(g) for g in re.findall(r'<Glyph [^>]*HPOS="(\d+)"', inner)]
        if wc >= 0.995 and 3 <= len(w) <= 8 and len(gl) == len(w): strings.append((st, w, hp, wd, gl))
random.seed(7); random.shuffle(strings)
def crop(st, w, hp, wd, gl, a, b):
    im = Image.open(D / f"ocr/frags/{st}.png").convert("L"); W, H = im.size
    x0, x1 = max(0, gl[0] + OFFSET - 30), min(W, gl[-1] + OFFSET + 30)
    cr = im.crop((x0, 0, x1, H)).convert("RGB"); d = ImageDraw.Draw(cr, "RGBA")
    c = [g + OFFSET - x0 for g in gl]   # glyph centres; box runs midpoint to midpoint between neighbouring glyphs
    l = (c[a - 1] + c[a]) / 2 if a > 0 else c[a] - 20; r = (c[b - 1] + c[b]) / 2 if b < len(c) else c[b - 1] + 20
    d.rectangle((l, 2, r, H - 3), fill=(214, 120, 40, 55), outline=(190, 90, 20, 200), width=2)
    s = 76 / H; return cr.resize((max(1, int(cr.size[0] * s)), 76), Image.LANCZOS)
DESC = {
 "o": ("o", "A small closed loop, like Latin o.", "The commonest glyph. Appears everywhere in a word."),
 "a": ("a", "Like a Latin a: a loop with a short stroke on the right.", "Almost always followed by i-strokes (aiin, ain) or by l, r, m."),
 "y": ("9-like", "A loop with a descending tail, like the numeral 9. Latin scribes used a very similar 9-shaped mark as an abbreviation (for con- or -us).", "Overwhelmingly at the end of words (dy, chy, chedy)."),
 "d": ("8-like", "Like an 8 with an open top, or a looped Latin d.", "Frequent before y and aiin (dy, daiin)."),
 "q": ("4-like", "Like the numeral 4.", "Almost only at the very start of a word and almost always followed by o (qo-: qokeedy, qokain)."),
 "i": ("minim", "A single short vertical stroke (a minim), as in Latin i, m, n.", "Comes in runs of 1–3 before n or r: in, iin, iiin, ir. How many minims a run has is one of the hardest things to read."),
 "n": ("n-like", "A minim with a curl at the top, like a Latin n or the final flourish of an n.", "Ends words, after i-strokes (aiin, ain)."),
 "r": ("2-like r", "Like Latin r rotunda (a 2-shaped r).", "Ends words (ar, or, chor)."),
 "s": ("s-like", "A curved stroke like a Latin s, sometimes like a 2 with a hook. Our encoder separates it from r in the ink.", "Starts words or forms sh; also alone."),
 "l": ("l-like", "A tall stroke with a loop, like a Latin l.", "Ends words (ol, al, chol) and starts some (lchedy)."),
 "e": ("c-like hook", "A small c-shaped hook. Often doubled (ee).", "Inside words, after benches and gallows (chedy, qokeedy)."),
 "m": ("m-like", "Like a Latin m, or an n with an extra tail.", "Rare; at word ends."),
 "ch": ("bench", "Two c-shapes joined across the top by a bar, the 'bench'. It looks like a ligature; EVA writes it as two letters, c + h.", "Very common at word starts (chol, chedy, chey)."),
 "sh": ("bench with plume", "A bench whose first stroke carries a small hook or plume on top.", "Like ch, mostly word-initial (shedy, shol)."),
 "k": ("gallows", "A tall letter with two loops on the left, one of the four 'gallows'. No clear Latin counterpart.", "Inside words, often after qo- or o- (qokeedy, okaiin)."),
 "t": ("gallows", "A gallows like k but with a single loop. Our label-free encoder separates k from t in the ink with the neighbouring glyphs held fixed (strongly, though not a clean pass of the pre-registered rule), so they are very probably different glyphs.", "Like k (qotedy, otaiin)."),
 "p": ("gallows, wide", "A gallows with a long horizontal stroke to the right.", "Mostly on the first line of a paragraph."),
 "f": ("gallows, wide", "Like p, with a second loop. The rarest gallows.", "Mostly on the first line of a paragraph."),
 "cth": ("bench gallows", "A gallows (t) drawn through a bench, a 'pedestal' ligature. EVA writes three letters for one shape.", "Mostly on A-type pages (cthy, cthol)."),
 "ckh": ("bench gallows", "A k drawn through a bench.", "Inside words (chckhy)."),
 "cph": ("bench gallows", "A p drawn through a bench.", "Rare, paragraph-first lines."),
 "cfh": ("bench gallows", "An f drawn through a bench.", "Rare."),
 "g": ("rare", "A rare glyph, sometimes read as a variant of d or m.", "Rare."),
 "x": ("rare; sign 6 of the f57v ring", "An inverted V (like the sign ZL writes v) with a short bar across the top, much like a Chinese 人 with a lid. It is the same sign as number 6 in the 17-sign sequence written four times around the f57v ring (Casey's 1–17 reading, Numbers tab); the first two pictures are that sign from the ring.", "Rare: about 40 times in ZL. Half are on the f57v and f66r sign lists and the Rosettes foldout; it also stands alone as a word 11 times."),
}
order = ["o", "a", "y", "d", "q", "i", "n", "r", "s", "l", "e", "m", "ch", "sh", "k", "t", "p", "f", "cth", "ckh", "cph", "cfh", "g", "x"]
rows = []
for u in order:
    ex = []
    for st, w, hp, wd, gl in strings:
        if len(ex) >= 6: break
        if any(w == e["word"] for e in ex): continue
        hit = [(a, b) for uu, a, b in units(w) if uu == u]
        if not hit: continue
        a, b = hit[0]; fn = f"{u}_{len(ex)}.png"
        try: crop(st, w, hp, wd, gl, a, b).save(OUT / fn)
        except Exception: continue
        ex.append(dict(img=f"data/script/{fn}", word=w))
    p = pos[u]; n = sum(p.values())
    rows.append(dict(eva=u, name=DESC[u][0], looks=DESC[u][1], where=DESC[u][2], count=tok[u], share=tok[u] / nu if nu else 0,
                     pos={k: (p[k] / n if n else 0) for k in ("start", "middle", "end", "alone")}, examples=ex))
    if u == "x":   # Casey 2026-12-16: x is the f57v ring sign 6; show it from the ring (cells of site/data/numbers/signs_5_6_10.jpg, column '6')
        ring = Image.open(R / "site/data/numbers/signs_5_6_10.jpg").convert("RGB")
        for n, box in enumerate([(300, 380, 480, 580), (300, 680, 480, 880)]):
            c = ring.crop(box); c = c.resize((int(c.size[0] * 76 / c.size[1]), 76), Image.LANCZOS); c.save(OUT / f"x_ring{n}.png")
        rows[-1]["examples"] = [dict(img=f"data/script/x_ring{n}.png", word=f"f57v sign 6, copy {n + 2}") for n in range(2)] + ex[:4]
    print(u, tok[u], len(ex))
intro = [
 "The Voynich script has about 20–25 distinct glyphs. Several look like 15th-century Latin minuscule letters (o, a, i, l, r, s), some like numerals or the shorthand marks Latin scribes used for abbreviations (a 4, an 8, a 9-shaped tail), and some, the tall 'gallows' and the joined 'benches', have no clear counterpart in any known script. That mix is why it looks almost Latin but not quite.",
 "To work with the text, researchers transcribe each glyph into Latin letters. This page uses EVA (the European Voynich Alphabet, Landini and Zandbergen, 1998). EVA letters were chosen to look like the glyphs, so that a transcription can be checked against the page by eye. They say nothing about sound or meaning: EVA 'a' is just the glyph that looks like an a.",
 "EVA deliberately splits some shapes that may really be one sign: the bench is written ch (two letters), a gallows through a bench is cth, and runs of minims are written i, ii or iii. Other alphabets (Currier's, FSG) group these differently, which changes statistics such as entropy. Our own tests found that the low entropy holds under every grouping, and that a vs o, o vs y and r vs s are visibly different shapes in the ink, not transcriber choices.",
 "Every example image below was cut from the Beinecke scans by our own handwriting recogniser, with the glyph highlighted. Frequencies and positions are counted on our own machine reading (about 35,000 words), not on a published transcription. The recogniser was trained on lines matched to the ZL transcription, so it uses EVA's letter boundaries.",
]
import importlib.util
spec = importlib.util.spec_from_file_location("speak", R / "vms/speak.py"); speak = importlib.util.module_from_spec(spec); spec.loader.exec_module(speak)
for r in rows: r["say"] = speak.word(r["eva"]) if r["eva"] not in ("q",) else "k (qo = ko)"
patterns = [
 ("qo-", "4o", "A word-initial pair: q is almost never anything but the first glyph, and almost always followed by o. About one word in seven starts with qo."),
 ("-aiin, -ain", "a + minims + n", "A very common word ending (daiin, okaiin, qokain). The number of minims varies, which may or may not be meaningful."),
 ("-edy, -eedy", "hook(s) + 8 + 9", "The signature ending of B-type pages (chedy, shedy, qokeedy). On A-type pages the same stems end in -ol or -or instead."),
 ("-ol, -or", "o + l / r", "The common endings on A-type pages (chol, chor, shol)."),
]
json.dump(dict(intro=intro, words=nw, units=nu, rows=rows, patterns=patterns), open(R / "site/data/script.json", "w"), indent=1)
print("words", nw)

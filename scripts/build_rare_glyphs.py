"""Script tab, rare signs (Casey 2026-12-16): every numbered rare glyph (@NNN;) in the ZL transcription, cut from the scans, with its closest
ordinary reading three ways:
  ZL   - ZL's own alternative reading, where ZL gives one ([a:b]).
  IT   - what the Takahashi transcription (IT2a, which has no rare codes) writes in the same place, by aligning the two lines.
  OCR  - what our own recogniser (kraken v1, ALTO in data/glyphs/alto) read in the same place, by aligning ZL's line to its output.
The OCR alignment also gives the sign's x position in the line image, used for the crop.
-> site/data/script_rare.json, site/data/script/rare/*.png"""
import re, json, pathlib, sys
from collections import Counter, defaultdict
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = R / "site/data/script/rare"; OUT.mkdir(parents=True, exist_ok=True)
OFFSET = 23   # CTC peaks sit ~23 px left of the glyph centre (as in build_script_tab.py)
PUA = 0xE000

def clean(t, keep_code=True):
    """IVTFF line -> list of symbols; @NNN; -> one PUA char. Returns (symbols, {pos_in_text: zl_alt})."""
    t = re.sub(r"<![^>]*>", "", t)
    t = re.sub(r"<[%$\-@~]?[^>]*>", lambda m: "." if m.group(0) == "<->" else "", t)
    alts = []
    def br(m):
        opts = m.group(1).split(":")
        withc = [o for o in opts if "@" in o]
        pick = withc[0] if (withc and keep_code) else opts[0]
        if withc and keep_code:
            others = [re.sub(r"[{}']", "", o) for o in opts if o is not pick]
            alts.append((pick, others))
        return pick
    t = re.sub(r"\[([^\]]*)\]", br, t)
    t = re.sub(r"@(\d+);", lambda m: chr(PUA + int(m.group(1))), t)
    t = re.sub(r"[{}'!]", "", t).replace(".", " ").replace(",", " ")
    t = re.sub(r" +", " ", t).strip()
    zl_alt = {}
    for pick, others in alts:   # map each alt back to the code char(s) it replaces
        for c in re.findall(r"@(\d+);", pick): zl_alt.setdefault(chr(PUA + int(c)), []).extend(others)
    return t, zl_alt

def read_ivtff(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"<(f\w+)\.(\w+),([^>]*)>\s+(.*)", line.rstrip("\n"))
        if m: out.setdefault((m.group(1), m.group(2)), m.group(4))
    return out

def align(a, b, semi=False, cost=False):
    """Levenshtein alignment of a against b; returns list of (i or None, j or None). semi=True: b must align in full, a has free
    leading/trailing ends (b is a partial line of a). cost=True also returns the cost."""
    n, m = len(a), len(b); dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = 0 if semi else i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i = min(range(n + 1), key=lambda r: dp[r][m]) if semi else n; c = dp[i][m]; j = m
    ops = [(r, None) for r in range(n - 1, i - 1, -1)]
    while i or j:
        if semi and j == 0: ops.append((i - 1, None)); i -= 1
        elif i and j and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]): ops.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1: ops.append((i - 1, None)); i -= 1
        else: ops.append((None, j - 1)); j -= 1
    return (ops[::-1], c) if cost else ops[::-1]

def reading_at(a, b, k, ops=None):
    """Other-string symbols standing in place of a[k]: everything between the ops of a[k-1] and a[k+1]. Returns (text, [j...])."""
    ops = ops or align(a, b); idx = {i: n for n, (i, _) in enumerate(ops) if i is not None}
    lo = idx.get(k - 1, -1); hi = idx.get(k + 1, len(ops))
    js = [j for i, j in ops[lo + 1:hi] if j is not None]
    return "".join(b[j] for j in js).strip(), js

ZL = read_ivtff(D / "raw/ZL3b-n.txt"); IT = read_ivtff(D / "raw/IT2a-n.txt")
img_of = {f: p["i"] for p in json.load(open(R / "site/data/pages.json")) for f in p.get("folios", [])}
frags_by_img = defaultdict(list)
for f in sorted((D / "ocr/frags").glob("*.png")): frags_by_img[int(f.stem.split("_")[0])].append(f.stem)

def alto(stem):
    p = D / f"glyphs/alto/{stem}.xml"
    if not p.exists(): return None
    syms, xs = [], []
    for m in re.finditer(r'<String [^>]*CONTENT="([^"]+)"[^>]*>(.*?)</String>', p.read_text(), re.S):
        w, gl = m.group(1), [int(g) for g in re.findall(r'<Glyph [^>]*HPOS="(\d+)"', m.group(2))]
        if len(gl) != len(w): return None
        if syms: syms.append(" "); xs.append(None)
        syms += list(w); xs += gl
    return "".join(syms), xs

META = json.load(open(D / "ocr/frags/_meta.json")); SCANS = {r["i"]: r["file"] for r in json.load(open(D / "scans/index.json"))}; _scan = {}
def crop(stem, cx, tag):
    """Colour crop from the full scan around x = cx in the line fragment (fragments are unscaled cuts of the scan at META bbox)."""
    i = int(stem.split("_")[0]); x0f, y0, _, y1 = META[stem]["bbox"]
    im = _scan.get(i) or _scan.setdefault(i, Image.open(D / "scans" / SCANS[i]).convert("RGB"))
    X = x0f + cx; pad = 8; cr = im.crop((int(X - 100), y0 - pad, int(X + 100), y1 + pad)); d = ImageDraw.Draw(cr, "RGBA")
    d.rectangle((100 - 26, 2, 100 + 26, cr.size[1] - 3), outline=(190, 90, 20, 220), width=3)
    s = 96 / cr.size[1]; cr = cr.resize((max(1, int(cr.size[0] * s)), 96), Image.LANCZOS); fn = f"{tag}.jpg"; cr.save(OUT / fn, quality=85); return f"data/script/rare/{fn}"

occ = defaultdict(list); ALTO = {}
for (folio, loc), raw in ZL.items():
    text, zl_alt = clean(raw)
    for k, ch in enumerate(text):
        if ord(ch) < PUA: continue
        code = ord(ch) - PUA
        o = dict(folio=folio, loc=loc, ctx=text[max(0, k - 8):k + 9], zl=sorted(set(zl_alt.get(ch, []))))
        if (folio, loc) in IT:
            it, _ = clean(IT[(folio, loc)], keep_code=False); o["it"] = reading_at(text, it, k)[0]
        best = None   # the OCR line image on this page that best matches the stretch of ZL text around the sign
        for st in frags_by_img.get(img_of.get(folio), []):
            A = ALTO.get(st) if st in ALTO else ALTO.setdefault(st, alto(st))
            if not A or len(A[0]) < 6: continue
            ops, c = align(text, A[0], semi=True, cost=True)
            cov = [i for i, j in ops if i is not None and j is not None]
            if not cov or not (min(cov) < k < max(cov)): continue
            if best is None or c / len(A[0]) < best[0]: best = (c / len(A[0]), st, A, ops)
        if best and best[0] < 0.45:
            _, st, (s, xs), ops = best; r, js = reading_at(text, s, k, ops); o["ocr"] = r; o["match"] = round(best[0], 2)
            px = [xs[j] for j in js if xs[j] is not None]
            if not px:   # sign not read at all: midway between the neighbours' positions
                px = [xs[j] for i, j in ops if i is not None and j is not None and abs(i - k) == 1 and xs[j] is not None]
            if px: o["_crop"] = (st, sum(px) / len(px) + OFFSET)
        occ[code].append(o)

def vote(xs):
    c = Counter(x if x else "(nothing)" for x in xs if x is not None)
    return [dict(r=r, n=n) for r, n in c.most_common(3)]

rows = []
for code, os in sorted(occ.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    ex = []
    for n, o in enumerate(os):
        if "_crop" in o and len(ex) < 4:
            try: ex.append(dict(img=crop(o["_crop"][0], o["_crop"][1], f"r{code}_{n}"), where=f"{o['folio']}.{o['loc']}"))
            except Exception as e: print("crop fail", code, e)
    zl = Counter(a for o in os for a in o["zl"])
    rows.append(dict(code=code, n=len(os), pages=sorted({o["folio"] for o in os}, key=lambda f: (int(re.sub(r"\D", "", f) or 0), f)),
                     zl=[dict(r=r, n=n) for r, n in zl.most_common(3)], it=vote([o.get("it") for o in os]), ocr=vote([o.get("ocr") for o in os]),
                     ctx=[o["ctx"].replace(chr(PUA + code), "■") for o in os[:3]], examples=ex))
for r in rows:   # other rare codes in the context strings -> @NNN
    r["ctx"] = [re.sub("[-]", lambda m: f"@{ord(m.group(0)) - PUA}", c) for c in r["ctx"]]
json.dump(dict(total=sum(r["n"] for r in rows), distinct=len(rows), rows=rows,
               note="Every numbered rare sign (@NNN;) in the running text of the ZL transcription (ZL3b), excluding codes inside ZL's comments. "
                    "Closest reading: ZL = ZL's own alternative where it gives one; Takahashi = what the Takahashi transcription writes in the same place "
                    "(found by aligning the two lines letter by letter); our OCR = what our own recogniser read there. The crop position also comes from "
                    "that alignment, so a few crops may sit one glyph off."),
          open(R / "site/data/script_rare.json", "w"), indent=1, ensure_ascii=False)
print(len(rows), "codes,", sum(r["n"] for r in rows), "occurrences,", sum(len(r["examples"]) for r in rows), "crops")
for r in rows[:12]: print(r["code"], r["n"], r["pages"][:4], "ZL", r["zl"][:1], "IT", r["it"][:2], "OCR", r["ocr"][:2])

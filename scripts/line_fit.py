"""Pre-registered (NOTES 2026-11-23): would the next line's first word have fitted on the line above? Pixel test on own segmentation + glyph-count controls. -> data/out_line_fit.json"""
import sys, json, re, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from build_lines import frags, rows_of, label
def zl_lines():
    raw = {}
    for line in open(D / "raw/ZL3b-n.txt", encoding="latin-1"):
        m = re.match(r"^<(f\w+)\.(\w+),(.)(\w+)>\s*(.*)$", line.rstrip("\n"))
        if m: raw.setdefault(m.group(1), []).append((m.group(2), m.group(4), m.group(5)))
    return raw
def fitstats(pairs):
    """pairs: list of (slack, need_first, [need_other...]) -> F, F0"""
    if not pairs: return None, None, 0
    F = np.mean([n <= s for s, n, _ in pairs]); F0 = np.mean([np.mean([o <= s for o in os_]) for s, _, os_ in pairs if os_])
    return float(F), float(F0), len(pairs)
def pixel_pairs(pg, raw):
    xml = D / f"ocr/seg/{pg}.xml"
    if not xml.exists(): return None
    rows, h = rows_of(frags(xml)); zl = raw[pg]
    if len(rows) != len(zl): return None
    L = []
    for r, (loc, typ, txt) in zip(rows, zl):
        x1 = max(g["x1"] for g in r); x0 = min(g["x0"] for g in r); lab = label(txt); ws = lab.split()
        L.append(dict(typ=typ[0] if typ else "", P=("P" in typ), start="<%>" in txt, end="<$>" in txt, x0=x0, x1=x1, ws=ws, units=len(lab)))
    return L
def page_pairs_px(L):
    P = [l for l in L if l["P"] and l["ws"]]
    nonfinal = [l["x1"] for l in P if not l["end"]]
    if len(nonfinal) < 6: return []
    M = np.percentile(nonfinal, 90); out = []
    firsts = [(i, P[i]["ws"][0]) for i in range(1, len(P)) if not P[i]["start"]]
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        if a["end"] or b["start"]: continue
        ppu = (b["x1"] - b["x0"]) / max(b["units"], 1); need = lambda w: (len(w) + 1) * ppu
        others = [need(w) for j, w in firsts if j != i + 1]
        out.append((M - a["x1"], need(b["ws"][0]), others))
    return out
def page_pairs_glyph(lines, para_end=None, para_start=None):
    """lines: list of word lists on one page; consecutive pairs within paragraphs."""
    n = len(lines); para_end = para_end or [False] * n; para_start = para_start or [False] * n
    ln = [sum(map(len, l)) + len(l) - 1 for l in lines]
    nonfinal = [ln[i] for i in range(n) if not para_end[i]]
    if len(nonfinal) < 6: return []
    M = np.percentile(nonfinal, 90); firsts = [(i, lines[i][0]) for i in range(1, n) if not para_start[i]]; out = []
    for i in range(n - 1):
        if para_end[i] or para_start[i + 1]: continue
        out.append((M - ln[i], len(lines[i + 1][0]) + 1, [len(w) + 1 for j, w in firsts if j != i + 1]))
    return out
def summarise(name, page_pairs, B=1000):
    allp = [p for pp in page_pairs for p in pp]; F, F0, n = fitstats(allp)
    rng = np.random.default_rng(0); qs = []
    for _ in range(B):
        s = [p for k in rng.integers(0, len(page_pairs), len(page_pairs)) for p in page_pairs[k]]; f, f0, _ = fitstats(s)
        if f0: qs.append(f / f0)
    r = dict(name=name, pages=len(page_pairs), pairs=n, F=F, F0=F0, Q=(F / F0 if F0 else None), Q_ci=[float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))] if qs else None)
    print(f"{name:48s} pages {r['pages']:3d} pairs {n:5d}  F {F:.3f}  F0 {F0:.3f}  Q {r['Q']:.2f}  CI {r['Q_ci'][0]:.2f}-{r['Q_ci'][1]:.2f}", flush=True); return r
def wrap_fixed(words, W):
    lines, cur, w = [], [], 0
    for x in words:
        add = len(x) + (1 if cur else 0)
        if cur and w + add > W: lines.append(cur); cur, w = [], 0; add = len(x)
        cur.append(x); w += add
    if cur: lines.append(cur)
    return lines
if __name__ == "__main__":
    raw = zl_lines(); PG = json.load(open(D / "ocr_pages.json")); out = {"pixel": [], "glyph": []}
    sets = collections.defaultdict(list); gsets = collections.defaultdict(list); widths = []
    for p in PG:
        if p["drawing_breaks"] != 0: continue
        L = pixel_pairs(p["page"], raw)
        if L is None: continue
        pp = page_pairs_px(L)
        if pp: sets[p["illus"]].append(pp)
        P = [l for l in L if l["P"] and l["ws"]]
        gp = page_pairs_glyph([l["ws"] for l in P], [l["end"] for l in P], [l["start"] for l in P])
        if gp: gsets[p["illus"]].append(gp)
        nf = [sum(map(len, l["ws"])) + len(l["ws"]) - 1 for l in P if not l["end"]]
        if len(nf) >= 6: widths.append((int(np.percentile(nf, 90)), len(P)))
    print("== PIXEL (primary: S)")
    for k in ("S", "H", "B"):
        if sets[k]: out["pixel"].append(summarise(f"VMS pixel, illus {k}", sets[k]))
    out["pixel"].append(summarise("VMS pixel, all eligible", [x for k in sets for x in sets[k]]))
    print("== GLYPH COUNT")
    for k in ("S", "H", "B"):
        if gsets[k]: out["glyph"].append(summarise(f"VMS ZL glyph, illus {k}", gsets[k]))
    # controls
    from ivtff_parser import load_comparison_corpora
    import verse_lines as VL
    C = load_comparison_corpora(min_tokens=20000); rng = random.Random(0)
    for nm in ["med:lat_med_herbal", "med:dum", "bible:Latin", "genre:eng_simples", "med:ces_old"]:
        ws = C[nm][1][:35000]; pages, i = [], 0
        while i < len(ws):
            W, n = rng.choice(widths); seg = []
            ls = wrap_fixed(ws[i:i + 400], W)[:n]; i += sum(map(len, ls)); pages.append(page_pairs_glyph(ls))
        out["glyph"].append(summarise(f"[ctrl wrapped prose, fixed page width] {nm}", [p for p in pages if p]))
    for k, pth in VL.SRC.items():
        L = VL.lines_of(pth, 35000); pages = [page_pairs_glyph(L[j:j + 40]) for j in range(0, len(L), 40)]
        out["glyph"].append(summarise(f"[ctrl verse, real lines] {k}", [p for p in pages if p]))
    for f in sorted((D / "timm_port").glob("page_seed1_35k.txt")) + sorted((D / "timm_port").glob("position_seed1_35k.txt")):
        L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; pages = [page_pairs_glyph(L[j:j + 29]) for j in range(0, len(L), 29)]
        out["glyph"].append(summarise(f"[gen] Timm {f.stem}", [p for p in pages if p]))
    import p3_ruler as P3; P3.setup()
    sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0, seed=42)
    out["glyph"].append(summarise("[gen] Gemini (0.44, 0.9, 1.0)", [p for p in (page_pairs_glyph([l for l in ls if l]) for _, _, ls in sp) if p]))
    S = next(r for r in out["pixel"] if r["name"] == "VMS pixel, illus S")
    wr = [r for r in out["glyph"] if r["name"].startswith("[ctrl wrapped")]; vr = [r for r in out["glyph"] if r["name"].startswith("[ctrl verse")]
    valid = all(r["Q"] is not None and r["Q"] <= 0.3 for r in wr) and all(r["Q"] is not None and r["Q"] >= 0.7 for r in vr)
    call = "VOID" if not valid else ("consistent with wrapped running text" if S["Q"] <= 0.3 else "lines composed as units" if S["Q"] >= 0.7 else "mixed / inconclusive")
    out.update(valid=valid, call=call); print("VALID", valid, "CALL", call)
    json.dump(out, open(D / "out_line_fit.json", "w"), indent=1)

"""Pre-registered (NOTES 2026-11-23): break-after-overflow test. -> data/out_line_overflow.json"""
import sys, json, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import line_fit as LF
def rc(pages):
    a, b = [], []
    for p in pages:
        if len(p) < 3: continue
        s = np.array([x[0] for x in p]); w = np.array([x[1] for x in p]); a.append(s - s.mean()); b.append(w - w.mean())
    a, b = np.concatenate(a), np.concatenate(b); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def wrap_overflow(words, T):
    lines, cur, w = [], [], 0
    for x in words:
        cur.append(x); w += len(x) + (1 if len(cur) > 1 else 0)
        if w >= T: lines.append(cur); cur, w = [], 0
    if cur: lines.append(cur)
    return lines
def glyph_pairs(ls, sd, rng):
    """(start of last word, width of last word) in units, with noise on the line end."""
    out = []
    for l in ls[:-1]:
        ln = sum(map(len, l)) + len(l) - 1 + rng.gauss(0, sd); wl = len(l[-1]); out.append((ln - wl, wl))
    return out
def draws(kind, ws, widths, sd, n=10, size=702):
    res = []
    for d in range(n):
        rng = random.Random(d); st = rng.randrange(0, len(ws) - 25000); i, pages, tot = st, [], 0
        while tot < size:
            W, nl = rng.choice(widths); seg = ws[i:i + 400]
            ls = (LF.wrap_fixed(seg, W) if kind == "lookahead" else wrap_overflow(seg, W))[:nl]; i += sum(map(len, ls))
            pp = glyph_pairs(ls, sd, rng); pages.append(pp); tot += len(pp)
        res.append(rc(pages))
    return res
if __name__ == "__main__":
    raw = LF.zl_lines(); PG = json.load(open(D / "ocr_pages.json")); px, gl, widths = [], [], []
    for p in PG:
        if p["drawing_breaks"] != 0 or p["illus"] != "S": continue
        L = LF.pixel_pairs(p["page"], raw)
        if L is None: continue
        P = [l for l in L if l["P"] and l["ws"]]; pp, gp = [], []
        for l in P:
            if l["end"] or len(l["ws"]) < 2: continue
            ppu = (l["x1"] - l["x0"]) / max(l["units"], 1); wl = len(l["ws"][-1])
            pp.append(((l["x1"] - l["x0"]) / ppu - wl, wl)); gp.append((l["units"] - wl, wl))
        px.append(pp); gl.append(gp)
        nf = [l["units"] for l in P if not l["end"]]
        if len(nf) >= 6: widths.append((int(np.percentile(nf, 90)), len(P)))
    out = {"vms_pixel": rc(px), "vms_glyph": rc(gl)}; print("VMS S pixel r_o", round(out["vms_pixel"], 3), "glyph", round(out["vms_glyph"], 3), "lines", sum(map(len, px)))
    from ivtff_parser import load_comparison_corpora
    import verse_lines as VL
    C = load_comparison_corpora(min_tokens=20000); ws = C["bible:Latin"][1]
    for sd in (0, 3.6):
        for kind in ("lookahead", "overflow"):
            d = draws(kind, ws, widths, sd); out[f"{kind} sd{sd}"] = d; print(f"{kind:9s} noise {sd}: r_o mean {np.mean(d):+.3f} 5-95% {np.percentile(d,5):+.3f}..{np.percentile(d,95):+.3f}")
        vr = []
        for k, pth in list(VL.SRC.items())[:8]:
            L = VL.lines_of(pth, 35000); rng = random.Random(0); vr.append(rc([glyph_pairs(L[j:j + 40], sd, rng) for j in range(0, len(L), 40)]))
        out[f"verse sd{sd}"] = vr; print(f"verse     noise {sd}: r_o {np.round(vr, 3).tolist()}")
    a, b = np.array(out["lookahead sd3.6"]), np.array(out["overflow sd3.6"]); v = np.array(out["verse sd3.6"])
    se = np.std(b); gate = abs(b.mean() - a.mean()) >= 3 * se and abs(b.mean() - v.mean()) >= 3 * se
    x = out["vms_pixel"]; inside = {k: bool(np.percentile(arr, 5) <= x <= np.percentile(arr, 95)) for k, arr in (("lookahead", a), ("overflow", b), ("verse", v))}
    m = [k for k, i in inside.items() if i]; call = "VOID" if not gate else (m[0] if len(m) == 1 else "none matches" if not m else "ambiguous: " + ",".join(m))
    out.update(gate=bool(gate), inside=inside, call=call); print("GATE", gate, "INSIDE", inside, "CALL", call)
    json.dump(out, open(D / "out_line_overflow.json", "w"), indent=1)

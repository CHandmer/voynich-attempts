"""Cluster kraken fragments into manuscript rows, match to ZL lines, export line images + EVA labels.

A page is accepted only if #rows == #ZL lines. Labels: ZL line, `<->` and `,` and `.` all -> space; lines with '?' kept
as images but flagged (excluded from train/eval).
"""
import sys, json, pathlib, re
import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vms.ivtff import parse

R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
OUT = D / "ocr/lines"; OUT.mkdir(parents=True, exist_ok=True)

def frags(xml):
    t = etree.parse(str(xml)); ns = {"a": t.getroot().nsmap[None]}
    fs = []
    for l in t.findall(".//a:TextLine", ns):
        bl = np.array([float(v) for v in l.get("BASELINE").replace(",", " ").split()]).reshape(-1, 2)
        p = l.find(".//a:Polygon", ns)
        poly = np.array([float(v) for v in p.get("POINTS").replace(",", " ").split()]).reshape(-1, 2)
        x0, y0 = poly.min(0); x1, y1 = poly.max(0)
        fs.append(dict(bl=bl, poly=poly, x0=x0, x1=x1, y=np.interp((x0 + x1) / 2, bl[:, 0], bl[:, 1]), h=y1 - y0, w=x1 - x0))
    return fs

def rows_of(fs, tol=0.55):
    if not fs: return []
    h = np.median([f["h"] for f in fs])
    big = sorted([f for f in fs if f["w"] >= 2.5 * h], key=lambda f: f["y"])
    small = [f for f in fs if f["w"] < 2.5 * h]
    rows = []
    for f in big:
        # join a row only if close in y AND not horizontally overlapping its members
        cand = [r for r in rows if abs(np.mean([g["y"] for g in r]) - f["y"]) < tol * h
                and all(f["x1"] < g["x0"] + 0.1 * h or f["x0"] > g["x1"] - 0.1 * h for g in r)]
        if cand: min(cand, key=lambda r: abs(np.mean([g["y"] for g in r]) - f["y"])).append(f)
        else: rows.append([f])
    rows.sort(key=lambda r: np.mean([g["y"] for g in r]))
    for f in small:  # attach gallows heads / short words to nearest row, else drop
        if not rows: break
        d = [abs(np.mean([g["y"] for g in r]) - f["y"]) for r in rows]
        k = int(np.argmin(d))
        if d[k] < 0.9 * h: rows[k].append(f)
    return [sorted(r, key=lambda g: g["x0"]) for r in rows], h

def label(zl_text):
    t = zl_text.replace("<->", ".")
    t = re.sub(r"<![^>]*>", "", t); t = re.sub(r"<[^>]*>", "", t)
    t = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", t); t = re.sub(r"@\d+;", "?", t)
    t = t.replace("{", "").replace("}", "").replace("'", "")
    t = re.sub(r"[.,]+", " ", t).strip()
    return t

def main():
    pages = json.load(open(D / "ocr_pages.json"))
    raw = {}
    for line in open(D / "raw/ZL3b-n.txt", encoding="latin-1"):
        m = re.match(r"^<(f\w+)\.(\w+),.(\w+)>\s*(.*)$", line.rstrip("\n"))
        if m: raw.setdefault(m.group(1), []).append((m.group(2), m.group(4)))
    report = []
    for s in pages:
        pg = s["page"]; xml = D / f"ocr/seg/{pg}.xml"
        img = next(iter((D / "scans").glob(f"{s['i']:03d}_*.jpg")), None)
        if not xml.exists() or img is None: continue
        rows, h = rows_of(frags(xml))
        zl = raw[pg]
        ok = len(rows) == len(zl)
        rec = dict(page=pg, n_rows=len(rows), n_zl=len(zl), ok=ok, lang=s["lang"], hand=s["hand"])
        if ok:
            im = Image.open(img).convert("L"); bg = int(np.median(np.asarray(im)))
            widths, nchar = [], []
            for k, (r, (loc, txt)) in enumerate(zip(rows, zl)):
                polys = [g["poly"] for g in r]
                allp = np.vstack(polys); x0, y0 = allp.min(0).astype(int); x1, y1 = allp.max(0).astype(int) + 1
                crop = im.crop((x0, y0, x1, y1)); mask = Image.new("L", crop.size, 0); md = ImageDraw.Draw(mask)
                for p in polys: md.polygon([(float(a - x0), float(b - y0)) for a, b in p], fill=255)
                out = Image.composite(crop, Image.new("L", crop.size, bg), mask)
                lab = label(txt); stem = OUT / f"{pg}_{loc}"
                out.save(f"{stem}.png"); open(f"{stem}.gt.txt", "w").write(lab)
                widths.append(sum(g["w"] for g in r)); nchar.append(len(lab.replace(" ", "")))
            rec["width_char_corr"] = float(np.corrcoef(widths, nchar)[0, 1]) if len(zl) > 2 else None
            rec["px_per_char"] = float(np.median(np.array(widths) / np.maximum(nchar, 1)))
        report.append(rec)
    json.dump(report, open(D / "ocr/build_report.json", "w"), indent=0)
    acc = [r for r in report if r["ok"]]
    print(f"{len(acc)}/{len(report)} pages accepted, {sum(r['n_zl'] for r in acc)} lines")
    cc = [r["width_char_corr"] for r in acc if r.get("width_char_corr") is not None]
    print("width~chars corr: median %.3f, min %.3f" % (np.median(cc), np.min(cc)))
    for r in sorted(acc, key=lambda r: r.get("width_char_corr") or 1)[:6]: print(" low corr:", r)
    bad = [r for r in report if not r["ok"]]
    print("rejected (rows vs zl):", [(r["page"], r["n_rows"], r["n_zl"]) for r in bad][:40])

if __name__ == "__main__":
    main()

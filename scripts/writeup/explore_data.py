"""Data for the write-up's Explore tab (static, fetched by the page on first open).
- text.json: our own machine transcription (data/ocr/site_ocr.json, via site/data/pages.json) per folio, with section, Currier language,
  hand, quire and the scan it sits on. Lines flagged h=1 are on held-out folios (recogniser never trained on them).
- bank.json: langbank v1.1 fingerprint (14 statistics) for every natural text in the full (N=34,863) and short (N=5,000) tiers, with the
  robust-z medians/MADs exactly as scripts/langbank/rank.py computes them (natural pool, WC distance), and the VMS rows.
- scans/<idx>.jpg: 560 px wide JPEG of each scan (Beinecke public-domain images).
-> site/public/voynich/data/{text,bank}.json, site/public/voynich/scans/"""
import json, pathlib, re, sys
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; OUT = R / "site/public/voynich"
WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"]; CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"]

def text():
    pages = json.load(open(R / "site/data/pages.json")); out = []
    for p in pages:
        ocr = p.get("ocr") or {}
        if not p["folios"]: continue
        for f in p["folios"]:
            ls = ocr.get(f, [])
            lines = [[loc, re.sub(r"[.,]+", " ", t).strip(), 1 if h else 0] for loc, t, h in ls if t.strip()]
            out.append(dict(f=f[1:], scan=p["i"], sec=p.get("section", ""), lang=p.get("lang", ""), hand=p.get("hand", ""), quire=p.get("quire", ""),
                            lines=lines))
    return out

def bank():
    cat = {e["id"]: e for e in map(json.loads, open(LB / "catalog.jsonl"))}
    F = [json.loads(l) for l in open(LB / "features.jsonl")]; res = {}
    for tier, N in (("full", 34863), ("short", 5000)):
        rows = [f for f in F if f.get("N") == N and "error" not in f]
        nat = [f for f in rows if f["id"] in cat and not cat[f["id"]]["constructed"] and cat[f["id"]]["iso3"] and (tier == "short" or cat[f["id"]]["tier"] == tier) and f["C"]]   # short: first 5,000 words of every text (wider pool than rank.py's short tier)
        X = np.array([[f["W"][k] for k in WK] + [f["C"][k] for k in CK] for f in nat], float)
        med = np.nanmedian(X, 0); mad = np.nanmedian(np.abs(X - med), 0) * 1.4826; mad[mad == 0] = 1
        txt = [dict(n=cat[f["id"]]["name"], s=cat[f["id"]]["source"], p=cat[f["id"]].get("period", ""), fam=cat[f["id"]].get("family", ""),
                    g=cat[f["id"]].get("genre", ""), v=[round(float(x), 5) for x in X[i]]) for i, f in enumerate(nat)]
        vms = {f["id"]: [round(float(f["W"][k]), 5) for k in WK] + [round(float(f["C"][k]), 5) for k in CK] for f in rows if f["id"].startswith("VMS:")}
        res[tier] = dict(N=N, med=[float(x) for x in med], mad=[float(x) for x in mad], texts=txt, vms=vms)
    res["keys"] = WK + CK
    return res

def scans():
    from PIL import Image
    d = OUT / "scans"; d.mkdir(parents=True, exist_ok=True); n = 0
    for p in sorted((R / "data/scans").glob("[0-9][0-9][0-9]_*.jpg")):
        o = d / f"{int(p.name[:3])}.jpg"
        if o.exists(): continue
        im = Image.open(p).convert("RGB"); w = 560; im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        im.save(o, quality=72, optimize=True, progressive=True); n += 1
    return n

if __name__ == "__main__":
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    T = text(); json.dump(T, open(OUT / "data/text.json", "w"), separators=(",", ":"), ensure_ascii=False)
    B = bank(); json.dump(B, open(OUT / "data/bank.json", "w"), separators=(",", ":"), ensure_ascii=False)
    print("folios", len(T), "lines", sum(len(x["lines"]) for x in T), "words", sum(len(l[1].split()) for x in T for l in x["lines"]),
          "bank full", len(B["full"]["texts"]), "short", len(B["short"]["texts"]), "vms", list(B["full"]["vms"]))
    if "--scans" in sys.argv: print("scans written", scans())

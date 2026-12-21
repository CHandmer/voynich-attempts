"""Pre-registered 2026-11-21 (NOTES): co-locality sign test, bands F (>=15) and R (5-14). -> data/out_colocality_sign.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import colocality as CL, multilang_stats as M, shootout as SH
own = json.load(open(R / "data/ocr/own_transcription.json"))
P = [p for p in ([w for _, t in own[sc] for w in t.split() if w and "?" not in w] for sc in sorted(own)) if len(p) >= 60]
isB = lambda p: sum(w.endswith("edy") for w in p) / len(p) >= 0.05
E = CL.enc_pages(P); seq = [len(p) for p in P]
ZA = CL.enc_pages([[w for l in v for w in l] for k, v in SH.PAGES.items() if SH.LANG[k] == "A"]); ZB = CL.enc_pages([[w for l in v for w in l] for k, v in SH.PAGES.items() if SH.LANG[k] == "B"])
C = M.corpora(10 ** 9); LP = {}
for k, w in C.items():
    w = [x for x in w if x][:35000]
    if len(w) < 30000: continue
    pg, i = [], 0
    while i < len(w): n = seq[len(pg) % len(seq)]; pg.append(w[i:i + n]); i += n
    LP[k] = pg
G2 = CL.enc_pages([[w for l in v for w in l] for s in range(3) for v in SH.GENS["G2 self-citation"](s).values()])
G0 = CL.enc_pages([[w for l in v for w in l] for s in range(3) for v in SH.GENS["G0 independent words"](s).values()])
OUT = {}
for band, lo, hi in (("R", 5, 14), ("F", 15, 10 ** 9)):
    print(f"--- band {band}: {lo}..{hi} tokens", flush=True); o = {}
    o["VMS own A"] = CL.analyse([e for e, p in zip(E, P) if not isB(p)], "VMS own A", lo=lo, hi=hi)
    o["VMS own B"] = CL.analyse([e for e, p in zip(E, P) if isB(p)], "VMS own B", lo=lo, hi=hi)
    o["ZL A"] = CL.analyse(ZA, "ZL A (external)", lo=lo, hi=hi); o["ZL B"] = CL.analyse(ZB, "ZL B (external)", lo=lo, hi=hi)
    o["G2"] = CL.analyse(G2, "G2 self-citation", lo=lo, hi=hi); o["G0"] = CL.analyse(G0, "G0 independent", lo=lo, hi=hi)
    L = {k: CL.analyse(pg, k[:34], lo=lo, hi=hi) for k, pg in LP.items()}; o["langs"] = L
    mn = min(x["z"][">=3"] for x in L.values()); a, b = o["VMS own A"]["z"][">=3"], o["VMS own B"]["z"][">=3"]
    void = abs(o["G0"]["z"][">=3"]) >= 2
    v = "VOID (G0 sanity)" if void else "below the language range" if a < mn and b < mn else "within" if a >= mn and b >= mn else "split"
    o["lang_min"] = mn; o["verdict"] = v; OUT[band] = o
    print(f"band {band}: language min z(>=3) {mn:.1f}; VMS own A {a:.1f}, B {b:.1f}; ZL {o['ZL A']['z']['>=3']:.1f}/{o['ZL B']['z']['>=3']:.1f}; G2 {o['G2']['z']['>=3']:.1f}; VERDICT {v}", flush=True)
    json.dump(OUT, open(R / "data/out_colocality_sign.json", "w"), indent=1)

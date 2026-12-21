"""Pre-registered (NOTES 2026-11-22): does verse with its real line breaks reproduce the VMS line structure (S5, S6, S7, the S7 stem shift,
no end-to-end coupling)? Motivated by Casey's prior that the key was simple enough to read at sight. -> data/out_verse_lines.json"""
import sys, json, random, collections, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import multilang_stats as M
import s7_cause as S7, line_coupling as LC
from genre_wordorder import OWN
D = R / "data/corpora"
SRC = {"Dante (it)": D / "pg1012.txt", "Goethe Faust (de)": D / "pg2229.txt", "Chaucer (enm)": D / "medieval/enm.txt", "Wolfram (gmh)": D / "medieval/gmh.txt",
       "Old French couplets (fro)": D / "medieval/fro.txt", "Occitan laisses (oci_old)": D / "medieval/oci_old.txt", "Maerlant (dum)": D / "medieval/dum.txt",
       "Dalimil (ces_old)": D / "medieval/ces_old.txt", "Kalevala (fin)": D / "medieval/fin.txt"}
def lines_of(path, cap=40000):
    t = path.read_text(encoding="utf-8", errors="ignore")
    if "*** START" in t: t = t.split("*** START", 1)[1].split("\n", 1)[1]
    if "*** END" in t: t = t.split("*** END", 1)[0]
    out, n = [], 0
    for raw in t.splitlines():
        w = M.norm_words(raw)
        if len(w) >= 3: out.append(w); n += len(w)
        if n >= cap: break
    return out
def edges(lines):
    S, Mi, E, Ml = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for l in lines:
        if len(l) < 3: continue
        S[l[0][0]] += 1; E[l[-1][-1]] += 1
        for w in l[1:-1]: Mi[w[0]] += 1; Ml[w[-1]] += 1
    return S7.jsd(S, Mi), S7.jsd(E, Ml)
def perm_all(lines, rng):
    out = []
    for l in lines: l = list(l); rng.shuffle(l); out.append(l)
    return out
def analyse(lines, name, stemsplit=None, nperm=200):
    if stemsplit: S7.split = stemsplit
    s5, s6 = edges(lines); st = S7.stats(lines); rng = random.Random(0); nl = []
    for _ in range(nperm):
        p = perm_all(lines, rng); a, b = edges(p); s = S7.stats(S7.permuted([list(x) for x in lines], rng)); nl.append((a, b, s["S7"], s["stem_term"]))
    nl = np.array(nl); q = np.percentile(nl, 95, axis=0); mn = nl.mean(0)
    pages = {i: lines[i * 25:(i + 1) * 25] for i in range(len(lines) // 25)} if name != "VMS own OCR" else OWN
    cp = LC.run(pages, name + " coupling", lambda w: w, nperm=300)
    r = dict(n_lines=len(lines), mean_words=float(np.mean([len(l) for l in lines])), S5=s5, S6=s6, S7=st["S7"], S5_null95=q[0], S6_null95=q[1], S7_null95=q[2],
             stem_excess=st["stem_term"] - mn[3], stem_null95_excess=q[3] - mn[3], coupling_excess=cp["mi"] - cp["null_mean"], coupled=cp["coupled"])
    print(f"{name:28s} lines {len(lines):5d} ({r['mean_words']:.1f} w) S5 {s5:.3f} (n {q[0]:.3f}) S6 {s6:.3f} (n {q[1]:.3f}) S7 {st['S7']:.4f} (n {q[2]:.4f}) "
          f"stem excess {r['stem_excess']:+.4f} (n95 {r['stem_null95_excess']:+.4f}) coupled {cp['coupled']}", flush=True)
    return r
if __name__ == "__main__":
    out = {}; vms = [l for v in OWN.values() for l in v]; base = S7.split
    out["VMS own OCR"] = v = analyse(vms, "VMS own OCR")
    for k, p in SRC.items():
        r = analyse(lines_of(p), k, stemsplit=lambda w: (w[0], w[1:]))
        r["line_structure"] = all(r[s] >= v[s] / 2 and r[s] > r[s + "_null95"] for s in ("S5", "S6", "S7"))
        r["full_picture"] = r["line_structure"] and r["stem_excess"] > r["stem_null95_excess"] and not r["coupled"]
        out[k] = r; print(f"   -> line structure match: {r['line_structure']}; full picture: {r['full_picture']}", flush=True)
    json.dump(out, open(R / "data/out_verse_lines.json", "w"), indent=1, default=float)

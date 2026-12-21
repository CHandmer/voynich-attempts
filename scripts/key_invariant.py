"""Pre-registered (NOTES 2026-11-22): under Casey's sight-readable word-level key, statistics defined on word identities survive encryption,
so the plaintext itself must match the VMS on S2, S3, S9, S10, S11, S12. Real-line verse, wrapped prose and list genres. -> data/out_key_invariant.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery, NAMES
import genre_wordorder as GW, verse_lines as VL, multilang_stats as M
INV = ["S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11_local_repeat", "S12_sameline_ratio"]
G = json.load(open(D / "out_genre_wordorder.json")); REF, TOL = G["ref"], G["tol"]
def paginate(lines):
    pages, i = {}, 0
    for k, n in enumerate(GW.PL * 10):
        if i >= len(lines): break
        pages[f"p{k}"] = lines[i:i + n]; i += n
    return pages
def job(a):
    name, kind, payload = a
    if kind == "lines": rs = [battery(paginate(payload), seed=0)]
    else: rs = [battery(GW.wrap(payload, s), seed=s) for s in range(3)]
    return name, {n: float(np.nanmean([r[n] for r in rs])) for n in NAMES}
if __name__ == "__main__":
    jobs = [(f"[verse, real lines] {k}", "lines", VL.lines_of(p, 35000)) for k, p in VL.SRC.items()]
    C = M.corpora(35000)
    for k in ("Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Spanish (Quijote)", "English (KJV)"):
        jobs.append((f"[prose, wrapped] {k[:40]}", "items", GW.items_of(k, words=C[k], cap=35000)))
    for e in json.load(open(D / "corpora/genre/manifest.json")):
        f = D / "corpora/genre" / f"{e['code']}.txt"
        if f.exists(): jobs.append((f"[{e['genre']}, item lines] {e['code']}", "items", GW.items_of(e["code"], text=f.read_text(encoding="utf-8"), cap=35000)))
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(job, jobs))
    res = {"ref": REF, "tol": TOL, "texts": {}}
    print(f"{'text':52s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in INV) + "  in")
    print(f"{'VMS own OCR':52s} " + " ".join(f"{REF[n]:7.3f}" for n in INV)); print(f"{'tolerance':52s} " + " ".join(f"{TOL[n]:7.3f}" for n in INV))
    for name, st in sorted(out, key=lambda x: -sum(abs(x[1][n] - REF[n]) <= TOL[n] for n in INV)):
        ok = [n for n in INV if abs(st[n] - REF[n]) <= TOL[n]]; res["texts"][name] = dict(stats=st, inside=ok, consistent=len(ok) == len(INV))
        print(f"{name[:52]:52s} " + " ".join((f"{st[n]:7.3f}" + ("" if n in ok else "*"))[:8].rjust(8) for n in INV) + f"  {len(ok)}/6{'  CONSISTENT' if len(ok) == 6 else ''}")
    json.dump(res, open(D / "out_key_invariant.json", "w"), indent=1)

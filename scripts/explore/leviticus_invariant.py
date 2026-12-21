"""Registered 2026-12-10 (NOTES; Casey: "use the Leviticus code as a reference"). Six key-invariant word-identity statistics on
(A) Leviticus alone, size-matched VMS reference, and (B) Leviticus then Numbers to the VMS's 34,985 tokens, for every Bible with an OT.
-> reports/leviticus_invariant.json"""
import sys, json, glob, pathlib, collections, statistics
import xml.etree.ElementTree as ET
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import bible_families as BF, genre_wordorder as GW, key_invariant as KI
from genre_wordorder import OWN
N = sum(len(l) for v in OWN.values() for l in v)

def books(f, codes):
    root = ET.parse(f).getroot(); out = {c: [] for c in codes}
    for s in root.iter("seg"):
        sid = s.get("id") or ""
        for c in codes:
            if sid.startswith(f"b.{c}."): out[c].append((s.text or "").strip())
    return out

def stats_items(items, seeds=3):
    rs = [battery_inv(GW.wrap(items, s), seed=s) for s in range(seeds)]
    return {k: float(np.nanmean([r[k] for r in rs])) for k in INVU}

def job(f):
    lang = pathlib.Path(f).stem
    try:
        B = books(f, ("LEV", "NUM"))
        lev = [w for w in (BF.words(lang, v) for v in B["LEV"]) if w]; num = [w for w in (BF.words(lang, v) for v in B["NUM"]) if w]
    except Exception as e: return lang, None, repr(e)
    nl = sum(map(len, lev))
    if nl < 8000: return lang, None, f"Leviticus missing/short ({nl})"
    out = dict(lev_tokens=nl, A=stats_items(lev))
    its, n = [], 0
    for w in lev + num:
        if n >= N: break
        w = w[:N - n]; its.append(w); n += len(w)
    out["B_tokens"] = n
    if n >= 30000: out["B"] = stats_items(its)
    return lang, out, None

def vms_windows(n, k=4):
    """VMS own pages, contiguous windows of about n tokens (k windows spread through the MS)"""
    keys = list(OWN); tot = [sum(len(l) for l in OWN[x]) for x in keys]; res = []
    starts = np.linspace(0, len(keys) - 1, k + 1)[:-1].astype(int)
    for s in starts:
        pg, c, i = {}, 0, s
        while c < n:
            x = keys[i % len(keys)]; pg[f"{i}:{x}"] = OWN[x]; c += tot[i % len(keys)]; i += 1
        res.append(battery_inv(pg, seed=0))
    return res

if __name__ == "__main__":
    files = [f for f in sorted(glob.glob(str(BF.RAW / "*.xml"))) if "-NT" not in f and "-PART" not in f and pathlib.Path(f).stem not in BF.DROP]   # DROP: unsegmented/duplicate files (fix 2026-12-10)
    with ProcessPoolExecutor(2) as ex: out = list(ex.map(job, files))
    keys = sorted(OWN); ev = battery_inv({k: OWN[k] for k in keys[::2]}); od = battery_inv({k: OWN[k] for k in keys[1::2]}); ref = battery_inv(OWN)
    TOL = {k: max(KI.TOL.get(k, 0), abs(ev[k] - od[k])) for k in ("S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup")}
    TOL["S11u"] = max(KI.TOL["S11_local_repeat"], abs(ev["S11u"] - od["S11u"])); TOL["S12u"] = max(KI.TOL["S12_sameline_ratio"], abs(ev["S12u"] - od["S12u"]))
    # size-matched references for arm A, binned to 2.5k tokens
    bins = {}
    for lang, r, e in out:
        if r: bins.setdefault(int(round(r["lev_tokens"] / 2500) * 2500), None)
    for b in sorted(bins):
        ws = vms_windows(b); bins[b] = dict(ref={k: float(np.mean([w[k] for w in ws])) for k in INVU},
                                            tol={k: max(TOL[k], 2 * float(np.std([w[k] for w in ws]))) for k in INVU})
    nt = json.load(open(R / "data/out_invariant_recheck.json"))["texts"]
    res, skipped = {}, []
    for lang, r, e in out:
        if r is None: skipped.append((lang, e)); continue
        b = bins[int(round(r["lev_tokens"] / 2500) * 2500)]
        A_in = [k for k in INVU if abs(r["A"][k] - b["ref"][k]) <= b["tol"][k]]
        row = dict(lev_tokens=r["lev_tokens"], A=r["A"], A_inside=A_in, A_ref_bin=int(round(r["lev_tokens"] / 2500) * 2500))
        if "B" in r:
            row.update(B=r["B"], B_inside=[k for k in INVU if abs(r["B"][k] - ref[k]) <= TOL[k]])
            ntr = nt.get(f"[Bible] {lang}")
            if ntr: row["B_minus_NT_toward_VMS"] = {k: round(abs(ntr["stats"][k] - ref[k]) - abs(r["B"][k] - ref[k]), 4) for k in INVU}
        res[lang] = row
    summ = dict(n=len(res), A_dist=sorted(collections.Counter(len(v["A_inside"]) for v in res.values()).items()),
                B_dist=sorted(collections.Counter(len(v["B_inside"]) for v in res.values() if "B_inside" in v).items()),
                A_inside_per_stat={k: sum(k in v["A_inside"] for v in res.values()) for k in INVU},
                B_inside_per_stat={k: sum(k in v.get("B_inside", []) for v in res.values()) for k in INVU},
                A_passes=[l for l, v in res.items() if len(v["A_inside"]) >= 5], B_passes=[l for l, v in res.items() if len(v.get("B_inside", [])) >= 5],
                median_B_minus_NT_toward_VMS={k: float(np.median([v["B_minus_NT_toward_VMS"][k] for v in res.values() if "B_minus_NT_toward_VMS" in v])) for k in INVU})
    json.dump(dict(ref=ref, tol=TOL, bins=bins, summary=summ, langs=res, skipped=skipped), open(R / "reports/leviticus_invariant.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("VMS ref", {k: round(ref[k], 3) for k in INVU}, "tol", {k: round(TOL[k], 3) for k in INVU})
    for l, v in sorted(res.items(), key=lambda x: -len(x[1].get("B_inside", [])))[:12]:
        print(l, len(v["A_inside"]), "/6 A |", len(v.get("B_inside", [])), "/6 B", {k: round(v.get("B", v["A"])[k], 3) for k in INVU})

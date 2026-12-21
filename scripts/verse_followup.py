"""Pre-registered (NOTES 2026-11-23): A replication of Ovid in hexameter; B XW~hapax sparsity fit; C truncation (merge) keys; D verse INVU. -> data/out_verse_followup.json"""
import sys, json, re, html, pathlib, unicodedata
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
RAW = R / "data/corpora/latin_verse/raw"
def norm(t): return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if "a" <= c <= "z")
def lines_of(prefix, books):
    out = []
    for b in books:
        t = (RAW / f"{prefix}{b}.html").read_text(encoding="utf-8", errors="ignore")
        title = re.search(r"<title>(.*?)</title>", t, re.S | re.I); title = {norm(x) for x in (title.group(1) if title else "").split()}
        t = t.split('<div class="footer">')[0]; i = re.search(r"<p", t, re.I); t = t[i.start():] if i else t
        t = re.sub(r"(?i)<font[^>]*>.*?</font>", " ", t); t = re.sub(r"<span[^>]*>.*?</span>", " ", t, flags=re.S)
        t = re.sub(r"(?i)<br\s*/?>|</p>", "\n", t); t = html.unescape(re.sub(r"<[^>]+>", " ", t))
        for raw in t.splitlines():
            w = [x for x in (norm(y) for y in raw.split()) if x]
            if 3 <= len(w) <= 14 and not set(w) <= title: out.append(w)
    return out
def score(a):
    from heldout_pairs_v2 import excess, wrapped
    from heldout_pairs import inv
    import key_invariant as KI
    name, lines, N, lay, want_inv = a; words = [w for l in lines for w in l]; n = min(N, len(words))
    if lay == "wrapped": pg = wrapped(words, n)
    else:
        L, c = [], 0
        for l in lines:
            L.append(l); c += len(l)
            if c >= n: break
        pg = list(KI.paginate(L).values())
    r = excess(pg); r["tokens"] = n
    if want_inv: r.update(inv(pg))
    return name, N, lay, r
def trunc(words, n): return [w[:n] for w in words]
if __name__ == "__main__":
    V2 = json.load(open(R / "data/out_heldout_pairs_v2.json")); vm = {r["name"]: r for r in V2["rows"] if r["tag"] == "vms"}
    ref = {35000: (vm["VMS ZL"], V2["tol"]), 11231: (vm["VMS A"], V2["tolAB"]["A"]), 23084: (vm["VMS B"], V2["tolAB"]["B"])}
    rng = lambda a, b: range(a, b + 1)
    T = {"Ovid Met I-VIII": lines_of("met", rng(1, 8)), "Vergil Aen I-VIII": lines_of("aen", rng(1, 8)), "Ovid Met IX-XV [new]": lines_of("met", rng(9, 15)),
         "Lucan I-VIII [new]": lines_of("luc", rng(1, 8)), "Statius Theb I-VIII [new]": lines_of("theb", rng(1, 8))}
    for k, v in T.items(): print(k, len(v), "lines", sum(map(len, v)), "tok |", " ".join(v[0]), "|", " ".join(v[-1]), flush=True)
    from ivtff_parser import load_comparison_corpora
    C = load_comparison_corpora(min_tokens=20000)
    jobs = [(k, v, N, lay, N == 35000 and lay == "printed") for k, v in T.items() for N in ref for lay in ("wrapped", "printed")]
    for nm in ("med:lat_med_herbal", "bible:Italian", "med:dum"):
        for n in (2, 3, 4, 5): jobs.append((f"{nm} truncated to {n}", [trunc(C[nm][1], n)], 35000, "wrapped", True))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(score, jobs))
    out = {"A": [], "C": [], "D": []}
    print("\nA. XW (90% CI) vs VMS")
    for name, N, lay, r in res:
        if "truncated" in name: continue
        V, t = ref[N]; ci = [r["XW"] - 1.645 * r["XW_sd"], r["XW"] + 1.645 * r["XW_sd"]]; ins = abs(r["XW"] - V["XW"]) <= t["XW"]
        out["A"].append(dict(text=name, size=N, layout=lay, tokens=r["tokens"], XC=r["XC"], XW=r["XW"], XW_ci=ci, inside=bool(ins)))
        print(f"{name:26s} N {N:5d} ({r['tokens']:5d}) {lay:7s} XC {r['XC']:+.3f} XW {r['XW']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] VMS {V['XW']:.3f}±{t['XW']:.3f} {'INSIDE' if ins else 'outside'}")
    new = [k for k in T if "[new]" in k]; rep = sum(any(x["inside"] for x in out["A"] if x["text"] == k and x["size"] == 35000) for k in new); out["A_replicates"] = rep >= 2
    print("A: new samples inside at full size:", rep, "/3 ->", "REPLICATES" if rep >= 2 else "Ovid I-VIII is an outlier")
    H1 = json.load(open(R / "data/out_heldout_pairs.json"))["texts"]; xw = {r["name"]: r["XW"] for r in V2["rows"] if r["tag"] == "full"}
    X = np.array([H1[k]["stats"]["S3_hapax"] for k in xw]); Y = np.array([xw[k] for k in xw]); b, a0 = np.polyfit(X, Y, 1); sdr = float(np.std(Y - (a0 + b * X)))
    vh = json.load(open(R / "data/out_p3_ruler_v2.json"))["full"]["S3_hapax"]; vres = vm["VMS ZL"]["XW"] - (a0 + b * vh)
    out["B"] = dict(slope=float(b), intercept=float(a0), resid_sd=sdr, prose_hapax_range=[float(X.min()), float(X.max())], vms_hapax=vh, vms_resid=float(vres), r=float(np.corrcoef(X, Y)[0, 1]),
                    verdict="sparsity predicts the VMS's low XW" if abs(vres) <= 2 * sdr else "VMS below the sparsity trend" if vres < 0 else "VMS above the sparsity trend")
    print(f"\nB. prose XW = {a0:.3f} + {b:.3f}*hapax (r {out['B']['r']:.2f}, resid SD {sdr:.3f}); prose hapax {X.min():.2f}-{X.max():.2f}; VMS hapax {vh:.3f} predicted {a0 + b * vh:.3f} actual {vm['VMS ZL']['XW']:.3f} resid {vres:+.3f} -> {out['B']['verdict']}")
    for name, N, lay, r in res:
        if N == 35000 and lay == "printed" and "truncated" not in name:
            p_ = a0 + b * r["S3_hapax"]; out["D"].append(dict(text=name, **{k: r[k] for k in r if k.startswith("S")}, XW=r["XW"], XW_pred_from_hapax=p_))
            print(f"   {name:26s} hapax {r['S3_hapax']:.3f} XW {r['XW']:.3f} predicted {p_:.3f} resid {r['XW'] - p_:+.3f}")
    IT = json.load(open(R / "data/out_invariant_recheck.json"))["tol"]; P = json.load(open(R / "data/out_p3_ruler_v2.json"))["full"]; keys = [k for k in IT if k in P]
    print("\nC/D. INVU (VMS", {k: round(P[k], 3) for k in keys}, ")")
    for name, N, lay, r in res:
        if "truncated" in name or (N == 35000 and lay == "printed"):
            ins = {k: abs(r[k] - P[k]) <= IT[k] for k in keys}; row = dict(text=name, inside=ins, n_inside=sum(ins.values()), **{k: r[k] for k in keys}, XC=r["XC"], XW=r["XW"])
            (out["C"] if "truncated" in name else out["D"]).append(row) if "truncated" in name else None
            print(f"   {name:36s} " + " ".join(f"{k.split('_')[0]}={r[k]:+.4f}{'' if ins[k] else '*'}" for k in keys) + f" | XC {r['XC']:+.3f} XW {r['XW']:+.3f} | {sum(ins.values())}/6")
    cw = any(r["inside"]["S10_redup"] and r["inside"]["S3_hapax"] for r in out["C"]); out["C_withdraw_row_inference"] = cw
    print("C: merge key inside on S10 and S3:", cw); json.dump(out, open(R / "data/out_verse_followup.json", "w"), indent=1, default=float)

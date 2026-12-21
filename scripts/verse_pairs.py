"""Pre-registered (NOTES 2026-11-23): XC/XW for free-order verse (Aeneid, Metamorphoses, Dante, Faust, Rgveda, Kumarasambhava). -> data/out_verse_pairs.json"""
import sys, json, re, html, pathlib, unicodedata
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
RAW = R / "data/corpora/latin_verse/raw"
def norm(t): return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if "a" <= c <= "z")
def latin_lines(prefix):
    out = []
    for f in sorted(RAW.glob(prefix + "*.html"), key=lambda p: int(re.sub(r"\D", "", p.stem))):
        t = f.read_text(encoding="utf-8", errors="ignore"); t = t.split("</h1>", 1)[-1] if "</h1>" in t else t
        t = re.sub(r"<span[^>]*>.*?</span>", " ", t, flags=re.S); t = re.sub(r"(?i)<br\s*/?>|</p>", "\n", t); t = html.unescape(re.sub(r"<[^>]+>", " ", t))
        for raw in t.splitlines():
            w = [x for x in (norm(y) for y in raw.split()) if x]
            if 3 <= len(w) <= 14: out.append(w)
    return out
def job(a):
    from heldout_pairs_v2 import excess, wrapped
    import key_invariant as KI
    name, lines, N = a; words = [w for l in lines for w in l]; n = min(N, len(words)); res = {}
    res["wrapped"] = excess(wrapped(words, n))
    L, c = [], 0
    for l in lines:
        L.append(l); c += len(l)
        if c >= n: break
    res["printed"] = excess(list(KI.paginate(L).values())); res["tokens"] = n; return name, N, res
if __name__ == "__main__":
    import noneu_invariant as NE, multilang_stats as M
    NOLINES = set(); T = {"Vergil Aeneid I-VIII": latin_lines("aen"), "Ovid Metamorphoses I-VIII": latin_lines("met")}
    C = M.corpora(10 ** 6)
    for k in ("Italian (Dante)", "German (Faust)"):
        ws = [x for x in (norm(y) for y in C[k]) if x]; T[k] = [ws[i:i + 8] for i in range(0, len(ws), 8)]; NOLINES.add(k)     # word list only: no printed lines
    S = dict((n, L) for n, _, L in NE.sources()); T["Sanskrit Rgveda"] = S["Sanskrit Rgveda"]; T["Sanskrit Kumarasambhava"] = S["Sanskrit Kumarasambhava"]
    for k, v in T.items(): print(k, len(v), "lines", sum(map(len, v)), "tokens; sample:", " ".join(v[0]), "|", " ".join(v[len(v) // 2]), flush=True)
    V2 = json.load(open(R / "data/out_heldout_pairs_v2.json")); row = {r["name"]: r for r in V2["rows"] if r["tag"] == "vms"}; tol, tolA = V2["tol"], V2["tolAB"]["A"]
    jobs = [(k, v, N) for k, v in T.items() for N in (35000, 11231)]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    out = {"rows": [], "vms": {k: row[k] for k in ("VMS ZL", "VMS A")}}; ok = True
    for name, N, r in res:
        ref, t = (row["VMS ZL"], tol) if N == 35000 else (row["VMS A"], tolA)
        for lay in (("wrapped",) if name in NOLINES else ("wrapped", "printed")):
            x = r[lay]; above = x["XW"] > ref["XW"] + t["XW"]; ok &= above
            out["rows"].append(dict(text=name, size=N, tokens=r["tokens"], layout=lay, XC=x["XC"], XW=x["XW"], above=bool(above)))
            print(f"{name:28s} N {N:5d} ({r['tokens']:5d} tok) {lay:7s} XC {x['XC']:+.3f} XW {x['XW']:+.3f}  VMS {ref['XW']:.3f}+{t['XW']:.3f} -> {'above' if above else 'REACHES VMS LEVEL'}", flush=True)
    out["verdict"] = "Free word order does not reach the Voynich level" if ok else "a free-order verse text reaches the Voynich level"
    print(out["verdict"]); json.dump(out, open(R / "data/out_verse_pairs.json", "w"), indent=1, default=float)

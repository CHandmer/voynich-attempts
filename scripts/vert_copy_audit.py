"""Audit of Gemini Phase 28v2 (registered in reports/audit_gemini_p22_29.md, 2026-11-26). Own code, no Gemini code.
V1: Gemini-style t-1 vertical triad minus within-page line-permutation null.
V2: page-wide same-position triad (all earlier lines s<t on the page) minus a cross-page partner-line null.
Texts: Timm Python port (shipped conf = page; and position), fresh seeds 101-105; 10 wrapped naturals; VMS (ZL) read only after gates.
Usage: python -I vert_copy_audit.py controls | vms  -> data/out_vert_copy_audit.json"""
import sys, json, random, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
OUT = R / "data/out_vert_copy_audit.json"; NPERM = 40; WID = 51; LPP = 29; SEEDS = range(101, 106)
NATS = ["English", "Latin", "Italian", "German", "Spanish", "Finnish", "Turkish", "Hungarian", "Maori", "Shona"]
CONF = R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/conf.properties"
def vms_pages():
    import byear_curB2 as B
    return [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in B.ZL if any(l.locus_type == "P" and l.words for l in f.loci)]
NTOK = 34863
def paginate(lines): return [lines[i:i + LPP] for i in range(0, len(lines), LPP)]
def cut(lines):
    out, n = [], 0
    for l in lines:
        if n >= NTOK: break
        out.append(l); n += len(l)
    return out
def wrap(words):
    lines, cur, w = [], [], 0
    for x in words:
        if cur and w + 1 + len(x) > WID: lines.append(cur); cur, w = [], 0
        w += len(x) + (1 if cur else 0); cur.append(x)
    if cur: lines.append(cur)
    return lines
def text(name):
    if name.startswith("timm:"):
        from timm_port.run import build_props, generate_min_tokens
        mode, seed = name.split(":")[1:]; p = build_props(CONF, seed=int(seed), source_chooser=mode)
        return paginate(cut([l.split() for l in generate_min_tokens(p, NTOK + 2000)[2] if l.split()]))
    if name == "VMS": return vms_pages()
    import port_languages as PL; ws, _ = PL.load(name); return paginate(cut(wrap(list(ws))))
_bg = {}
def bg(w):
    s = _bg.get(w)
    if s is None: s = _bg[w] = frozenset(a + b for a, b in zip("^" + w, w + "$"))
    return s
def J(a, b):
    A, B = bg(a), bg(b); return len(A & B) / len(A | B)
def mids(line):
    x, out = 0, []
    for w in line: out.append(x + len(w) / 2); x += len(w) + 1
    return out
def triads(src, tgt):
    """Sum and count of triads for interior words of tgt against src (nearest-midpoint word within 6 chars, flanks +-2 interior)."""
    ms, mt = mids(src), mids(tgt); Ls, Lt = len(src), len(tgt); s = 0.0; n = 0
    if Ls < 6 or Lt < 3: return 0.0, 0
    for i in range(1, Lt - 1):
        j = min(range(1, Ls - 1), key=lambda k: abs(ms[k] - mt[i]))
        if abs(ms[j] - mt[i]) > 6 or j - 2 < 1 or j + 2 > Ls - 2: continue
        w = tgt[i]; s += J(w, src[j]) - 0.5 * (J(w, src[j - 2]) + J(w, src[j + 2])); n += 1
    return s, n
def v1_of(pages):
    S = N = 0
    for pg in pages:
        for t in range(1, len(pg)):
            a, b = triads(pg[t - 1], pg[t]); S += a; N += b
    return S / max(N, 1), N
def v2_of(pages, partner=None):
    S = N = 0
    for p, pg in enumerate(pages):
        for t in range(1, len(pg)):
            for s in range(t):
                src = pg[s] if partner is None else partner(p)
                a, b = triads(src, pg[t]); S += a; N += b
    return S / max(N, 1), N
def score(name):
    pages = [pg for pg in text(name) if len(pg) >= 2]; rng = random.Random(7)
    o1, n1 = v1_of(pages); null1 = []
    for _ in range(NPERM): null1.append(v1_of([rng.sample(pg, len(pg)) for pg in pages])[0])
    o2, n2 = v2_of(pages); null2 = []
    allp = list(range(len(pages)))
    for _ in range(NPERM):
        def partner(p):
            q = rng.choice(allp)
            while q == p: q = rng.choice(allp)
            return rng.choice(pages[q])
        null2.append(v2_of(pages, partner)[0])
    d1, d2 = o1 - np.mean(null1), o2 - np.mean(null2)
    return name, dict(n_tok=sum(len(l) for pg in pages for l in pg), n_pages=len(pages), V1=float(d1), V1_obs=o1, V1_null=float(np.mean(null1)), V1_sd=float(np.std(null1)), V1_n=n1,
                      V2=float(d2), V2_obs=o2, V2_null=float(np.mean(null2)), V2_sd=float(np.std(null2)), V2_z=float(d2 / max(np.std(null2), 1e-12)), V2_n=n2)
if __name__ == "__main__":
    res = json.load(open(OUT)) if OUT.exists() else {}
    if sys.argv[1] == "controls":
        names = [f"timm:{m}:{s}" for m in ("page", "position") for s in SEEDS] + NATS
        with ProcessPoolExecutor(2) as ex:
            for n, r in ex.map(score, [n for n in names if n not in res]):
                res[n] = r; print(n, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}, flush=True); json.dump(res, open(OUT, "w"), indent=1)
        nat = [res[n] for n in NATS]; pg = [res[f"timm:page:{s}"] for s in SEEDS]; po = [res[f"timm:position:{s}"] for s in SEEDS]
        nmax1, nmax2 = max(r["V1"] for r in nat), max(r["V2"] for r in nat)
        GV1 = all(r["V1"] > nmax1 for r in po); GV2 = sum(r["V2_z"] >= 3 and r["V2"] > nmax2 for r in pg) >= 4; GV0 = sum(r["V2_z"] >= 3 for r in nat) <= 1
        res["gates"] = dict(GV0=GV0, GV1=GV1, GV2=GV2, nat_max_V1=nmax1, nat_max_V2=nmax2, page_min_V2=min(r["V2"] for r in pg), pos_min_V1=min(r["V1"] for r in po))
        print("GATES", res["gates"], flush=True); json.dump(res, open(OUT, "w"), indent=1)
    else:
        g = res["gates"]; assert g["GV0"] and g["GV2"], "gates failed: VMS not read"
        _, v = score("VMS"); res["VMS"] = v
        verdict = "Timm-page-like" if v["V2"] >= g["page_min_V2"] else ("natural-like" if v["V2"] <= g["nat_max_V2"] and v["V2_z"] < 3 else "intermediate")
        res["verdict_V2"] = verdict; print("VMS", v, "\nV2 verdict", verdict, "| V1 VMS", round(v["V1"], 5), "vs Timm-position min", round(g["pos_min_V1"], 5), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)

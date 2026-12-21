"""Pre-registered (NOTES 2026-11-24): per-page glyph rules. Do word pairs related by the same glyph substitution swing together page by page?
Gate first (both generators unplanted must be null; planted per-page rules on both must be detected); VMS (ZL, Takahashi) scored only if it passes.
-> data/out_page_glyph_rule.json. python -I, 2 workers."""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL
MINT = 5; MINPAIRS = 3; NNULL = 200; QS = [0.1, 0.25, 0.5]; SEEDS = 5; FRAC = 0.2
U = lambda w: tuple(IL.units(w))
def vms(path, sel=None):
    from vms.ivtff import parse
    sec = {f: p.get("section") for p in json.load(open(R / "site/data/pages.json")) for f in p["folios"]}
    pg = collections.OrderedDict()
    for l in parse(path):
        if l.ltype[:1] not in "PCR" or "?" in l.text or "*" in l.text or not l.words: continue
        lang = l.props.get("L", "?")
        if sel and lang != sel: continue
        pg.setdefault(l.page, [f"{lang}|{l.props.get('H', '?')}|{sec.get(l.page, '?')}", []])[1].extend(l.words)
    return [(k, s, ws) for k, (s, ws) in pg.items()]
def gen(name):
    if name.startswith("wrap:"):
        allw = [w for _, _, ls in IL.get(name) for x in ls for w in x[0]]; return [(f"p{i}", "x", allw[i:i + 170]) for i in range(0, len(allw), 170)]
    return [(p, "x", [w for x in ls for w in x[0]]) for p, _, ls in IL.get(name)]
def rules(pages):
    c = collections.Counter(w for _, _, ws in pages for w in ws); T = {U(w): w for w, n in c.items() if n >= MINT}
    by = collections.defaultdict(list); slot = collections.defaultdict(list)
    for a in T:
        for k in range(len(a)): slot[(a[:k], a[k + 1:])].append((k, a))
    for (pre, suf), lst in slot.items():
        for k, a in lst:
            for k2, b in lst:
                if a[k] >= b[k]: continue
                by[(pre[-1] if pre else "^", a[k], b[k], suf[0] if suf else "$")].append((T[a], T[b]))
    out = {}
    for key, prs in by.items():
        prs.sort(key=lambda p: -(c[p[0]] + c[p[1]])); used = set(); keep = []
        for a, b in prs:
            if a in used or b in used: continue
            used |= {a, b}; keep.append((a, b))
        if len(keep) >= MINPAIRS: out[key] = keep
    return out
def matrices(pages, R_):
    """per rule: counts A[i, p], B[i, p]; stratum ids per page."""
    cs = [collections.Counter(ws) for _, _, ws in pages]; st = [s for _, s, _ in pages]
    M = {k: (np.array([[c[a] for c in cs] for a, _ in prs], float), np.array([[c[b] for c in cs] for _, b in prs], float)) for k, prs in R_.items()}
    return M, st
def zmat(A, B, st):
    Z = np.zeros_like(A); n = A + B
    for s in set(st):
        idx = [j for j, x in enumerate(st) if x == s]; na, nb = A[:, idx].sum(1), B[:, idx].sum(1); tot = na + nb
        pi = np.where(tot > 0, nb / np.maximum(tot, 1), 0.5)[:, None]; nn = n[:, idx]
        ok = (nn >= 2) & (pi > 0) & (pi < 1)
        Z[:, idx] = np.where(ok, (B[:, idx] - nn * pi) / np.sqrt(np.maximum(nn * pi * (1 - pi), 1e-12)), 0.0)
    return Z
def Q(M, st, rng=None):
    num = 0.0; cnt = 0
    for A, B in M.values():
        if rng is not None:
            A = A.copy(); B = B.copy()
            for s in set(st):
                idx = np.array([j for j, x in enumerate(st) if x == s])
                if len(idx) < 2: continue
                for i in range(A.shape[0]):
                    pm = rng.permutation(idx); A[i, idx] = A[i, pm]; B[i, idx] = B[i, pm]
        Z = zmat(A, B, st); I = (Z != 0).astype(float)
        num += float((((Z.sum(0)) ** 2 - (Z ** 2).sum(0)) / 2).sum()); cnt += float((((I.sum(0)) ** 2 - (I ** 2).sum(0)) / 2).sum())
    return num / max(cnt, 1), cnt
def score(pages, seed=0, per_rule=False):
    R_ = rules(pages); M, st = matrices(pages, R_); q, cnt = Q(M, st); rng = np.random.default_rng(seed)
    nl = np.array([Q(M, st, rng)[0] for _ in range(NNULL)])
    out = dict(Q=q, null_mean=float(nl.mean()), null_sd=float(nl.std()), E=q - float(nl.mean()), z=(q - nl.mean()) / max(nl.std(), 1e-12),
               p=float((1 + (nl >= q).sum()) / (NNULL + 1)), rules=len(R_), pairs=sum(len(v) for v in R_.values()), terms=cnt, pages=len(pages))
    if per_rule:
        pr = []
        for k, (A, B) in M.items():
            Z = zmat(A, B, st); I = (Z != 0).astype(float); c = float((((I.sum(0)) ** 2 - (I ** 2).sum(0)) / 2).sum())
            if c: pr.append(("".join(k[:1]) + "[" + k[1] + "/" + k[2] + "]" + k[3], float((((Z.sum(0)) ** 2 - (Z ** 2).sum(0)) / 2).sum()), c, R_[k][:4]))
        out["top_rules"] = sorted(pr, key=lambda x: -x[1])[:12]
    return out
def plant(pages, q, seed):
    rng = random.Random(seed); R_ = rules(pages); keys = sorted(R_); out = []
    for p, s, ws in pages:
        mp = {}
        for k in keys:
            if rng.random() < FRAC:
                d = rng.random() < 0.5
                for a, b in R_[k]: (mp.__setitem__(a, b) if d else mp.__setitem__(b, a))
        out.append((p, s, [mp[w] if w in mp and rng.random() < q else w for w in ws]))
    return out
def job(a):
    kind, name, q, seed = a
    if kind == "vms":
        path = D / "raw" / name; return a, score(vms(path, q), seed, per_rule=True)
    pg = gen(name)
    if kind == "plant": pg = plant(pg, q, seed)
    return a, score(pg, seed)
if __name__ == "__main__":
    G = ["gen:Timm", "gen:Gemini"]
    jobs = [("gen", g, 0, 0) for g in G] + [("plant", g, q, s) for g in G for q in QS for s in range(SEEDS)] + [("gen", r, 0, 0) for r in ("wrap:med:lat_med_herbal", "verse:Maerlant")]
    with ProcessPoolExecutor(2) as ex: CR = dict(ex.map(job, jobs))
    for k, v in CR.items(): print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()}, flush=True)
    neg_ok = all(CR[("gen", g, 0, 0)]["p"] >= 0.01 for g in G)
    det = {g: {q: sum(CR[("plant", g, q, s)]["p"] < 0.01 for s in range(SEEDS)) for q in QS} for g in G}
    pos_ok = all(det[g][0.25] >= 4 for g in G); qstar = next((q for q in QS if all(det[g][q] >= 4 for g in G)), None)
    gate = neg_ok and pos_ok; out = dict(controls={str(k): v for k, v in CR.items()}, detect=det, neg_ok=neg_ok, pos_ok=pos_ok, q_star=qstar, gate=gate)
    print("GATE", gate, "neg_ok", neg_ok, "detect", det, "q*", qstar, flush=True)
    if gate:
        vj = [("vms", "ZL3b-n.txt", None, 0), ("vms", "IT2a-n.txt", None, 0), ("vms", "ZL3b-n.txt", "A", 0), ("vms", "ZL3b-n.txt", "B", 0)]
        with ProcessPoolExecutor(2) as ex: V = dict(ex.map(job, vj))
        out["vms"] = {f"{k[1]}|{k[2] or 'all'}": v for k, v in V.items()}
        zl, it = V[vj[0]], V[vj[1]]
        call = ("per-page glyph-rule signal" if zl["E"] > 0 and zl["p"] < 0.01 and it["E"] > 0 and it["p"] < 0.01 else
                "reading artefact suspected" if (zl["p"] < 0.01) != (it["p"] < 0.01) else
                "no per-page glyph rule detected" if zl["p"] >= 0.05 else "undecided")
        out["call"] = call
        for k, v in out["vms"].items(): print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items() if x != "top_rules"}, flush=True)
        for r in zl.get("top_rules", []): print("  ", r, flush=True)
        print("CALL", call)
    else: print("GATE FAILED: VMS not scored")
    json.dump(out, open(D / "out_page_glyph_rule.json", "w"), indent=1, default=str)

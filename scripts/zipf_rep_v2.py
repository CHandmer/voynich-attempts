"""Pre-registered (NOTES 2026-11-25): rare-word local repetition v2 (R_rare, +-3-page far baseline), fixed margin T, validation on unused data,
mixture specificity and planted power gates; VMS only after gates. -> data/out_zipf_rep_v2.json. python -I."""
import sys, json, random, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL, zipf_rep_profile as Z
from heldout_pairs_v2 import wrapped
N = PL.N
def rr(pages):
    toks = [w for p in pages for l in p for w in l]; cnt = collections.Counter(toks); rank = {w: i + 1 for i, (w, _) in enumerate(cnt.most_common())}
    near = far = tot = 0; keys = [i for i, p in enumerate(pages) if len(p) > 3]
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        for k in keys:
            ls = pages[k]; others = [o for o in keys if o != k and abs(o - k) <= 3]
            for j in range(3, len(ls)):
                pn = set(w for l in ls[j - 3:j] for w in l); o = pages[rng.choice(others)]; st = rng.randrange(0, len(o) - 2); pf = set(w for l in o[st:st + 3] for w in l)
                for w in ls[j]:
                    if rank[w] > 300: tot += 1; near += w in pn; far += w in pf
    r = (near / tot) / max(far / tot, 1e-9); assert np.isfinite(r); return dict(R_rare=float(r), near=near / tot, far=far / tot, n=tot)
def st(stream): return rr(wrapped(stream[:N], N))
def job_A(k):
    ws, _ = PL.load(k); ws = list(ws)
    if len(ws) < N: return k, None
    out = dict(cal=st(ws[:N]))
    if len(ws) >= 2 * N:
        h = ws[N:2 * N]; out["val"] = st(h); out["planted"] = {str(c): st(Z.plant(h, c, 7)) for c in (.1, .2)}; out["half"] = h[:N // 2]
    return k, out
def job_G(name): return name, st(Z.gen_stream(name))
def job_mix(a): return a[0], st(a[1])
if __name__ == "__main__":
    langs = json.load(open(PL.D / "out_byear_sticky.json"))["langs"]; _, _, _, med = PL.keys_all(); rows = list(dict.fromkeys(langs + med))
    gcal = [f"gemini_def|{s}" for s in range(42, 47)] + [f"gemini_best|{s}" for s in range(42, 47)] + [f"G2x|{s}" for s in range(5)]
    gval = [f"gemini_def|{s}" for s in range(47, 50)] + [f"gemini_best|{s}" for s in range(47, 50)] + [f"G2x|{s}" for s in range(5, 8)]
    with ProcessPoolExecutor(2) as ex:
        A = {k: v for k, v in ex.map(job_A, rows) if v}; G = dict(ex.map(job_G, gcal + gval))
        pairs = [(a, b) for a, b in zip(langs[0::2], langs[1::2]) if "half" in A.get(a, {}) and "half" in A.get(b, {})]
        MX = dict(ex.map(job_mix, [(f"{a}+{b}", A[a]["half"] + A[b]["half"]) for a, b in pairs]))
    maxA = max(v["cal"]["R_rare"] for v in A.values()); minG = min(G[g]["R_rare"] for g in gcal); T = (maxA + minG) / 2; margin = maxA < minG
    val = [v["val"]["R_rare"] for v in A.values() if "val" in v]; gateV = margin and np.mean([x < T for x in val]) >= .95 and all(G[g]["R_rare"] > T for g in gval)
    gateN = margin and np.mean([v["R_rare"] < T for v in MX.values()]) >= .9
    pl = {c: float(np.mean([A[k]["planted"][c]["R_rare"] > T for k in langs if "planted" in A.get(k, {})])) for c in (".1", ".2") for c in [str(float(c))]}
    gateP = margin and pl["0.2"] >= .8
    print(f"A rows {len(A)} maxA {maxA:.2f} ({max(A, key=lambda k: A[k]['cal']['R_rare'])}) | G cal min {minG:.2f} ({min(gcal, key=lambda g: G[g]['R_rare'])}) | T {T:.2f} margin {margin}", flush=True)
    print(f"gateV {gateV}: val A below T {np.mean([x < T for x in val]):.3f} (n {len(val)}, max {max(val):.2f}); G val {[round(G[g]['R_rare'], 1) for g in gval]}", flush=True)
    print(f"gateN {gateN}: mixtures below T {np.mean([v['R_rare'] < T for v in MX.values()]):.2f} (max {max(v['R_rare'] for v in MX.values()):.2f}) | gateP {gateP}: planted above T {pl}", flush=True)
    for g in ("gemini_def", "gemini_best", "G2x"): print(g, [round(G[x]["R_rare"], 1) for x in gcal + gval if x.startswith(g + "|")], flush=True)
    out = dict(T=T, maxA=maxA, minG=minG, margin=margin, gateV=gateV, gateN=gateN, gateP=gateP, planted_frac=pl, A={k: {x: y for x, y in v.items() if x != "half"} for k, v in A.items()}, G=G, MX=MX)
    if gateV and gateN and gateP:
        from ivtff_parser import RAW_DIR, parse_ivtff
        import genre_wordorder as GW
        ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
        zp = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]; zs = [w for p in zp for l in p for w in l]
        own = [w for k in sorted(GW.OWN) for l in GW.OWN[k] for w in l]
        vms = {"VMS ZL re-wrapped (primary)": st(zs), "VMS ZL real pages (secondary)": rr(zp), "VMS own OCR re-wrapped": st(own)}
        for k, v in vms.items(): print(k, {x: round(y, 4) for x, y in v.items()}, "-> above T" if v["R_rare"] > T else "-> within no-copy range", flush=True)
        out["vms"] = vms
    else: print("GATES FAILED - VMS NOT SCORED", flush=True)
    json.dump(out, open(PL.D / "out_zipf_rep_v2.json", "w"), indent=1, default=float)

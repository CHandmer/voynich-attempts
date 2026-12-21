"""Pre-registered (NOTES 2026-11-23): self-repeats on interior pairs with an edge-fixed null, by band and lag. -> data/out_self_follow_v2.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path(__file__).resolve().parent; R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(G)]; sys.path += [str(R / "scripts"), str(R)]
BANDS = [(1, 10), (11, 50), (51, 200), (201, 10 ** 9)]; LAGS = (1, 2, 3)
def counts(lines, rank):
    c = np.zeros((len(LAGS), len(BANDS)))
    for l in lines:
        n = len(l)
        for li, g in enumerate(LAGS):
            for i in range(1, n - 1 - g):
                if l[i] == l[i + g]:
                    r = rank[l[i]]; c[li, next(k for k, (lo, hi) in enumerate(BANDS) if lo <= r <= hi)] += 1
    return c
def analyse(a):
    name, lines = a; lines = [l for l in lines if len(l) >= 4]
    rank = {w: i + 1 for i, (w, _) in enumerate(collections.Counter(w for l in lines for w in l).most_common())}
    obs = counts(lines, rank); null = []
    for s in range(200):
        rng = random.Random(s); null.append(counts([[l[0]] + rng.sample(l[1:-1], len(l) - 2) + [l[-1]] for l in lines], rank))
    null = np.array(null); E = null.mean(0)
    def stat(o, nl):
        e = nl.mean(); return dict(obs=float(o), exp=float(e), ratio=float(o / e) if e else None, p_hi=float(np.mean(nl >= o)), p_lo=float(np.mean(nl <= o)))
    out = {"name": name}
    for li, g in enumerate(LAGS):
        out[f"lag{g}"] = dict(overall=stat(obs[li].sum(), null[:, li].sum(1)), bands={f"{lo}-{hi if hi < 10**9 else 'max'}": stat(obs[li, k], null[:, li, k]) for k, (lo, hi) in enumerate(BANDS)})
    b = out["lag1"]["bands"]; out["gradient"] = (b["51-200"]["ratio"] or 0) - (b["1-10"]["ratio"] or 0)
    return out
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW, verse_followup as VF, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    L = lambda fs: [l.words for f in fs for l in f.loci if l.locus_type == "P" and l.words]
    C = load_comparison_corpora(min_tokens=20000)
    T = [("VMS ZL", L(ZL)), ("VMS Currier A", L([f for f in ZL if f.meta.get("L") == "A"])), ("VMS Currier B", L([f for f in ZL if f.meta.get("L") == "B"])),
         ("VMS even folios", L(ZL[0::2])), ("VMS odd folios", L(ZL[1::2])), ("Indonesian Bible", [l for p in GW.wrap([C["bible:Indonesian"][1][:35000]], 0).values() for l in p]),
         ("Ovid Met I-VIII", VF.lines_of("met", range(1, 9)))]
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T.append(("Timm & Schinner shipped", timm)); P3.setup()
    for nm, kw in (("Gemini generator (default, avoid 0.40)", {}), ("Gemini generator (avoid off, 1.0)", dict(lag1_exact_avoid=1.0))):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); T.append((nm, [l for _, _, ls in sp for l in ls]))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(analyse, T))
    D = {r["name"]: r for r in res}
    for r in res:
        f = lambda d: f"{d['obs']:.0f}/{d['exp']:.1f}={d['ratio']:.2f}(p{min(d['p_hi'], d['p_lo']):.3f})" if d["ratio"] is not None else f"{d['obs']:.0f}/0"
        print(f"\n{r['name']}: gradient {r['gradient']:+.2f}")
        for g in LAGS: print(f"   lag{g} overall {f(r[f'lag{g}']['overall'])} | " + " ".join(f"{k}:{f(v)}" for k, v in r[f"lag{g}"]["bands"].items()))
    p1 = all(D[h]["lag1"]["bands"]["51-200"]["ratio"] > 1.2 and D[h]["lag1"]["bands"]["51-200"]["p_hi"] < 0.05 for h in ("VMS even folios", "VMS odd folios"))
    p2 = all(D[h]["gradient"] > 0 for h in ("VMS even folios", "VMS odd folios")); p3 = D["Gemini generator (avoid off, 1.0)"]["gradient"] <= 0
    pr = dict(P1_mid_band_both_halves=p1, P2_gradient_both_halves=p2, P3_gemini_avoid_off_gradient_le0=p3); print("\npredictions", pr)
    json.dump(dict(rows=res, predictions=pr), open(R / "data/out_self_follow_v2.json", "w"), indent=1, default=float)

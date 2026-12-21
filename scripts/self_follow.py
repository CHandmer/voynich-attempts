"""Pre-registered (NOTES 2026-11-23): which words follow themselves (by frequency band, concentration, line position). -> data/out_self_follow.json"""
import sys, json, random, pathlib, collections
import numpy as np
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
BANDS = [(1, 10), (11, 50), (51, 200), (201, 10 ** 9)]
def reps(lines):
    c = collections.Counter(); st = en = 0
    for l in lines:
        for i in range(len(l) - 1):
            if l[i] == l[i + 1]: c[l[i]] += 1; st += i == 0; en += i + 1 == len(l) - 1
    return c, st, en
def analyse(name, lines):
    lines = [l for l in lines if l]; rank = {w: i + 1 for i, (w, _) in enumerate(collections.Counter(w for l in lines for w in l).most_common())}
    obs, st, en = reps(lines); exp = collections.Counter(); est = een = 0
    for s in range(20):
        rng = random.Random(s); c, a, b = reps([rng.sample(l, len(l)) for l in lines]); exp.update(c); est += a; een += b
    for k in exp: exp[k] /= 20
    est /= 20; een /= 20; O, E = sum(obs.values()), sum(exp.values())
    band = {}
    for lo, hi in BANDS:
        o = sum(v for w, v in obs.items() if lo <= rank[w] <= hi); e = sum(v for w, v in exp.items() if lo <= rank[w] <= hi); band[f"{lo}-{hi if hi < 10**9 else 'max'}"] = dict(obs=o, exp=e, ratio=o / e if e else None)
    top = sorted(obs, key=lambda w: obs[w] - exp.get(w, 0), reverse=True)[:10]; conc = sum(obs[w] for w in top) / O if O else 0; conc_e = sum(exp.get(w, 0) for w in top) / E if E else 0
    out = dict(name=name, obs=O, exp=E, ratio=O / E if E else None, bands=band, top10=[(w, obs[w], round(exp.get(w, 0), 2), rank[w]) for w in top], conc=conc, conc_exp=conc_e,
               start_share=st / O if O else None, start_share_exp=est / E if E else None, end_share=en / O if O else None, end_share_exp=een / E if E else None)
    rs = [b["ratio"] for b in band.values() if b["ratio"] is not None and b["exp"] >= 3]
    chance = all(0.7 <= r <= 1.4 for r in rs) and (conc_e == 0 or conc / conc_e <= 1.5)
    redup = (any(r >= 1.5 for r in rs) and any(r < 0.7 for r in rs)) or (conc_e > 0 and conc / conc_e >= 2)
    out["reading"] = "chance-like" if chance else "reduplication-like" if redup else "mixed"; return out
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    L = lambda fs: [l.words for f in fs for l in f.loci if l.locus_type == "P" and l.words]
    C = load_comparison_corpora(min_tokens=20000)
    T = [("VMS ZL", L(ZL)), ("VMS Currier A", L([f for f in ZL if f.meta.get("L") == "A"])), ("VMS Currier B", L([f for f in ZL if f.meta.get("L") == "B"])), ("VMS own OCR", [l for k in sorted(GW.OWN) for l in GW.OWN[k]]),
         ("Indonesian Bible", [l for p in GW.wrap([C["bible:Indonesian"][1][:35000]], 0).values() for l in p])]
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T.append(("Timm & Schinner shipped", timm)); P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42); T.append(("Gemini generator", [l for _, _, ls in sp for l in ls]))
    res = [analyse(n, l) for n, l in T]
    for r in res:
        print(f"\n{r['name']}: obs {r['obs']} exp {r['exp']:.1f} ratio {r['ratio']:.2f} | bands " + " ".join(f"{k}:{v['obs']}/{v['exp']:.1f}={v['ratio']:.2f}" if v['ratio'] else f"{k}:{v['obs']}/0" for k, v in r["bands"].items())
              + f" | top10 conc {r['conc']:.2f} vs exp {r['conc_exp']:.2f} | line-start share {r['start_share']:.2f} (exp {r['start_share_exp']:.2f}) end share {r['end_share']:.2f} (exp {r['end_share_exp']:.2f}) -> {r['reading']}")
        print("   top10:", r["top10"])
    json.dump(res, open(R / "data/out_self_follow.json", "w"), indent=1, default=float)

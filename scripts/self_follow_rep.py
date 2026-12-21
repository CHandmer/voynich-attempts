"""Pre-registered (NOTES 2026-11-23): replicate the self-repeat band and line-edge pattern on Takahashi (IT2a) and Glen Claston (GC2a). -> data/out_self_follow_rep.json"""
import sys, json, pathlib
from scipy.stats import poisson, binom
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from self_follow import analyse
from ivtff_parser import RAW_DIR, parse_ivtff
out = {}
for tag, fn in (("ZL (reference)", "ZL3b-n.txt"), ("Takahashi IT2a", "IT2a-n.txt"), ("Glen Claston GC2a", "GC2a-n.txt")):
    F = [f for f in parse_ivtff(RAW_DIR / fn) if f.paragraph_words()]; L = [l.words for f in F for l in f.loci if l.locus_type == "P" and l.words]
    r = analyse(tag, L); b = r["bands"]; mid = b["51-200"]; top = b["1-10"]
    p1 = float(poisson.sf(mid["obs"] - 1, mid["exp"])); p3 = float(binom.cdf(round(r["start_share"] * r["obs"]), r["obs"], r["start_share_exp"]))
    pe = float(binom.cdf(round(r["end_share"] * r["obs"]), r["obs"], r["end_share_exp"]))
    pr = {"P1_mid>1.2": mid["ratio"] > 1.2 and p1 < 0.05, "P2_top10<1": top["ratio"] < 1.0, "P3_edges": r["start_share"] < 0.6 * r["start_share_exp"] and r["end_share"] < 0.8 * r["end_share_exp"] and p3 < 0.05}
    r.update(p_mid=p1, p_start=p3, p_end=pe, predictions=pr); out[tag] = r
    print(f"{tag:20s} tokens {sum(map(len, L))} repeats {r['obs']} (exp {r['exp']:.0f}) | 1-10 {top['ratio']:.2f} | 51-200 {mid['obs']}/{mid['exp']:.1f} = {mid['ratio']:.2f} p {p1:.4f} | start {r['start_share']:.3f} vs {r['start_share_exp']:.3f} p {p3:.2g} | end {r['end_share']:.3f} vs {r['end_share_exp']:.3f} p {pe:.2g} | {pr}")
rep = all(all(out[t]["predictions"].values()) for t in ("Takahashi IT2a", "Glen Claston GC2a")); out["replicated"] = rep; print("replicated:", rep)
json.dump(out, open(R / "data/out_self_follow_rep.json", "w"), indent=1, default=float)

"""Pre-registered (NOTES 2026-11-23): topic test on a Dioscorides letter stream re-cut by a local symbol rule. -> data/out_recut_topic.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import topic_pooled as TP
SYM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
def recut(stream, S, m=0, M=99):
    out, cur = [], ""
    for c in stream:
        cur += c
        if (c in S and len(cur) >= m) or len(cur) >= M: out.append(cur); cur = ""
    if cur: out.append(cur)
    return out
def job(a):
    name, E, shape, off = a; return name, off, TP.analyse(TP.mimic_entries(E, shape, off), seed=off)
if __name__ == "__main__":
    from genre_wordorder import OWN
    V = TP.vms_folios(); shape = [(b, len(ws)) for b, ws in V]
    vlen = [len(w) for v in OWN.values() for l in v for w in l]; vmean = float(np.mean(vlen)); vd = collections.Counter(min(x, 12) for x in vlen)
    E = TP.entries(TP.ENTRY["Greek Dioscorides"]); chars = collections.Counter(c for e in E for w in e for c in w)
    sub = {c: SYM[i] for i, (c, _) in enumerate(chars.most_common())}; streams = ["".join(sub[c] for w in e for c in w) for e in E]
    order = [sub[c] for c, _ in chars.most_common()]
    best = min(range(1, len(order)), key=lambda k: abs(np.mean([len(p) for s in streams[:200] for p in recut(s, set(order[:k]))]) - vmean)); S1 = set(order[:best])
    def kl(k, m):
        L = collections.Counter(min(len(p), 12) for s in streams[:200] for p in recut(s, set(order[:k]), m, 9)); n = sum(L.values()); nv = sum(vd.values())
        return sum(vd[x] / nv * np.log((vd[x] / nv) / ((L[x] + 0.5) / n)) for x in vd)
    k2, m2 = min(((k, m) for k in range(1, 15) for m in range(1, 7)), key=lambda t: kl(*t))
    P1 = [recut(s, S1) for s in streams]; P2 = [recut(s, set(order[:k2]), m2, 9) for s in streams]
    info = dict(vms_mean_len=vmean, k_primary=best, mean_len_primary=float(np.mean([len(p) for e in P1 for p in e])), k2=k2, m2=m2, mean_len_secondary=float(np.mean([len(p) for e in P2 for p in e])),
                types_primary=len({p for e in P1 for p in e}), types_secondary=len({p for e in P2 for p in e}))
    print(info, flush=True)
    texts = {"[planted] re-cut, local rule (primary)": P1, "[planted] re-cut, length-aware rule": P2, "[plain] Dioscorides words": E}
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, [(nm, e, shape, off) for nm, e in texts.items() for off in range(10)]))
    out = dict(info=info, controls={})
    for nm in texts:
        rs = [r for n_, o, r in res if n_ == nm and r["lift"] is not None]; L = [r["lift"] for r in rs]; pw = float(np.mean([r["p"] < 0.05 for r in rs]))
        out["controls"][nm] = dict(lifts=L, power=pw, mean=float(np.mean(L)), p5=float(np.percentile(L, 5))); print(f"{nm:45s} lift {np.mean(L):+.4f} (5th {np.percentile(L,5):+.4f}) power {pw:.1f}", flush=True)
    pl = out["controls"]["[planted] re-cut, local rule (primary)"]; vl = 0.0047
    out["verdict"] = ("topic test cannot see a re-cut stream" if pl["power"] < 0.9 else "disfavoured at power" if vl < pl["p5"] else "inconclusive")
    print("VERDICT:", out["verdict"]); json.dump(out, open(R / "data/out_recut_topic.json", "w"), indent=1)

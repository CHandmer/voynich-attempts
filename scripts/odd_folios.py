"""Pre-registered 2026-12-16 (NOTES): 9a hand-2 herbal-B vs bio-B; 9b Rosettes vocabulary sharing. ZL external, descriptive."""
import sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
L = [l for l in parse(R / "data/raw/ZL3b-n.txt") if l.words]
ok = lambda w: "?" not in w and "*" not in w
pw = defaultdict(list); grp = {}
for l in L:
    if l.ltype.startswith("P") and l.props.get("H") == "2" and l.props.get("L") == "B" and l.props.get("I") in ("H", "B"):
        pw[l.page] += [w for w in l.words if ok(w)]; grp[l.page] = l.props["I"]
def jsd(c1, c2, keys):
    a = np.array([c1[k] for k in keys], float) + 0.5; b = np.array([c2[k] for k in keys], float) + 0.5; a /= a.sum(); b /= b.sum(); m = (a + b) / 2
    return float(0.5 * (a * np.log2(a / m)).sum() + 0.5 * (b * np.log2(b / m)).sum())
fns = {"word": lambda w: w, "ending": lambda w: w[-2:], "stem": lambda w: w[:-2] or "#"}
H = [p for p in pw if grp[p] == "H"]; B = [p for p in pw if grp[p] == "B"]; rng = random.Random(0); res = {"pages": dict(herbal=len(H), bio=len(B)), "words": dict(herbal=sum(len(pw[p]) for p in H), bio=sum(len(pw[p]) for p in B))}
for name, f in fns.items():
    pc = {p: Counter(map(f, pw[p])) for p in pw}; tot = sum(pc.values(), Counter()); keys = [k for k, _ in tot.most_common(200)]
    agg = lambda ps: sum((pc[p] for p in ps), Counter())
    obs = jsd(agg(H), agg(B), keys); allp = H + B; null = []
    for _ in range(2000):
        rng.shuffle(allp); null.append(jsd(agg(allp[:len(H)]), agg(allp[len(H):]), keys))
    res[f"9a_{name}"] = dict(jsd=obs, null_mean=float(np.mean(null)), null_max=float(np.max(null)), ratio=obs / float(np.mean(null)), p=(sum(x >= obs for x in null) + 1) / 2001)
ch, cb = sum((Counter(pw[p]) for p in H), Counter()), sum((Counter(pw[p]) for p in B), Counter()); nh, nb = sum(ch.values()), sum(cb.values())
lo = {w: math.log2(((ch[w] + 0.5) / nh) / ((cb[w] + 0.5) / nb)) for w in set(ch) | set(cb) if ch[w] + cb[w] >= 15}
def boot(w):
    v = []
    for _ in range(200):
        hs = [rng.choice(H) for _ in H]; bs = [rng.choice(B) for _ in B]
        a = sum(pw[p].count(w) for p in hs) + 0.5; na = sum(len(pw[p]) for p in hs); b = sum(pw[p].count(w) for p in bs) + 0.5; nb_ = sum(len(pw[p]) for p in bs)
        v.append(math.log2((a / na) / (b / nb_)))
    return [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
srt = sorted(lo.items(), key=lambda kv: kv[1])
res["9a_herbal_heavy"] = [dict(word=w, log2_ratio=round(r, 2), herbal=ch[w], bio=cb[w], ci=boot(w)) for w, r in srt[::-1][:12]]
res["9a_bio_heavy"] = [dict(word=w, log2_ratio=round(r, 2), herbal=ch[w], bio=cb[w], ci=boot(w)) for w, r in srt[:12]]
ros = [w for l in L if l.page == "fRos" for w in l.words if ok(w)]; sec = defaultdict(list)
for l in L:
    if l.page != "fRos": sec[l.props.get("I", "?")] += [w for w in l.words if ok(w)]
names = dict(H="herbal", B="biological", P="pharma", S="stars", Z="zodiac", A="astro", C="cosmo", T="text-only")
out = {}
for k, ws in sec.items():
    if len(ws) < 3000: continue
    v = []
    for _ in range(200):
        st = set(rng.sample(ws, 3000)); v.append(sum(w in st for w in ros) / len(ros))
    out[names.get(k, k)] = dict(mean=round(float(np.mean(v)), 3), lo=round(float(np.min(v)), 3), hi=round(float(np.max(v)), 3), tokens=len(ws))
res["9b_rosettes"] = dict(ros_tokens=len(ros), shared=dict(sorted(out.items(), key=lambda kv: -kv[1]["mean"])),
                         small_sections_skipped={names.get(k, k): len(ws) for k, ws in sec.items() if len(ws) < 3000})
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/odd_folios.json", "w"), indent=1)

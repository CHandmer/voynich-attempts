"""Registered 2026-12-05 (NOTES): are i-runs tally strokes? -> reports/irun_tally.json"""
import sys, re, json, random, math, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
toks = []; lines = []
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    row = []
    for w in l.words:
        if "?" in w or "*" in w: continue
        runs = re.findall(r"i+", w)
        if len(runs) != 1: row.append(None); continue
        L = min(len(runs[0]), 4); fr = re.sub(r"i+", "_", w)
        t = dict(L=L, frame=fr, page=l.page, sec=l.props.get("I")); toks.append(t); row.append(t)
    lines.append((l.page, row))
def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values() if v)
fc = Counter(t["frame"] for t in toks); T = [t for t in toks if fc[t["frame"]] >= 20]
HL = H(Counter(t["L"] for t in T)); byf = defaultdict(Counter)
for t in T: byf[t["frame"]][t["L"]] += 1
HLF = sum(sum(c.values()) / len(T) * H(c) for c in byf.values()); U = (HL - HLF) / HL
def cmi(tt):  # I(L; page | frame)
    tot = 0.0
    for f, grp in tt.items():
        n = len(grp); hl = H(Counter(L for L, _ in grp)); bp = defaultdict(Counter)
        for L, p in grp: bp[p][L] += 1
        tot += n * (hl - sum(sum(c.values()) / n * H(c) for c in bp.values()))
    return tot / sum(len(g) for g in tt.values())
grp = defaultdict(list)
for t in T: grp[t["frame"]].append((t["L"], t["page"]))
obs2 = cmi(grp); rng = random.Random(0); nul2 = []
for _ in range(500):
    g2 = {}
    for f, g in grp.items():
        Ls = [L for L, _ in g]; rng.shuffle(Ls); g2[f] = [(L, p) for L, (_, p) in zip(Ls, g)]
    nul2.append(cmi(g2))
p2 = (1 + sum(x >= obs2 for x in nul2)) / 501
def steps(lines):
    s = n = 0
    for _, row in lines:
        seq = [t["L"] for t in row if t]
        for a, b in zip(seq, seq[1:]): n += 1; s += (b == a + 1)
    return s / max(n, 1), n
obs3, n3 = steps(lines); bypage = defaultdict(list)
for pg, row in lines: bypage[pg].append(row)
nul3 = []
for _ in range(1000):
    L2 = []
    for pg, rows in bypage.items():
        Ls = [t["L"] for r in rows for t in r if t]; rng.shuffle(Ls); it = iter(Ls)
        for r in rows: L2.append((pg, [dict(L=next(it)) if t else None for t in r]))
    nul3.append(steps(L2)[0])
p3 = (1 + sum(x >= obs3 for x in nul3)) / 1001
dist = Counter(t["L"] for t in toks); bysec = {s: dict(Counter(t["L"] for t in toks if t["sec"] == s)) for s in sorted({t["sec"] for t in toks if t["sec"]})}
multi = sum(1 for c in byf.values() if len(c) >= 3) / len(byf)
verdict = "tally-like" if U < 0.5 and p2 < 0.01 and p3 < 0.01 else "spelling-like" if U >= 0.5 and p3 >= 0.05 else "mixed/undetermined"
out = dict(n_tokens=len(toks), n_frame_tokens=len(T), n_frames=len(byf), U=U, H_L=HL, P2=dict(obs=obs2, null_mean=float(np.mean(nul2)), p=p2),
           P3=dict(obs=obs3, n_steps=n3, null_mean=float(np.mean(nul3)), p=p3), L_dist=dict(dist), by_section=bysec, share_frames_3plus_L=multi,
           top_frames={f: dict(c) for f, c in sorted(byf.items(), key=lambda kv: -sum(kv[1].values()))[:12]}, verdict=verdict)
json.dump(out, open(R / "reports/irun_tally.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("by_section",)}, indent=1))

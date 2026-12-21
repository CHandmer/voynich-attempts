"""Pseudo-text controls for langbank (pre-registered NOTES 2026-12-20). Writes data/langbank/synthetic/pseudo/{untuned,tuned}/{id}.txt
Untuned: 5 mechanisms x 4 bases (Latin eBible, English KJV, Hungarian eBible, Italian Dante). Tuned: self-citation and grille on ZL; Naibbe copied."""
import sys, random, pathlib, shutil
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path[:0] = [str(R / "scripts"), str(R), str(R / "scripts/langbank")]
import multilang_stats as M
from tok import words
import importlib.util as u
s = u.spec_from_file_location("F", R / "scripts/langbank/features.py"); F = u.module_from_spec(s); s.loader.exec_module(F)
N = 34863; LINE = 9
VOW = set("aeiouy")
def m1_shuffle(ws, rng): w = ws[:]; rng.shuffle(w); return w[:N]
def m2_bigram(ws, rng):
    nxt = defaultdict(list)
    for a, b in zip(ws, ws[1:]): nxt[a].append(b)
    out = [rng.choice(ws)]
    while len(out) < N: out.append(rng.choice(nxt[out[-1]]) if nxt[out[-1]] else rng.choice(ws))
    return out
def m3_char(ws, rng):
    t = " ".join(ws[:200000]); k = 3; nxt = defaultdict(list)
    for i in range(len(t) - k): nxt[t[i:i + k]].append(t[i + k])
    i = rng.randrange(len(t) - k); st = t[i:i + k]; buf = []; out = []
    while len(out) < N:
        c = rng.choice(nxt[st]) if nxt[st] else " "
        if c == " ":
            if buf: out.append("".join(buf)); buf = []
        else: buf.append(c)
        st = (st + c)[-k:]
        if not nxt[st]: i = rng.randrange(len(t) - k); st = t[i:i + k]
    return out
def letters(ws):
    c = Counter("".join(ws)); L = [x for x, _ in c.most_common()]; return [x for x in L if x in VOW], [x for x in L if x not in VOW], c
def m4_selfcite(ws, rng, seed=200):
    vow, con, c = letters(ws); vw = [c[x] for x in vow]; cw = [c[x] for x in con]
    out = ws[:seed]
    while len(out) < N:
        lo = max(0, (len(out) // LINE - 3) * LINE); src = rng.choice(out[lo:]) if len(out) > lo else rng.choice(out)
        w = list(src)
        if rng.random() < 0.5:
            op = rng.random(); i = rng.randrange(len(w))
            if op < 0.6: w[i] = rng.choices(vow, vw)[0] if w[i] in VOW and vow else rng.choices(con, cw)[0]
            elif op < 0.8: w.insert(rng.choice([0, len(w)]), rng.choices(vow + con, vw + cw)[0])
            elif len(w) > 2: del w[rng.choice([0, len(w) - 1])]
        out.append("".join(w))
    return out[:N]
def m5_grille(ws, rng, rows=36):
    pre, mid, suf = Counter(), Counter(), Counter()
    for w in ws:
        a, b = (2, 2) if len(w) >= 5 else (1, 1) if len(w) >= 3 else (len(w), 0)
        pre[w[:a]] += 1; suf[w[len(w) - b:] if b else ""] += 1; mid[w[a:len(w) - b] if b else ""] += 1
    cols = [[x for x, _ in C.most_common(rows)] for C in (pre, mid, suf)]
    for col in cols:
        while len(col) < rows: col.append("")
        rng.shuffle(col)
    table = [[cols[j][i] if rng.random() > 0.15 else "" for j in range(3)] for i in range(rows)]
    out = []
    while len(out) < N:
        d1, d2 = rng.randrange(rows), rng.randrange(rows); r0 = rng.randrange(rows)
        for k in range(rows):
            r = (r0 + k) % rows; w = table[r][0] + table[(r + d1) % rows][1] + table[(r + d2) % rows][2]
            if w: out.append(w)
    return out[:N]
def bases():
    g = lambda p: words(M.strip_gutenberg(open(p, encoding="utf-8", errors="ignore").read()))
    return {"lat": words(open(LB / "text/ebible/lat.txt", encoding="utf-8").read()), "eng": g(R / "data/corpora/pg10.txt"),
            "hun": words(open(LB / "text/ebible/hun.txt", encoding="utf-8").read()), "ita": g(R / "data/corpora/pg1012.txt")}
if __name__ == "__main__":
    out = LB / "synthetic/pseudo"; (out / "untuned").mkdir(parents=True, exist_ok=True); (out / "tuned").mkdir(parents=True, exist_ok=True)
    MECH = {"M1shuffle": m1_shuffle, "M2bigram": m2_bigram, "M3char3": m3_char, "M4selfcite": m4_selfcite, "M5grille": m5_grille}
    for b, ws in bases().items():
        print(b, len(ws))
        for k, (name, fn) in enumerate(MECH.items()):
            rng = random.Random(1220 + k); t = fn(ws, rng)
            (out / f"untuned/{name}_{b}.txt").write_text("\n".join(" ".join(t[i:i + LINE]) for i in range(0, len(t), LINE)), encoding="utf-8")
    V = F.vms_zl()
    for name, fn in (("T1selfcite_vms", m4_selfcite), ("T2grille_vms", m5_grille)):
        t = fn(V, random.Random(1299)); (out / f"tuned/{name}.txt").write_text("\n".join(" ".join(t[i:i + LINE]) for i in range(0, len(t), LINE)))
    shutil.copy(LB / "raw/naibbe/nathist_output_ciphertext.txt", out / "tuned/T3naibbe_pliny.txt")
    (out / "tuned/T4llm_vms.txt").write_text("\n".join(open(p).read() for p in sorted((LB / "synthetic/meta/vms").glob("part*.txt"))))
    print("done")

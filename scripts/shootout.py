"""Pre-registered generator shootout (NOTES.md 'PRE-REGISTERED (2026-11-18 ...): generator shootout').
-> data/out_shootout.json"""
import sys, json, pathlib, random, re, zlib, math, time
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.ivtff import parse
from vms.battery import battery, NAMES
import word_order_test as WOT

# ---------------- data ----------------
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
def sp(f):
    if f in split0: return split0[f]
    r = zlib.crc32(f.encode()) % 7
    return "test" if r == 3 else "val" if r == 6 else "train"
PAGES, LANG = {}, {}
for l in parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    ws = [w for w in l.words if "?" not in w and "*" not in w]
    if not ws: continue
    PAGES.setdefault(l.page, []).append(ws); LANG[l.page] = l.props.get("L")
TRAIN = {k: v for k, v in PAGES.items() if sp(k) == "train"}
HELD = {k: v for k, v in PAGES.items() if sp(k) != "train"}
TL = [l for v in TRAIN.values() for l in v]
LINELEN = [len(l) for l in TL]
FIRST = Counter(l[0] for l in TL); LAST = Counter(l[-1] for l in TL if len(l) > 1)
MID = Counter(w for l in TL for w in l[1:-1]); UNI = Counter(w for l in TL for w in l)

def draw(rng, c, cache={}):
    key = id(c)
    if key not in cache: cache[key] = (list(c), np.cumsum(list(c.values())) / sum(c.values()))
    ks, cum = cache[key]; return ks[int(np.searchsorted(cum, rng.random()))]

def shape(rng):
    """Held-out structure: same pages and line counts; line lengths drawn from train."""
    return [(k, [rng.choice(LINELEN) for _ in v]) for k, v in HELD.items()]

# ---------------- generators ----------------
def G0(seed):
    rng = random.Random(seed); out = {}
    for k, lens in shape(rng):
        out[k] = [[draw(rng, FIRST)] + [draw(rng, MID) for _ in range(n - 2)] + ([draw(rng, LAST)] if n > 1 else []) for n in lens]
    return out

BIG = defaultdict(Counter)
for l in TL:
    for a, b in zip(["<s>"] + l, l): BIG[a][b] += 1
def G1(seed, lam=0.7):
    rng = random.Random(seed); out = {}
    for k, lens in shape(rng):
        page = []
        for n in lens:
            prev, line = "<s>", []
            for _ in range(n):
                w = draw(rng, BIG[prev]) if BIG[prev] and rng.random() < lam else draw(rng, UNI)
                line.append(w); prev = w
            page.append(line)
        out[k] = page
    return out

UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh", "iiin", "iin", "in", "iir", "ir", "eee", "ee"]
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UNITS:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out
SIMILAR = [["ch", "sh"], ["k", "t", "p", "f"], ["ckh", "cth", "cph", "cfh"], ["e", "ee", "eee"], ["o", "a"], ["d", "l", "r", "s"],
           ["in", "iin", "iiin", "ir", "iir"], ["y", "o"]]
SIMMAP = {u: g for g in SIMILAR for u in g}
from rapidfuzz.distance import Levenshtein
# edit-distance distribution of train words to the nearest word in the previous 3 lines (non-initial words)
_d = []
for v in TRAIN.values():
    for j in range(1, len(v)):
        pool = [w for l in v[max(0, j - 3):j] for w in l]
        for w in v[j][1:]:
            _d.append(min(Levenshtein.distance(w, x) for x in pool))
DDIST = Counter(min(x, 4) for x in _d)
def mutate(w, k, rng):
    u = units(w)
    for _ in range(k):
        op = rng.random()
        if op < 0.6 and u:
            i = rng.randrange(len(u)); g = SIMMAP.get(u[i])
            if g: u[i] = rng.choice([x for x in g if x != u[i]] or g)
            else: u[i] = rng.choice(["o", "e", "y", "d", "l", "ch"])
        elif op < 0.8:
            if u and u[0] in ("q", "o", "y") and len(u) > 2: u = u[1:]
            else: u = [rng.choice(["q", "o", "y", "d", "s"])] + (["o"] if rng.random() < 0.5 and (not u or u[0] != "o") else []) + u
        else:
            if u and u[-1] in ("y", "l", "r", "n", "s", "m") and len(u) > 2: u = u[:-1]
            else: u = u + [rng.choice(["y", "dy", "l", "r", "in", "iin"])]
    return "".join(u) or w
def G2(seed):
    rng = random.Random(seed); out = {}
    ds = list(DDIST); dw = np.array([DDIST[x] for x in ds], float); dw /= dw.sum()
    for k, lens in shape(rng):
        page = []
        for n in lens:
            line = [draw(rng, FIRST)]
            for _ in range(n - 1):
                d = int(rng.choices(ds, weights=dw)[0])
                recent = [w for l in page[-3:] for w in l]; earlier = [w for l in page for w in l]
                if d >= 4 or not earlier: w = draw(rng, MID)
                else:
                    src = rng.choice(recent if recent and rng.random() < 0.7 else earlier)
                    w = mutate(src, d, rng)
                line.append(w)
            page.append(line)
        out[k] = page
    return out

PREF = ["qo", "q", "o", "y", "ch", "sh", "d", "s"]; SUFF = ["aiin", "ain", "iin", "in", "dy", "y", "ol", "al", "or", "ar", "am", "l", "r", "s"]
def parse3(w):
    p = next((x for x in PREF if w.startswith(x) and len(w) > len(x)), "")
    rest = w[len(p):]; s = next((x for x in SUFF if rest.endswith(x) and len(rest) >= len(x)), "")
    return p, rest[:len(rest) - len(s)], s
TABLE = [parse3(w) for l in TL for w in l]
def G3(seed):
    rng = random.Random(seed); out = {}; ptr = rng.randrange(len(TABLE))
    for k, lens in shape(rng):
        page = []
        for n in lens:
            line = []
            for _ in range(n):
                while True:
                    a = TABLE[(ptr) % len(TABLE)][0]; b = TABLE[(ptr + rng.randint(0, 3)) % len(TABLE)][1]; c = TABLE[(ptr + rng.randint(0, 3)) % len(TABLE)][2]
                    ptr += rng.randint(1, 3); w = a + b + c
                    if w: break
                line.append(w)
            page.append(line)
        out[k] = page
    return out

def _groups():
    c = Counter()
    for l in TL:
        for w in l:
            for n in (2, 3):
                for i in range(len(w) - n + 1): c[w[i:i + n]] += 1
    return [g for g, _ in c.most_common(26)]
def G4(seed):
    rng = random.Random(seed)
    lat = WOT.lang_lines(["pg23306.txt", "pliny_norm.txt"], 10 ** 9)
    words = [w for _, ls in lat for l in ls for w in l]
    lc = Counter("".join(words)); letters = [x for x, _ in lc.most_common()]
    groups = _groups(); mp = {x: groups[i % len(groups)] for i, x in enumerate(letters)}
    enc = ["".join(mp[ch] for ch in w) for w in words]
    out = {}; pos = rng.randrange(len(enc) // 2)
    for k, lens in shape(rng):
        page = []
        for n in lens: page.append(enc[pos:pos + n]); pos += n
        out[k] = page
    return out

def G5(seed):
    rng = random.Random(seed)
    it = WOT.rank_substitute(WOT.lang_lines(["pg1012.txt"], 10 ** 9), seed=0)
    lines = [l for _, ls in it for l in ls if l]
    out = {}; pos = rng.randrange(len(lines) // 2)
    for k, v in HELD.items():
        out[k] = lines[pos:pos + len(v)]; pos += len(v)
    return out

GENS = {"G0 independent words": G0, "G1 word bigram": G1, "G2 self-citation": G2, "G3 table-and-grille": G3,
        "G4 verbose cipher (Latin)": G4, "G5 Italian in VMS word shapes": G5}

if __name__ == "__main__":
    t0 = time.time(); res = {}
    ref = battery(HELD); res["reference"] = ref
    A = battery({k: v for k, v in PAGES.items() if LANG[k] == "A"}); B = battery({k: v for k, v in PAGES.items() if LANG[k] == "B"})
    res["A"], res["B"] = A, B
    rng = random.Random(1); keys = list(HELD); boots = []
    for b in range(200):
        smp = {f"{k}#{i}": HELD[k] for i, k in enumerate(rng.choice(keys) for _ in keys)}
        boots.append(battery(smp, seed=b))
    se = {n: float(np.nanstd([x[n] for x in boots])) for n in NAMES}; res["ref_se"] = se
    print("reference done", round(time.time() - t0), "s", flush=True)
    for g, fn in GENS.items():
        runs = [battery(fn(s), seed=s) for s in range(3)]
        mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
        tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(A[n] - B[n]) / 2) for n in NAMES}
        passed = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
        res[g] = dict(mean=mean, sd=sd, tol=tol, passed=passed, score=sum(passed.values()))
        json.dump(res, open(R / "data/out_shootout.json", "w"), indent=1)
        print(f"{g:32s} score {sum(passed.values())}/12  fails: {[n for n in NAMES if not passed[n]]}", flush=True)
    print("\n" + " " * 22 + " ".join(f"{n.split('_')[0]:>7s}" for n in NAMES))
    print(f"{'reference':22s}" + " ".join(f"{ref[n]:7.3f}" for n in NAMES))
    print(f"{'tolerance(G0)':22s}" + " ".join(f"{res['G0 independent words']['tol'][n]:7.3f}" for n in NAMES))
    for g in GENS: print(f"{g[:22]:22s}" + " ".join(f"{res[g]['mean'][n]:7.3f}{'' if res[g]['passed'][n] else '*'}" for n in NAMES))

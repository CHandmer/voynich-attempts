"""Pre-registered word-order damage test (NOTES.md: 'PRE-REGISTERED ... word-order damage test').
Usage: word_order_test.py [--only NAME,...]  -> data/out_word_order.json (incremental)"""
import sys, json, pathlib, random, re, math, zlib, argparse, time
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import longrange as LR
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text

BLOCK = 1500
def split_tag(k):
    r = (k // BLOCK) % 7
    return "test" if r == 3 else "val" if r == 6 else "train"

# ---------- line-structured corpora: list of (split, [lines of words]) ----------
def vms_lines(lang=None):
    split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
    def sp(f):
        if f in split0: return split0[f]
        r = zlib.crc32(f.encode()) % 7
        return "test" if r == 3 else "val" if r == 6 else "train"
    pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        if lang and l.props.get("L") != lang: continue
        pages.setdefault(l.page, []).append(list(l.words))
    return [(sp(f), ls) for f, ls in pages.items()]

def lang_lines(files, total_chars):
    lines = []
    for f in files:
        t = strip_gutenberg(open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read())
        for x in t.split("\n"):
            ws = [re.sub(r"[^a-z]", "", w.replace("ß", "ss")) for w in normalize_text(x)]
            ws = [w for w in ws if w]
            if ws: lines.append(ws)
    out, n, blk, cur = [], 0, [], 0
    for ws in lines:
        if n >= total_chars: break
        blk.append(ws); n += sum(map(len, ws)) + len(ws); cur += sum(map(len, ws)) + len(ws)
        if cur >= BLOCK: out.append((split_tag(len(out) * BLOCK), blk)); blk, cur = [], 0
    if blk: out.append((split_tag(len(out) * BLOCK), blk))
    return out

def total_chars(corpus): return sum(sum(map(len, l)) + len(l) for _, ls in corpus for l in ls)

def vms_word_model():
    W = [w for _, ls in vms_lines() for l in ls for w in l]
    return Counter(W), LR.KN("".join("^" + w + "$" for w in W), 5)

def rank_substitute(corpus, seed=0):
    vfreq, kn = vms_word_model(); vtypes = [w for w, _ in vfreq.most_common()]
    lfreq = Counter(w for _, ls in corpus for l in ls for w in l); ltypes = [w for w, _ in lfreq.most_common()]
    rng = random.Random(seed); used = set(vtypes); mp = {}
    for k, w in enumerate(ltypes):
        if k < len(vtypes): mp[w] = vtypes[k]; continue
        while True:   # novel VMS-shaped word from the within-word 5-gram
            s = "^"
            for _ in range(15):
                ps = np.array([kn.prob(s[-4:], v) for v in kn.V]); ps /= ps.sum(); c = kn.V[rng.choices(range(len(kn.V)), weights=ps)[0]]
                if c == "$": break
                if c != "^": s += c
            nw = s[1:]
            if nw and nw not in used: used.add(nw); mp[w] = nw; break
    return [(sp, [[mp[w] for w in l] for l in ls]) for sp, ls in corpus]

def null_vms(seed=0):
    src = vms_lines(); rng = random.Random(seed)
    L = [l for _, ls in src for l in ls if len(l) >= 1]
    first = Counter(l[0] for l in L); last = Counter(l[-1] for l in L if len(l) > 1); mid = Counter(w for l in L for w in l[1:-1])
    draw = lambda c: rng.choices(list(c), weights=list(c.values()))[0]
    out = []
    for sp, ls in src:
        nl = []
        for l in ls:
            n = len(l)
            nl.append([draw(first)] + [draw(mid) for _ in range(max(0, n - 2))] + ([draw(last)] if n > 1 else []))
        out.append((sp, nl))
    return out

def shuffle(corpus, mode, seed):
    rng = random.Random(seed); out = []
    for sp, ls in corpus:
        nl = []
        for l in ls:
            if len(l) <= 3: nl.append(list(l)); continue
            mid = list(l[1:-1])
            if mode == "A": rng.shuffle(mid)
            else:
                groups = {}
                for i, w in enumerate(mid): groups.setdefault((w[0], w[-1]), []).append(i)
                new = mid[:]
                for idx in groups.values():
                    vals = [mid[i] for i in idx]; rng.shuffle(vals)
                    for i, v in zip(idx, vals): new[i] = v
                mid = new
            nl.append([l[0]] + mid + [l[-1]])
        out.append((sp, nl))
    return out

def shuffle_slot(corpus, seed):
    """Shuffle C: within each folio/block, permute middle words ACROSS lines at the same absolute slot index.
    Keeps line edges and any positional drift along the line; destroys adjacency between neighbouring words."""
    rng = random.Random(seed); out = []
    for sp, ls in corpus:
        nl = [list(l) for l in ls]; slots = {}
        for li, l in enumerate(nl):
            for k in range(1, len(l) - 1): slots.setdefault(k, []).append(li)
        for k, lis in slots.items():
            vals = [nl[li][k] for li in lis]; rng.shuffle(vals)
            for li, v in zip(lis, vals): nl[li][k] = v
        out.append((sp, nl))
    return out

def texts(corpus):
    d = {"train": [], "val": [], "test": []}
    for sp, ls in corpus: d[sp].append("".join(" ".join(l) + "\n" for l in ls))
    return {k: "".join(v) for k, v in d.items()}

def score(corpus, seed, kn_n=None):
    t = texts(corpus); te = t["test"]
    r = LR.transformer_bpc(t["train"], t["val"], te, seed=seed, per_char=True)
    v = r["per_char"]; mask = np.array([c != "\n" for c in te]) & ~np.isnan(v)
    words = len(te.split())
    out = dict(tf_bits_per_word=float(v[mask].sum() / words * (len(te) / mask.sum())) if False else float(np.nansum(v[mask]) / words), words=words)
    if kn_n:
        kn = LR.KN(t["train"], kn_n); full = t["train"][-(kn_n - 1):] + te
        nl = np.array([-math.log2(kn.prob(full[i - kn_n + 1:i], full[i])) for i in range(kn_n - 1, len(full))])
        out["kn_bits_per_word"] = float(nl[mask[:len(nl)]].sum() / words) if len(nl) == len(te) else None
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--slot", action="store_true"); a = ap.parse_args()
    vall = vms_lines(); N = total_chars(vall)
    latin = lang_lines(["pg23306.txt", "pliny_norm.txt"], N); italian = lang_lines(["pg1012.txt"], N)
    corpora = {"VMS": vall, "VMS Currier B": vms_lines("B"), "Latin": latin, "Italian": italian,
               "LatinVMS (positive control)": rank_substitute(latin), "ItalianVMS (positive control)": rank_substitute(italian),
               "NullVMS (negative control)": null_vms()}
    out_p = R / "data/out_word_order.json"; res = json.load(open(out_p)) if out_p.exists() else {}
    only = set(x for x in a.only.split(",") if x)
    for name, c in corpora.items():
        if only and name not in only: continue
        if a.slot:   # add shuffle C to an existing row
            r = res[name]; o = np.array([x["tf_bits_per_word"] for x in r["orig"]]); t0 = time.time()
            r["shufC"] = [score(shuffle_slot(c, 200 + s), s) for s in range(3)]
            sh = np.array([x["tf_bits_per_word"] for x in r["shufC"]])
            r["DC"] = float(sh.mean() - o.mean()); r["sigmaC"] = float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2))
            json.dump(res, open(out_p, "w"), indent=1)
            print(f"{name:32s} D_A {r['DA']:+.3f}  D_C (slot-preserving, between lines) {r['DC']:+.3f} (σ {r['sigmaC']:.3f})  [{time.time()-t0:.0f}s]", flush=True)
            continue
        t0 = time.time(); r = dict(chars=total_chars(c))
        r["orig"] = [score(c, s, kn_n=5 if s == 0 else None) for s in range(3)]
        for mode in ("A", "B"):
            r["shuf" + mode] = [score(shuffle(c, mode, 100 + s), s, kn_n=5 if s == 0 else None) for s in range(3)]
        o = np.array([x["tf_bits_per_word"] for x in r["orig"]])
        for mode in ("A", "B"):
            sh = np.array([x["tf_bits_per_word"] for x in r["shuf" + mode]])
            r["D" + mode] = float(sh.mean() - o.mean()); r["sigma" + mode] = float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2))
            r["D" + mode + "_kn"] = r["shuf" + mode][0].get("kn_bits_per_word", 0) - r["orig"][0].get("kn_bits_per_word", 0)
        res[name] = r; json.dump(res, open(out_p, "w"), indent=1)
        print(f"{name:32s} bits/word orig {o.mean():.3f}±{o.std(ddof=1):.3f}  D_A {r['DA']:+.3f} (σ {r['sigmaA']:.3f}, kn {r['DA_kn']:+.3f})  "
              f"D_B {r['DB']:+.3f} (σ {r['sigmaB']:.3f}, kn {r['DB_kn']:+.3f})  [{time.time()-t0:.0f}s]", flush=True)

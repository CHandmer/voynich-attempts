"""Descriptive (Casey 2026-12-09): is the VMS's high adjacent word repetition confined to a few words, or general?
Paragraph text only, list pages excluded. For each word type: observed adjacent repeats (w w, same line) vs expected
under three shuffles (global, within page, within line). -> reports/repeat_by_word.json"""
import re, json, collections, pathlib, random, math, sys
import numpy as np
from scipy.stats import chi2, spearmanr
R = pathlib.Path(__file__).resolve().parents[2]
LISTS = {"f57v", "f66r", "f49v", "f76r", "f69r", "f75v"}

def load(path, definite=False, gap_split=False, keep_gaps=False):
    """gap_split (added 2026-12-13): treat the drawing-gap marker <-> as a word break. Default False reproduces all runs before
    2026-12-13, which merged the words on either side of a gap (627 lines). keep_gaps: also keep a "|" token at each gap."""
    pages = collections.defaultdict(list)
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"<(f\w+)\.(\d+),([@+*=&~]?)(\w)\w*>\s*(.*)", line)
        if not m or m.group(1) in LISTS or m.group(4) != "P": continue
        b = m.group(5)
        if gap_split or keep_gaps: b = b.replace("<->", " | " if keep_gaps else ".")
        b = re.sub(r"<[^>]*>", "", b); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$]", "", b)
        if definite: b = b.replace(",", "")
        ws = [w for w in re.split(r"[.,\s]+", b) if w and "?" not in w]
        if ws: pages[m.group(1)].append(ws)
    return pages

def reps(lines):
    c = collections.Counter()
    for ws in lines:
        for a, b in zip(ws, ws[1:]):
            if a == b: c[a] += 1
    return c

def ed1(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))

def near(lines):
    c = collections.Counter()
    for ws in lines:
        for a, b in zip(ws, ws[1:]):
            if ed1(a, b): c[a] += 1
    return c

def shuffled(pages, mode, rng):
    if mode == "line":
        return [rng.sample(ws, len(ws)) for p in pages.values() for ws in p]
    if mode == "page":
        out = []
        for p in pages.values():
            toks = [w for ws in p for w in ws]; rng.shuffle(toks); i = 0
            for ws in p: out.append(toks[i:i + len(ws)]); i += len(ws)
        return out
    toks = [w for p in pages.values() for ws in p for w in ws]; rng.shuffle(toks); out = []; i = 0
    for p in pages.values():
        for ws in p: out.append(toks[i:i + len(ws)]); i += len(ws)
    return out

def classify(w):
    end = next((e for e in ("aiin", "ain", "dy", "ey", "y", "ol", "al", "ar", "or", "am") if w.endswith(e)), "other")
    start = next((s for s in ("qo", "ch", "sh", "o", "d", "y") if w.startswith(s)), "other")
    return start, end

def analyse(pages, NS=200, seed=1):
    lines = [ws for p in pages.values() for ws in p]
    freq = collections.Counter(w for ws in lines for w in ws); N = sum(freq.values())
    pairs = sum(len(ws) - 1 for ws in lines)
    O = reps(lines); On = near(lines)
    rng = random.Random(seed); E = {}; En = {}
    for mode in ("global", "page", "line"):
        acc = collections.Counter(); accn = collections.Counter()
        for _ in range(NS):
            s = shuffled(pages, mode, rng); acc.update(reps(s))
            if mode == "page": accn.update(near(s))
        E[mode] = {w: acc[w] / NS for w in acc}
        if mode == "page": En = {w: accn[w] / NS for w in accn}
    tot = {m: sum(E[m].values()) for m in E}
    out = dict(tokens=N, types=len(freq), adjacent_pairs=pairs, observed_repeats=sum(O.values()), repeat_rate=round(sum(O.values()) / pairs, 5),
               expected={m: round(t, 1) for m, t in tot.items()}, ratio={m: round(sum(O.values()) / t, 2) for m, t in tot.items()},
               types_repeating=len(O), near_observed=sum(On.values()), near_expected_page=round(sum(En.values()), 1),
               near_ratio_page=round(sum(On.values()) / sum(En.values()), 2))
    # per-word, page-shuffle baseline (holds page vocabulary fixed); words with expected >= 1
    Ep = E["page"]; k = sum(O.values()) / tot["page"]
    rows = []
    for w in sorted(set(O) | set(Ep), key=lambda w: -freq[w]):
        e = Ep.get(w, 0.0)
        if e < 0.5 and O[w] == 0: continue
        rows.append(dict(w=w, n=freq[w], obs=O[w], exp=round(e, 2), ratio=round(O[w] / e, 2) if e > 0 else None))
    # heterogeneity: is O_w = k * E_w for all w? Poisson likelihood-ratio over words with kE >= 1 (+ a pooled remainder)
    big = [r for r in rows if k * r["exp"] >= 1]; rest_o = sum(O.values()) - sum(r["obs"] for r in big); rest_e = k * (tot["page"] - sum(r["exp"] for r in big))
    cells = [(r["obs"], k * r["exp"]) for r in big] + [(rest_o, rest_e)]
    G = 2 * sum(o * math.log(o / e) - (o - e) for o, e in cells if e > 0 and o > 0) + 2 * sum(e for o, e in cells if o == 0)
    df = len(cells) - 1
    # by frequency band
    bands = []
    for lo, hi in [(1, 10), (10, 30), (30, 100), (100, 300), (300, 100000)]:
        ws = [w for w in freq if lo <= freq[w] < hi]
        o = sum(O[w] for w in ws); e = sum(Ep.get(w, 0) for w in ws)
        bands.append(dict(band=f"{lo}-{hi - 1}" if hi < 100000 else f"{lo}+", types=len(ws), obs=o, exp=round(e, 1), ratio=round(o / e, 2) if e else None))
    # by word shape
    shape = {}
    for key in ("start", "end"):
        acc = collections.defaultdict(lambda: [0, 0.0])
        for w in freq:
            c = classify(w)[0 if key == "start" else 1]; acc[c][0] += O[w]; acc[c][1] += Ep.get(w, 0)
        shape[key] = {c: dict(obs=o, exp=round(e, 1), ratio=round(o / e, 2) if e else None) for c, (o, e) in sorted(acc.items(), key=lambda x: -x[1][1])}
    # concentration: share of observed repeats from the top-10 repeating words vs their share of expected
    top = sorted(O, key=lambda w: -O[w])[:10]
    conc = dict(top10_words=top, top10_share_obs=round(sum(O[w] for w in top) / sum(O.values()), 3), top10_share_exp=round(sum(Ep.get(w, 0) for w in top) / tot["page"], 3))
    # per-word ratio vs frequency for words with exp >= 2
    rr = [r for r in rows if r["exp"] >= 2]
    rho = spearmanr([r["n"] for r in rr], [r["ratio"] for r in rr])[0] if len(rr) > 5 else None
    out.update(k_page=round(k, 2), heterogeneity=dict(G=round(G, 1), df=df, p=chi2.sf(G, df), note="Poisson LR of O_w against k*E_w (page shuffle); small p = words differ in their excess"),
               bands=bands, shape=shape, concentration=conc, ratio_vs_freq_spearman=round(float(rho), 3) if rho is not None else None,
               excess_ge2=sum(1 for r in rr if r["ratio"] > 1), n_ge2=len(rr),
               most_over=[r for r in sorted(rr, key=lambda r: -r["ratio"])][:12], most_under=[r for r in sorted(rr, key=lambda r: r["ratio"])][:12],
               top30=rows[:30])
    return out

def latin_lines(path, per=9):
    t = open(path, encoding="utf-8", errors="replace").read().lower()
    ws = re.findall(r"[a-zà-ÿ]+", t)[:40000]
    pages = collections.defaultdict(list)
    for i in range(0, len(ws), per): pages[i // (per * 30)].append(ws[i:i + per])
    return pages

if __name__ == "__main__":
    res = {}
    for name, path in [("ZL", "data/raw/ZL3b-n.txt"), ("Takahashi", "data/raw/IT2a-n.txt")]:
        res[name] = analyse(load(R / path)); print(name, "done", file=sys.stderr)
    res["ZL definite spaces"] = analyse(load(R / "data/raw/ZL3b-n.txt", definite=True), NS=100)
    for lang in ("lat_med_herbal", "gmh", "oci_old", "enm"):
        try: res["control " + lang] = analyse(latin_lines(R / "data/corpora/medieval" / f"{lang}.txt"), NS=100)
        except Exception as e: res["control " + lang] = dict(error=str(e))
    json.dump(res, open(R / "reports/repeat_by_word.json", "w"), indent=1, default=float)
    for k, v in res.items():
        if "error" in v: print(k, v); continue
        print(f"\n== {k}: tokens {v['tokens']} pairs {v['adjacent_pairs']} repeats {v['observed_repeats']} ({100*v['repeat_rate']:.2f}%) types repeating {v['types_repeating']}")
        print("  O/E", v["ratio"], "| near(1 edit) O/E page", v["near_ratio_page"], v["near_observed"], v["near_expected_page"])
        print("  heterogeneity", v["heterogeneity"]["G"], v["heterogeneity"]["df"], v["heterogeneity"]["p"], "| rho(ratio,freq)", v["ratio_vs_freq_spearman"], "| words exp>=2 with excess", v["excess_ge2"], "/", v["n_ge2"])
        print("  bands", [(b["band"], b["obs"], b["exp"], b["ratio"]) for b in v["bands"]])
        print("  concentration", v["concentration"])
        if k.startswith("ZL") or k == "Takahashi":
            print("  end", {c: (d["obs"], d["exp"], d["ratio"]) for c, d in v["shape"]["end"].items()})
            print("  start", {c: (d["obs"], d["exp"], d["ratio"]) for c, d in v["shape"]["start"].items()})
            print("  top30", [(r["w"], r["n"], r["obs"], r["exp"], r["ratio"]) for r in v["top30"]])
            print("  over", [(r["w"], r["n"], r["obs"], r["exp"], r["ratio"]) for r in v["most_over"]])
            print("  under", [(r["w"], r["n"], r["obs"], r["exp"], r["ratio"]) for r in v["most_under"]])

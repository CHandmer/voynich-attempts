"""Pre-registered (NOTES.md): word-order battery for natural list-like genres vs the VMS (own OCR). -> data/out_genre_wordorder.json"""
import sys, json, pathlib, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.battery import battery, NAMES
import multilang_stats as M
WO = ["S8_cross_space_mi", "S9_top50_mi", "S10_redup", "S11_local_repeat", "S12_sameline_ratio"]
def vms_own():
    d = json.load(open(D / "ocr/own_transcription.json"))
    return {sc: [[w for w in t.split() if "?" not in w] for _, t in d[sc] if t.split()] for sc in sorted(d)}
def vms_zl():
    from vms.ivtff import parse
    P = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P"): continue
        ws = [w for w in l.words if "?" not in w and "*" not in w]
        if ws: P.setdefault(l.page, []).append(ws)
    return P
OWN = vms_own(); LL = [len(l) for v in OWN.values() for l in v]; PL = [len(v) for v in OWN.values()]
def wrap(items, seed):
    rng = random.Random(seed); pages, page, target = [], [], rng.choice(PL)
    for it in items:
        i = 0
        while i < len(it):
            n = rng.choice(LL); page.append(it[i:i + n]); i += n
            if len(page) >= target: pages.append(page); page, target = [], rng.choice(PL)
    if page: pages.append(page)
    return {f"p{k}": v for k, v in enumerate(pages)}
def items_of(name, text=None, words=None, cap=30000):
    if text is not None:
        its, n = [], 0
        for para in text.split("\n\n"):
            w = M.norm_words(para)
            if w: its.append(w); n += len(w)
            if n >= cap: break
        return its
    w = words[:cap]; return [w[i:i + 47] for i in range(0, len(w), 47)]
def run(args):
    name, its = args; rs = [battery(wrap(its, s), seed=s) for s in range(3)]
    return name, {n: float(np.mean([r[n] for r in rs])) for n in NAMES}, sum(map(len, its))
if __name__ == "__main__":
    ref = battery(OWN); zl = battery(vms_zl()); rng = random.Random(0); keys = list(OWN); boots = []
    for b in range(200): boots.append(battery({f"{k}#{i}": OWN[k] for i, k in enumerate(rng.choice(keys) for _ in keys)}, seed=b))
    sd = {n: float(np.nanstd([x[n] for x in boots])) for n in NAMES}; tol = {n: max(2 * sd[n], abs(ref[n] - zl[n])) for n in NAMES}
    print("VMS own:", {n: round(ref[n], 3) for n in NAMES}); print("VMS ZL: ", {n: round(zl[n], 3) for n in NAMES}); print("tol:    ", {n: round(tol[n], 3) for n in NAMES}, flush=True)
    jobs = [(f"[base] {k}", items_of(k, words=v)) for k, v in M.corpora(30000).items()]
    g = D / "corpora/genre/manifest.json"
    if g.exists():
        for e in json.load(open(g)):
            f = D / "corpora/genre" / f"{e['code']}.txt"
            if f.exists(): jobs.append((f"[{e['genre']}] {e['language']} {e['code']}", items_of(e["code"], text=open(f, encoding="utf-8").read())))
    with ProcessPoolExecutor(16) as ex: out = list(ex.map(run, jobs))
    res = dict(ref=ref, zl=zl, tol=tol, boot_sd=sd, texts={})
    for name, st, nw in out:
        dz = {n: (st[n] - ref[n]) / tol[n] for n in NAMES}; ok = [n for n in WO if abs(dz[n]) <= 1]
        res["texts"][name] = dict(stats=st, dz=dz, n_words=nw, wo_in=len(ok), match=len(ok) == len(WO))
    json.dump(res, open(D / "out_genre_wordorder.json", "w"), indent=1)
    short = {"S5_line_start": "S5", "S6_line_end": "S6", "S7_gradient": "S7", "S8_cross_space_mi": "S8", "S9_top50_mi": "S9", "S10_redup": "S10", "S11_local_repeat": "S11", "S12_sameline_ratio": "S12"}
    print(f"\n{'text':60s} {'words':>6s} " + " ".join(f"{v:>6s}" for v in short.values()) + "  WOin")
    print(f"{'VMS own':60s} {'':6s} " + " ".join(f"{ref[k]:6.3f}" for k in short)); print(f"{'tol':60s} {'':6s} " + " ".join(f"{tol[k]:6.3f}" for k in short))
    for name, v in sorted(res["texts"].items(), key=lambda kv: (-kv[1]["wo_in"], kv[0])):
        print(f"{name[:60]:60s} {v['n_words']:6d} " + " ".join(f"{v['stats'][k]:6.3f}{'' if abs(v['dz'][k]) <= 1 else '*'}"[:7].rjust(7) for k in short) + f"  {v['wo_in']}/5{'  MATCH' if v['match'] else ''}")

"""langbank v1 fingerprint (pre-registered NOTES 2026-12-19). For every segmented catalogue text with >= N tokens, at N in {34863, 5000}:
W block: R2 (bigram reversibility vs within-172-word-chunk shuffle, 10 draws), types, hapax share, Zipf slope (ranks 5-1000), top1, top10, redup.
C block: h1, h2, h3, h2/h1, mean and sd word length, edit-distance neighbour density (multilang_stats definitions).
Also the VMS: ZL and own OCR (multilang_stats.vms_words). -> data/langbank/features.jsonl"""
import sys, json, math, random, pathlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts/langbank"))
import multilang_stats as M
from tok import words as lb_words
NS = (34863, 5000); CH = 172
def pairs(docs):
    g = set((d[i], d[i + 1]) for d in docs for i in range(len(d) - 1))
    return sum(1 for a, b in g if a != b and (b, a) in g) / 2
def R2(ws):
    docs = [ws[i:i + CH] for i in range(0, len(ws), CH)]; rng = random.Random(408); o = pairs(docs)
    s = sum(pairs([rng.sample(d, len(d)) for d in docs]) for _ in range(10)) / 10
    return o / s if s else float("nan")
def feats(ws):
    N = len(ws); cw = Counter(ws); f = np.array(sorted(cw.values(), reverse=True), float); rk = np.arange(1, len(f) + 1); m = (rk >= 5) & (rk <= min(1000, len(f)))
    W = dict(R2=R2(ws), types=len(cw), hapax=sum(v == 1 for v in cw.values()) / len(cw), zipf=float(np.polyfit(np.log(rk[m]), np.log(f[m]), 1)[0]),
             top1=float(f[0] / N), top10=float(f[:10].sum() / N), redup=sum(a == b for a, b in zip(ws, ws[1:])) / (N - 1))
    s = " ".join(ws); c1 = Counter(s); c2 = Counter(zip(s, s[1:])); c3 = Counter(zip(s, s[1:], s[2:])); h1 = M.H(c1)
    L = np.array([len(w) for w in ws])
    C = dict(h1=h1, h2=M.H(c2) - h1, h3=M.H(c3) - M.H(c2), h2_over_h1=(M.H(c2) - h1) / h1, wlen=float(L.mean()), wlen_sd=float(L.std()), density=M.density(ws))
    return W, C
def vms_zl():
    """ZL paragraph words exactly as in scripts/word_palindromes.py (the 12-18 R2 definition; 34,863 tokens)."""
    import re
    pages = {}
    for line in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
        m = re.match(r"<(f\w+)\.(\w+),[@+=*]?P\w*>\s+(.*)", line.rstrip())
        if not m: continue
        t = re.sub(r"<![^>]*>|<[^>]*>", ".", m.group(3)); t = re.sub(r"\[([^:\]]*)[^\]]*\]", r"\1", t); t = re.sub(r"[{}']", "", t)
        pages.setdefault(m.group(1), []).extend(w for w in re.split(r"[.,\s]+", t) if w and re.fullmatch(r"[a-z]+", w))
    return [w for ws in pages.values() for w in ws]
def job(e):
    try:
        t = (R / e["path"]).read_text(encoding="utf-8", errors="ignore")
        if e["source"] == "gutenberg": t = M.strip_gutenberg(t)
        ws = lb_words(t); out = []
        for N in NS:
            if len(ws) >= N:
                W, C = feats(ws[:N]); out.append(dict(id=e["id"], N=N, W=W, C=C if e["script_class"] in ("alphabet", "abjad") else None))
        return out
    except Exception as ex: return [dict(id=e["id"], error=repr(ex)[:200])]
if __name__ == "__main__":
    cat = [json.loads(l) for l in open(LB / "catalog.jsonl")]
    todo = [e for e in cat if e["segmented"] and e["tokens"] >= 5000]
    out = []
    for src in ("zl", "ocr"):
        V = vms_zl() if src == "zl" else M.vms_words(src)
        for N in NS:
            W, C = feats(V[:N]); out.append(dict(id=f"VMS:{src}", N=N, W=W, C=C, available=len(V)))
    print("VMS done", flush=True)
    with ProcessPoolExecutor(2) as ex:
        for k, rs in enumerate(ex.map(job, todo, chunksize=4)):
            out += rs
            if k % 100 == 0: print(k, len(todo), flush=True)
    with open(LB / "features.jsonl", "w") as fh:
        for r in out: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", len(out), flush=True)

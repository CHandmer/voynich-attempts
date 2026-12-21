"""Registered 2026-12-03 (NOTES): paragraph-unit O/E (Fable's MH statistic) on VMS ZL vs paragraph-bearing controls, plain and enciphered."""
import re, sys, json, random, pathlib, collections, unicodedata, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
CTRL = "ang_lacnunga cat_coch eng_simples enm_ancient enm_cury enm_henslow frm_menagier frm_viandier gmh_bgs ita_cucina lat_apicius lat_bened lat_celsus5".split()
def vms(path=R / "data/raw/ZL3b-n.txt"):
    pages, meta, pid, cur = {}, {}, 0, None
    for ln in open(path, encoding="latin-1"):
        ln = ln.rstrip("\n"); m = re.match(r"<(f\w+)>\s+<!(.*)>", ln)
        if m: cur = m.group(1); meta[cur] = dict(x.split("=") for x in m.group(2).split() if "=" in x); continue
        m = re.match(r"<(f\w+)\.(\d+\w*),([@+*=&~/!]?)(\w)(\w*)>\s+(.*)", ln)
        if not m: continue
        pg, _, _, typ, _, txt = m.groups()
        if typ != "P": continue
        first = "<%>" in txt; last = "<$>" in txt
        if first: pid += 1
        txt = re.sub(r"<!.*?>", "", txt); txt = re.sub(r"<[^>]*>", ".", txt); txt = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", txt); txt = re.sub(r"@\d+;?", "?", txt)
        txt = txt.replace("{", "").replace("}", "").replace("'", "")
        ws = [w for w in re.split(r"[.,\s]+", txt) if w and "?" not in w]
        pages.setdefault(pg, []).append((pid, first, ws))
    return pages, meta
def fold(s): return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
def paras(path):
    out, n = [], 0
    for blk in re.split(r"\n\s*\n", open(path, encoding="utf-8").read()):
        ws = re.findall(r"[a-z]+", fold(blk))
        if n + len(ws) > 35000: break   # bugfix after first run: cc.cipher truncates at 35,000 words
        if ws: out.append(ws); n += len(ws)
    return out
def layout(ps, wpl, lpp):
    pages, cur, pid = {}, [], 0
    for ws in ps:
        pid += 1
        for i in range(0, len(ws), wpl):
            cur.append((pid, i == 0, ws[i:i + wpl]))
            if len(cur) >= 2 * lpp: pages[len(pages)] = cur; cur = []
        if len(cur) >= lpp: pages[len(pages)] = cur; cur = []
    if cur: pages[len(pages)] = cur
    return pages
def ed1(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    return any(a == b[:i] + b[i + 1:] for i in range(len(b)))
def oe(pages, near, seed=1):
    strata = collections.defaultdict(lambda: [0, 0, 0, 0])
    for pg, L in pages.items():
        ls = [(i, p, ws[1:-1]) for i, (p, f, ws) in enumerate(L) if not f]
        for x in range(len(ls)):
            for y in range(x + 1, len(ls)):
                i, p, a = ls[x]; j, q, b = ls[y]; d = j - i
                if d > 5: break
                if not a or not b: continue
                v = sum(ed1(u, w) for u in a for w in b) if near else sum(u == w for u in a for w in b)
                s = strata[(pg, d)]
                if p == q: s[0] += v; s[1] += len(a) * len(b)
                else: s[2] += v; s[3] += len(a) * len(b)
    keys = [k for k, s in strata.items() if s[1] and s[3]]; bypg = collections.defaultdict(list)
    for k in keys: bypg[k[0]].append(k)
    def est(ks):
        O = E = 0.0
        for k in ks: a, na, b, nb = strata[k]; O += a; E += (a + b) * na / (na + nb)
        return O / E if E else float("nan")
    rng = random.Random(seed); pg = list(bypg); bs = sorted(est([k for p in rng.choices(pg, k=len(pg)) for k in bypg[p]]) for _ in range(1000))
    return dict(oe=est(keys), ci=[bs[25], bs[974]], pages=len(pg))
def run():
    import cc
    V, meta = vms(); out = {}
    wl = [len(ws) for L in V.values() for (_, f, ws) in L]; wpl = int(np.median(wl))
    lpp = int(np.median([len(L) for L in V.values()]))   # median paragraph-text lines per page
    print("VMS words/line", wpl, "page close at lines >=", lpp, flush=True)
    for lab, sel in (("VMS all", lambda m: True), ("VMS A", lambda m: m.get("$L") == "A"), ("VMS B", lambda m: m.get("$L") == "B")):
        P = {k: v for k, v in V.items() if sel(meta[k])}; out[lab] = {k: oe(P, near) for k, near in (("exact", 0), ("near", 1))}; print(lab, out[lab], flush=True)
    srcs = {c: R / f"data/corpora/genre/{c}.txt" for c in CTRL}; srcs["spa_old"] = R / "data/corpora/medieval/spa_old.txt"; srcs["lat_med_herbal"] = R / "data/corpora/medieval/lat_med_herbal.txt"
    for c, path in srcs.items():
        ps = paras(path); out[f"plain:{c}"] = {k: oe(layout(ps, wpl, lpp), near) for k, near in (("exact", 0), ("near", 1))}; print("plain", c, out[f"plain:{c}"], flush=True)
        flat = [w for p in ps for w in p]
        for sh in ("short", "long"):
            enc, meta_c = cc.cipher(flat, sh, "native", random.Random(0)); assert len(enc) == len(flat)
            it = iter(enc); eps = [[next(it) for _ in p] for p in ps]
            out[f"cipher-{sh}:{c}"] = {k: oe(layout(eps, wpl, lpp), near) for k, near in (("exact", 0), ("near", 1))}; print("cipher", sh, c, out[f"cipher-{sh}:{c}"], flush=True)
        json.dump(dict(wpl=wpl, lpp=lpp, res=out), open(R / "reports/para_units.json", "w"), indent=1)
if __name__ == "__main__": run()

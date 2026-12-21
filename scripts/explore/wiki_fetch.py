"""(d) registered 2026-12-11. Stream the start of each open Wikipedia's pages-articles dump, keep article paragraphs (crude wikitext strip)
until ~36k tokens. One connection, generic UA. -> data/corpora/wiki_dl/{db}.json (untrusted data)."""
import sys, os, re, json, bz2, time, pathlib, urllib.request, html
R = pathlib.Path(__file__).resolve().parents[2]; OUT = R / os.environ.get("WIKI_DIR", "data/corpora/wiki_dl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from wiki_invariant import toks as _toks; UA = {"User-Agent": "ScienceAudit/0.1"}   # v2: stop on the screen token count
TARGET = 37000; MAXBYTES = 300 * 2**20

def wikis():
    u = "https://commons.wikimedia.org/w/api.php?action=sitematrix&format=json&smtype=language&smsiteprop=dbname|code|closed&smlimit=5000"
    d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60))["sitematrix"]; out = []
    for k, v in d.items():
        if k == "count": continue
        for s in v.get("site", []):
            if s.get("code") == "wiki" and "closed" not in s: out.append((s["dbname"], v.get("code"), v.get("localname") or v.get("name")))
    return out

def innermost(t, pat):
    while True:
        t2 = re.sub(pat, " ", t, flags=re.S)
        if t2 == t: return t
        t = t2
def strip(t):
    t = html.unescape(html.unescape(t)); t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", " ", t); t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.S)
    t = re.sub(r"<(math|gallery|timeline|score|syntaxhighlight|source|pre|code|table)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = innermost(t, r"\{\{[^{}]*\}\}"); t = innermost(t, r"\{\|(?:(?!\{\|).)*?\|\}")
    t = innermost(t, r"\[\[[^\[\]|:]{1,30}:[^\[\]]*\]\]")            # namespaced links (files, categories, interwiki)
    t = re.sub(r"\[\[([^\[\]|]*)\|([^\[\]]*)\]\]", r"\2", t); t = re.sub(r"\[\[([^\[\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s([^\]]*)\]", r"\1", t); t = re.sub(r"\[?https?://\S+\]?", " ", t)
    t = re.sub(r"<[^>]+>", " ", t); t = t.replace("'''", "").replace("''", "")
    paras, cur = [], []
    for line in t.split("\n"):
        s = line.strip()
        if not s:
            if cur: paras.append(" ".join(cur)); cur = []
            continue
        if s[0] in "|!{}=*#:;" or s.startswith("__"): continue   # v2: list and indent lines dropped (prose only)
        cur.append(s)
    if cur: paras.append(" ".join(cur))
    return [p for p in paras if len(p.split()) >= 5]

def fetch(db):
    url = f"https://dumps.wikimedia.org/{db}/latest/{db}-latest-pages-articles.xml.bz2"
    dec = bz2.BZ2Decompressor(); buf = ""; paras = []; arts = []; ntok = 0; nb = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        while ntok < TARGET and nb < MAXBYTES:
            chunk = r.read(1 << 18)
            if not chunk: break
            nb += len(chunk)
            try: buf += dec.decompress(chunk).decode("utf-8", "replace")
            except EOFError: break
            while True:
                i = buf.find("</page>")
                if i < 0: break
                page, buf = buf[:i], buf[i + 7:]
                if "<ns>0</ns>" not in page or "<redirect" in page: continue
                m = re.search(r"<text[^>]*>(.*?)</text>", page, flags=re.S)
                if not m: continue
                ps = strip(m.group(1)); n = sum(len(_toks(p)) for p in ps)
                if n: paras += ps; arts.append(n); ntok += n
                if ntok >= TARGET: break
            if dec.eof: break
    return dict(db=db, paragraphs=paras, article_tokens=arts, bytes=nb, ws_tokens=ntok)

if __name__ == "__main__":
    W = wikis(); json.dump(W, open(OUT / "_wikis.json", "w")); print(len(W), "wikis", flush=True)
    for db, code, name in W:
        f = OUT / f"{db}.json"
        if f.exists(): continue
        for attempt in range(3):
            try:
                d = fetch(db); d.update(code=code, name=name); json.dump(d, open(f, "w"), ensure_ascii=False)
                print(db, name, d["ws_tokens"], len(d["article_tokens"]), d["bytes"] >> 20, "MB", flush=True); break
            except Exception as e:
                print(db, "ERR", repr(e)[:120], flush=True); time.sleep(20)
        time.sleep(2)

"""langbank v1, native layer: Wikipedia + Wikisource dumps (pre-registered filters, NOTES 2026-12-19).
Streams {wiki}-latest-pages-articles(.xml.bz2 | 1.xml-p1p*.bz2) with curl|bzip2 and stops at RAW_CAP words of kept candidate text.
Per article (ns 0, not redirect): wikitext -> plain text (mwparserfromhell strip_code), keep paragraphs >= MINPAR chars that are >= 70% letters
or spaces, keep the article if its kept prose is >= 1,500 chars. Then drop every sentence whose skeleton (digits -> 0, capitalised words -> X)
occurs > 3 times in the language (bot stubs). Output capped at OUT_CAP words. -> data/langbank/text/{wiki}.txt + manifest line.
Usage: fetch_wiki.py wikis_file. One connection; resumable."""
import sys, re, json, time, hashlib, pathlib, subprocess, xml.etree.ElementTree as ET
from collections import Counter
import mwparserfromhell as mw
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; OUT = LB / "text/wiki"; OUT.mkdir(parents=True, exist_ok=True)
man_p = LB / "_meta/manifest_wiki.jsonl"; done = {json.loads(l)["wiki"] for l in open(man_p)} if man_p.exists() else set()
RAW_CAP, OUT_CAP = 450_000, 300_000
UA = "ScienceAudit/0.1"
def latest_file(w):
    h = subprocess.run(["curl", "-sS", "-f", "-A", UA, "--max-time", "60", f"https://dumps.wikimedia.org/{w}/latest/"], capture_output=True, text=True).stdout
    fs = sorted(set(re.findall(rf"{w}-latest-pages-articles(\d*)\.xml((?:-p\d+p\d+)?)\.bz2", h)))
    if ("", "") in fs: return f"{w}-latest-pages-articles.xml.bz2"
    parts = sorted((int(a), b) for a, b in fs if a)
    return f"{w}-latest-pages-articles{parts[0][0]}.xml{parts[0][1]}.bz2" if parts else None
SENT = re.compile(r"(?<=[.!?։।။።。！？])\s+")
def skel(s): return re.sub(r"\b[^\W\d_][^\W\d_]*", lambda m: "X" if m.group(0)[0].isupper() else m.group(0), re.sub(r"\d+", "0", s))
def run(w):
    f = latest_file(w)
    if not f: return dict(wiki=w, error="no dump file")
    url = f"https://dumps.wikimedia.org/{w}/latest/{f}"; src = w.endswith("wikisource"); minpar = 25 if src else 80
    p = subprocess.Popen(f"curl -sS -f -A '{UA}' --max-time 3600 '{url}' | bzip2 -dc", shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    arts, nw, npages, nkept = [], 0, 0, 0
    try:
        title = ns = None; redirect = False
        for ev, el in ET.iterparse(p.stdout, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "title": title = el.text
            elif tag == "ns": ns = el.text
            elif tag == "redirect": redirect = True
            elif tag == "text":
                txt = el.text or ""
            elif tag == "page":
                npages += 1
                if ns == "0" and not redirect and txt and not txt.lstrip().lower().startswith("#"):
                    txt = re.sub(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", " ", txt, flags=re.S | re.I)
                    try: plain = mw.parse(txt).strip_code(normalize=True, collapse=True)
                    except Exception: plain = ""
                    pars = []
                    for line in plain.split("\n"):
                        line = re.sub(r"\s+", " ", line).strip()
                        if len(line) >= minpar and sum(c.isalpha() or c.isspace() for c in line) >= 0.7 * len(line) and not line.startswith(("|", "{", "!", "*", "#", "=")):
                            pars.append(line)
                    body = "\n".join(pars)
                    if len(body) >= 1500:
                        arts.append(body); nkept += 1; nw += len(body.split())
                title = ns = None; redirect = False; txt = ""; el.clear()
                if nw >= RAW_CAP: break
    except ET.ParseError: pass
    finally:
        p.kill(); p.wait()
    sents = [s for a in arts for s in SENT.split(a)]
    sk = Counter(skel(s) for s in sents)
    keep, n = [], 0
    for a in arts:
        ss = [s for s in SENT.split(a) if sk[skel(s)] <= 3]
        if ss:
            t = " ".join(ss); keep.append(t); n += len(t.split())
        if n >= OUT_CAP: break
    out = "\n".join(keep); (OUT / f"{w}.txt").write_text(out, encoding="utf-8")
    dropped = sum(1 for s in sents if sk[skel(s)] > 3)
    return dict(wiki=w, layer="native", genre="literary" if src else "encyclopedia", source="wikisource" if src else "wikipedia", url=url,
                licence="CC BY-SA 4.0 / GFDL" if not src else "mixed (mostly public domain), CC BY-SA", pages_seen=npages, articles_kept=nkept,
                sentences=len(sents), sentences_dropped_template=dropped, words=len(out.split()), chars=len(out),
                sha256=hashlib.sha256(out.encode()).hexdigest(), fetched=time.strftime("%Y-%m-%d"))
if __name__ == "__main__":
    wikis = [l.strip() for l in open(sys.argv[1]) if l.strip() and l.strip() not in done]
    print(len(wikis), "wikis to do", flush=True)
    for w in wikis:
        t0 = time.time()
        try: m = run(w)
        except Exception as e: m = dict(wiki=w, error=repr(e)[:200])
        m["secs"] = round(time.time() - t0)
        with open(man_p, "a") as fh: fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(w, m.get("words"), m.get("articles_kept"), m.get("sentences_dropped_template"), m.get("error", ""), m["secs"], "s", flush=True)
        time.sleep(1)

"""Crawl TITUS text editions politely (sequential, 1.5 s delay): frame page -> first part -> follow 'Next part' links.
Saves raw HTML under raw/c1400/titus/{key}/NNN.htm. Never executes downloaded content."""
import sys, pathlib, re, time, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, disk_ok

TEXTS = {  # key: frame url
    "buzuk": "https://titus.uni-frankfurt.de/texte/etcs/alban/buzuku/buzuk.htm",
    "matra": "https://titus.uni-frankfurt.de/texte/etcs/alban/matranga/matra.htm",
    "bogda": "https://titus.uni-frankfurt.de/texte/etcs/alban/bogdani/bogda.htm",
    "freis": "https://titus.uni-frankfurt.de/texte/etcs/slav/asloven/freisdk/freis.htm",
    "mazvk": "https://titus.uni-frankfurt.de/texte/etcs/balt/lit/mazvkat/mazvk.htm",
    "dauks": "https://titus.uni-frankfurt.de/texte/etcs/balt/lit/dauksakt/dauks.htm",
    "herac": "https://titus.uni-frankfurt.de/texte/etcs/arm/heraci/herac.htm",
    "frik": "https://titus.uni-frankfurt.de/texte/etcs/arm/frik/frik.htm",
    "vepx": "https://titus.uni-frankfurt.de/texte/etcs/cauc/mgeo/vepx/vepx.htm",
    "kcx1": "https://titus.uni-frankfurt.de/texte/etcs/cauc/ageo/kcx1/kcx1.htm",
    "kcx2": "https://titus.uni-frankfurt.de/texte/etca/cauc/mgeo/kcx2/kcx2.htm",
    "bunda": "https://titus.uni-frankfurt.de/texte/etcs/iran/miran/mpers/bundahis/bunda.htm",
    "wp": "https://titus.uni-frankfurt.de/texte/etcs/balt/lit/wp/wp.htm",
    "dadde": "https://titus.uni-frankfurt.de/texte/etcs/iran/miran/mpers/dadden/dadde.htm",
    "mx": "https://titus.uni-frankfurt.de/texte/etcs/iran/miran/mpers/mx/mx.htm",
    "pahlr": "https://titus.uni-frankfurt.de/texte/etcs/iran/miran/mpers/pahlriv/pahlr.htm",
    "arda": "https://titus.uni-frankfurt.de/texte/etcs/iran/miran/mpers/arda/arda.htm",
}
NEXT = re.compile(r'<A HREF="([^"]+)"><img src="/arribar.gif" alt="Next part"', re.I)


def crawl(key, url, maxpages=1500):
    d = rawdir(f"titus/{key}")
    fr = fetch(url, d / "frame.htm", delay=1.5)
    if not fr:
        return
    m = re.search(r'<frame src="([^"]+)"', fr.read_text(encoding="utf-8", errors="replace"), re.I)
    if not m:
        print("NO FRAME", key, flush=True); return
    nxt = urllib.parse.urljoin(url, m.group(1))
    seen = set()
    for i in range(1, maxpages + 1):
        if nxt in seen:
            break
        seen.add(nxt)
        p = fetch(nxt, d / f"{i:04d}.htm", delay=1.5)
        if not p:
            break
        m = NEXT.search(p.read_text(encoding="utf-8", errors="replace"))
        if not m:
            break
        nxt = urllib.parse.urljoin(nxt, m.group(1))
    print("CRAWLED", key, i, "pages", flush=True)


if __name__ == "__main__":
    disk_ok()
    keys = sys.argv[1:] or list(TEXTS)
    for k in keys:
        crawl(k, TEXTS[k])

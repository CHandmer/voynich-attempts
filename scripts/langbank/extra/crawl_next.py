"""Polite sequential crawler: start at a page, follow the page's own 'Next part' link (TITUS: <a href=..><img alt="Next part">),
staying inside the start page's directory. Saves raw pages into raw/extra/{source}/{work}/. Resumable.
usage: crawl_next.py SOURCE WORK START_URL [DELAY]"""
import sys, pathlib, re, time, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch

src, work, start = sys.argv[1:4]
delay = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
D = rawdir(src) / work
D.mkdir(parents=True, exist_ok=True)
base_dir = start.rsplit("/", 1)[0] + "/"
url, seen, n = start, set(), 0
NEXT = re.compile(r'<A\s+HREF="([^"]+)"[^>]*>\s*<img[^>]*alt="Next part"', re.I)
while url and url not in seen:
    seen.add(url)
    name = url.rsplit("/", 1)[1]
    f = fetch(url, D / name, delay=delay)
    if f is None:
        print("stop: fetch failed", url, flush=True); break
    n += 1
    html = f.read_bytes().decode("utf-8", errors="replace")
    m = NEXT.search(html)
    if not m:
        break
    nxt = urllib.parse.urljoin(url, m.group(1))
    if not nxt.startswith(base_dir):
        print("stop: next link leaves the work dir", nxt, flush=True); break
    url = nxt
print("done", work, n, "pages", flush=True)

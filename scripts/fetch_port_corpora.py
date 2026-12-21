"""Fetch comparison texts for the port-language ranking (NOTES 2026-11-24). Public sources only, generic UA, sequential, polite.
eBible.org readaloud zips -> data/downloads/ebible_<id>/t.zip ; Wikipedia CirrusSearch content dump (static 20251229 snapshot, streamed,
stopped after WORDS words of article text) -> data/downloads/wiki_<code>/text.txt. Downloads are untrusted: each in its own dir, parsed by
scripts here run with python -I. Usage: python -I scripts/fetch_port_corpora.py [ebible|wiki]"""
import sys, csv, re, json, gzip, time, pathlib, subprocess, urllib.request
R = pathlib.Path(__file__).resolve().parents[1]; DL = R / "data/downloads"; UA = "ScienceAudit/0.1"; WORDS = 200000; SNAP = "20251229"
REGION = re.compile(r"\b(India|Sri Lanka|Nepal|Myanmar|Burma|Bangladesh|Pakistan|Maldiv|Ethiopia|Eritrea)", re.I)
EXTRA = ["tam2017", "ory", "pan", "ben2006", "benirv", "urd", "div", "asmfb", "mai", "mni", "ckb", "azb", "uigara", "gaze", "bcc", "esg", "tsg",
         "zlmKSZI", "mkn", "pesOPV", "aii", "aeb", "rifa", "rmc", "rmyChergash", "rmna", "turytc", "arb-vd", "arbnav", "heb",
         "mal", "mal2015", "tel2017", "hin2017", "swhulb", "swhonen", "som", "amh", "kanokcv", "npiulb", "myajvb"]   # last row: roster re-score checks
WIKI = ["si", "ka", "xmf", "lzz", "ab", "ady", "kbd", "os", "ce", "crh", "tt", "kk", "uz", "mn", "ms", "jv", "su", "ace", "min", "ban", "mt", "sc",
        "gom", "tcy", "sd", "ps", "ti", "dv", "bh", "sat", "sa", "pi", "lad", "ckb", "ku",
        "kab", "wo", "so", "mi", "ta", "tr", "ar", "ml", "hi", "ka"]   # second row: calibration (also have Bible rows)
def ebible_ids():
    rows = list(csv.DictReader(open(DL / "ebible_index/translations.csv", encoding="utf-8-sig"))); best = {}
    for r in rows:
        if r["downloadable"] != "True" or r["Redistributable"] != "True": continue
        nv = int(r["OTverses"] or 0) + int(r["NTverses"] or 0)
        if nv < 7000 or not REGION.search(r["description"] + " " + r["title"]): continue
        c = r["languageCode"]
        if c not in best or nv > best[c][0]: best[c] = (nv, r["translationId"])
    return sorted({t for _, t in best.values()} | set(EXTRA))
def get(url, dest):
    subprocess.run(["curl", "-s", "-f", "-L", "-A", UA, "-o", str(dest), url], check=False); return dest.exists() and dest.stat().st_size > 1000
def wiki(code):
    d = DL / f"wiki_{code}"; d.mkdir(exist_ok=True); out = d / "text.txt"
    if out.exists() and out.stat().st_size > 1000: return "have"
    url = f"https://dumps.wikimedia.org/other/cirrussearch/{SNAP}/{code}wiki-{SNAP}-cirrussearch-content.json.gz"
    req = urllib.request.Request(url, headers={"User-Agent": UA}); n = arts = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, gzip.GzipFile(fileobj=resp) as gz, open(out, "w", encoding="utf-8") as f:
            for raw in gz:
                try: doc = json.loads(raw)
                except Exception: continue
                t = doc.get("text") if isinstance(doc, dict) else None
                if not t or doc.get("namespace", 0) != 0: continue
                k = len(t.split())
                if k < 100: continue   # skip stubs
                f.write(t.replace("\n", " ") + "\n"); n += k; arts += 1
                if n >= WORDS: break
    except Exception as e: return f"error {e}"
    return f"{arts} articles {n} words"
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "ebible"
    if what == "ebible":
        ids = ebible_ids(); print(len(ids), "eBible ids", flush=True)
        for t in ids:
            d = DL / f"ebible_{t}"; d.mkdir(exist_ok=True); z = d / "t.zip"
            if z.exists() and z.stat().st_size > 1000: continue
            ok = get(f"https://ebible.org/Scriptures/{t}_readaloud.zip", z); print(t, "ok" if ok else "FAILED", flush=True); time.sleep(1)
    else:
        for c in dict.fromkeys(WIKI): print(c, wiki(c), flush=True); time.sleep(1)

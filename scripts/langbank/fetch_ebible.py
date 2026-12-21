"""langbank v1, parallel layer: one eBible translation per language (most verses; ties -> PD/CC-BY over NC/ND), readaloud zip,
NT chapters only (books 070-096, from Matthew), chapter heading lines dropped. -> data/langbank/text/ebible/{lang}.txt and manifest.
Untrusted downloads: each zip unpacked in its own fresh dir, only .txt read as data. Resumable. One connection, 1 s apart."""
import csv, json, hashlib, pathlib, re, subprocess, time, zipfile, io, sys
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; OUT = LB / "text/ebible"; RAW = LB / "raw/ebible"
OUT.mkdir(parents=True, exist_ok=True); RAW.mkdir(parents=True, exist_ok=True)
man_p = LB / "_meta/manifest_ebible.jsonl"; done = set()
if man_p.exists(): done = {json.loads(l)["lang"] for l in open(man_p)}
rows = [r for r in csv.DictReader(open(LB / "_meta/ebible_translations.csv", encoding="utf-8-sig")) if r["downloadable"] == "True" and r["Redistributable"] == "True"]
def score(r):
    lic = r["license"].lower(); free = ("public domain" in lic) or ("non" not in lic and "nd" not in lic.split())
    return (int(r["NTverses"] or 0) >= 5000, int(r["NTverses"] or 0) + int(r["OTverses"] or 0), free)
best = {}
for r in rows:
    if r["languageCode"] not in best or score(r) > score(best[r["languageCode"]]): best[r["languageCode"]] = r
todo = [r for l, r in sorted(best.items()) if l not in done and int(r["NTverses"] or 0) >= 1000]
print(len(best), "languages;", len(todo), "to fetch", flush=True)
for r in todo:
    tid = r["translationId"]; url = f"https://ebible.org/Scriptures/{tid}_readaloud.zip"
    zp = RAW / f"{tid}_readaloud.zip"
    if not zp.exists():
        p = subprocess.run(["curl", "-sS", "-f", "-A", "ScienceAudit/0.1", "--max-time", "300", "-o", str(zp), url], capture_output=True)
        time.sleep(1)
        if p.returncode != 0: print("FAIL", tid, p.stderr[:100], flush=True); zp.unlink(missing_ok=True); continue
    try:
        z = zipfile.ZipFile(zp); names = sorted(n for n in z.namelist() if re.search(r"_(0[7-9]\d)_[A-Z0-9]{3}_\d+_read\.txt$", n) and 70 <= int(re.search(r"_(\d{3})_[A-Z0-9]{3}_", n).group(1)) <= 96)
        chunks = []
        for n in names:
            L = z.read(n).decode("utf-8", errors="replace").lstrip("﻿").splitlines()
            chunks.append("\n".join(x for x in L[2:] if x.strip()))   # line 1 = book title, line 2 = chapter number
        txt = "\n".join(chunks)
    except Exception as e: print("BAD", tid, e, flush=True); continue
    (OUT / f"{r['languageCode']}.txt").write_text(txt, encoding="utf-8")
    m = dict(lang=r["languageCode"], name=r["languageNameInEnglish"], dialect=r["dialect"], layer="parallel", genre="bible", source="ebible", id=tid, url=url,
             licence=r["license"], copyright=r["Copyright"], script=r["script"], nt_verses=int(r["NTverses"] or 0), chars=len(txt),
             words=len(txt.split()), sha256=hashlib.sha256(txt.encode()).hexdigest(), fetched=time.strftime("%Y-%m-%d"))
    with open(man_p, "a") as f: f.write(json.dumps(m, ensure_ascii=False) + "\n")
print("done", flush=True)

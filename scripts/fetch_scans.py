"""Fetch Beinecke MS 408 full-size JPEGs via IIIF manifest. Polite: sequential, 1 s gap, skip existing."""
import json, sys, time, re, pathlib, urllib.request
d = pathlib.Path(sys.argv[1]); m = json.load(open(d / "manifest.json"))
idx = []
for i, c in enumerate(m["items"]):
    lab = c["label"]["none"][0]; url = c["items"][0]["items"][0]["body"]["id"]
    fn = f"{i:03d}_{re.sub(r'[^A-Za-z0-9]+', '_', lab).strip('_')}.jpg"
    idx.append({"i": i, "label": lab, "url": url, "file": fn})
    out = d / fn
    if out.exists() and out.stat().st_size > 10000: continue
    req = urllib.request.Request(url, headers={"User-Agent": "ScienceAudit/0.1"})
    for attempt in range(3):
        try:
            out.write_bytes(urllib.request.urlopen(req, timeout=120).read()); break
        except Exception as e:
            print("retry", fn, e, flush=True); time.sleep(10)
    print(i, lab, flush=True); time.sleep(1)
json.dump(idx, open(d / "index.json", "w"), indent=1)
print("done")

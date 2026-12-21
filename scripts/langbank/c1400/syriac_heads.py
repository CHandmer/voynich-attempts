"""Fetch only the first 8 KB (HTTP Range) of each Digital Syriac Corpus TEI file to read author/title/date headers."""
import sys, pathlib, json, subprocess, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, UA

d = rawdir("syriac")
heads = d / "heads"
heads.mkdir(exist_ok=True)
tree = json.loads((d / "tree.json").read_text())
for e in tree["tree"]:
    p = e["path"]
    if not (p.startswith("data/tei/") and p.endswith(".xml")):
        continue
    out = heads / pathlib.Path(p).name
    if out.exists() and out.stat().st_size > 0:
        continue
    subprocess.run(["curl", "-sS", "-f", "-A", UA, "-r", "0-8191", "-o", str(out),
                    "https://raw.githubusercontent.com/srophe/syriac-corpus/main/" + p], check=False)
    time.sleep(0.5)
print("done", len(list(heads.iterdir())))

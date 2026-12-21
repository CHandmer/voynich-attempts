"""Run a recognition model over every aligned line image; write data/ocr/site_ocr.json {folio: [[loc, hyp, heldout]]}."""
import sys, json, pathlib, subprocess, tempfile, os, glob
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
model = sys.argv[1]
split = json.load(open(D / "ocr/split/folio_split.json"))
paths = sorted(glob.glob(str(D / "ocr/lines/*.png")))
tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
args = []
for p in paths: args += ["-i", p, str(tmp / (pathlib.Path(p).stem + ".txt"))]
subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", model, "-B", "32"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out = {}
for p in paths:
    st = pathlib.Path(p).stem; pg, loc = st.split("_", 1)
    hyp = " ".join(open(tmp / f"{st}.txt").read().split()).replace(" ", ".")
    out.setdefault(pg, []).append([loc, hyp, split.get(pg) == "test"])
for v in out.values(): v.sort(key=lambda r: int(r[0]) if r[0].isdigit() else 0)
json.dump(out, open(D / "ocr/site_ocr.json", "w"))
print(len(out), "folios", sum(map(len, out.values())), "lines")

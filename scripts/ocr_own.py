"""Own transcription: run our recogniser over EVERY kraken fragment on every scan (data/ocr/frags/*.png, our own
segmentation, no transliteration alignment). -> data/ocr/own_transcription.json {scan: [[frag_id, reading], ...]}
Caveat: the model (v1) was trained on ZL-labelled lines, so it outputs EVA symbols."""
import sys, json, pathlib, subprocess, tempfile, os, glob
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
model = sys.argv[1] if len(sys.argv) > 1 else str(D / "ocr/models/v1/best_0.9517.safetensors")
paths = sorted(glob.glob(str(D / "ocr/frags/*.png")))
tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
args = []
for p in paths: args += ["-i", p, str(tmp / (pathlib.Path(p).stem + ".txt"))]
subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", model, "-B", "32"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out = {}
for p in paths:
    st = pathlib.Path(p).stem; sc, fi = st.split("_")
    out.setdefault(sc, []).append([fi, " ".join(open(tmp / f"{st}.txt").read().split())])
json.dump(out, open(D / "ocr/own_transcription.json", "w"))
print(len(out), "scans", sum(map(len, out.values())), "fragments", sum(len(r[1].split()) for v in out.values() for r in v), "words")

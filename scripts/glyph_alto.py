"""Run our recogniser over every fragment with ALTO output, to get per-character positions (CTC peaks) and confidences.
-> data/glyphs/alto/<frag>.xml"""
import glob, pathlib, subprocess
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; out = D / "glyphs/alto"; out.mkdir(parents=True, exist_ok=True)
paths = sorted(glob.glob(str(D / "ocr/frags/*.png"))); args = []
for p in paths: args += ["-i", p, str(out / (pathlib.Path(p).stem + ".xml"))]
subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "-a", "ocr", "-s", "-m", str(D / "ocr/models/v1/best_0.9517.safetensors"), "-B", "32"],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(len(list(out.glob("*.xml"))), "ALTO files")

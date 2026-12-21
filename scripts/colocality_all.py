"""Registered extension 2026-11-21 (NOTES): co-locality statistic over all comparison languages. -> data/out_colocality_all.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import colocality as CL, multilang_stats as M
prev = json.load(open(R / "data/out_colocality.json")); own = json.load(open(R / "data/ocr/own_transcription.json"))
seq = [len(p) for p in ([w for _, t in own[sc] for w in t.split() if w and "?" not in w] for sc in sorted(own)) if len(p) >= 60]
C = M.corpora(10 ** 9); OUT = {}
for k, w in C.items():
    w = [x for x in w if x][:35000]
    if len(w) < 30000: print("skip (short)", k, len(w)); continue
    pg, i = [], 0
    while i < len(w): n = seq[len(pg) % len(seq)]; pg.append(w[i:i + n]); i += n
    OUT[k] = CL.analyse(pg, k[:34])
zs = {k: o["z"][">=3"] for k, o in OUT.items()}; lo = min(zs.values())
valid = sum(z > 3 for z in zs.values()) >= 0.75 * len(zs) and prev["G2 self-citation"]["z"][">=3"] < 2
a, b = prev["VMS own A"]["z"][">=3"], prev["VMS own B"]["z"][">=3"]
print(f"languages {len(zs)}: z(>=3) range {lo:.1f} .. {max(zs.values()):.1f}; share > 3: {sum(z > 3 for z in zs.values()) / len(zs):.2f}; controls valid: {valid}")
print(f"VMS A {a:.1f}, B {b:.1f}: outside the language range: {valid and a < lo and b < lo}")
json.dump(dict(langs=OUT, valid=valid, outside=bool(valid and a < lo and b < lo), lang_min=lo), open(R / "data/out_colocality_all.json", "w"), indent=1)

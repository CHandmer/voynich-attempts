"""Integrity check of manifest_extra_c1400.jsonl against files in text/extra (c1400_* only)."""
import sys, pathlib, json, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import MAN, LB, OUT, GENRES, CAP

KEYS = ["id", "file", "iso3", "language", "work", "date", "period", "genre", "source_url", "licence", "private_only", "words", "sha256", "notes"]
recs = [json.loads(l) for l in MAN.read_text(encoding="utf-8").splitlines() if l.strip()]
bad = 0
ids = [r["id"] for r in recs]
if len(ids) != len(set(ids)):
    print("DUPLICATE IDS"); bad += 1
files = set()
for r in recs:
    miss = [k for k in KEYS if k not in r]
    fn = LB / r["file"]; files.add(fn.name)
    probs = []
    if miss: probs.append(f"missing keys {miss}")
    if r.get("genre") not in GENRES: probs.append("bad genre")
    if r.get("period") != "historical": probs.append("period")
    if not isinstance(r.get("private_only"), bool): probs.append("private_only type")
    if r["id"] != "extra:" + fn.stem: probs.append("id/file mismatch")
    if not fn.exists():
        probs.append("FILE MISSING")
    else:
        b = fn.read_bytes(); t = b.decode("utf-8")
        if hashlib.sha256(b).hexdigest() != r["sha256"]: probs.append("sha256 mismatch")
        if len(t.split()) != r["words"]: probs.append(f"words {r['words']} != {len(t.split())}")
        if len(t.split()) > CAP: probs.append("over cap")
        if len(t.split()) < 500: probs.append(f"small ({len(t.split())})")
    if probs:
        bad += 1; print(r["id"], "; ".join(probs))
orphans = sorted(p.name for p in OUT.glob("c1400_*.txt") if p.name not in files)
if orphans:
    print("ORPHAN FILES (no manifest line):", orphans); bad += 1
print(f"{len(recs)} records, {sum(r['words'] for r in recs)} words, {bad} problems")

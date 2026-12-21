"""Verify manifest_extra.jsonl against the files: sha256, word count, digit/Latin-script stats; print a summary table."""
import json, hashlib, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import LB, MAN
rows = [json.loads(l) for l in MAN.read_text(encoding="utf-8").splitlines() if l.strip()]
ids = [r["id"] for r in rows]
assert len(ids) == len(set(ids)), "duplicate ids"
for r in rows:
    f = LB / r["file"]
    b = f.read_bytes(); t = b.decode("utf-8")
    ok = hashlib.sha256(b).hexdigest() == r["sha256"] and len(t.split()) == r["words"]
    dig = sum(c.isdigit() for c in t) / max(1, len(t))
    print(f"{r['id']:32s} {r['words']:7d} {r['genre']:9s} {r['period']:10s} priv={str(r['private_only'])[0]} ok={ok} digits={dig:.4f} lines={t.count(chr(10))}")
print(len(rows), "rows")

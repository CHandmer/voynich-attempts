"""QC for c1400 langbank files: script composition, digit-line share, top tokens, sample lines, Latin-line share.
Usage: qc.py [glob-substring ...]  (default: all files in manifest_extra_c1400.jsonl)."""
import sys, pathlib, json, re, random, collections, unicodedata
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import MAN, LB, is_latin


def script_of(c):
    try:
        n = unicodedata.name(c)
    except ValueError:
        return "?"
    return n.split()[0]


def qc(rec, nsample=4):
    p = LB / rec["file"]
    t = p.read_text(encoding="utf-8")
    lines = t.splitlines()
    letters = [c for c in t if c.isalpha()]
    sc = collections.Counter(script_of(c) for c in letters)
    tot = max(1, len(letters))
    digit = sum(bool(re.search(r"\d", l)) for l in lines) / max(1, len(lines))
    lat = sum(is_latin(l, 0.5, 4) for l in lines) / max(1, len(lines))
    toks = collections.Counter(w.lower() for w in re.findall(r"[^\W\d_]+", t))
    nonchar = collections.Counter(c for c in t if not c.isalnum() and not c.isspace())
    print(f"=== {rec['id']}  words={rec['words']} lines={len(lines)} digit_lines={digit:.3f} latin_lines={lat:.3f}")
    print("  scripts:", ", ".join(f"{k}:{v/tot:.3f}" for k, v in sc.most_common(4)))
    print("  punct:", " ".join(f"{k}{v}" for k, v in nonchar.most_common(15)))
    print("  top:", " ".join(w for w, _ in toks.most_common(40)))
    rnd = random.Random(0)
    n = len(lines)
    for lab, lo, hi in (("head", 0, n // 10 + 1), ("mid", n // 2 - n // 20, n // 2 + n // 20 + 1), ("tail", n - n // 10 - 1, n)):
        cand = lines[max(0, lo):max(lo + 1, hi)]
        for l in rnd.sample(cand, min(2, len(cand))):
            print(f"  [{lab}] {l[:160]}")


if __name__ == "__main__":
    recs = [json.loads(l) for l in MAN.read_text(encoding="utf-8").splitlines() if l.strip()]
    pats = sys.argv[1:]
    for r in recs:
        if not pats or any(s in r["id"] for s in pats):
            qc(r)

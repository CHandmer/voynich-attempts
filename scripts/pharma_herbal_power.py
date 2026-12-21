"""Power check (before any real pairing) for the pharma-label -> herbal-page test. Items = (label word, matched herbal page). Statistic H = number
of items whose label (>= 4 glyphs) occurs in the matched herbal page's own-OCR text within edit distance <= 1. Null: permute the herbal-page
assignment across items (keeps label and page word frequencies). Synthetic power: random herbal pages as 'true' matches, real pharma-label-like
words (own-OCR labels on pharma pages) as labels; plant a fraction f of items whose label is a random >=4-glyph word of the matched page, and a
match error rate e (matched page replaced by a random herbal page). -> data/out_pharma_herbal_power.json"""
import sys, json, re, random, pathlib, numpy as np
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
own = json.load(open(D / "ocr/own_transcription.json")); P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
herb = {int(s): [w for _, t in rows for w in re.split(r"[.\s,]+", t) if w and "?" not in w] for s, rows in own.items() if P.get(int(s), {}).get("section") == "herbal"}
herb = {k: v for k, v in herb.items() if len(v) >= 20}; HP = sorted(herb); HS = {k: set(v) for k, v in herb.items()}   # was >= 30; lowered to 20 (2026-11-19) so f38r (25 words) can enter; HP = sorted(herb); HS = {k: set(v) for k, v in herb.items()}
LAB = [w for l in json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/dev/null")) for w in l["word"].split(".") if len(w) >= 4] if len(sys.argv) > 1 else []
import math
from collections import Counter
DF = Counter(w for k in HP for w in HS[k])            # number of herbal pages containing each word
def hit(w, page): return math.log(len(HP) / DF[w]) if w in HS[page] else 0.0     # exact match, weighted by rarity (idf)
def H(items): return sum(hit(w, p) for w, p in items)
NAMES = {k: [w for w in HS[k] if len(w) >= 4 and DF[w] <= 3] for k in HP}       # page-specific words: candidate plant names
def test(items, nperm=400, rng=None):
    h = H(items); ws = [w for w, _ in items]; ps = [p for _, p in items]; null = []
    for _ in range(nperm): q = ps[:]; rng.shuffle(q); null.append(H(list(zip(ws, q))))
    return h, (1 + sum(x >= h for x in null)) / (nperm + 1), float(np.mean(null))
if __name__ == "__main__":
    rng = random.Random(0); out = {}
    print("herbal pages", len(HP), "label words >=4", len(LAB))
    for N in (20, 40, 80):
        for f in (0.0, 0.1, 0.2, 0.4):
            for e in (0.0, 0.5):
                ps = []; base = []
                for rep in range(100):
                    items = []
                    for k in range(N):
                        true = rng.choice([k for k in HP if NAMES[k]]); w = rng.choice(NAMES[true]) if rng.random() < f else rng.choice(LAB)
                        items.append((w, rng.choice(HP) if rng.random() < e else true))
                    h, p, m = test(items, 200, rng); ps.append(p); base.append(m / N)
                pw = float(np.mean(np.array(ps) < 0.05)); out[f"N{N}_f{f}_e{e}"] = dict(power=pw, null_hit_rate=float(np.mean(base)))
                print(f"N={N:3d} planted f={f:.1f} mismatch e={e:.1f}: power {pw:.2f}  (null score/item {np.mean(base):.3f})", flush=True)
    json.dump(out, open(D / "out_pharma_herbal_power.json", "w"), indent=1)

"""Held-out test of Hromada (2021) published Slavic keys (registered NOTES 2026-12-02 before running on held-out labels).
Keys (Table 1, fitness-240 rows) map EVA a c d e f g h i k l m n o p q r s t y on REVERSED tokens; fitness = total EVA length of distinct
tokens whose transcription is in the crib (his List 2). Step 1 (validation of our transcription of the key): reproduce fitness 240 on his
calendar.uniq. Step 2 (held-out): Takahashi label types (L* lines) outside f70v2-f73v and not in calendar.uniq, restricted to tokens using
only the 19 letters; statistic = fitness and share of types hit; null = 10,000 random permutations of the key's 19 output values (same letters,
reassigned) and 10,000 keys drawn i.i.d. from the crib's letter frequencies. Transfers if held-out fitness > 99th percentile of BOTH nulls.
Also reported: in-sample (calendar) fitness under the same nulls, i.e. what fitting buys. -> data/out_hromada_test.json"""
import sys, json, random, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
C = pathlib.Path("data/hromada_cribs")
EVA = "acdefghiklmnopqrsty"
KEYS = {"run5 (fitness 240)": "iktnakflklmeajgrina", "run10 (fitness 240)": "istnsknlklmeajIrina"}
crib = {l.strip() for l in open(C / "slavic_extended.crib", encoding="utf-8") if l.strip()}
cal = [l.strip() for l in open(C / "calendar.uniq") if l.strip()]
def fitness(tokens, key):
    m = dict(zip(EVA, key)); hit = {t for t in tokens if "".join(m.get(c, c) for c in t[::-1]) in crib}; return sum(map(len, hit)), len(hit)
def zodiac(page):
    import re
    m = re.match(r"f(\d+)([rv])(\d*)", page); n = int(m.group(1)); return (n, m.group(2)) >= (70, "v") and n <= 73
held = set()
for l in parse(R / "data/raw/IT2a-n.txt"):
    if l.ltype.startswith("L") and not zodiac(l.page):
        for w in l.words:
            if w and set(w) <= set(EVA) and "?" not in w and w not in cal: held.add(w)
held = sorted(held); lf = Counter(c for w in crib for c in w.lower()); letters, p = zip(*lf.items()); p = np.array(p, float) / sum(p)
def _main():
  global res
  rng = random.Random(0); nr = np.random.default_rng(0); res = dict(n_calendar=len(cal), n_heldout=len(held), crib=len(crib))
  for name, key in KEYS.items():
      fc, hc = fitness(cal, key); fh, hh = fitness(held, key)
      perm = [fitness(held, "".join(rng.sample(key, len(key))))[0] for _ in range(10000)]
      iid = [fitness(held, "".join(nr.choice(letters, len(key), p=p)))[0] for _ in range(10000)]
      permc = [fitness(cal, "".join(rng.sample(key, len(key))))[0] for _ in range(2000)]
      r = dict(calendar_fitness=fc, calendar_hits=hc, heldout_fitness=fh, heldout_hits=hh, heldout_hit_share=hh / len(held),
               perm_p99=float(np.percentile(perm, 99)), perm_mean=float(np.mean(perm)), p_perm=float(np.mean([x >= fh for x in perm])),
               iid_p99=float(np.percentile(iid, 99)), iid_mean=float(np.mean(iid)), p_iid=float(np.mean([x >= fh for x in iid])),
               calendar_perm_mean=float(np.mean(permc)), calendar_perm_p99=float(np.percentile(permc, 99)))
      r["transfers"] = bool(fh > r["perm_p99"] and fh > r["iid_p99"]); res[name] = r; print(name, json.dumps(r), flush=True)
  json.dump(res, open(R / "data/out_hromada_test.json", "w"), indent=1)

if __name__ == "__main__": _main()

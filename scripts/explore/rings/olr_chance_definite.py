"""Chance check: how often do single-letter words o, l, r appear as 'o l r' (consecutive) under within-line word shuffles? -> printed + reports/olr_chance_definite_spaces.json"""
import re, random, json, pathlib
R = pathlib.Path(__file__).resolve().parents[3]
lines = []
for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"<(f\w+)\.(\d+),[@+*=&~]?(\w)\w?>\s*(.*)", line)
    if not m or m.group(1) == "f57v": continue
    body = re.sub(r"<[^>]*>", "", m.group(4)); body = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", body); body = re.sub(r"[{}'!*%$]", "", body)
    w = [t for t in body.replace(",", "").split(".") if t]
    if len(w) >= 3: lines.append(w)
def count(ls):
    olr = run3 = 0
    for w in ls:
        for a, b, c in zip(w, w[1:], w[2:]):
            if (a, b, c) == ("o", "l", "r"): olr += 1
            if len(a) == len(b) == len(c) == 1: run3 += 1
    return olr, run3
obs = count(lines); rng = random.Random(1); sims = []
for _ in range(2000):
    sh = [rng.sample(w, len(w)) for w in lines]; sims.append(count(sh))
p_olr = (sum(s[0] >= obs[0] for s in sims) + 1) / 2001; p_run = (sum(s[1] >= obs[1] for s in sims) + 1) / 2001
res = dict(observed_olr=obs[0], observed_run3=obs[1], mean_olr_null=sum(s[0] for s in sims) / len(sims), mean_run3_null=sum(s[1] for s in sims) / len(sims), p_olr=p_olr, p_run3=p_run)
json.dump(res, open(R / "reports/olr_chance_definite_spaces.json", "w"), indent=1); print(res)

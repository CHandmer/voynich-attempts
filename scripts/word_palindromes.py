"""Casey 2026-12-18: word sequences that occur both forwards and backwards. Running paragraph text per page (ZL, external), words with
no ? or rare codes. For n = 2..6, count distinct n-grams g (not equal to its own reversal) such that reversed(g) also occurs; also count
true palindromes (g == reversed(g), e.g. "a b a"). Null: words shuffled within each page (20 draws). English control: same token count
from pg25261. -> reports/word_palindromes.json"""
import re, json, random, pathlib
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]
pages = {}
for line in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"<(f\w+)\.(\w+),[@+=*]?P\w*>\s+(.*)", line.rstrip())
    if not m: continue
    t = re.sub(r"<![^>]*>|<[^>]*>", ".", m.group(3)); t = re.sub(r"\[([^:\]]*)[^\]]*\]", r"\1", t); t = re.sub(r"[{}']", "", t)
    ws = [w for w in re.split(r"[.,\s]+", t) if w]
    pages.setdefault(m.group(1), []).append([w for w in ws if re.fullmatch(r"[a-z]+", w)])
def runs(pg):  # running text per page; a dropped word breaks nothing here (kept simple)
    return [[w for L in Ls for w in L] for Ls in pg.values()]
def count(docs, N=range(2, 7)):
    out = {}
    for n in N:
        grams = Counter(tuple(d[i:i + n]) for d in docs for i in range(len(d) - n + 1))
        pos = {}
        for k, d in enumerate(docs):
            for i in range(len(d) - n + 1): pos.setdefault(tuple(d[i:i + n]), []).append((k, i))
        # a forward/backward pair counts only if some forward and some backward occurrence do not overlap
        # (inside a palindrome "a b c b a", "a b c b" and "b c b a" overlap and are not a separate find)
        pairs = {g for g in grams if g != g[::-1] and g[::-1] in grams and any(k1 != k2 or abs(i1 - i2) >= n for k1, i1 in pos[g] for k2, i2 in pos[g[::-1]])}
        pal = [g for g in grams if g == g[::-1] and len(set(g)) > 1]
        out.setdefault("rep", {})[n] = sum(any(g[i] == g[i + 1] for i in range(n - 1)) for g in pal)
        out[n] = dict(reversible=len(pairs) // 2, palindromes=len(pal), ex=sorted(pairs, key=lambda g: -grams[g] * grams[g[::-1]])[:6], pal_ex=pal[:6])
    return out
V = runs(pages); ntok = sum(map(len, V))
obs = count(V)
random.seed(408); nulls = []
for _ in range(20):
    S = [random.sample(d, len(d)) for d in V]; nulls.append(count(S))
eng = re.findall(r"[a-z]+", open(R / "data/corpora/pg25261.txt", encoding="utf-8", errors="ignore").read().lower())
eng = eng[len(eng) // 10: len(eng) // 10 + ntok]; E = [eng[i:i + 180] for i in range(0, len(eng), 180)]
eobs = count(E); es = []
for _ in range(20): es.append(count([random.sample(d, len(d)) for d in E]))
res = {}
for n in range(2, 7):
    m = lambda L, k: sum(x[n][k] for x in L) / len(L)
    res[n] = dict(vms=obs[n]["reversible"], vms_null=m(nulls, "reversible"), vms_pal=obs[n]["palindromes"], vms_pal_null=m(nulls, "palindromes"), vms_pal_with_repeat=obs["rep"].get(n, 0),
                  eng=eobs[n]["reversible"], eng_null=m(es, "reversible"), eng_pal=eobs[n]["palindromes"],
                  vms_ex=[" ".join(g) + "  <->  " + " ".join(g[::-1]) for g in obs[n]["ex"]], vms_pal_ex=[" ".join(g) for g in obs[n]["pal_ex"]],
                  eng_ex=[" ".join(g) for g in eobs[n]["ex"][:3]])
json.dump(dict(tokens=ntok, by_n=res), open(R / "reports/word_palindromes.json", "w"), indent=1)
print("tokens", ntok)
for n, r in res.items(): print(n, {k: v for k, v in r.items() if not k.endswith("ex")}); print("   ", r["vms_ex"][:4], r["vms_pal_ex"][:3], "| eng", r["eng_ex"][:2])

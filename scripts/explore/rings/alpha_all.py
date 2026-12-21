"""Registered 2026-12-09 (NOTES): f57v ring 3 as the first 17 letters of every reference alphabet (128 corpora + 8 numeral orders).
Spearman rho between VMS running-text counts of ring-3 signs and the corpus's letter counts; look-elsewhere p over all alphabets. -> reports/alpha_all.json"""
import re, json, collections, pathlib, unicodedata
import numpy as np
from scipy.stats import rankdata
import alpha_numerals as AN   # VMS counts, the 8 numeral-order alphabets, corpus readers
R = AN.R; C = AN.C
POS = AN.POS_USED
HIJAI = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
PERSIAN = list("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی")
ARFOLD = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ك": "ك"}
FAFOLD = {"أ": "ا", "إ": "ا", "آ": "ا", "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه"}
HEBFOLD = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}

def script_of(text):
    c = collections.Counter(unicodedata.name(ch, "?").split()[0] for ch in text[:300000] if ch.isalpha())
    return c.most_common(1)[0][0] if c else "?"

def alphabet(text, name):
    sc = script_of(text)
    if sc in ("CJK", "HIRAGANA", "KATAKANA"): return sc, None, None
    if sc == "ARABIC":
        fa = name.lower().startswith(("farsi", "fas"))
        t = text
        for a, b in (FAFOLD if fa else ARFOLD).items(): t = t.replace(a, b)
        cnt = collections.Counter(t); order = PERSIAN if fa else HIJAI
        letters = [ch for ch in order if cnt[ch] / max(1, sum(cnt[x] for x in order)) >= 1e-4][:17]
        return sc, letters, [cnt[ch] for ch in letters]
    if sc == "ETHIOPIC":
        fam = collections.Counter((ord(ch) - 0x1200) // 8 for ch in text if 0x1200 <= ord(ch) < 0x1380 and ch.isalpha())
        tot = sum(fam.values()); keys = [k for k in sorted(fam) if fam[k] / tot >= 1e-4][:17]
        return sc, [chr(0x1200 + 8 * k) for k in keys], [fam[k] for k in keys]
    t = unicodedata.normalize("NFD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.upper() if sc == "CHEROKEE" else t.lower()
    if sc == "HEBREW":
        for a, b in HEBFOLD.items(): t = t.replace(a, b)
    if sc == "SYRIAC": t = t.replace("ܤ", "ܣ")
    if sc == "GREEK": t = t.replace("ς", "σ")
    cnt = collections.Counter(ch for ch in t if ch.isalpha() and unicodedata.name(ch, "?").split()[0] == sc)
    if sc == "LATIN": cnt = collections.Counter({k: v for k, v in cnt.items() if "a" <= k <= "z"})
    if sc == "CYRILLIC": cnt = collections.Counter({k: v for k, v in cnt.items() if "а" <= k <= "я"})
    tot = sum(cnt.values())
    letters = [ch for ch in sorted(cnt) if cnt[ch] / tot >= 1e-4][:17]
    return sc, letters, [cnt[ch] for ch in letters]

def corpora():
    for f in sorted((C / "bible/raw").glob("*.xml")):
        yield "bible:" + f.stem, lambda f=f: AN.bible(f.stem)
    for f in sorted((C / "medieval").glob("*.txt")):
        yield "medieval:" + f.stem, lambda f=f: open(f, encoding="utf-8", errors="replace").read()

def main():
    rows = []
    for name, get in corpora():
        try: text = get()
        except Exception as e: rows.append(dict(name=name, skip=str(e))); continue
        if len(text) < 20000: rows.append(dict(name=name, skip="too short")); continue
        sc, letters, counts = alphabet(text, name.split(":")[1])
        if letters is None or len(letters) < 17: rows.append(dict(name=name, script=sc, skip="not alphabetic / fewer than 17 letters")); continue
        rows.append(dict(name=name, script=sc, letters="".join(letters), counts=counts))
    for k, (alpha, fold) in AN.A.items():   # the 8 numeral-order alphabets
        cs = [AN.letters(f(), alpha, fold) for f in AN.CORP[k]]
        rows.append(dict(name="numeral order:" + k, script="numeral", letters="".join(a or "-" for a in alpha), counts=np.sum(cs, axis=0).tolist()))
    use = [r for r in rows if "counts" in r]
    # gate: same-language corpus pairs (alphabets compared on letters they share, by letter identity)
    gate = {}
    byname = {r["name"]: r for r in use}
    for a, b in [("bible:Latin", "medieval:lat_med_herbal"), ("bible:Greek", "medieval:grc"), ("bible:Hebrew", "medieval:heb_med"),
                 ("bible:Arabic", "medieval:ara_cla"), ("bible:English", "bible:English-WEB")]:
        if a in byname and b in byname:
            A1 = dict(zip(byname[a]["letters"], byname[a]["counts"])); B1 = dict(zip(byname[b]["letters"], byname[b]["counts"]))
            common = [x for x in A1 if x in B1]
            gate[f"{a} vs {b}"] = round(float(np.corrcoef(rankdata([A1[x] for x in common]), rankdata([B1[x] for x in common]))[0, 1]), 3)
    M = np.array([[r["counts"][p - 1] for p in POS] for r in use], dtype=float)
    Z = np.apply_along_axis(rankdata, 1, M); Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    out = dict(gate=gate, n_alphabets=len(use), skipped=[(r["name"], r.get("script", ""), r["skip"]) for r in rows if "skip" in r], results={})
    rng = np.random.default_rng(1)
    for src, path in [("ZL", R / "data/raw/ZL3b-n.txt"), ("Takahashi", R / "data/raw/IT2a-n.txt")]:
        v = AN.vms_counts(path); x = rankdata([v[p] for p in POS]); xz = (x - x.mean()) / x.std()
        rho = Z @ xz / len(POS); order = np.argsort(-rho); best = rho[order[0]]
        ge = 0; NP = 100000
        for i in range(0, NP, 10000):
            P = np.array([rng.permutation(xz) for _ in range(10000)])
            ge += int(((P @ Z.T / len(POS)).max(1) >= best - 1e-12).sum())
        out["results"][src] = dict(best=use[order[0]]["name"], best_rho=round(float(best), 3), p_max=(ge + 1) / (NP + 1),
                                   top10=[(use[j]["name"], use[j]["letters"], round(float(rho[j]), 3)) for j in order[:10]],
                                   bottom3=[(use[j]["name"], round(float(rho[j]), 3)) for j in order[-3:]],
                                   median_rho=round(float(np.median(rho)), 3), all={use[j]["name"]: round(float(rho[j]), 3) for j in order})
    json.dump(out, open(R / "reports/alpha_all.json", "w"), indent=1, ensure_ascii=False)
    print("alphabets", len(use), "skipped", len(out["skipped"])); print("gate", gate)
    for s, r in out["results"].items():
        print(s, "best", r["best"], r["best_rho"], "p_max", r["p_max"], "median", r["median_rho"])
        for t in r["top10"]: print("   ", t)
if __name__ == "__main__": main()

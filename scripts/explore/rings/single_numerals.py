"""Registered 2026-12-09 (NOTES): are single-letter words numerals? Test 1 magnitude profile vs Latin control; Test 2 positional baseline;
Test 3 acrophonic equality structure against 32 languages. -> reports/single_numerals.json"""
import re, json, collections, pathlib, unicodedata
R = pathlib.Path(__file__).resolve().parents[3]
LISTS = {"f57v", "f66r", "f49v", "f76r", "f69r", "f75v"}
KEY = {"o": 1, "l": 2, "d": 3, "r": 4, "v": 5, "x": 6, "k": 7, "m": 8, "f": 9, "p": 9, "t": 11, "y": 15, "c": 16}

def vms(path, definite=True):
    tot, init, fin, alone, nw = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"<(f\w+)\.(\d+),[^>]*>\s*(.*)", line)
        if not m or m.group(1) in LISTS: continue
        b = re.sub(r"<[^>]*>", "", m.group(3)); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$?]", "", b)
        if definite: b = b.replace(",", "")
        for w in re.split(r"[.,\s]", b):
            u = [x.rstrip(";") for x in re.findall(r"@\d+;|[a-zA-Z]", w)]
            if not u: continue
            nw += 1; tot.update(u)
            if len(u) == 1: alone[u[0]] += 1
            else: init[u[0]] += 1; fin[u[-1]] += 1
    return dict(tot=tot, init=init, fin=fin, alone=alone, nw=nw)

# ---- Test 1: Latin control, number words 1-10
FORMS = {1: "unus una unum unius uni uno unam unae unorum unarum unis unos unas", 2: "duo duae duorum duarum duobus duabus duos duas",
         3: "tres tria trium tribus", 4: "quattuor quatuor", 5: "quinque", 6: "sex", 7: "septem", 8: "octo", 9: "novem", 10: "decem"}
def latin_counts():
    c = collections.Counter()
    for f in ["data/corpora/pliny_norm.txt", "data/corpora/medieval/lat_med_herbal.txt"]:
        t = open(R / f, encoding="utf-8", errors="replace").read().lower().replace("v", "u").replace("j", "i")
        words = collections.Counter(re.findall(r"[a-z]+", t))
        for n, fs in FORMS.items():
            c[n] += sum(words[x.replace("v", "u")] for x in fs.split())
    return c

def test1(d, lat):
    a = d["alone"]; obs = {n: sum(a[g] for g, v in KEY.items() if v == n) for n in range(1, 11)}
    obs[10] = 0  # the joined 10 sign never stands alone outside the list pages (checked: @169 alone only on f66r)
    n14 = sum(obs[n] for n in (1, 2, 3, 4)); n510 = obs[5] + obs[10]
    p = (lat[5] + lat[10]) / sum(lat[n] for n in (1, 2, 3, 4, 5, 10))
    from math import comb
    N = n14 + n510; P = sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(n510 + 1))
    return dict(observed=obs, latin=dict(lat), share_5_10_latin=round(p, 4), n_1to4=n14, n_5and10=n510, expected_5and10=round(N * p, 1), p_at_most_observed=P)

# ---- Test 2: positional baseline
def test2(d):
    W = sum(d["init"].values()); pi = {g: d["init"][g] / W for g in d["tot"]}; pf = {g: d["fin"][g] / W for g in d["tot"]}
    ref = [g for g in "saenihqg" if g in d["tot"]]
    sc = sum(d["alone"][g] for g in ref) / max(1e-12, sum(pi[g] * pf[g] for g in ref))
    rows = []
    for g in sorted(set(KEY) | set(ref), key=lambda g: -d["alone"][g]):
        e = sc * pi.get(g, 0) * pf.get(g, 0)
        rows.append(dict(g=g, key=KEY.get(g, ""), alone=d["alone"][g], expected=round(e, 1), ratio=round(d["alone"][g] / e, 2) if e > 0.05 else None))
    return rows

# ---- Test 3: acrophonic equality structure
TWELVE = {"Latin": "d", "Tuscan Italian": "d", "Venetian": "d", "Middle French": "d", "Occitan": "d", "Catalan": "d", "Castilian": "d", "Portuguese": "d",
          "Romanian": "d", "Middle High German": "ts", "Middle Low German": "t", "Middle Dutch": "t", "Middle English": "t", "Old Norse": "t", "Old Czech": "d",
          "Polish": "d", "Croatian": "d", "Church Slavonic": "d", "Hungarian": "t", "Lithuanian": "d", "Albanian": "d", "Basque": "h", "Byzantine Greek": "d",
          "Hebrew": "ʃ", "Arabic": "i", "Syriac": "t", "Ottoman Turkish": "o", "Cuman (Kipchak)": "o", "Middle Mongol": "h", "Persian": "d", "Armenian": "e", "Georgian": "t"}
VOW = set("aeiouyæøœɛɔəɪʊʏɐɑɒʌɨʉɯɤøɵeɘ")
def initial(ipa):
    s = unicodedata.normalize("NFD", ipa).lstrip("ˈˌ.ʔ '(")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    for dg in ("ts", "tʃ", "dʒ", "dz", "tɕ", "dʑ", "kʷ"):
        if s.startswith(dg): return dg
    return s[:1]
def test3():
    N = json.load(open(R / "reports/numerals_1_10.json"))["languages"]; out = []
    for L in N:
        ini = {x["n"]: initial(x["ipa"]) for x in L["nums"]}
        first9 = [ini[n] for n in range(1, 10)]; dup = sorted({c for c in first9 if first9.count(c) > 1})
        same_4_12 = TWELVE.get(L["lang"]) is not None and ini[4][:1] == TWELVE[L["lang"]][:1]
        mask = [(1, True)] + [(n, False) for n in (2, 3, 4, 7, 8, 9)]
        vc = sum((ini[n][:1] in VOW) == want for n, want in mask)
        out.append(dict(lang=L["lang"], initials=" ".join(ini[n] for n in range(1, 11)), distinct_1to9=not dup, shared_initials=" ".join(dup),
                        initial_4=ini[4], initial_12=TWELVE.get(L["lang"]), four_twelve_match=same_4_12, survives=(not dup) and same_4_12, vowel_mask_of_7=vc))
    return out

if __name__ == "__main__":
    lat = latin_counts(); res = {}
    for name, path in [("ZL (seen)", "data/raw/ZL3b-n.txt"), ("Takahashi IT2a (replication)", "data/raw/IT2a-n.txt")]:
        d = vms(R / path); res[name] = dict(test1=test1(d, lat), test2=test2(d), words=d["nw"])
    res["test3"] = test3()
    res["summary"] = dict(languages=len(res["test3"]), distinct_1to9=sum(r["distinct_1to9"] for r in res["test3"]),
                          four_twelve=sum(r["four_twelve_match"] for r in res["test3"]), survive=[r["lang"] for r in res["test3"] if r["survives"]],
                          vowel_mask_7of7=[r["lang"] for r in res["test3"] if r["vowel_mask_of_7"] == 7])
    json.dump(res, open(R / "reports/single_numerals.json", "w"), indent=1, ensure_ascii=False, default=str)
    for k in ("ZL (seen)", "Takahashi IT2a (replication)"):
        t = res[k]["test1"]; print(k, "obs", t["observed"], "| 5+10 obs", t["n_5and10"], "exp", t["expected_5and10"], "p", t["p_at_most_observed"])
        print("  ratios", [(r["g"], r["key"], r["alone"], r["expected"], r["ratio"]) for r in res[k]["test2"]][:16])
    print("latin", dict(lat))
    print(res["summary"])
    for r in res["test3"]: print(f'{r["lang"][:20]:20} {r["initials"]:40} distinct={r["distinct_1to9"]} dup={r["shared_initials"]:8} 4/12={r["initial_4"]}/{r["initial_12"]} vmask={r["vowel_mask_of_7"]}')

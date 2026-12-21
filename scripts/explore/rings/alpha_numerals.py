"""Registered 2026-12-09 (NOTES): is f57v ring 3 an alphabet in numeral order, used to write the main text?
P1: Spearman between VMS running-text counts of ring-3 signs and letter frequencies of each alphabet (numeral order). -> reports/alpha_numerals.json"""
import re, json, collections, pathlib, unicodedata, random
import numpy as np
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[3]; C = R / "data/corpora"
LISTS = {"f57v", "f66r", "f49v", "f76r", "f69r", "f75v"}
POS_USED = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

def vms_counts(path):
    c = collections.Counter()
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"<(f\w+)\.(\d+),[^>]*>\s*(.*)", line)
        if not m or m.group(1) in LISTS: continue
        b = re.sub(r"<[^>]*>", "", m.group(3)); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$?.,\s]", " ", b)
        u = [x.rstrip(";") for x in re.findall(r"@\d+;|[a-zA-Z]", b)]
        for i, g in enumerate(u):
            if g == "c" and i + 1 < len(u) and u[i + 1] in ("h", "k", "t", "p", "f"): continue   # c inside ch / bench gallows
            c[g] += 1
    v = {1: c["o"], 2: c["l"], 3: c["d"], 4: c["r"], 5: c["v"], 6: c["x"], 7: c["k"], 8: c["m"], 9: c["f"] + c["p"], 10: c["@169"], 11: c["t"],
         12: None, 13: c["@170"], 14: c["@171"], 15: c["y"], 16: c["c"], 17: c["@172"]}
    return v

def strip(t): return "".join(ch for ch in unicodedata.normalize("NFD", t) if not unicodedata.combining(ch))
def bible(name):
    t = open(C / "bible/raw" / f"{name}.xml", encoding="utf-8", errors="replace").read()
    return " ".join(re.findall(r'<seg id=["\'][^"\']*["\'][^>]*>\s*([^<]*)', t))
def letters(text, alpha, fold=None):
    t = strip(text).lower()
    if fold:
        for a, b in fold.items(): t = t.replace(a, b)
    cnt = collections.Counter(t)
    return [cnt[ch] if ch else 0 for ch in alpha]

A = {  # 17 letters in numeral order (None = letter absent from the corpus orthography: count 0)
 "Latin a-r (f1r)": (list("abcdefghiklmnopqr"), {"j": "i", "v": "u"}),
 "Greek": (["α", "β", "γ", "δ", "ε", None, "ζ", "η", "θ", "ι", "κ", "λ", "μ", "ν", "ξ", "ο", "π"], {"ς": "σ"}),
 "Hebrew": (list("אבגדהוזחטיכלמנסעפ"), {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}),
 "Arabic abjad": (list("ابجدهوزحطيكلمنسعف"), {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}),
 "Syriac": (list("ܐܒܓܕܗܘܙܚܛܝܟܠܡܢܣܥܦ"), {"ܤ": "ܣ"}),
 "Cyrillic numerals": (["а", "в", "г", "д", "е", None, "з", "и", "ф", None, "к", "л", "м", "н", None, "о", "п"], None),
 "Glagolitic order": (["а", "б", "в", "г", "д", "е", "ж", None, "з", "и", None, None, "к", "л", "м", "н", "о"], None),
 "Armenian": (list("աբգդեզէըթժիլխծկհձ"), None),
}
CORP = {
 "Latin a-r (f1r)": [lambda: bible("Latin"), lambda: open(C / "medieval/lat_med_herbal.txt", encoding="utf-8").read()],
 "Greek": [lambda: bible("Greek"), lambda: open(C / "medieval/grc.txt", encoding="utf-8").read()],
 "Hebrew": [lambda: bible("Hebrew"), lambda: open(C / "medieval/heb_med.txt", encoding="utf-8").read()],
 "Arabic abjad": [lambda: bible("Arabic"), lambda: open(C / "medieval/ara_cla.txt", encoding="utf-8").read()],
 "Syriac": [lambda: bible("Syriac-NT")], "Cyrillic numerals": [lambda: bible("Russian")],
 "Glagolitic order": [lambda: bible("Bulgarian")], "Armenian": [lambda: bible("Armenian-PART")],
}
def main():
    out = dict(vms={}, alphabets={}, gate={})
    V = {"ZL": vms_counts(R / "data/raw/ZL3b-n.txt"), "Takahashi": vms_counts(R / "data/raw/IT2a-n.txt")}
    out["vms"] = V
    F = {}
    for k, (alpha, fold) in A.items():
        cs = [letters(f(), alpha, fold) for f in CORP[k]]
        F[k] = np.sum(cs, axis=0).tolist()
        if len(cs) == 2:
            pos = [i for i in range(17) if alpha[i] is not None]
            out["gate"][k] = round(float(spearmanr([cs[0][i] for i in pos], [cs[1][i] for i in pos])[0]), 3)
    def score(vv, pos):
        return {k: float(spearmanr([vv[p] for p in pos], [F[k][p - 1] for p in pos])[0]) for k in A}
    rng = random.Random(1)
    for src, vv in V.items():
        for tag, pos in [("primary (4 and 12 excluded)", POS_USED), ("sensitivity (r at 4)", sorted(POS_USED + [4]))]:
            obs = score(vv, pos); mx = max(obs.values())
            vals = [vv[p] for p in pos]; ge = 0; NP = 100000
            Fm = {k: [F[k][p - 1] for p in pos] for k in A}
            from scipy.stats import rankdata
            Fr = {k: rankdata(v) for k, v in Fm.items()}
            for _ in range(NP):
                rng.shuffle(vals); rv = rankdata(vals)
                best = max(np.corrcoef(rv, Fr[k])[0, 1] for k in A)
                ge += best >= mx - 1e-12
            out["alphabets"][f"{src} {tag}"] = dict(rho={k: round(v, 3) for k, v in obs.items()}, max=round(mx, 3), best=max(obs, key=obs.get), p_max=(ge + 1) / (NP + 1))
    out["letter_freq"] = {k: dict(zip([a or "-" for a in A[k][0]], F[k])) for k in A}
    json.dump(out, open(R / "reports/alpha_numerals.json", "w"), indent=1, ensure_ascii=False)
    print("gate", out["gate"]); print("VMS ZL", V["ZL"]); print("VMS IT", V["Takahashi"])
    for k, v in out["alphabets"].items(): print(k, "| best", v["best"], v["max"], "p_max", round(v["p_max"], 4), "|", v["rho"])
if __name__ == "__main__": main()

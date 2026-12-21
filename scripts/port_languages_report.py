"""Gates, rankings and gazetteer status from data/out_port_languages.json (registered NOTES 2026-11-24).
-> data/out_port_languages_report.json and site/data/ports.json. python -I."""
import sys, json, csv, re, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts")]
import ports_gazetteer as PG
KEYS = ["XC", "XW", "S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11u", "S12u"]
O = json.load(open(D / "out_port_languages.json")); REF, TOL, S = O["ref"], O["tol"], O["s"]; ROWS = O["rows"]; BE = O.get("byear", {})
G1 = [("med:ara_cla", "Arabic"), ("med:dum", "Dutch"), ("med:enm", "English"), ("genre:eng_simples", "English"), ("med:fas_cla", "Farsi"), ("med:fin", "Finnish"),
      ("med:fro", "French"), ("genre:frm_menagier", "French"), ("med:gmh", "German"), ("med:grc", "Greek"), ("med:heb_med", "Hebrew"), ("med:lat_med_herbal", "Latin"),
      ("med:por_old", "Portuguese"), ("med:spa_old", "Spanish"), ("med:ces_old", "Czech"), ("verse:Dante", "Italian")]
G3 = {"mal": "Malayalam", "tel2017": "Telugu", "hin2017": "Hindi", "swhulb": "Swahili-NT", "som": "Somali", "amh": "Amharic", "kanokcv": "Kannada", "npiulb": "Nepali", "myajvb": "Burmese"}
G2_TRANS = [("Swahili-NT", "eb:swhulb", "eb:swhonen"), ("Arabic", "eb:arb-vd", "eb:arbnav"), ("eb:mal", "eb:mal2015"), ("eb:ben2006", "eb:benirv")]
G2_SPLIT = ["Latin", "English", "German", "Turkish", "Hindi", "Arabic", "Swahili-NT", "Malayalam", "Indonesian", "Russian"]
def dist(a, b): return float(np.sqrt(np.mean([((a[k] - b[k]) / S[k]) ** 2 for k in KEYS])))
def ins(st): return [k for k in KEYS if abs(st[k] - REF[k]) <= TOL[k]]
aw = {k: v["aw"] for k, v in ROWS.items() if "aw" in v}
roster = [k for k in aw if ":" not in k]
# names for eBible rows
idx = {r["translationId"]: r for r in csv.DictReader(open(D / "downloads/ebible_index/translations.csv", encoding="utf-8-sig"))}
WN = {"si": "Sinhala", "ka": "Georgian", "xmf": "Mingrelian", "ab": "Abkhaz", "ady": "Adyghe", "kbd": "Kabardian", "os": "Ossetian", "ce": "Chechen", "crh": "Crimean Tatar",
      "tt": "Volga Tatar", "kk": "Kazakh", "uz": "Uzbek", "mn": "Mongolian", "ms": "Malay", "jv": "Javanese", "su": "Sundanese", "ace": "Acehnese", "min": "Minangkabau",
      "ban": "Balinese", "mt": "Maltese", "sc": "Sardinian", "gom": "Konkani", "tcy": "Tulu", "sd": "Sindhi", "ps": "Pashto", "ti": "Tigrinya", "dv": "Dhivehi", "bh": "Bhojpuri",
      "sat": "Santali", "sa": "Sanskrit", "pi": "Pali", "lad": "Ladino", "ckb": "Kurdish (Sorani)", "ku": "Kurdish (Kurmanji)", "kab": "Kabyle", "wo": "Wolof", "so": "Somali",
      "mi": "Maori", "ta": "Tamil", "tr": "Turkish", "ar": "Arabic", "ml": "Malayalam", "hi": "Hindi"}
MN = {"med:ara_cla": "Classical Arabic (Muqaddima)", "med:dum": "Middle Dutch", "med:enm": "Middle English", "genre:eng_simples": "English herbal (simples)", "med:fas_cla": "Classical Persian",
      "med:fin": "Finnish", "med:fro": "Old French", "genre:frm_menagier": "Middle French (Ménagier)", "med:gmh": "Middle High German", "med:grc": "Greek (Dioscorides)",
      "med:heb_med": "Medieval Hebrew", "med:heb_med_pd": "Medieval Hebrew (pd)", "med:lat_med_herbal": "Latin herbal", "med:por_old": "Old Portuguese", "med:spa_old": "Old Spanish",
      "med:ces_old": "Old Czech (Dalimil)", "verse:Dante": "Italian (Dante)", "med:cat_med": "Old Catalan (Desclot)", "med:non": "Old Norse", "med:oci_old": "Old Occitan",
      "med:yid": "Old Yiddish", "genre:cat_coch": "Catalan cookery"}
def label(k):
    if k.startswith("eb:"): r = idx.get(k[3:], {}); return f"{r.get('languageNameInEnglish', k[3:])} (Bible, {k[3:]})"
    if k.startswith("wiki:"): return f"{WN.get(k[5:], k[5:])} (Wikipedia)"
    if k in MN: return MN[k]
    return f"{k.replace('-NT', '').replace('-PART', '').replace('-tok', '')} (Bible)"
india = [k for k in aw if k.startswith("eb:") and re.search(r"\bIndia\b", idx.get(k[3:], {}).get("description", ""))]
# ---- G1
g1 = []
for t, own in G1:
    if t not in aw or own not in aw: g1.append(dict(target=t, own=own, rank=None)); continue
    order = sorted(roster, key=lambda k: dist(aw[k], aw[t])); g1.append(dict(target=t, own=own, rank=order.index(own) + 1, top3=order[:3]))
g1_pass = sum(1 for g in g1 if g["rank"] and g["rank"] <= 10) >= 8
# ---- G2
pairs = [(a, "split") for a in G2_SPLIT if a in ROWS and "aw2" in ROWS[a]]; floorv = [dist(ROWS[a]["aw"], ROWS[a]["aw2"]) for a, _ in pairs]; trans = []
for tup in G2_TRANS:
    for i, a in enumerate(tup):
        for b in tup[i + 1:]:
            if a in aw and b in aw: trans.append((a, b, dist(aw[a], aw[b])))
allf = floorv + [x for _, _, x in trans]; floor = float(np.percentile(allf, 90))
# ---- G3
g3 = {e: (dist(aw["eb:" + e], aw[r]) if "eb:" + e in aw and r in aw else None) for e, r in G3.items()}; g3_pass = sum(1 for v in g3.values() if v is not None and v <= floor) >= 6
# ---- rows
def row(k):
    st = aw[k]; r = dict(key=k, label=label(k), words=ROWS[k]["words"], D=dist(st, REF), inside=len(ins(st)), z={x: (st[x] - REF[x]) / S[x] for x in KEYS}, XW=st["XW"])
    b = BE.get(k)
    if b: r.update(byear_D=dist(b["held"], REF), byear_in=len(b["held_in"]), byear_best=b["best"], byear_XW=b["held"]["XW"])
    return r
table = sorted((row(k) for k in aw), key=lambda r: r["D"])
ctrl = {k: dict(D=dist(v, REF), inside=len(ins(v)), XW=v["XW"]) for k, v in O["controls"].items()}
unsc = {k: v.get("unscorable") or v.get("error") for k, v in ROWS.items() if "aw" not in v}
leads = [r["label"] for r in table if r["inside"] >= 7 or r.get("byear_in", 0) >= 7]
# ---- gazetteer status
byk = {r["key"]: r for r in table}
def lstat(lang):
    ks = india if PG.LANG.get(lang) == "EB_INDIA" else PG.LANG.get(lang, [])
    have = [byk[k] for k in ks if k in byk]
    if not ks: return dict(lang=lang, status="no corpus")
    if not have: return dict(lang=lang, status="not scorable or missing", keys=ks)
    b = min(have, key=lambda r: r["D"]); be = [r for r in have if "byear_D" in r]
    out = dict(lang=lang, status="scored", best=b["label"], D=b["D"], inside=b["inside"], n=len(have))
    if be: bb = min(be, key=lambda r: r["byear_D"]); out.update(byear_D=bb["byear_D"], byear_in=bb["byear_in"])
    return out
langs = sorted({l for p in PG.PORTS for l in p[5]}); LS = {l: lstat(l) for l in langs}
ports = [dict(port=p[0], region=p[1], evidence=p[2], presence=p[3], source=p[4], langs=[LS[l] for l in p[5]]) for p in PG.PORTS]
rep = dict(gate=dict(G1=g1, G1_pass=g1_pass, G2_floor=floor, G2_split=dict(zip([a for a, _ in pairs], floorv)), G2_trans=trans, G3=g3, G3_pass=g3_pass),
           table=table, controls=ctrl, unscorable=unsc, leads=leads, langs=LS, ports=ports, s=S, ref=REF, tol=TOL, india=india)
json.dump(rep, open(D / "out_port_languages_report.json", "w"), indent=1, default=float, ensure_ascii=False)
print("G1", [(g["own"], g["rank"]) for g in g1], "pass", g1_pass); print("G2 floor", round(floor, 3), "split", [round(x, 2) for x in floorv], "trans", [(a, b, round(x, 2)) for a, b, x in trans])
print("G3", {k: (None if v is None else round(v, 2)) for k, v in g3.items()}, "pass", g3_pass)
print("controls", {k: (round(v["D"], 2), v["inside"]) for k, v in ctrl.items()})
print("leads", leads, "| unscorable", unsc)
for r in table[:25]: print(f"{r['D']:6.2f} {r['inside']}/8 XW {r['XW']:.3f} {r['label'][:44]:44s}" + (f" | by-ear D {r['byear_D']:.2f} {r['byear_in']}/8" if "byear_D" in r else ""))
print("...", len(table), "rows; worst", [(r["label"], round(r["D"], 1)) for r in table[-3:]])

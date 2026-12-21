"""Entropy budget for the dashboard (descriptive, assembled from registered results; no new model fitting).
Sources: data/out_info_ledger_v2.json, out_info_ledger_v3.json (online code length from empty, paragraph text, layout coded),
out_noise_floor.json (ZL vs Takahashi), out_gap_attrib2.json (held-out transformer gap), out_endc.json (line-end budget rule).
New here: only the 'uniform' rung (every glyph unit, plus the word end, equally likely), counted on the same unit split as the ledger.
-> site/data/entropy.json. Run with python -I."""
import sys, json, math, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL
TEXTS = [("VMS", "Voynich (ZL paragraph text)"), ("wrap:bible:Latin", "Latin Bible (wrapped to VMS lines)"), ("wrap:med:lat_med_herbal", "Latin herbal (wrapped)"),
         ("verse:Maerlant", "Middle Dutch verse (Maerlant)"), ("gen:Timm", "Timm & Schinner generator"), ("gen:Gemini", "Gemini's generator")]
V2 = json.load(open(D / "out_info_ledger_v2.json")); V3 = json.load(open(D / "out_info_ledger_v3.json"))
P = lambda r, k: r[k]["bits"]["P"]
def split(total, firsts):
    """Share a joint gain over experts in proportion to their first-in gains (an approximation; overlaps make exact attribution impossible)."""
    pos = {k: max(0.0, v) for k, v in firsts.items()}; s = sum(pos.values())
    return {k: (total * v / s if s > 0 else 0.0) for k, v in pos.items()}
out = {}
for key, label in TEXTS:
    pg = IL.get(key); ws = [w for _, _, ls in pg for x in ls if x[2] == "P" for w in x[0]]
    inv = {u for w in ws for u in IL.units(w)}; nsym = sum(len(IL.units(w)) + 1 for w in ws)
    uni = nsym * math.log2(len(inv) + 1)
    r = V2[key]; nw = r["FULL"]["words"]["P"]; lay = r["FULL"]["bits"]["layout"]
    assert abs(nw - len(ws)) < 2, (key, nw, len(ws))
    b0, g3, base, full2 = P(r, "B0 glyph unigram"), P(r, "+ glyph grammar (order 3)"), P(r, "+ word reuse (base)"), P(r, "FULL")
    f2 = split(base - full2, {e: base - P(r, f"first-in {e}") for e in ("SPELL5", "VAR", "POS", "PAGE", "SECT", "PREV")})
    if key in V3:
        r3 = V3[key]; full3 = P(r3, "v3 FULL"); f3 = split(full2 - full3, {e: full2 - P(r3, f"first-in {e}") for e in ("XW", "LPS", "PGS")}); v3run = True
    else: full3 = full2; f3 = {"XW": 0.0, "LPS": 0.0, "PGS": 0.0}; v3run = False
    out[key] = dict(label=label, words=nw, glyph_units=nsym - nw, inventory=len(inv), uniform=uni, layout=lay, b0=b0, v3run=v3run,
                    named={"glyph frequencies": uni - b0, "glyph grammar (order-3)": b0 - g3, "long glyph context (order-5)": f2["SPELL5"],
                           "word reuse (lexicon)": g3 - base, "look-alike variants": f2["VAR"],
                           "line position": f2["POS"] + f3["LPS"], "page locality": f2["PAGE"] + f3["PGS"], "dialect & hand": f2["SECT"],
                           "previous word": f2["PREV"] + f3["XW"]},
                    remaining_words=full3)
# VMS-only items
nf = json.load(open(D / "out_noise_floor.json")); g = json.load(open(D / "out_gap_attrib2.json")); e = json.load(open(D / "out_endc.json"))
v = out["VMS"]; nw = v["words"]
wh = {(t, m): x for t, m, x in e["summary"]["whole"]}; nlines = v["layout"] / wh[("VMS", "T3")]["layout_per_line"]
v["endc_saving"] = (wh[("VMS", "T3")]["layout_per_line"] - wh[("VMS", "+ENDC")]["layout_per_line"]) * nlines
noise = [nf["H_plugin"], nf["H_mm"]]
v["noise_per_word"] = noise; v["noise"] = sum(noise) / len(noise) * nw if noise else 0.275 * nw
v["tf_gap_source"] = "held-out test pages: v3-family mixture minus the full-context transformer (data/out_gap_attrib2.json), scaled per word"
t = g["totals"]; v["tf_gap_heldout"] = t; v["tf_gap"] = (t["T3 +page/section (full)"] - t["tf full"]) / g["n_words"] * nw
v["endc_heldout_scaled"] = e["summary"]["+ENDC"]["layout_saved"] / g["n_words"] * nw   # part of the held-out gap that ENDC already names
json.dump(out, open(D / "out_entropy_budget.json", "w"), indent=1)
print(json.dumps({k: {kk: (round(vv) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk != "named"} | {"named": {a: round(b) for a, b in x["named"].items()}} for k, x in out.items()}, indent=1))

# ---------------- dashboard file: groups for the Sankey and the comparison bars
GROUPS = [("glyph", "Glyph structure", ["glyph frequencies", "glyph grammar (order-3)", "long glyph context (order-5)"]),
          ("lex", "Lexicon (whole words)", ["word reuse (lexicon)", "look-alike variants"]),
          ("ctx", "Context (grammar-like)", ["line position", "page locality", "dialect & hand", "previous word"])]
def bars(x):
    n = x["named"]; b = {g: sum(n[k] for k in ks) for g, _, ks in GROUPS}
    b["layout"] = x["layout"]; b["rest"] = x["remaining_words"]; return {k: v / x["words"] for k, v in b.items()}
v = out["VMS"]; lay_left = v["layout"] - v["endc_saving"]; tf = v["tf_gap"] - v["endc_heldout_scaled"]
unexpl = v["remaining_words"] + lay_left - tf - v["noise"]
leaves = [dict(id=k, group=g, bits=v["named"][k]) for g, _, ks in GROUPS for k in ks]
leaves += [dict(id="line-end budget (ENDC, failed held out)", group="layout", bits=v["endc_saving"]),
           dict(id="learnable, unnamed (transformer)", group="unnamed", bits=tf),
           dict(id="transcriber disagreement", group="unnamed", bits=v["noise"]),
           dict(id="not predicted by any model we have", group="unnamed", bits=unexpl)]
groups = [dict(id=g, label=l) for g, l, _ in GROUPS] + [dict(id="layout", label="Layout rule"), dict(id="unnamed", label="Not accounted for")]
total = v["uniform"] + v["layout"]; assert abs(sum(l["bits"] for l in leaves) - total) < 1, (sum(l["bits"] for l in leaves), total)
E = dict(updated="2026-11-24", total=total, words=v["words"], uniform=v["uniform"], layout=v["layout"], groups=groups, leaves=leaves,
         compare=[dict(key=k, label=out[k]["label"], words=out[k]["words"], inventory=out[k]["inventory"], uniform=out[k]["uniform"] / out[k]["words"],
                       v3run=out[k]["v3run"], per_word=bars(out[k])) for k, _ in TEXTS])
json.dump(E, open(R / "site/data/entropy.json", "w"), indent=1, ensure_ascii=False)
print("total", round(total), "unexplained", round(unexpl), "tf", round(tf))
for c in E["compare"]: print(c["label"], {k: round(x, 2) for k, x in c["per_word"].items()}, round(c["uniform"], 2))

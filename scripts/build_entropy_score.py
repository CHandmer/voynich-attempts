"""Entropy scoreboard for the Entropy tab (NOTES 2026-12-02): registered TEST checkpoints from reports/entropy_history.jsonl and the
val group accounting (reports/glm_groups.json) -> site/data/entropy_score.json"""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
H = [json.loads(l) for l in open(R / "reports/entropy_history.jsonl") if l.strip()]
G = json.load(open(R / "reports/glm_groups.json")); C = json.load(open(R / "reports/glm_checkpoint.json"))
NAMES = {"XW": "Previous word's ending -> next word's start", "DIA": "Currier A/B changes the spelling", "LP": "Position in the line (esp. paragraph starts)", "LEN": "Distance along the line -> where it ends"}
R2 = json.load(open(R / "reports/glm_round2.json")); R3 = json.load(open(R / "reports/glm_round3.json"))
EXTRA = [("XP", "Previous word's first letter", R2["XP"]["gain"]), ("PC", "Words and spellings already used on this page recur", R3["PC"]["gain"]), ("RC", "...or in the previous 3 lines", R3["RC"]["gain"])]
# added-last gains on val, as registered when each was adopted (checkpoints 3-4; reports/glm_rescore2/3, glm_round8/9)
J = lambda f: json.load(open(R / "reports" / f))
RS2, RS3, R8, R9 = J("glm_rescore2.json"), J("glm_rescore3.json"), J("glm_round8.json"), J("glm_round9.json")
EXTRA += [("PU", "This page's recent glyph and glyph-pair mix (local glyph climate)", R9["PU1+PU2"]["gain"]),
          ("XS", "A word copies the previous word letter by letter", RS2["XS@0.0001"]["gain"]), ("XB", "Which words follow which", RS2["XB@0.0001"]["gain"]),
          ("DIA2", "Currier A/B spell word endings differently", RS2["DIA2@0.0001"]["gain"]), ("XWD", "Previous word's ending, by dialect", RS3["XWD"]["gain"]),
          ("LENP", "Neighbouring words' lengths go together", R8["LENP"]["gain"]), ("XW3", "Previous word's last three glyphs", RS3["XW3"]["gain"]),
          ("LEN2", "Line length x the last glyph", RS3["LEN2"]["gain"]), ("LC", "Words already on this line recur", R8["LC"]["gain"])]
R10, R11 = J("glm_round10.json"), J("glm_round11.json")   # banked together at checkpoint 5 (each sub-bar alone)
EXTRA += [("PUL", "This line's own glyph mix so far", R10["PUL"]["gain"]), ("XG", "Which glyphs the previous word contains", R11["XG"]["gain"]),
          ("XWA", "Previous word's ending, later in this word", R10["XWA"]["gain"])]
# checkpoint 6 (2026-12-14): half-B gains of the banked members (selection on half A, go/no-go on half B; reports/glm_checkpoint6.json)
C6 = J("glm_checkpoint6.json")["halfB"]
EXTRA += [("LW", "Where earlier lines on the page ended -> when this line ends", C6["member_LW+LWM"]["gain"]),
          ("PU3", "This page's glyph-triple mix so far", C6["member_PU3+PUL3"]["gain"])]
groups = [dict(id=g, label=NAMES[g], first=G["base"]["all"] - G["first " + g]["all"], last=G["last " + g]["all"] - G["full"]["all"]) for g in NAMES] + [dict(id=g, label=l, first=None, last=v) for g, l, v in EXTRA]
out = dict(updated=H[-1]["date"], history=H, groups=groups, val_base=G["base"]["all"], val_full=G["full"]["all"], by_class=C["by_class"],
           scale_words=33226, test_words=H[-1]["words"])
json.dump(out, open(R / "site/data/entropy_score.json", "w"), indent=1); print(len(H), "checkpoints")

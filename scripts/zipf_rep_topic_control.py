"""Post-hoc control (NOTES 2026-11-25, advisor): does topic-per-page text (herbals, recipes) reach the generators' local-baseline R_rare (15-40) with no copying?
As written (first 35k or all), and by ear at the modal sticky-v2 setting (v .5, d 1, lam 3) where >= 70k. No VMS. -> data/out_zipf_rep_topic.json. python -I."""
import sys, json, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL, zipf_rep_profile as Z
from heldout_pairs_v2 import wrapped
T = ["med:lat_med_herbal", "genre:cat_coch", "genre:eng_simples", "genre:frm_menagier", "med:ara_cla", "med:spa_old", "Latin", "English"]
out = {}
for k in T:
    ws, _ = PL.load(k); ws = list(ws); r = dict(words=len(ws), aw=Z.profile(wrapped(ws[:PL.N], min(PL.N, len(ws))), True))
    if len(ws) >= 2 * PL.N: r["byear"] = Z.profile(wrapped(Z.byear_stream(ws, (.5, 1.0, 3), 1, PL.N), PL.N), True)
    out[k] = r; print(k, len(ws), "as written", {x: round(r["aw"][x], 2) for x in Z.KR}, "| by ear", {x: round(r["byear"][x], 2) for x in Z.KR} if "byear" in r else "-", flush=True)
json.dump(out, open(PL.D / "out_zipf_rep_topic.json", "w"), indent=1)

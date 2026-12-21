"""Pre-registered (NOTES 2026-11-24): ENDC character-budget line-end code vs T3's up-front length code. -> data/out_endc.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import rules3 as R3, info_ledger as IL, spell_class as SC
R3.CFG.clear(); R3.CFG.update({"T3": [], "+END": ["END"], "+ENDC": ["ENDC"]})
def whole(a):
    text, name = a; pages = IL.get(text); cl = SC.classes([w for p, s, ls in pages for ws, ps, _ in ls for w in ws], 6)
    r = IL.code3(pages, IL.ALL3 + R3.CFG[name], base_experts=IL.ALL2, spell=lambda: SC.Mix(cl), **R3.hp)
    nl = sum(len(ls) for p, s, ls in pages); w = sum(r["words"].values())
    return text, name, dict(layout_per_line=r["bits"]["layout"] / nl, word_bits_per_word=sum(v for k, v in r["bits"].items() if k != "layout") / w)
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        H = dict(ex.map(R3.heldout, list(R3.CFG))); W = list(ex.map(whole, [(t, n) for t in ("VMS", "wrap:bible:Latin", "wrap:bible:Tagalog") for n in ("T3", "+ENDC")]))
    b = H["T3"]; summ = {k: dict(layout_saved=b["layout"] - v["layout"], word_change=(b["L"] + b["C"] + b["P"]) - (v["L"] + v["C"] + v["P"]), net=b["total"] - v["total"]) for k, v in H.items()}
    summ["carries"] = bool(summ["+ENDC"]["net"] >= 200); summ["whole"] = W
    print(json.dumps(H, indent=1)); print(json.dumps(summ, indent=1)); json.dump(dict(heldout=H, summary=summ), open(D / "out_endc.json", "w"), indent=1)

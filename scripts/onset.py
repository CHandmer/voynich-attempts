"""Pre-registered (NOTES 2026-11-24): exactly normalised ONSET expert on top of T3. Reuses the rules3 harness. -> data/out_onset.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import rules3 as R3
R3.CFG.clear(); R3.CFG.update({"T3": [], "+ONSET": ["ONSET"]})
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        H = dict(ex.map(R3.heldout, list(R3.CFG))); W = list(ex.map(R3.whole, [(t, n) for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant") for n in R3.CFG]))
    b, v = H["T3"], H["+ONSET"]; wg = {t: dict((n, x) for tt, n, x in W if tt == t) for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant")}
    g = {t: x["T3"] - x["+ONSET"] for t, x in wg.items()}
    summ = dict(L_gain=(b["L"] - v["L"]) / b["n"]["L"], C_gain=(b["C"] - v["C"]) / b["n"]["C"], P_gain=(b["P"] - v["P"]) / b["n"]["P"], total_saved=b["total"] - v["total"],
                carries=bool((b["L"] - v["L"]) / b["n"]["L"] >= 0.10), whole_gain=g, vms_specific=bool(g["VMS"] >= 2 * max(g["wrap:bible:Latin"], g["verse:Maerlant"], 1e-9)))
    print(json.dumps(H, indent=1)); print(json.dumps(summ, indent=1)); json.dump(dict(heldout=H, summary=summ, whole=W), open(D / "out_onset.json", "w"), indent=1)

"""Registered 2026-12-11 (NOTES, oracle-climb entry, "then: weak-word-order check"). Can the v3 order-gain estimator see a TRUE key when the
plaintext's word order is as weak as the VMS's? Plants: the 4 fresh texts. A fraction q of lines is shuffled within line; plaintext excess MI
(wordorder_bibles.excess) and the true key's held order gain (40 held blocks) are measured per q. -> reports/weak_order.json"""
import os, sys, json, random, pathlib
os.environ.setdefault("NE_NPERM", "2")
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE
src = open(HERE / "wordorder_bibles.py").read().split("LL, LP = PD.vms_dist()")[0]   # take only mi()/excess(), not the script body
ns = {"__file__": str(HERE / "wordorder_bibles.py")}; exec(compile(src, "wordorder_bibles_head", "exec"), ns); excess = ns["excess"]
R = MD.R; MODE = "bracket"; QS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
if __name__ == "__main__":
    vms = json.load(open(R / "reports/wordorder_bibles.json"))["VMS ZL"][0]; S = NE.Scorer(); out = dict(vms_excess_mi=vms)
    for spec in ("fresh:ita", "fresh:frm", "fresh:enm", "fresh:lat"):
        P, truth = MD.plant(spec, "one-to-one", 5); fit, held = MD.split(P)
        import collections
        fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= 10]; tk = {t: truth[t] for t in types}
        rows = []
        for q in QS:
            rng = random.Random(7); H = [rng.sample(l, len(l)) if rng.random() < q else list(l) for l in held]
            plain = [[truth[t] for t in l] for l in H]
            ex = excess(plain)[0]; g, se = NE.summarise(NE.block_gains(S, H[:NE.BLOCK * 40], tk, MODE), NE.channel(H[:NE.BLOCK * 40], tk))
            rows.append(dict(q=q, plaintext_excess_mi=ex, truth_held_order_gain=round(g, 4), se=round(se, 4))); print(spec, rows[-1], flush=True)
        out[spec] = rows; json.dump(out, open(R / "reports/weak_order.json", "w"), indent=1)

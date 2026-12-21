"""Pre-registered (NOTES 2026-11-25): shuffled-text transfer gain T = Grel on the shuffled twin (pretrained vs random Pythia-410M, ciphered,
same pipeline as ft_transfer). Fresh naturals (incl. 7 low-h2), fresh generators (incl. Timm port), random-lexicon planted negatives.
Usage: python -I ft_twin.py run | analyse.  VMS (existing shuf:VMS runs) is read only by 'analyse' after the gates pass. -> data/out_ft_twin.json."""
import sys, json, random, pathlib, collections, os, time
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import ft_transfer as F
LOWH = ["Maori", "Vietnamese", "Malagasy", "Ashaninka-NT", "Cabecar-NT", "Lukpa-NT", "Aukan-NT"]
MIDH = ["Turkish", "Hungarian", "Swahili-NT", "Tagalog", "Hindi", "Arabic", "Basque-NT"]
NAT2 = LOWH + MIDH; GEN2 = ["gen:gemini_def", "gen:gemini_best43", "gen:G2x1", "gen:timm"]; RLEX = ["English", "Turkish", "Maori", "Shona"]
TEXTS = ["shuf:" + t for t in NAT2 + GEN2] + ["shuf:rlex:" + t for t in RLEX]
_orig = F.words
def gen_words(base):
    if base == "gen:timm":
        from timm_port.run import build_props, generate_min_tokens
        p = build_props(F.pathlib.Path(__file__).resolve().parents[1] / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/conf.properties", seed=19)
        return [w for l in generate_min_tokens(p, F.BLK * F.NBLK)[2] for w in l.split()]
    import zipf_rep_profile as Z
    return {"gen:gemini_def": lambda: Z.gen_stream("gemini_def|42"), "gen:gemini_best43": lambda: Z.gen_stream("gemini_best|43"), "gen:G2x1": lambda: Z.gen_stream("G2x|1")}[base]()
def rlex(lang):
    """Same tokens and order; each word type replaced by an iid letter string of the same length (letters drawn from the language's letter frequencies)."""
    import port_languages as PL; ws, _ = PL.load(lang); ws = list(ws[:F.BLK * F.NBLK]); rng = random.Random(7)
    cnt = collections.Counter(c for w in ws for c in w); ks = list(cnt); wt = [cnt[k] for k in ks]; mp = {}
    for w in ws:
        if w not in mp: mp[w] = "".join(rng.choices(ks, wt, k=len(w)))
    return [mp[w] for w in ws]
def words(name):
    shuf = name.startswith("shuf:"); base = name[5:] if shuf else name
    if base in GEN2: ws = gen_words(base)
    elif base.startswith("rlex:"): ws = rlex(base[5:])
    else: return _orig(name)
    ws = list(ws[:F.BLK * F.NBLK]); assert len(ws) == F.BLK * F.NBLK, (name, len(ws))
    blocks = [ws[i * F.BLK:(i + 1) * F.BLK] for i in range(F.NBLK)]
    tr = [w for i, b in enumerate(blocks) if i % F.HOLD != 3 for w in b]; ho = [w for i, b in enumerate(blocks) if i % F.HOLD == 3 for w in b]
    if shuf: random.Random(0).shuffle(tr); random.Random(1).shuffle(ho)
    return tr, ho
F.words = words
def T(name, s):
    ra, rb = json.load(open(F.fn(name, "rand", s))), json.load(open(F.fn(name, "pre", s))); return (ra["bpc_min"] - rb["bpc_min"]) / ra["bpc_min"]
def h2(name):
    tr, _ = words(name.replace("shuf:", "", 1)) if not name.startswith("shuf:rlex") else words(name); s = " ".join(tr)
    pc = collections.Counter(zip(s, s[1:])); c1 = collections.Counter(s[:-1]); n = sum(pc.values())
    return float(-sum(v / n * np.log2(v / c1[a]) for (a, b), v in pc.items()))
if __name__ == "__main__":
    if sys.argv[1] == "run":
        for s in F.SEEDS:
            for n in TEXTS:
                for i in ("pre", "rand"):
                    if F.fn(n, i, s).exists(): continue
                    while int(os.popen("sensors | awk '/Tctl/{gsub(/[+°C]/,\"\",$2); print int($2)}'").read().strip() or 0) > 85: time.sleep(60)
                    r = F.run(n, i, s); json.dump(r, open(F.fn(n, i, s), "w")); print("done", n, i, s, round(r["secs"]), "s", flush=True)
    else:
        S = range(len(F.SEEDS)); NAT1 = F.NAT_SEEN + F.NAT_LOW
        t = {n: [T("shuf:" + n, s) for s in S] for n in NAT1 + F.GEN + NAT2 + GEN2 + ["rlex:" + x for x in RLEX]}; m = {k: float(np.mean(v)) for k, v in t.items()}
        auc = float(np.mean([m[a] > m[b] for a in NAT2 for b in GEN2])); gate1 = auc >= 0.9
        gmax = max(m[g] for g in GEN2 + F.GEN); nlow = sum(m[x] > gmax for x in LOWH); gate2 = nlow >= 6
        nat_of = {x: x for x in RLEX}; pw = [T("shuf:rlex:" + x, s) < T("shuf:" + x, s) for x in RLEX for s in S]; power = float(np.mean(pw)); gate3 = power >= 10 / 12
        H = {k: h2(k) for k in NAT1 + NAT2}; r = float(np.corrcoef([H[k] for k in NAT1 + NAT2], [m[k] for k in NAT1 + NAT2])[0, 1])
        print("T mean", {k: round(v, 4) for k, v in m.items()}, "\nGate1 AUC fresh nat>gen", round(auc, 3), gate1, "| Gate2 low-h2 above all gens", nlow, "/7", gate2,
              "(gen max", round(gmax, 4), ") | Gate3 rlex<nat", round(power, 3), gate3, "| corr(T,h2) naturals", round(r, 3), flush=True)
        out = dict(T=t, mean=m, auc=auc, gate1=gate1, n_low=nlow, gen_max=gmax, gate2=gate2, power=power, gate3=gate3, h2=H, corr_T_h2=r)
        if gate1 and gate2 and gate3:
            tv = [T("shuf:VMS", s) for s in S]; mv = float(np.mean(tv)); nmin = min(m[k] for k in NAT1 + NAT2)
            verdict = "natural-like" if mv >= nmin else ("generator-like" if mv <= gmax else "inconclusive")
            print("VMS T", round(mv, 4), [round(x, 4) for x in tv], "| nat min", round(nmin, 4), "gen max", round(gmax, 4), "->", verdict, flush=True)
            out.update(VMS=tv, verdict=verdict)
        else: print("GATES FAILED - VMS NOT READ", flush=True)
        json.dump(out, open(pathlib.Path(__file__).resolve().parents[1] / "data/out_ft_twin.json", "w"), indent=1)

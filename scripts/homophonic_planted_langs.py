"""Pre-registered (NOTES 2026-11-23): per-language planted gates for the stationary homophonic attack. -> data/out_homophonic_planted_langs.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H
OUT_OF_MODEL = {"German": "German (Faust)", "Czech": "Old Czech (Hussite period) (ces_old_prose)", "Spanish": "Old Spanish (Castilian) (spa_old)", "Portuguese": "Old Portuguese (15th c.) (por_old)"}
HELD = ["Italian", "English", "French", "Dutch", "Hungarian", "Polish"]; HOLD = 15000
def init():
    H.init(); import xml.etree.ElementTree as ET, bible_families as BF
    global PLANT, ST
    ST = H.vms_streams()
    PLANT = {}
    import multilang_stats as M_, ga_scheme as GS
    C = M_.corpora(10 ** 6)
    for lang, key in OUT_OF_MODEL.items(): PLANT[lang] = H.letters(GS.clean(C[key]))
    T, _ = H.lang_texts()
    for lang in HELD:
        root = ET.parse(BF.RAW / f"{lang}.xml").getroot(); bw = [w for s in root.iter("seg") for w in BF.words(lang, (s.text or ""))]
        held = bw[-HOLD:]; n_b = len(bw); rest = T[lang][: n_b - HOLD] + T[lang][n_b:]        # T = bible words + medieval words
        H.LM[lang + "*"] = H.lm4(H.letters(rest)); H.VOC[lang + "*"] = H.VOC[lang]; PLANT[lang + "*"] = H.letters(held)
def job(a):
    if "PLANT" not in globals(): init()
    tag, S, lang = a[:3]
    if tag == "planted":
        tr, te, M = ST[S]; N = len(tr) + len(te); x = PLANT[lang]; ptr, pte, xtr, xte = H.plant(np.tile(x, 1 + N // len(x)), M, N, 7)
        return H.job(("planted", S, lang, ptr, pte, M, 1, xte))
    return H.job(a)
if __name__ == "__main__":
    ST = H.vms_streams(); jobs = []
    for S in ("S1", "S2", "S3"):
        tr, te, M = ST[S]
        for lang in list(OUT_OF_MODEL) + [l + "*" for l in HELD]: jobs.append(("planted", S, lang))
        for lang in HELD:
            rng = np.random.default_rng(3)
            for s in range(2): jobs.append(("shuffle", S, lang + "*", rng.permutation(tr), rng.permutation(te), M, 2 + s, None))
            for s in range(2): mtr, mte = H.markov(tr, te, M, 50 + s); jobs.append(("markov", S, lang + "*", mtr, mte, M, 4 + s, None))
    print("jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(4, initializer=init) as ex: res = list(ex.map(job, jobs))
    old = json.load(open(D / "out_homophonic_attack.json")); leads = {(s, l) for s, l in old["lead"]}; out = {"runs": res, "verdict": {}}
    for S in ("S1", "S2", "S3"):
        for lang in list(OUT_OF_MODEL) + [l + "*" for l in HELD]:
            pl = next(r for r in res if r["tag"] == "planted" and r["stream"] == S and r["lang"] == lang)
            nh = [r["H"] for r in (old["runs"] if lang in OUT_OF_MODEL else res) if r["tag"] in ("shuffle", "markov") and r["stream"] == S and r["lang"] == lang]
            gate = pl["acc"] >= 0.8 and pl["H"] < min(nh); base = lang.rstrip("*")
            v = ("Excluded" + (" (in-domain control; optimistic)" if lang.endswith("*") else "")) if gate and (S, base) not in leads else ("LEAD on VMS" if (S, base) in leads else "Not found (underpowered)")
            out["verdict"][f"{S}|{base}"] = dict(planted_acc=pl["acc"], planted_H=pl["H"], null_min=min(nh), gate=gate, verdict=v)
            print(f"{S} {lang:12s} planted acc {pl['acc']:.2f} H {pl['H']:.3f} null min {min(nh):.3f} gate {gate} -> {v}", flush=True)
    json.dump(out, open(D / "out_homophonic_planted_langs.json", "w"), indent=1, default=float)

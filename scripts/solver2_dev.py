"""Solver v2 development runs on OWN planted ciphers (decipher.encipher stages 3 and 4; lat_med_herbal plaintext, Vulgate LM).
Not a registered test. GPU with a duty-cycle throttle (sleep 2x each score call; host cap 50% SM).
  python -I solver2_dev.py STAGE N_TRAIN MERGE(0/1) [sa_restarts sa_steps] -> data/decipher/s2dev_stage{S}_m{M}.json"""
import sys, json, time, pathlib, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import decipher as D, solver2 as S
_score = D.score
def _thr(*a, **k):
    t = time.time(); r = _score(*a, **k); torch.cuda.synchronize(); time.sleep(2.0 * (time.time() - t)); return r
D.score = _thr
stage, N, merge = int(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])); sr = int(sys.argv[4]) if len(sys.argv) > 4 else 256; ss = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
plain = D.clean(D.corpus("lat_med_herbal")); vul = D.vulgate(); lm5 = D.LM(vul); lmb = S.Bigram(vul); units = S.Units(lmb, vul, 0, 0); prior = S.unit_prior(units, vul)
cw, code = D.encipher(plain, stage, seed=stage); A = "abcdefghijklmnopqrstuvwxyz"; cwords = ["".join(A[g] for g in w) for w in cw]
tr, te = cwords[:N], cwords[N:N + 2000]; tt = plain[N:N + 2000] if stage < 4 else None
t = time.time(); dec, obj, info = S.pipeline(tr, te, D, lm5, lmb, units, prior, K=2, restarts=16, sa_restarts=sr, sa_steps=ss, dev="cuda", log=lambda m: print(m, flush=True), merge_slots=merge)
out = dict(stage=stage, N=N, info=info, obj=obj, secs=time.time() - t, L=D.L_stat(dec, D.lexicon()), sample=" ".join(dec[:30]))
if tt: out["word_acc"] = float(np.mean([a == b for a, b in zip(dec, tt)]))
print("RESULT", json.dumps({k: v for k, v in out.items() if k != "sample"}, default=float), "|", out["sample"][:150], flush=True)
json.dump(out, open(D.OUT / f"s2dev_stage{stage}_m{int(merge)}.json", "w"), indent=1, default=float)

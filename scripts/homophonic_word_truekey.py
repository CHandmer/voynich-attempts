"""Check (NOTES 2026-11-23, advisor): is the whole-word planted failure a search failure? Compare the training objective of the found key with the true key's. -> data/out_homophonic_word_truekey.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H, homophonic_word as W
def job(a):
    S, seed = a; H.init(); T, herbal = H.lang_texts(); HL = H.letters(herbal); tr, te, M, oth = W.streams()[S]; N = len(tr) + len(te)
    ptr, pte, xtr, xte = H.plant(np.tile(HL, 1 + N // len(HL)), M - 1, N, 7); rng = np.random.default_rng(11)
    ptr = np.where(rng.random(len(ptr)) < oth, M - 1, ptr).astype(np.int32); lm = H.LM["Latin"]
    mp = H.solve(ptr, M, lm, seed, 3_000_000); found = float(H.score_all(mp[ptr].astype(np.int32), lm[0])) / len(ptr)
    tk = np.zeros(M, np.int32)                        # true key: each homophone -> its letter; 'other' -> best single letter
    for sym in range(M - 1):
        xs = xtr[ptr == sym]; tk[sym] = np.bincount(xs, minlength=26).argmax() if len(xs) else 0
    best = None
    for c in range(26):
        tk[M - 1] = c; v = float(H.score_all(tk[ptr].astype(np.int32), lm[0])) / len(ptr)
        if best is None or v > best[0]: best = (v, c)
    keep = ptr != M - 1; acc = float(np.mean(mp[ptr][keep] == xtr[keep]))
    # symbol-frequency profile (is it Zipf-like like the VMS's?)
    fr = np.sort(np.bincount(ptr[keep], minlength=M - 1))[::-1]; vf = np.sort(np.bincount(tr[tr != M - 1], minlength=M - 1))[::-1]
    return dict(stream=S, seed=seed, found_obj=found, true_obj=best[0], train_acc_kept=acc, planted_top10_share=float(fr[:10].sum() / fr.sum()), vms_top10_share=float(vf[:10].sum() / vf.sum()))
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(job, [("W400", 1), ("W400", 2), ("W800", 1), ("W800", 2)]))
    for r in res: print(r, flush=True)
    json.dump(res, open(R / "data/out_homophonic_word_truekey.json", "w"), indent=1)

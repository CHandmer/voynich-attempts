"""Fit bigram-MCMC keys to null texts (Timm, Dstream, VMS shuffled within lines) and save keys + held lines, for nonsense_est.py."""
import os, sys, json, pathlib
os.environ["MCMC_KEYS"] = "1"
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import mcmc_dict as MD
if __name__ == "__main__":
    import multiprocessing as mp
    J = [("null", L, nm, 1) for nm in ("Timm", "Dstream", "VMS shuffled within lines") for L in ("Latin", "Italian")]
    with mp.Pool(2) as pool: res = pool.map(MD.job, J, chunksize=1)
    json.dump(res, open(MD.R / "data/null_keys.json", "w"), default=float)

"""Merge compression-ladder outputs, compute capture ratios C(K), MDL table; inspect an HMM.
usage: compress_report.py [--inspect CORPUS STREAM K]"""
import sys, json, pathlib, glob, math
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
def merged():
    base = json.load(open(R / "data/out_compress.json"))
    for f in glob.glob(str(R / "data/out_compress_*.json")):
        for c, v in json.load(open(f)).items():
            for st, x in v.items():
                if isinstance(x, dict): base.setdefault(c, {}).setdefault(st, {}).update({k: y for k, y in x.items() if k in ("hmm", "tf")})
    return base
def report(M):
    out = {}
    for c, v in M.items():
        for st in ("S", "N"):
            x = v[st]; h1 = x["unigram"]; tf = float(np.mean(x["tf"])) if "tf" in x else float("nan"); kn = min(x["kn"].values())
            hm = {int(k): y["test"] for k, y in x.get("hmm", {}).items()}
            C = {K: (h1 - b) / (h1 - tf) for K, b in sorted(hm.items())}
            out.setdefault(c, {})[st] = dict(unigram=h1, best_kn=kn, best_kn_n=int(min(x["kn"], key=x["kn"].get)), tf=tf, compressors=x["compressors"], hmm=hm, C=C, C_kn=(h1 - kn) / (h1 - tf))
            print(f"{c:8s} {st}  H1 {h1:.3f}  KN {kn:.3f}  TF {tf:.3f}  bzip2 {x['compressors']['bzip2']:.3f}  | HMM " +
                  " ".join(f"{K}:{b:.3f}" for K, b in sorted(hm.items())) + "  | C " + " ".join(f"{K}:{c_:.2f}" for K, c_ in C.items()) + f"  C_kn {out[c][st]['C_kn']:.2f}")
    return out
def inspect(corpus, stream, K, top=6):
    import torch
    from vms.hmm import HMM
    d = torch.load(R / f"data/hmm_{corpus.replace(' ', '_')}_{stream}_{K}.pt"); V = d["V"]
    m = HMM(K, len(V)); m.load_state_dict(d["state"]); pi, A, B = [t.detach().numpy() for t in m.probs()]
    # stationary distribution
    w, vec = np.linalg.eig(A.T); st = np.real(vec[:, np.argmin(abs(w - 1))]); st /= st.sum()
    order = np.argsort(-st)
    for k in order:
        em = " ".join(f"{V[j].replace(chr(10), '⏎').replace(' ', '␣')}{B[k, j]:.2f}" for j in np.argsort(-B[k])[:top] if B[k, j] > 0.02)
        tr = " ".join(f"→{j}:{A[k, j]:.2f}" for j in np.argsort(-A[k])[:4] if A[k, j] > 0.05)
        print(f"state {k:3d} occ {st[k]:.3f} | H(emit) {-(B[k] * np.log2(B[k] + 1e-12)).sum():.2f} | {em:60s} | {tr}")
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--inspect": inspect(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        r = report(merged()); json.dump(r, open(R / "data/out_compress_report.json", "w"), indent=1)

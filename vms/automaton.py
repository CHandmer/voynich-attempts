"""Readable automaton format + scorer.
File lines:  STATE  name  : emits g=p g=p ... ; next name=p name=p ...   (# comments; '⏎' = newline glyph)
Optional line 'start name=p ...'. Unlisted emissions/transitions get a floor EPS (shared mass), probabilities are
renormalised. #numbers = count of explicit probabilities written in the file."""
import math, re, sys, pathlib
import numpy as np, torch
EPS = 1e-3
def parse(path):
    states, em, tr, start = [], {}, {}, {}
    for raw in open(path, encoding="utf-8"):
        line = raw.split("#")[0].strip()
        if not line: continue
        if line.startswith("start"):
            start = {k: float(v) for k, v in (x.split("=") for x in line.split()[1:])}; continue
        m = re.match(r"STATE\s+(\S+)\s*:\s*emits(.*);\s*next(.*)$", line)
        if not m: raise ValueError(raw)
        n = m.group(1); states.append(n)
        em[n] = {k: float(v) for k, v in (x.rsplit("=", 1) for x in m.group(2).split())}
        tr[n] = {k: float(v) for k, v in (x.rsplit("=", 1) for x in m.group(3).split())}
    nums = sum(len(v) for v in em.values()) + sum(len(v) for v in tr.values()) + len(start)
    return states, em, tr, start, nums
def matrices(path, V):
    states, em, tr, start, nums = parse(path); K = len(states); si = {s: i for i, s in enumerate(states)}
    vi = {("⏎" if c == "\n" else "␣" if c == " " else c): i for i, c in enumerate(V)}
    B = np.full((K, len(V)), EPS / len(V)); A = np.full((K, K), EPS / K); pi = np.full(K, 1.0 / K)
    for s in states:
        for g, p in em[s].items(): B[si[s], vi[g]] += p
        for t, p in tr[s].items(): A[si[s], si[t]] += p
    for t, p in start.items(): pi[si[t]] += p
    B /= B.sum(1, keepdims=True); A /= A.sum(1, keepdims=True); pi /= pi.sum()
    return pi, A, B, nums, K
def bits(path, V, seq):
    pi, A, B, nums, K = matrices(path, V)
    pi, A, B = (torch.tensor(x, dtype=torch.float64) for x in (pi, A, B))
    ix = {c: i for i, c in enumerate(V)}; x = [ix[c] for c in seq]
    a = pi * B[:, x[0]]; ll = math.log(a.sum()); a = a / a.sum()
    Bt = B.T.contiguous()
    for t in x[1:]:
        a = (a @ A) * Bt[t]; c = a.sum(); ll += math.log(c); a = a / c
    return -ll / len(x) / math.log(2), nums, K
def dump(model_pt, out, prune=0.05, digits=2):
    from vms.hmm import HMM
    d = torch.load(model_pt); V = d["V"]; K = d["state"]["A"].shape[0]
    m = HMM(K, len(V)); m.load_state_dict(d["state"]); pi, A, B = [t.detach().numpy() for t in m.probs()]
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# auto-dump of {pathlib.Path(model_pt).name}: pruned < {prune}, rounded to {digits} digits\n")
        f.write("start " + " ".join(f"s{k}={pi[k]:.{digits}f}" for k in range(K) if pi[k] >= prune) + "\n")
        for k in range(K):
            e = " ".join(f"{('⏎' if V[j] == chr(10) else ('␣' if V[j] == ' ' else V[j]))}={B[k, j]:.{digits}f}" for j in np.argsort(-B[k]) if B[k, j] >= prune)
            t = " ".join(f"s{j}={A[k, j]:.{digits}f}" for j in np.argsort(-A[k]) if A[k, j] >= prune)
            f.write(f"STATE s{k} : emits {e} ; next {t}\n")

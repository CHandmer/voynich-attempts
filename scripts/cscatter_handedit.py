"""Phase 2c hand edits (registration: reports/compress_scatter_registration.md). Replays the cached frozen-model outputs
(cscatter_nn2.py cache) with a candidate edit, using StepO2's exact post-network arithmetic, and reports bits on the dev part and
on the held-back part (registered order: dev pages, then held-back pages).
usage:
  cscatter_handedit.py diag                         dev-only diagnostics (per in-word bucket and per symbol); held-back not read
  cscatter_handedit.py dev EDIT.json                dev bits for a candidate edit (held-back not read)
  cscatter_handedit.py try EDIT.json "rationale"    dev and held-back bits; appends to reports/cscatter_handedits.jsonl; kept iff held-back total falls
python -I."""
import sys, json, time, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import cscatter_ac as AC
C = np.load(R / "data/cscatter/cache_vms_O2.npz"); Z, G, B, X, ND = C["Z"].astype(np.float64), C["G"], C["B"].astype(int), C["X"].astype(int), int(C["ndev"])
REC = json.load(open(R / "reports/cscatter_recipes/O2_tuned.json")); V = Z.shape[1]; LOG = R / "reports/cscatter_handedits.jsonl"
def bits(edit, upto):
    """per-position code length (bits) under edit, positions [0, upto). Same arithmetic as StepO2 (mixer online, fixed share)."""
    T = edit.get("temp", {}); Bs = edit.get("bias", {}); W0 = edit.get("w0", {}); share = REC.get("share", 0.02)
    ex = lambda x: [x.get(str(j), 0) for j in range(V)] if isinstance(x, dict) else x
    tv = np.array([T.get(str(b), 1.0) for b in range(8)]); bv = np.array([ex(Bs.get(str(b), [0.0] * V)) for b in range(8)], float) / 16
    z = Z[:upto] / tv[B[:upto], None] + bv[B[:upto]]; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    W, out, last, lb = {}, np.empty(upto), None, 0
    for i in range(upto):
        P = np.concatenate([p[i:i + 1], G[i]]); b = B[i] if REC.get("mixctx") else 0
        if i and last is not None:
            w = W[lb] * last[:, X[i - 1]]; w = w / w.sum(); W[lb] = (1 - share) * w + share / len(w)
        if b not in W: W[b] = np.array(W0.get(str(b), [1 / len(P)] * len(P)), float)
        last, lb = P, b; q = W[b] @ P; q = q / q.sum(); f = AC.quantize(q); out[i] = -np.log2(f[X[i]] / f.sum())
    return out
CODE_DELTA = 40   # bytes of extra decoder code for the sparse-bias form (measured: code_size after - before), charged once any bias edit is kept
def hdr(edit): return (len(json.dumps(dict(REC, edit=edit))) - len(json.dumps(REC)) + (CODE_DELTA if edit.get("bias") else 0)) if edit else 0
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "diag":
        b0 = bits({}, ND); print("dev bits/char", round(b0.mean(), 4), "n", ND)
        for k in range(8):
            m = B[:ND] == k; print(f"bucket {k}: n {m.sum():6d}  bits/char {b0[m].mean():.3f}  share of bits {b0[m].sum() / b0.sum():.3f}")
    elif a[0] == "dev":
        e = json.load(open(a[1])); b0 = bits({}, ND).sum(); b1 = bits(e, ND).sum()
        print(f"dev: base {b0:.0f} bits, edit {b1:.0f} bits, change {b1 - b0:+.0f} bits, header +{hdr(e)} B ({8 * hdr(e)} bits)")
    elif a[0] == "try":
        e = json.load(open(a[1])); prev = [json.loads(l) for l in open(LOG)] if LOG.exists() else []
        kept = {}
        for r in prev:
            if r["kept"]: kept = r["edit_total"]
        n = len(X); bk = bits(kept, n); be = bits(e, n)
        d = dict(when=time.strftime("%F %T"), edit=e, rationale=a[2], base_kept=kept,
                 dev_bits_change=float(be[:ND].sum() - bk[:ND].sum()), held_bits_change=float(be[ND:].sum() - bk[ND:].sum()),
                 header_bytes_change=hdr(e) - hdr(kept), n_dev=ND, n_held=n - ND)
        d["held_total_change_bits"] = d["held_bits_change"] + 8 * d["header_bytes_change"]; d["kept"] = d["held_total_change_bits"] < 0
        d["edit_total"] = e if d["kept"] else kept
        with open(LOG, "a") as f: f.write(json.dumps(d) + "\n")
        print(json.dumps({k: v for k, v in d.items() if k not in ("edit", "base_kept", "edit_total")}))

"""Context-length ablation of the same char transformer (ctx 4, 8, 16, 64, 256), 2 seeds, on VMS, Italian, Latin.
If ctx 8-16 already captures most of the VMS gain over ctx 4, the structure is short-range (within-word scale)."""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import longrange as LR
total = sum(len(b) for _, b in LR.vms_blocks()); res = {}
for name, blocks in [("VMS", LR.vms_blocks()), ("Italian", LR.lang_blocks("pg1012.txt", total)), ("Latin", LR.lang_blocks("pg23306.txt", total))]:
    tr, va, te = LR.join(blocks, {"train"}), LR.join(blocks, {"val"}), LR.join(blocks, {"test"})
    res[name] = {}
    for c in (4, 8, 16, 64, 256):
        v = [LR.transformer_bpc(tr, va, te, seed=s, ctx=c)["test"] for s in range(2)]
        res[name][c] = float(np.mean(v)); print(name, c, [round(x, 3) for x in v], flush=True)
    json.dump(res, open(R / "data/out_context_ablation.json", "w"), indent=1)
for k, v in res.items():
    g = v[4] - v[256]
    print(f"{k:8s} " + " ".join(f"ctx{c}={b:.3f}" for c, b in v.items()) + "  share of ctx4->256 gain reached at: " + " ".join(f"{c}:{(v[4]-v[c])/g:.2f}" for c in (8, 16, 64)))

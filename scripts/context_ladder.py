"""POST-HOC: where does the transformer's word-start advantage live? Retrain the transformer (stream S, Currier A and B)
with capped context ctx in {4,8,16,32,64,128,256}; evaluate test with stride 1, so each glyph sees exactly ctx-1 glyphs of
history (except the first window). Report mean bits overall, at the glyph after a space, at the line-break target and
elsewhere; KN-4 at the same positions for reference. -> data/out_context_ladder.json (incremental)"""
import sys, json, pathlib, math, time
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
CAPS = [4, 8, 16, 32, 64, 128, 256]
out_p = R / "data/out_context_ladder.json"; res = json.load(open(out_p)) if out_p.exists() else {}
for lang in ("A", "B"):
    d = vms(lang); te = d["test"]
    after = np.array([i > 0 and te[i - 1] == " " for i in range(len(te))]); nl = np.array([c == "\n" for c in te])
    kn = LR.KN(d["train"], 4); full = d["train"][-3:] + te
    knv = np.array([-math.log2(kn.prob(full[i - 3:i], full[i])) for i in range(3, len(full))])
    groups = {"all": np.ones(len(te), bool), "after_space": after, "newline": nl, "other": ~after & ~nl}
    r = res.setdefault(lang, {}); r["kn4"] = {g: float(knv[m].mean()) for g, m in groups.items()}
    for cap in CAPS:
        if str(cap) in r: continue
        t0 = time.time(); vs = []
        for s in range(2):
            vs.append(LR.transformer_bpc(d["train"], d["val"], te, seed=s, ctx=cap, per_char=True, eval_stride=1)["per_char"])
        v = np.nanmean(vs, axis=0); ok = ~np.isnan(v)
        r[str(cap)] = {g: float(v[m & ok].mean()) for g, m in groups.items()}
        r[str(cap)]["seed_sd_all"] = float(np.std([np.nanmean(x) for x in vs]))
        json.dump(res, open(out_p, "w"), indent=1)
        print(f"{lang} ctx {cap:3d}: " + " ".join(f"{g} {x:.3f} (kn {r['kn4'][g]:.3f})" for g, x in r[str(cap)].items() if g in groups) + f" [{time.time()-t0:.0f}s]", flush=True)

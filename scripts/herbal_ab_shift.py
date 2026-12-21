"""Pre-registered (NOTES.md): B's ending shift on herbal pages only (leaves 1-57). -> data/out_herbal_ab_shift.json"""
import sys, json, re, pathlib
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_types as MT
T, _ = MT.page_types(MT.OWN); P = json.load(open(R / "site/data/pages.json")); ENDS = ["ol", "or", "y", "ey", "edy"]
leafc = defaultdict(lambda: defaultdict(Counter))   # (type) -> leaf -> Counter((stem,end))
for p in P:
    m = re.match(r"(\d+)", p["label"]); t = T.get(f"{p['i']:03d}")
    if not m or t is None or f"{p['i']:03d}" not in MT.OWN: continue
    for l in MT.OWN[f"{p['i']:03d}"]:
        for w in l:
            for st in ("ch", "sh"):
                if w.startswith(st):
                    rest = w[len(st):]
                    if rest in ENDS: leafc[(t, int(m[1]) <= 57)][int(m[1])][rest] += 1
def share(d): c = sum(d, Counter()); n = sum(c.values()); return c["edy"] / n if n else float("nan"), n
rng = np.random.default_rng(0); out = {}
for t in (0, 1):
    for herb in (True, False):
        L = leafc[(t, herb)]; ks = list(L); sh, n = share(L.values())
        bs = [share([L[k] for k in rng.choice(ks, len(ks))])[0] for _ in range(500)] if ks else []
        out[f"type{t} {'herbal' if herb else 'other'}"] = dict(share=sh, se=float(np.nanstd(bs)) if bs else None, tokens=n, leaves=len(ks))
allB = share(list(leafc[(1, True)].values()) + list(leafc[(1, False)].values()))[0]; hA = out["type0 herbal"]["share"]; hB = out["type1 herbal"]["share"]
out["allB_share"] = allB
out["verdict"] = ("convention-like (holds on herbal pages)" if hB >= 0.5 * allB and hA <= 0.05 else
                  "content-driven" if hB <= 2 * hA + 0.05 else "partial")
for k, v in out.items(): print(k, v)
json.dump(out, open(D / "out_herbal_ab_shift.json", "w"), indent=1)

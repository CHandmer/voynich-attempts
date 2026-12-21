"""Post-hoc control (NOTES 2026-11-24): generator labels on the 51-page label template. Text = consecutive generator tokens;
labels = the next k generated tokens (page-local copying without meaning). Is the VMS own-page excess (+0.013 all, +0.048 B) within it?
-> data/out_label_gen_control.json"""
import sys, re, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import label_own_page as L
OK = re.compile(r"[a-z]{3,}")
def stream(src):
    if src.startswith("timm"): return [w for l in open(D / f"timm_port/page_seed{src[4:]}_35k.txt") if not l.startswith("#") for w in l.split()]
    import info_ledger as IL; return [w for p, s, ls in IL.get("gen:Gemini") for l in ls for w in l[0]]
def build(words, T, off):
    pages, k = [], off
    for t in T:
        n = len(t["text"]); txt = [w for w in words[k:k + n] if OK.fullmatch(w)]; k += n
        lab = sorted({w for w in words[k:k + len(t["labels"])] if OK.fullmatch(w)}) or ["zzz"]; k += len(t["labels"])
        pages.append(dict(stratum=t["stratum"], quire=t["quire"], text=txt, labels=lab))
    return pages
T = L.TEMPLATE; need = sum(len(t["text"]) + len(t["labels"]) for t in T); out = {}
for src in ["timm1", "timm3", "timm7", "timm11", "timm55", "gemini"]:
    W = stream(src); rng = random.Random(0); res = []
    for s in range(4 if src != "gemini" else 20):
        pg = build(W, T, rng.randrange(0, len(W) - need)); H = L.hitmats(pg)["exact"]; st = [p["stratum"] for p in pg]
        a = L.perm_test(H, st, s); ib = [i for i, p in enumerate(pg) if p["stratum"] == "B"]
        b = L.perm_test(H[np.ix_(ib, ib)], ["B"] * len(ib), s)
        res.append(dict(all_ex=a["obs"] - a["null_mean"], all_p=a["p"], B_ex=b["obs"] - b["null_mean"], B_p=b["p"]))
    out[src] = res; print(src, len(W), [(round(r["all_ex"], 3), round(r["all_p"], 3), round(r["B_ex"], 3)) for r in res], flush=True)
A = [r["all_ex"] for v in out.values() for r in v]; B = [r["B_ex"] for v in out.values() for r in v]
out["summary"] = dict(n=len(A), all_ex_mean=float(np.mean(A)), all_ex_range=[float(min(A)), float(max(A))], frac_all_ge_vms=float(np.mean([x >= 0.0134 for x in A])),
                      B_ex_mean=float(np.mean(B)), frac_B_ge_vms=float(np.mean([x >= 0.048 for x in B])), frac_p_lt_01=float(np.mean([r["all_p"] < 0.01 for v in out.values() if isinstance(v, list) for r in v])))
print(json.dumps(out["summary"], indent=1)); json.dump(out, open(D / "out_label_gen_control.json", "w"), indent=1)

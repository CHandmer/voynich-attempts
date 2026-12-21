"""Discriminating probe (registered NOTES 2026-12-02): a black-box combiner on EXACTLY the CP3 named inputs.
GLMH = CP3's linear path + a hidden path (EmbeddingBag over the same feature keys -> d -> ReLU -> V, with the cache rows as extra
inputs). Early-stopped on the last ~10% of training positions (held out, whole pages at the end). 4 seeds, probabilities averaged. val only.
-> data/glm_hidden_val.npy, data/out_glm_hidden.json"""
import sys, json, math, time, pathlib, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glm as G
D = R / "data"; dev = G.dev; HID = 128
class GLMH(G.GLM):
    seed = 0
    def fit(self, text, feats, V, cache=None):
        torch.manual_seed(self.seed)
        self.V = V; self.ix = {c: i for i, c in enumerate(V)}; self.fid = {}
        self.cw = [torch.zeros(4, device=dev, requires_grad=True) for _ in (cache or [])]
        ids, offs = self._pack(feats, grow=True); y = torch.tensor([self.ix[c] for c in text], device=dev); T = len(y)
        self.emb = torch.nn.EmbeddingBag(len(self.fid), len(V), mode="sum").to(dev); torch.nn.init.zeros_(self.emb.weight)
        grp = [k[0] for k in sorted(self.fid, key=self.fid.get)]
        self.lamt = torch.tensor([self.lam.get(g, self.lam.get("*", 1e-5)) for g in grp], device=dev)[:, None]
        self.b = torch.zeros(len(V), device=dev, requires_grad=True)
        nc = len(cache or []); self.h1 = torch.nn.EmbeddingBag(len(self.fid), HID, mode="sum").to(dev)
        torch.nn.init.normal_(self.h1.weight, std=0.02); self.hc = torch.nn.Linear(nc * len(V), HID).to(dev) if nc else None
        self.h2 = torch.nn.Linear(HID, len(V)).to(dev); torch.nn.init.zeros_(self.h2.weight); torch.nn.init.zeros_(self.h2.bias)
        C = torch.cat([torch.as_tensor(F, device=dev) for F, _ in cache], 1) if nc else None
        cut = int(T * 0.9); tr_m = torch.zeros(T, dtype=torch.bool, device=dev); tr_m[:cut] = True
        params = list(self.emb.parameters()) + [self.b] + self.cw + list(self.h1.parameters()) + list(self.h2.parameters()) + (list(self.hc.parameters()) if nc else [])
        opt = torch.optim.Adam(params, lr=0.003); best = (1e9, None)
        for s in range(1500):
            lo = self._logits(ids, offs, cache, C, train=True)
            l = torch.nn.functional.cross_entropy(lo, y, reduction="none")
            loss = l[tr_m].mean() + (self.lamt * self.emb.weight ** 2).sum() + 1e-5 * (self.h1.weight ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if dev == "cuda": torch.cuda.synchronize(); time.sleep(0.02)   # shared GPU: duty cycle <= 50%
            if s % 10 == 9:
                with torch.no_grad(): hv = torch.nn.functional.cross_entropy(self._logits(ids, offs, cache, C), y, reduction="none")[~tr_m].mean().item()
                if hv < best[0]: best = (hv, {k: v.detach().clone() for k, v in self._state().items()}, s)
        for k, v in self._state().items(): v.data.copy_(best[1][k])
        self.best_step = best[2]; return self
    def _state(self):
        st = {"emb": self.emb.weight, "b": self.b, "h1": self.h1.weight, "h2w": self.h2.weight, "h2b": self.h2.bias}
        st.update({f"cw{i}": w for i, w in enumerate(self.cw)})
        if self.hc is not None: st.update(hcw=self.hc.weight, hcb=self.hc.bias)
        return st
    def _logits(self, ids, offs, cache, C, train=False):
        h = self.h1(ids, offs)
        if C is not None: h = h + self.hc(C)
        h = torch.relu(h)
        if train: h = torch.nn.functional.dropout(h, 0.2)
        return self.emb(ids, offs) + self.b + self._cache_term(cache) + self.h2(h)
    @torch.no_grad()
    def bits(self, text, feats, cache=None):
        ids, offs = self._pack(feats); y = torch.tensor([self.ix[c] for c in text], device=dev)
        C = torch.cat([torch.as_tensor(F, device=dev) for F, _ in cache], 1) if cache else None
        return (torch.nn.functional.cross_entropy(self._logits(ids, offs, cache, C), y, reduction="none") / math.log(2)).cpu().numpy()
P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
CP4 = "--cp4" in sys.argv; tag = "cp4" if CP4 else "cp3"
lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]; groups = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]
if CP4: lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]; groups += ["XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
G.GLM_orig = G.GLM; G.GLM = GLMH; Pr = []; steps = []
for s in range(4):
    GLMH.seed = s; b, e, _, _ = G.run_split(groups, P, lam, V); Pr.append(2.0 ** -b.astype(np.float64)); steps.append(G.run_split.last.best_step)
    print("seed", s, "best step", steps[-1], "val bpw", G.per_word(b, e[2])[0], flush=True)
ens = -np.log2(np.mean(Pr, axis=0)); np.save(D / f"glm_hidden_{tag}_val.npy", ens)
cp3 = None
G.GLM = G.GLM_orig; b0, _, _, _ = G.run_split(groups, P, lam, V); np.save(D / f"glm_{tag}_val_bits_h.npy", b0)
tf = np.load(D / "glm_floor_big4_val.npy"); ok = ~np.isnan(tf); sp = [x for x in e[2] if ok[x[0]:x[0] + x[1]].all()]
pw = lambda b: float(sum(b[a:a + n].sum() for a, n, c, pi in sp) / len(sp))
r = dict(base=tag, cp3=pw(b0), hidden_ens=pw(ens), big4=pw(tf), steps=steps); r["closed_share"] = (r["cp3"] - r["hidden_ens"]) / (r["cp3"] - r["big4"])
print(json.dumps(r), flush=True); json.dump(r, open(D / ("out_glm_hidden_cp4.json" if CP4 else "out_glm_hidden.json"), "w"), indent=1)

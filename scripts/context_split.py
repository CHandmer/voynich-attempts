"""Pre-registered (NOTES 2026-11-24): context-limited transformers. Same model and training as longrange.transformer_bpc,
with an attention mask that limits each position to its own word, word + previous word, its own line, or the full window.
-> data/out_context_split.json"""
import sys, json, math, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.streams import corpora
MODES = ("word", "word2", "line", "full")
import os, time
THROTTLE = float(os.environ.get("GPU_THROTTLE", "0"))

def run(train, val, test, seed, mode, steps=6000, ctx=256, d=192, L=4, H=4, dev="cuda", per_char=False, labs=None, keep_model=False, init_state=None):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    V = sorted(set(train + val + test)); idx = {c: i for i, c in enumerate(V)}
    enc = lambda s: torch.tensor([idx[c] for c in s], dtype=torch.long, device=dev)
    tr, va, te = enc(train), enc(val), enc(test)
    nV = len(V)
    if labs is not None:   # dialect label packed into the token index: token + nV * label (label never predicted)
        lt = lambda z: torch.tensor([int(c, 36) for c in z], dtype=torch.long, device=dev)   # base 36: '0'-'9','a'-'z' (2026-12-02; digits unchanged)
        nlab = 3 if max(max(int(c, 36) for c in z) for z in labs) < 3 else 36
        tr, va, te = tr + nV * lt(labs[0]), va + nV * lt(labs[1]), te + nV * lt(labs[2])
    SP, NL = idx.get(" ", -1), idx["\n"]
    causal = torch.tril(torch.ones(ctx, ctx, dtype=torch.bool, device=dev))
    def fm(ok): return torch.zeros(ok.shape, device=dev).masked_fill(~ok, float("-inf")).repeat_interleave(H, 0)
    def mask(x):
        """-> (first-layer mask, later-layer mask), additive (B*H, T, T). Masks stack across layers, so only closed sets are exact:
        word / line / full use one closed mask; word2 lets layer 1 see the previous word and keeps later layers inside the word;
        wordkK lets layer 1 see the last K chars of the word and later layers only the position itself; wordd is its control (layer 1 whole word)."""
        T = x.shape[1]; c = causal[:T, :T][None].expand(x.shape[0], T, T)
        if mode == "full": m = fm(c); return m, m
        sep = (x == NL) if mode == "line" else ((x == NL) | (x == SP))
        seg = torch.cumsum(sep.long(), 1); dif = seg[:, :, None] - seg[:, None, :]
        same = c & (dif == 0)
        if mode in ("word", "line"): m = fm(same); return m, m
        if mode == "word2": return fm(c & (dif >= 0) & (dif <= 1)), fm(same)
        if mode.startswith("wordp"):   # current word + last K chars of the previous word (layer 1 only)
            K = int(mode[5:]); ar = torch.arange(T, device=dev)[None].expand(x.shape[0], T)
            st = torch.cummax(torch.where(sep, ar, torch.zeros_like(ar)), 1).values          # start (separator) index of each position's segment
            near = (ar[:, None, :] >= (st[:, :, None] - K))                                      # key index >= segment start - K
            return fm(same | (c & (dif == 1) & near)), fm(same)
        diag = torch.eye(T, dtype=torch.bool, device=dev)[None].expand(x.shape[0], T, T)
        if mode == "wordd": return fm(same), fm(diag)
        k = int(mode[5:]); ar = torch.arange(T, device=dev)
        return fm(same & ((ar[:, None] - ar[None, :]) <= k)[None]), fm(diag)
    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.emb = nn.Embedding(len(V), d); s.pos = nn.Embedding(ctx, d)
            layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.2, batch_first=True, norm_first=True)
            s.tf = nn.TransformerEncoder(layer, L, enable_nested_tensor=False); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, len(V))
            if labs is not None: s.lab = nn.Embedding(nlab, d)
        def forward(s, x):
            T = x.shape[1]; xb = x % nV; h = s.emb(xb) + s.pos(torch.arange(T, device=x.device)); m0, m1 = mask(xb)
            if labs is not None: h = h + s.lab(x // nV)
            for i, lay in enumerate(s.tf.layers): h = lay(h, src_mask=m0 if i == 0 else m1)
            return s.out(s.ln(h))
    m = M().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    def batch(data, B=64):
        ix = torch.randint(0, len(data) - ctx - 1, (B,), device=dev)
        return torch.stack([data[i:i + ctx] for i in ix]), torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    @torch.no_grad()
    def evaluate(data, stride=128, vec=None):
        m.eval(); tot, n = 0.0, 0; starts = list(range(0, max(1, len(data) - ctx), stride))
        for k in range(0, len(starts), 64):
            ss = starts[k:k + 64]; x = torch.stack([data[s:s + ctx] for s in ss]); y = torch.stack([data[s + 1:s + ctx + 1] for s in ss])
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x).float()
            nll = F.cross_entropy(lo.reshape(-1, len(V)), (y % nV).reshape(-1), reduction="none").view(len(ss), ctx)
            for j, s in enumerate(ss):
                a = 0 if s == 0 else ctx - stride; tot += nll[j, a:].sum().item(); n += ctx - a
                if vec is not None: vec[s + 1 + a:s + 1 + ctx] = nll[j, a:].float().cpu().numpy() / math.log(2)
        m.train(); return tot / n / math.log(2), n
    best, best_state, bad = 9e9, None, 0
    if init_state is not None: steps = 0; best = float('nan'); best_state = torch.load(init_state, map_location=dev)   # saved model, no training (2026-12-14)
    for step in range(steps):
        x, y = batch(tr)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x)
        loss = F.cross_entropy(lo.float().reshape(-1, len(V)), (y % nV).reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if THROTTLE: torch.cuda.synchronize(); time.sleep(THROTTLE)   # shared GPU: cap duty cycle
        if step % 250 == 249:
            v, _ = evaluate(va)
            if v < best - 1e-3: best, bad = v, 0; best_state = {k: t.clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 6: break
    m.load_state_dict(best_state); vec = np.full(len(te), np.nan) if per_char else None; t, n = evaluate(te, vec=vec)
    out = dict(val=best, test=t, n=n, per_char=vec)
    if keep_model: m.eval(); out.update(model=m, idx=idx, nV=nV)   # for intervention probes (remainder_probe.py, 2026-12-14)
    return out

if __name__ == "__main__":
    C = corpora(); out = {}
    for name, dd in C.items():
        out[name] = {}
        for mode in MODES:
            rs = [run(dd["train"], dd["val"], dd["test"], s, mode) for s in range(2)]
            out[name][mode] = dict(test=[r["test"] for r in rs], mean=float(np.mean([r["test"] for r in rs])), half_spread=float(abs(rs[0]["test"] - rs[1]["test"]) / 2), n=rs[0]["n"])
            print(name, mode, out[name][mode], flush=True)
        o = out[name]; dec = {}
        for a, b, lab in (("word", "word2", "previous word"), ("word2", "line", "rest of line"), ("line", "full", "beyond line")):
            g = o[a]["mean"] - o[b]["mean"]; thr = 3 * (o[a]["half_spread"] + o[b]["half_spread"])
            dec[lab] = dict(gain_bpc=g, threshold=thr, carries=bool(g > thr), bits=g * o["full"]["n"])
        o["decomposition"] = dec; print(name, json.dumps(dec), flush=True)
        json.dump(out, open(D / "out_context_split.json", "w"), indent=1)
    v = out["VMS"]; P1 = (v["word2"]["mean"] - v["full"]["mean"]) < 0.03
    bl = {k: out[k]["decomposition"]["beyond line"]["gain_bpc"] for k in out}
    P2 = bl["VMS"] < min(bl["Latin"], bl["Italian"])
    out["_verdict"] = dict(P1_word2_minus_full_lt_0p03=P1, word2_minus_full=v["word2"]["mean"] - v["full"]["mean"], P2_beyond_line_smaller=P2, beyond_line=bl)
    print(json.dumps(out["_verdict"], indent=1)); json.dump(out, open(D / "out_context_split.json", "w"), indent=1)

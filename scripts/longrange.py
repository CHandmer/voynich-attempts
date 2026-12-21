"""Pre-registered long-range structure test (see NOTES.md, 'PRE-REGISTERED ... long-range structure test').
Held-out bits/char of interpolated Kneser-Ney char n-grams (n=1..8) vs a small char transformer, per corpus at
matched size. G = (BPC_best_ngram - BPC_transformer) / BPC_3gram.
Usage: longrange.py [--seeds 2] [--only NAME,...]   -> data/out_longrange.json
"""
import sys, json, pathlib, random, math, re, zlib, argparse, time
from collections import defaultdict, Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text

# ---------------- corpora ----------------
def vms_blocks():
    split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
    def sp(f):
        if f in split0: return split0[f]
        r = zlib.crc32(f.encode()) % 7
        return "test" if r == 3 else "val" if r == 6 else "train"
    pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        pages.setdefault(l.page, []).append(" ".join(l.words))
    return [(sp(f), "\n".join(ls) + "\n") for f, ls in pages.items()]

def lang_blocks(fname, total, block=1500, shuffle_words=False, seed=0):
    t = strip_gutenberg(open(R / "data/corpora" / fname, encoding="utf-8", errors="ignore").read())
    rng = random.Random(seed); lines = []
    for x in t.split("\n"):
        ws = normalize_text(x)
        if not ws: continue
        if shuffle_words: rng.shuffle(ws)
        lines.append(" ".join(ws))
    text = "\n".join(lines) + "\n"
    text = re.sub(r"[^a-z \n]", "", text.replace("ß", "ss"))[:total]
    out = []
    for k in range(0, len(text), block):
        r = (k // block) % 7
        out.append(("test" if r == 3 else "val" if r == 6 else "train", text[k:k + block]))
    return out

def join(blocks, which):
    return "".join(b for s, b in blocks if s in which)

# ---------------- Kneser-Ney ----------------
class KN:
    def __init__(self, text, N, d=0.75):
        self.N, self.d = N, d; self.V = sorted(set(text)) ; self.c = [defaultdict(Counter) for _ in range(N + 1)]
        for n in range(1, N + 1):
            for i in range(n - 1, len(text)):
                self.c[n][text[i - n + 1:i]][text[i]] += 1
        # continuation counts for lower orders
        self.cc = [defaultdict(Counter) for _ in range(N + 1)]
        for n in range(2, N + 1):
            for ctx, cnt in self.c[n].items():
                for ch in cnt: self.cc[n - 1][ctx[1:]][ch] += 1
        self.tot = [dict() for _ in range(N + 1)]; self.tc = [dict() for _ in range(N + 1)]
        for n in range(1, N + 1):
            src = self.c[n] if n == N else self.cc[n]
            for ctx, cnt in src.items(): self.tot[n][ctx] = (sum(cnt.values()), len(cnt))
        self.top = N
    def prob(self, ctx, ch, n=None):
        n = self.N if n is None else n
        if n == 0: return 1.0 / (len(self.V) + 1)
        ctx = ctx[-(n - 1):] if n > 1 else ""
        if n == 0: return 1.0 / (len(self.V) + 1)
        src = self.c[n] if n == self.top else self.cc[n]
        if ctx not in src: return self.prob(ctx, ch, n - 1)
        tot, types = self.tot[n][ctx]; cnt = src[ctx].get(ch, 0)
        return max(cnt - self.d, 0) / tot + self.d * types / tot * self.prob(ctx, ch, n - 1)
    def bpc(self, text, prefix=""):
        full = prefix + text; s = 0.0; off = len(prefix)
        for i in range(off, len(full)):
            s -= math.log2(self.prob(full[max(0, i - self.N + 1):i], full[i]))
        return s / len(text)
    def sample(self, n, seed=0, start="\n"):
        rng = random.Random(seed); out = start; V = self.V
        for _ in range(n):
            ctx = out[-(self.N - 1):]; ps = np.array([self.prob(ctx, v) for v in V]); ps /= ps.sum()
            out += V[rng.choices(range(len(V)), weights=ps)[0]]
        return out[len(start):]

# ---------------- transformer ----------------
def transformer_bpc(train, val, test, seed, steps=6000, ctx=256, d=192, L=4, H=4, dev="cuda", per_char=False, eval_stride=None, hist=None, return_model=False):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    V = sorted(set(train + val + test)); idx = {c: i for i, c in enumerate(V)}
    enc = lambda s: torch.tensor([idx[c] for c in s], dtype=torch.long)
    tr, va, te = enc(train).to(dev), enc(val).to(dev), enc(test).to(dev)
    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.emb = nn.Embedding(len(V), d); s.pos = nn.Embedding(ctx, d)
            layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.2, batch_first=True, norm_first=True)
            s.tf = nn.TransformerEncoder(layer, L); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, len(V))
            s.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), 1))
        def forward(s, x):
            T = x.shape[1]; h = s.emb(x) + s.pos(torch.arange(T, device=x.device))
            return s.out(s.ln(s.tf(h, mask=s.mask[:T, :T], is_causal=True)))
    m = M().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    def batch(data, B=64):
        ix = torch.randint(0, len(data) - ctx - 1, (B,), device=dev)
        return torch.stack([data[i:i + ctx] for i in ix]), torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    @torch.no_grad()
    def evaluate(data, stride=None, vec=None):
        stride = stride or min(128, ctx // 2)
        m.eval(); tot, n = 0.0, 0
        # first window scores all its positions, later windows only their last `stride` positions
        starts = list(range(0, max(1, len(data) - ctx), stride))
        for k in range(0, len(starts), 64):
            ss = starts[k:k + 64]; x = torch.stack([data[s:s + ctx] for s in ss]); y = torch.stack([data[s + 1:s + ctx + 1] for s in ss])
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x).float()
            nll = F.cross_entropy(lo.reshape(-1, len(V)), y.reshape(-1), reduction="none").view(len(ss), ctx)
            for j, s in enumerate(ss):
                a = 0 if s == 0 else ctx - stride
                tot += nll[j, a:].sum().item(); n += ctx - a
                if vec is not None: vec[s + 1 + a:s + 1 + ctx] = nll[j, a:].cpu().numpy() / math.log(2)
        m.train(); return tot / n / math.log(2)
    best, best_state, bad = 9e9, None, 0
    for step in range(steps):
        x, y = batch(tr)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x)
        loss = F.cross_entropy(lo.float().reshape(-1, len(V)), y.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 249:
            v = evaluate(va)
            if v < best - 1e-3: best, bad = v, 0; best_state = {k: t.clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 6: break
    m.load_state_dict(best_state)
    if return_model:
        m.eval(); return dict(val=best, model=m, idx=idx)
    if hist:   # score each test position i >= max(hist) from exactly h preceding glyphs, for each h in hist
        m.eval(); H0 = max(hist); out = {}
        with torch.no_grad():
            for h in hist:
                v = np.full(len(te), np.nan)
                for k in range(H0, len(te), 512):
                    ii = torch.arange(k, min(k + 512, len(te)), device=dev)
                    x = torch.stack([te[i - h:i] for i in ii])
                    with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x)[:, -1].float()
                    v[k:k + len(ii)] = (F.cross_entropy(lo, te[ii], reduction="none") / math.log(2)).cpu().numpy()
                out[h] = v
        return dict(val=best, hist=out)
    if per_char:
        vec = np.full(len(te), np.nan); bpc = evaluate(te, stride=eval_stride, vec=vec)
        return dict(val=best, test=bpc, per_char=vec)
    return dict(val=best, test=evaluate(te), params=sum(p.numel() for p in m.parameters()), steps=step + 1)

# ---------------- main ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--only", default="")
    a = ap.parse_args()
    vb = vms_blocks(); total = sum(len(b) for _, b in vb)
    corpora = {"VMS": vb}
    langs = [("Latin", "pg23306.txt"), ("Italian", "pg1012.txt"), ("Spanish", "pg2000.txt"), ("German", "pg2229.txt"), ("English", "pg10.txt")]
    for k, f in langs:
        corpora[k] = lang_blocks(f, total)
        corpora[k + " (words shuffled in line)"] = lang_blocks(f, total, shuffle_words=True)
    # Latin Descartes is ~150k chars only: top up with Pliny if short
    if sum(len(b) for _, b in corpora["Latin"]) < 0.8 * total: print("warning: Latin short", sum(len(b) for _, b in corpora["Latin"]))
    vtrain = join(vb, {"train"})
    kn5 = KN(vtrain, 5); synth = kn5.sample(total, seed=1)
    corpora["VMS-fitted 5-gram sample (control)"] = [(("test" if (k // 1500) % 7 == 3 else "val" if (k // 1500) % 7 == 6 else "train"), synth[k:k + 1500]) for k in range(0, len(synth), 1500)]
    out_p = R / "data/out_longrange.json"
    res = json.load(open(out_p)) if out_p.exists() else {}
    only = set(x for x in a.only.split(",") if x)
    for name, blocks in corpora.items():
        if only and name not in only: continue
        tr, va, te = join(blocks, {"train"}), join(blocks, {"val"}), join(blocks, {"test"})
        r = dict(chars=dict(train=len(tr), val=len(va), test=len(te)), alphabet=len(set(tr)))
        t0 = time.time()
        r["ngram"] = {}
        for n in range(1, 9):
            r["ngram"][n] = KN(tr, n).bpc(te, prefix=tr[-(n - 1):] if n > 1 else "")
        r["tf"] = [transformer_bpc(tr, va, te, seed=s) for s in range(a.seeds)]
        bn = min(r["ngram"].values()); bt = float(np.mean([x["test"] for x in r["tf"]]))
        r["best_ngram"] = bn; r["best_n"] = int(min(r["ngram"], key=r["ngram"].get)); r["tf_mean"] = bt
        r["G"] = (bn - bt) / r["ngram"][3]
        res[name] = r; json.dump(res, open(out_p, "w"), indent=1)
        print(f"{name:40s} A={r['alphabet']:2d} test={len(te):6d}  3g={r['ngram'][3]:.3f} best ng={bn:.3f} (n={r['best_n']})  tf={bt:.3f} "
              f"[{', '.join(f'{x['test']:.3f}' for x in r['tf'])}]  G={r['G']:+.3f}  ({time.time()-t0:.0f}s)", flush=True)

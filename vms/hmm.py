"""Discrete HMM on glyph streams, fitted by gradient (Adam on logits) with the scaled forward algorithm, on GPU.
bits(text) = exact -log2 p(text) with the state carried across the whole stream."""
import math, torch
class HMM(torch.nn.Module):
    def __init__(s, K, V, seed=0):
        super().__init__(); g = torch.Generator().manual_seed(seed)
        s.pi = torch.nn.Parameter(torch.randn(K, generator=g) * 0.1)
        s.A = torch.nn.Parameter(torch.randn(K, K, generator=g) * 1.0)
        s.B = torch.nn.Parameter(torch.randn(K, V, generator=g) * 1.0)
    def probs(s): return s.pi.softmax(0), s.A.softmax(1), s.B.softmax(1)
    def nll(s, x, alpha0=None):
        """x: (Bt, T) long. returns total nats per sequence (Bt,), final alpha"""
        pi, A, B = s.probs(); Bt, T = x.shape
        a = (pi.expand(Bt, -1) if alpha0 is None else alpha0) * B[:, x[:, 0]].T
        c = a.sum(1); a = a / c[:, None]; ll = c.log()
        for t in range(1, T):
            a = (a @ A) * B[:, x[:, t]].T; c = a.sum(1); a = a / c[:, None]; ll = ll + c.log()
        return -ll, a
def fit(train, val, V, K, seed=0, steps=1500, T=128, Bt=256, lr=0.05, dev="cuda", log=False):
    torch.manual_seed(seed); m = HMM(K, V, seed).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr)
    tr = torch.tensor(train, device=dev); best, bs = 9e9, None
    for st in range(steps):
        ix = torch.randint(0, len(tr) - T, (Bt,), device=dev); x = torch.stack([tr[i:i + T] for i in ix])
        loss = m.nll(x)[0].sum() / (Bt * T); opt.zero_grad(); loss.backward(); opt.step()
        if st % 250 == 249 or st == steps - 1:
            v = bits(m, val, dev)
            if log: print(K, st, round(loss.item() / math.log(2), 4), round(v, 4), flush=True)
            if v < best: best, bs = v, {k: t.detach().clone() for k, t in m.state_dict().items()}
    m.load_state_dict(bs); return m, best
@torch.no_grad()
def bits(m, seq, dev="cuda", chunk=4096):
    x = torch.tensor(seq, device=dev); tot = 0.0; a = None
    for i in range(0, len(x), chunk):
        n, a = m.nll(x[None, i:i + chunk], a); tot += n.item()
    return tot / len(x) / math.log(2)

"""Integer arithmetic coder (32-bit, Witten-Neal-Cleary with carry-free bit-plus-follow) and an adaptive escape-blended n-gram
model over bytes (the compression-ladder n-gram made into a real coder). Used by cscatter_run.py and cscatter_nn.py.
Container: 4-byte big-endian length, then the coded bits. python -I."""
import sys, struct
import numpy as np
PREC = 32; TOP = (1 << PREC) - 1; HALF = 1 << (PREC - 1); Q1 = 1 << (PREC - 2); Q3 = 3 * Q1
FTOT_BITS = 16
class Enc:
    def __init__(self): self.lo, self.hi, self.pend, self.bits = 0, TOP, 0, []
    def _out(self, b):
        self.bits.append(b); self.bits.extend([1 - b] * self.pend); self.pend = 0
    def code(self, cum, f, tot):
        r = self.hi - self.lo + 1
        self.hi = self.lo + r * (cum + f) // tot - 1; self.lo = self.lo + r * cum // tot
        while True:
            if self.hi < HALF: self._out(0)
            elif self.lo >= HALF: self._out(1); self.lo -= HALF; self.hi -= HALF
            elif self.lo >= Q1 and self.hi < Q3: self.pend += 1; self.lo -= Q1; self.hi -= Q1
            else: break
            self.lo = 2 * self.lo; self.hi = 2 * self.hi + 1
    def finish(self):
        self.pend += 1; self._out(0 if self.lo < Q1 else 1)
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))
class Dec:
    def __init__(self, data):
        self.data, self.pos = data, 0; self.lo, self.hi, self.v = 0, TOP, 0
        for _ in range(PREC): self.v = 2 * self.v + self._bit()
    def _bit(self):
        i = self.pos; self.pos += 1
        return (self.data[i >> 3] >> (7 - (i & 7))) & 1 if (i >> 3) < len(self.data) else 0
    def target(self, tot):
        r = self.hi - self.lo + 1
        return ((self.v - self.lo + 1) * tot - 1) // r
    def update(self, cum, f, tot):
        r = self.hi - self.lo + 1
        self.hi = self.lo + r * (cum + f) // tot - 1; self.lo = self.lo + r * cum // tot
        while True:
            if self.hi < HALF: pass
            elif self.lo >= HALF: self.lo -= HALF; self.hi -= HALF; self.v -= HALF
            elif self.lo >= Q1 and self.hi < Q3: self.lo -= Q1; self.hi -= Q1; self.v -= Q1
            else: break
            self.lo = 2 * self.lo; self.hi = 2 * self.hi + 1; self.v = 2 * self.v + self._bit()
def quantize(p):
    """float probabilities over the symbols -> integer frequencies, every symbol >= 1, total exactly 2^16."""
    f = np.floor(p * ((1 << FTOT_BITS) - len(p))).astype(np.int64) + 1
    f[int(np.argmax(f))] += (1 << FTOT_BITS) - int(f.sum())
    return f
def code_stream(data, probs_fn):
    """probs_fn(history_bytes) is stateful; called once per position with the previous symbol (or None)."""
    e = Enc(); prev = None
    for b in data:
        f = quantize(probs_fn(prev)); cum = int(f[:b].sum()); e.code(cum, int(f[b]), 1 << FTOT_BITS); prev = b
    return struct.pack(">I", len(data)) + e.finish()
def decode_stream(blob, probs_fn):
    n = struct.unpack(">I", blob[:4])[0]; d = Dec(blob[4:]); out = bytearray(); prev = None
    for _ in range(n):
        f = quantize(probs_fn(prev)); c = np.cumsum(f); t = d.target(1 << FTOT_BITS)
        b = int(np.searchsorted(c, t, side="right")); cum = int(c[b] - f[b]); d.update(cum, int(f[b]), 1 << FTOT_BITS)
        out.append(b); prev = b
    return bytes(out)
class NGram:
    """Adaptive Witten-Bell blend of orders 0..K over bytes, base uniform over 256 (so no alphabet header)."""
    def __init__(self, K=5):
        self.K, self.hist, self.tab = K, b"", [dict() for _ in range(K + 1)]
    def __call__(self, prev):
        if prev is not None:
            self.hist = (self.hist + bytes([prev]))[-(self.K + 1):]
            for k in range(self.K + 1):
                if len(self.hist) - 1 >= k:
                    ctx = self.hist[len(self.hist) - 1 - k:len(self.hist) - 1]
                    a = self.tab[k].get(ctx)
                    if a is None: a = self.tab[k][ctx] = np.zeros(256, np.int64)
                    a[prev] += 1
        p = np.full(256, 1 / 256)
        for k in range(min(self.K, len(self.hist)) + 1):
            a = self.tab[k].get(self.hist[len(self.hist) - k:] if k else b"")
            if a is None: continue
            n = a.sum(); u = np.count_nonzero(a)
            if n: p = (a + u * p) / (n + u)
        return p
if __name__ == "__main__":
    mode, K, src, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    data = open(src, "rb").read()
    out = code_stream(data, NGram(K)) if mode == "c" else decode_stream(data, NGram(K))
    open(dst, "wb").write(out)

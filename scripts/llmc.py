"""Pretrained-LLM compression under a learned glyph mapping (registration: reports/llm_compress_registration.md).
Shared pieces: label-blind mapping, allowed-token set, ONE incremental step function used identically by encoder and decoder,
a wide-total integer arithmetic coder, archive format. The LLM's weights and tokenizer are loaded from data/hf and are NOT counted.
usage:
  llmc.py c MODEL MAP.json IN OUT        compress IN (raw stream bytes) with the mapping
  llmc.py d MODEL IN OUT                 decompress (mapping comes from the archive)
python -I."""
import sys, os, json, struct, zlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
MAGIC = b"VLM1"; P = 64; TOT = 1 << 28; W, KEEP = 1024, 512          # coder precision, frequency total, context window and reset keep

def load(model_dir, dtype="float32"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.use_deterministic_algorithms(True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype)).cuda().eval()
    return tok, m

def allowed_ids(tok, chars):
    """token ids whose text uses only the given characters (same set for search, test and coder)."""
    cs = set(chars); out = []
    for i in range(len(tok)):
        s = tok.decode([i])
        if s and set(s) <= cs: out.append(i)
    return np.array(out)

class Step:
    """incremental next-token distribution over the allowed ids. Reset rule: when the cache would exceed W tokens, re-prime with
    the last KEEP tokens in one forward pass. Encoder and decoder call exactly this, in the same order."""
    def __init__(s, tok, m, allowed, prefix):
        import torch
        s.t, s.m, s.al = torch, m, torch.tensor(allowed).cuda(); s.hist = list(tok.encode(prefix)); s.cache = None; s.n = 0
    def __call__(s, prev):
        t = s.t
        with t.no_grad():
            if prev is not None: s.hist.append(int(prev))
            if s.cache is None or s.n >= W:
                ctx = s.hist[-KEEP:]; o = s.m(t.tensor([ctx]).cuda(), use_cache=True); s.cache = o.past_key_values; s.n = len(ctx)
            else:
                o = s.m(t.tensor([[s.hist[-1]]]).cuda(), past_key_values=s.cache, use_cache=True); s.cache = o.past_key_values; s.n += 1
            z = o.logits[0, -1].float()[s.al].double().cpu().numpy()
        z = z - z.max(); p = np.exp(z); return p / p.sum()

def quant(p):
    f = np.floor(p * (TOT - len(p))).astype(np.int64) + 1; return f

class Enc:
    def __init__(s): s.lo, s.hi, s.pend, s.bits = 0, (1 << P) - 1, 0, []
    def put(s, b):
        s.bits.append(b); s.bits.extend([1 - b] * s.pend); s.pend = 0
    def code(s, c0, c1, tot):
        r = s.hi - s.lo + 1; s.hi = s.lo + r * c1 // tot - 1; s.lo = s.lo + r * c0 // tot
        H, Q = 1 << (P - 1), 1 << (P - 2)
        while True:
            if s.hi < H: s.put(0)
            elif s.lo >= H: s.put(1); s.lo -= H; s.hi -= H
            elif s.lo >= Q and s.hi < 3 * Q: s.pend += 1; s.lo -= Q; s.hi -= Q
            else: break
            s.lo, s.hi = 2 * s.lo, 2 * s.hi + 1
    def done(s):
        s.pend += 1; s.put(0 if s.lo < (1 << (P - 2)) else 1)
        b = s.bits + [0] * (-len(s.bits) % 8); return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))

class Dec:
    def __init__(s, data):
        s.d, s.i, s.lo, s.hi, s.v = data, 0, 0, (1 << P) - 1, 0
        for _ in range(P): s.v = 2 * s.v + s.bit()
    def bit(s):
        j = s.i; s.i += 1; return (s.d[j >> 3] >> (7 - (j & 7))) & 1 if (j >> 3) < len(s.d) else 0
    def code(s, cum, tot):
        r = s.hi - s.lo + 1; target = ((s.v - s.lo + 1) * tot - 1) // r
        k = int(np.searchsorted(cum, target, side="right")) - 1; c0, c1 = int(cum[k]), int(cum[k + 1])
        s.hi = s.lo + r * c1 // tot - 1; s.lo = s.lo + r * c0 // tot
        H, Q = 1 << (P - 1), 1 << (P - 2)
        while True:
            if s.hi < H: pass
            elif s.lo >= H: s.lo -= H; s.hi -= H; s.v -= H
            elif s.lo >= Q and s.hi < 3 * Q: s.lo -= Q; s.hi -= Q; s.v -= Q
            else: break
            s.lo, s.hi, s.v = 2 * s.lo, 2 * s.hi + 1, 2 * s.v + s.bit()
        return k

def charset(mp): return sorted(set("abcdefghijklmnopqrstuvwxyz") | set(mp.values()) | {" ", "\n"})   # fixed: same set as the search and test

def compress(tok, m, mp, data):
    """mp: {source byte (int): target char}; space and newline fixed. Archive = magic + json(mapping) + token count + payload."""
    text = "".join(" " if b == 32 else "\n" if b == 10 else mp[b] for b in data)
    ids = tok.encode(text); assert tok.decode(ids) == text, "tokenizer round trip failed"
    al = allowed_ids(tok, charset(mp)); pos = {int(a): k for k, a in enumerate(al)}
    st = Step(tok, m, al, "\n"); e = Enc(); prev = None; bits = 0.0
    for i in ids:
        f = quant(st(prev)); cum = np.concatenate([[0], np.cumsum(f)]); k = pos[i]; e.code(int(cum[k]), int(cum[k + 1]), int(cum[-1]))
        bits -= np.log2(f[k] / cum[-1]); prev = i
    mj = json.dumps({str(k): v for k, v in sorted(mp.items())}, separators=(",", ":"), ensure_ascii=True).encode()
    head = MAGIC + struct.pack(">HI", len(mj), len(ids)) + mj; pay = e.done()
    return head + pay, dict(header_bytes=len(head), payload_bytes=len(pay), tokens=len(ids), ideal_bits=bits, allowed=len(al))

def decompress(tok, m, blob):
    n, nt = struct.unpack(">HI", blob[4:10]); mp = {int(k): v for k, v in json.loads(blob[10:10 + n]).items()}
    al = allowed_ids(tok, charset(mp)); st = Step(tok, m, al, "\n"); d = Dec(blob[10 + n:]); prev = None; ids = []
    for _ in range(nt):
        f = quant(st(prev)); cum = np.concatenate([[0], np.cumsum(f)]); prev = int(al[d.code(cum, int(cum[-1]))]); ids.append(prev)
    inv = {v: k for k, v in mp.items()}; inv[" "] = 32; inv["\n"] = 10
    return bytes(inv[c] for c in tok.decode(ids))

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "c":
        tok, m = load(a[1]); mp = {int(k): v for k, v in json.load(open(a[2])).items()}
        blob, info = compress(tok, m, mp, open(a[3], "rb").read()); open(a[4], "wb").write(blob); print(json.dumps(info))
    elif a[0] == "d":
        tok, m = load(a[1]); open(a[3], "wb").write(decompress(tok, m, open(a[2], "rb").read()))

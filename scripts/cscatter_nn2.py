"""Neural compressor (registration: reports/compress_scatter_registration.md, part 2). Character LSTM + integer arithmetic coder.
Scheme S: train on the stream (GPU, <=50% duty), ship int8 weights (xz) + payload; coding runs step by step on the CPU (numpy
float32, single thread) identically in encoder and decoder.  Scheme O: online (nncp-style), CPU torch single thread, weights not shipped.
Archive = magic + scheme + json recipe + alphabet + length + [xz weights] + payload; every byte is counted. Code size = xz -9e of
this file + cscatter_ac.py.
usage:
  cscatter_nn.py c S|O RECIPE.json IN OUT          compress (trains first for S)
  cscatter_nn.py d IN OUT                          decompress (fresh process; recipe and weights come from the archive)
  cscatter_nn.py dev S|O RECIPE.json NAME           tuning objective on the dev pages of stream NAME (log appended)
  cscatter_nn.py final S|O RECIPE.json NAME         full-text total + held-back check (needs a clean committed tree)
python -I."""
import sys, os, io, json, lzma, struct, time, hashlib, pathlib, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]
if R.name == "data": R = R.parent   # running the shipped copy from data/cscatter/ship
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cscatter_ac as AC
D = R / "data/cscatter"; LOG = R / "reports/cscatter_tuning_log2.jsonl"
V0 = {"S": dict(emb=16, hid=128, layers=1, lr=3e-3, wd=0.0, seq=128, batch=32, epochs=20, qbits=8, seed=0),
      "O": dict(emb=16, hid=128, layers=1, lr=2e-3, block=32, window=128, seed=0)}
MAGIC = b"VNN2"

SHIP = D / "ship2"
def ship():
    """stripped copies (no docstrings/comments) of the two decoder files; these are what the round trip runs and what is counted."""
    import ast
    SHIP.mkdir(parents=True, exist_ok=True)
    KEEP = {"cscatter_nn2.py": {"build", "dequant", "shapes_of", "StepS", "build2", "NGramV", "StepO2", "decompress"}, "cscatter_ac.py": {"Dec", "quantize", "decode_stream"}}
    for f in ("cscatter_nn2.py", "cscatter_ac.py"):
        t = ast.parse(open(R / "scripts" / f).read())
        t.body = [n for n in t.body if (isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign)) or (isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant)) or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in KEEP[f]))]
        if f == "cscatter_nn2.py": t.body += ast.parse("open(sys.argv[3], 'wb').write(decompress(open(sys.argv[2], 'rb').read()))").body
        for n in ast.walk(t):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
        txt = ast.unparse(t) + "\n"
        if not (SHIP / f).exists() or (SHIP / f).read_text() != txt:   # write only on change (two workers share this copy)
            tmp = SHIP / (f + ".tmp" + str(os.getpid())); tmp.write_text(txt); os.replace(tmp, SHIP / f)
def code_size():
    ship(); return sum(len(lzma.compress((SHIP / f).read_bytes(), preset=9 | lzma.PRESET_EXTREME)) for f in ("cscatter_nn2.py", "cscatter_ac.py"))

# ---------------- model (torch for training; numpy step function for coding in scheme S)
def build(V, r):
    import torch
    torch.manual_seed(r["seed"])
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.emb = torch.nn.Embedding(V + 1, r["emb"])          # index V = start symbol
            s.rnn = torch.nn.LSTM(r["emb"], r["hid"], r["layers"], batch_first=True); s.out = torch.nn.Linear(r["hid"], V)
        def forward(s, x, h=None):
            y, h = s.rnn(s.emb(x), h); return s.out(y), h
    return Net()

def train_S(ids, V, r):
    """ids: np.int64 array of symbol indices. Returns the state dict (float32 numpy) after training on the GPU (duty-limited)."""
    import torch
    dev = "cuda"; net = build(V, r).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=r["lr"], weight_decay=r["wd"])
    x_all = torch.tensor(np.concatenate([[V], ids]), device=dev)                 # start symbol, then the text
    n = len(ids); spe = max(1, n // (r["seq"] * r["batch"])); steps = spe * r["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); g = torch.Generator(device="cpu").manual_seed(r["seed"])
    last = None
    for st in range(steps):
        off = torch.randint(0, n - r["seq"], (r["batch"],), generator=g)
        idx = (off[:, None] + torch.arange(r["seq"] + 1)[None]).to(dev)
        xb = x_all[idx]; logits, _ = net(xb[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), xb[:, 1:].reshape(-1).clamp(max=V - 1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        torch.cuda.synchronize(); now = time.time()
        if last is not None: time.sleep(1.15 * (now - last))                     # GPU duty <= ~50%
        last = time.time()
    return {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()}

def quant(sd, bits):
    """per-tensor symmetric quantisation -> (bytes, dequantised dict). Tensor order = sorted keys; shapes come from the recipe."""
    qmax = 2 ** (bits - 1) - 1; buf = io.BytesIO(); deq = {}
    for k in sorted(sd):
        w = sd[k]; s = float(np.abs(w).max()) / qmax or 1.0; q = np.clip(np.round(w / s), -qmax, qmax).astype(np.int8)
        buf.write(struct.pack(">f", s)); buf.write(q.tobytes()); deq[k] = (q.astype(np.float32) * np.float32(s))
    return buf.getvalue(), deq

def dequant(blob, shapes, bits):
    deq, p = {}, 0
    for k in sorted(shapes):
        s = np.float32(struct.unpack(">f", blob[p:p + 4])[0]); p += 4; m = int(np.prod(shapes[k]))
        deq[k] = (np.frombuffer(blob[p:p + m], np.int8).astype(np.float32) * s).reshape(shapes[k]); p += m
    return deq

def shapes_of(V, r):
    return {k: tuple(v.shape) for k, v in build(V, r).state_dict().items()}

class StepS:
    """numpy float32 LSTM step; identical in encoder and decoder."""
    def __init__(s, W, V, r):
        s.W, s.V, s.L, s.H = W, V, r["layers"], r["hid"]; s.h = [np.zeros(s.H, np.float32) for _ in range(s.L)]; s.c = [np.zeros(s.H, np.float32) for _ in range(s.L)]
        s.prev = V
    def __call__(s, prev):
        if prev is not None: s.prev = prev
        x = s.W["emb.weight"][s.prev]
        for l in range(s.L):
            g = s.W[f"rnn.weight_ih_l{l}"] @ x + s.W[f"rnn.bias_ih_l{l}"] + s.W[f"rnn.weight_hh_l{l}"] @ s.h[l] + s.W[f"rnn.bias_hh_l{l}"]
            i, f, gg, o = np.split(g, 4); sig = lambda z: np.float32(1) / (np.float32(1) + np.exp(-z))
            s.c[l] = sig(f) * s.c[l] + sig(i) * np.tanh(gg); s.h[l] = sig(o) * np.tanh(s.c[l]); x = s.h[l]
        z = (s.W["out.weight"] @ x + s.W["out.bias"]).astype(np.float64); z -= z.max(); p = np.exp(z); return p / p.sum()

class StepO:
    """online scheme: torch CPU, single thread. Codes with the current weights, then trains on the last `window` symbols every `block`."""
    def __init__(s, V, r):
        import torch
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); s.t = torch
        s.net = build(V, r); s.opt = torch.optim.Adam(s.net.parameters(), lr=r["lr"]); s.V, s.r = V, r
        s.hist = [V]; s.h = None; s.n = 0
    def __call__(s, prev):
        t = s.t
        if prev is not None:
            s.hist.append(prev); s.n += 1
            if s.n % s.r["block"] == 0:
                w = t.tensor(s.hist[-(s.r["window"] + 1):])[None]
                for _ in range(s.r.get("steps", 1)):
                    logits, _ = s.net(w[:, :-1]); loss = t.nn.functional.cross_entropy(logits[0], w[0, 1:])
                    s.opt.zero_grad(); loss.backward(); s.opt.step()
                with t.no_grad():                                   # refresh the state with the new weights, up to (not incl.) the last symbol
                    _, s.h = s.net(w[:, 1:-1]) if w.shape[1] > 2 else (None, None)
        with t.no_grad():
            logits, s.h = s.net(t.tensor([[s.hist[-1]]]), s.h)
        z = logits[0, 0].double(); z = z - z.max(); p = t.exp(z); return (p / p.sum()).numpy()


# ---------------- v2 (phase 2b): network + adaptive n-gram mixture, optional position inputs
def build2(V, r):
    import torch
    torch.manual_seed(r["seed"])
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.emb = torch.nn.Embedding(V + 1, r["emb"])
            if r.get("feat"): s.el = torch.nn.Embedding(64, r["emb"]); s.ew = torch.nn.Embedding(16, r["emb"])
            s.rnn = torch.nn.LSTM(r["emb"], r["hid"], r["layers"], batch_first=True); s.out = torch.nn.Linear(r["hid"], V)
        def forward(s, x, fl=None, fw=None, h=None):
            e = s.emb(x)
            if r.get("feat"): e = e + s.el(fl) + s.ew(fw)
            y, h = s.rnn(e, h); return s.out(y), h
    return Net()
class NGramV:
    """adaptive Witten-Bell blend of orders 0..K over V symbols, uniform base."""
    def __init__(s, K, V): s.K, s.V, s.h, s.tab = K, V, b"", [dict() for _ in range(K + 1)]
    def update(s, c):
        s.h = (s.h + bytes([c]))[-(s.K + 1):]
        for k in range(s.K + 1):
            if len(s.h) - 1 >= k:
                ctx = s.h[len(s.h) - 1 - k:len(s.h) - 1]; a = s.tab[k].get(ctx)
                if a is None: a = s.tab[k][ctx] = np.zeros(s.V)
                a[c] += 1
    def probs(s):
        p = np.full(s.V, 1 / s.V)
        for k in range(min(s.K, len(s.h)) + 1):
            a = s.tab[k].get(s.h[len(s.h) - k:] if k else b"")
            if a is None: continue
            n = a.sum(); u = np.count_nonzero(a)
            if n: p = (a + u * p) / (n + u)
        return p
class StepO2:
    """online LSTM (CPU torch, one thread) mixed with adaptive n-grams; mixture weights per in-word position, fixed-share Bayes update."""
    def __init__(s, V, r, alpha):
        import torch
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); s.t = torch
        s.net = build2(V, r); s.opt = torch.optim.Adam(s.net.parameters(), lr=r["lr"]); s.V, s.r = V, r
        s.nl = alpha.index(10) if 10 in alpha else -1; s.sp = alpha.index(32) if 32 in alpha else -1
        s.hist, s.fl, s.fw = [V], [0], [0]; s.h = None; s.n = 0; s.ng = [NGramV(k, V) for k in r.get("mix", [])]
        s.W = {}; s.last = None; s.lastb = 0; s.cache = None
    def __call__(s, prev):
        t, r = s.t, s.r
        if prev is not None:
            if s.last is not None and s.ng:
                w = s.W[s.lastb] * s.last[:, prev]; w = w / w.sum(); a = r.get("share", 0.02); s.W[s.lastb] = (1 - a) * w + a / len(w)
            for g in s.ng: g.update(prev)
            s.hist.append(prev); s.n += 1
            s.fl.append(0 if prev == s.nl else min(s.fl[-1] + 1, 63)); s.fw.append(0 if prev in (s.nl, s.sp) else min(s.fw[-1] + 1, 15))
            if s.n % r["block"] == 0:
                W_ = r["window"] + 1; w = t.tensor(s.hist[-W_:])[None]; fl = t.tensor(s.fl[-W_:])[None]; fw = t.tensor(s.fw[-W_:])[None]
                for _ in range(r.get("steps", 1)):
                    logits, _ = s.net(w[:, :-1], fl[:, :-1], fw[:, :-1]); loss = t.nn.functional.cross_entropy(logits[0], w[0, 1:])   # features aligned with the input symbol (fixed 2026-11-26)
                    s.opt.zero_grad(); loss.backward(); s.opt.step()
                with t.no_grad():
                    _, s.h = s.net(w[:, 1:-1], fl[:, 1:-1], fw[:, 1:-1]) if w.shape[1] > 2 else (None, None)
        with t.no_grad():
            logits, s.h = s.net(t.tensor([[s.hist[-1]]]), t.tensor([[s.fl[-1]]]), t.tensor([[s.fw[-1]]]), s.h)
        b = min(s.fw[-1], 7) if r.get("mixctx") else 0; bb = str(min(s.fw[-1], 7))
        z = logits[0, 0].double().numpy()
        if s.cache is not None: s.cache.append((z.astype(np.float32), [g.probs() for g in s.ng], min(s.fw[-1], 7)))
        E = r.get("edit", {})                                     # phase-2c hand edits (post-network only; header-counted)
        z = z / E.get("temp", {}).get(bb, 1.0) + np.array(E.get("bias", {}).get(bb, [0.0] * s.V)) / 16
        z = z - z.max(); p = np.exp(z); p = p / p.sum()
        if not s.ng: return p
        P = np.stack([p] + [g.probs() for g in s.ng])
        if b not in s.W: s.W[b] = np.array(E.get("w0", {}).get(bb, [1 / len(P)] * len(P)), float)
        s.last, s.lastb = P, b; q = s.W[b] @ P; return q / q.sum()

# ---------------- archive
def compress(scheme, r, data, train_ids=None, alpha=None):
    alpha = alpha or sorted(set(data)); ix = {b: i for i, b in enumerate(alpha)}; V = len(alpha); ids = np.array([ix[b] for b in data], np.int64)
    head = MAGIC + scheme.encode() + struct.pack(">H", len(json.dumps(r))) + json.dumps(r).encode() + bytes([V - 1]) + bytes(alpha)
    t0 = time.time()
    if scheme == "S":
        sd = train_S(ids if train_ids is None else train_ids, V, r); wb, deq = quant(sd, r["qbits"]); wx = lzma.compress(wb, preset=9 | lzma.PRESET_EXTREME)
        head += struct.pack(">I", len(wx)) + wx; fn = StepS(deq, V, r)
    else: wx = b""; fn = StepO2(V, r, alpha)
    t1 = time.time(); payload = AC.code_stream(bytes(ids.astype(np.uint8)), fn)
    return head + payload, dict(weights_bytes=len(wx), payload_bytes=len(payload), header_bytes=len(head) - len(wx) - (4 if scheme == "S" else 0),
                                train_s=round(t1 - t0, 1), code_s=round(time.time() - t1, 1))

def decompress(blob):
    assert blob[:4] == MAGIC; scheme = chr(blob[4]); n = struct.unpack(">H", blob[5:7])[0]; r = json.loads(blob[7:7 + n]); p = 7 + n
    V = blob[p] + 1; alpha = blob[p + 1:p + 1 + V]; p += 1 + V
    if scheme == "S":
        m = struct.unpack(">I", blob[p:p + 4])[0]; wb = lzma.decompress(blob[p + 4:p + 4 + m]); p += 4 + m
        fn = StepS(dequant(wb, shapes_of(V, r), r["qbits"]), V, r)
    else: fn = StepO2(V, r, list(alpha))
    ids = AC.decode_stream(blob[p:], fn); return bytes(alpha[i] for i in ids)

def roundtrip(blob, data, tag):
    """decode in a separate process, byte-compare."""
    w = D / "nnwork"; w.mkdir(exist_ok=True); a, b = w / f"{tag}.vnn", w / f"{tag}.out"; a.write_bytes(blob)
    t0 = os.times(); ship(); subprocess.run(["nice", "-n", "10", sys.executable, "-I", str(SHIP / "cscatter_nn2.py"), "d", str(a), str(b)], check=True); t1 = os.times()
    out = b.read_bytes(); return dict(lossless=out == data, sha_in=hashlib.sha256(data).hexdigest()[:16], sha_out=hashlib.sha256(out).hexdigest()[:16],
                                      dec_cpu_s=round((t1.children_user - t0.children_user) + (t1.children_system - t0.children_system), 1))

# ---------------- dev / held-back split (the fence)
def split(name):
    man = json.load(open(D / "manifest.json"))["texts"][name]; fn = D / "texts" / man["file"]
    lines = fn.read_bytes().decode("latin-1").split("\n")[:-1]; keys = (D / "texts" / man["file"].replace(".txt", ".pages")).read_text().split("\n")[:-1]
    assert len(lines) == len(keys); hb = set(man["held_back"])
    dev = "".join(l + "\n" for l, k in zip(lines, keys) if k not in hb).encode("latin-1")
    held = "".join(l + "\n" for l, k in zip(lines, keys) if k in hb).encode("latin-1")
    return fn.read_bytes(), dev, held

def total(info, n):
    cs = code_size(); arch = info["weights_bytes"] + info["payload_bytes"] + info["header_bytes"] + (4 if info["weights_bytes"] else 0)
    return dict(info, code_bytes=cs, archive_bytes=arch, total_bytes=arch + cs, bpc_total=(arch + cs) * 8 / n, bpc_archive=arch * 8 / n)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "c":
        r = dict(V0[a[1]], **json.load(open(a[2]))) if a[2] != "v0" else V0[a[1]]
        blob, info = compress(a[1], r, open(a[3], "rb").read()); open(a[4], "wb").write(blob); print(json.dumps(info))
    elif a[0] == "d":
        open(a[2], "wb").write(decompress(open(a[1], "rb").read()))
    elif a[0] == "cache":
        # phase 2c: per-position raw network logits, n-gram probs, bucket, symbol, over dev then held-back pages (VMS-eva, frozen recipe)
        r = dict(V0["O"], **json.load(open(a[1]))); full, dev, held = split("VMS-eva"); alpha = sorted(set(full)); ix = {c: i for i, c in enumerate(alpha)}
        fn = StepO2(len(alpha), r, alpha); fn.cache = []; prev = None; seq = [ix[c] for c in dev] + [ix[c] for c in held]
        for c in seq: fn(prev); prev = c
        Z = np.stack([x[0] for x in fn.cache]); G = np.stack([np.stack(x[1]) for x in fn.cache]); B = np.array([x[2] for x in fn.cache], np.int8)
        np.savez_compressed(a[2], Z=Z, G=G, B=B, X=np.array(seq, np.int16), ndev=len(dev), alpha=np.array(alpha, np.int16)); print("cached", Z.shape, G.shape)
    elif a[0] in ("dev", "final"):
        scheme, rp, name = a[1], a[2], a[3]; r = dict(V0[scheme], **(json.load(open(rp)) if rp != "v0" else {}))
        full, dev, held = split(name); out = dict(mode=a[0], scheme=scheme, recipe=r, text=name, when=time.strftime("%F %T"), label="v0" if rp == "v0" else ("handedit" if "edit" in json.load(open(rp)) else "tuned"))
        if a[0] == "dev":
            if name != "VMS-eva" and "--plumbing" not in a: raise SystemExit("tuning runs on VMS-eva dev pages only (fence 1); use --plumbing for the dice text")
            blob, info = compress(scheme, r, dev); out.update(total(info, len(dev)), n=len(dev)); out.update(roundtrip(blob, dev, f"dev_{scheme}"))
            if "--plumbing" not in a:
                with open(LOG, "a") as f: f.write(json.dumps(out) + "\n")
        else:
            # the fence protects the codec and the frozen recipes (deviation 2026-11-26: site edits no longer block finals)
            st = subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--untracked-files=all", "--", "scripts/cscatter_nn2.py", "scripts/cscatter_ac.py", "reports/cscatter_recipes", "data/cscatter/manifest.json"], capture_output=True, text=True).stdout
            dirty = st.splitlines()
            if dirty: raise SystemExit("final needs a clean committed tree (fence 1): " + "; ".join(dirty))
            out["commit"] = subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            tag = name.replace(" ", "_").replace("(", "").replace(")", "") + "_" + scheme + "_" + hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:8]
            done = json.load(open(D / "out_part2b.json")) if (D / "out_part2b.json").exists() else []
            if any(d["text"] == name and d["scheme"] == scheme and d.get("label") == out["label"] for d in done): raise SystemExit(f"already done: {name} {scheme} {out['label']}")
            blob, info = compress(scheme, r, full); out["full"] = dict(total(info, len(full)), n=len(full), **roundtrip(blob, full, "full_" + tag))
            # held-back check (secondary): S = model trained on dev pages only, frozen; O = online model primed on the dev pages.
            # Reported as ideal code length (sum of -log2 of the quantised coding probabilities) over the held-back pages.
            alpha = sorted(set(full)); ix = {c: i for i, c in enumerate(alpha)}; V = len(alpha)
            dv = np.array([ix[c] for c in dev], np.int64); hv = [ix[c] for c in held]
            if scheme == "S": fn = StepS(quant(train_S(dv, V, r), r["qbits"])[1], V, r)
            else:
                fn = StepO2(V, r, alpha); prev = None
                for c in dv: fn(prev); prev = int(c)
            bits, prev = 0.0, (None if scheme == "S" else prev)
            for c in hv:
                f = AC.quantize(fn(prev)); bits -= np.log2(f[c] / f.sum()); prev = c
            out["held"] = dict(n=len(held), ideal_bpc=bits / len(held))
            import fcntl
            res = D / "out_part2b.json"
            with open(D / "out_part2b.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX); allr = json.load(open(res)) if res.exists() else []; allr.append(out); json.dump(allr, open(res, "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "recipe"}))

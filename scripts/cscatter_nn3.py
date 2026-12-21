"""Neural compressor v3 (registration: reports/compress_scatter_registration.md, phase 2d). Online character LSTM (CPU torch,
one thread, deterministic) mixed with adaptive n-grams, integer arithmetic coder. Weights are not shipped: encoder and decoder
learn them identically. The shipped decoder (data/cscatter/ship3) holds only this path; its xz -9e size is counted.
Mixers: "bayes" (phase-2b fixed-share) or "geo" (product of experts, online gradient), weights per in-word position.
usage:
  cscatter_nn3.py c RECIPE.json IN OUT     compress
  cscatter_nn3.py d IN OUT                 decompress (recipe comes from the archive)
  cscatter_nn3.py dev RECIPE.json          tuning objective on the VMS-eva dev pages (logged to reports/cscatter_tuning_log2.jsonl)
  cscatter_nn3.py final RECIPE.json NAME   full-text total + held-back check (needs a clean committed codec and recipes)
python -I."""
import sys, os, json, lzma, struct, time, hashlib, pathlib, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]
if R.name == "data": R = R.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cscatter_ac as AC
MAGIC = b"VNN3"

def build(V, r):
    import torch
    torch.manual_seed(r["seed"])
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.emb = torch.nn.Embedding(V + 1, r["emb"]); s.rnn = torch.nn.LSTM(r["emb"], r["hid"], r["layers"], batch_first=True); s.out = torch.nn.Linear(r["hid"], V)
        def forward(s, x, h=None):
            y, h = s.rnn(s.emb(x), h); return s.out(y), h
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

class Step:
    def __init__(s, V, r, alpha):
        import torch
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); s.t = torch
        s.net = build(V, r); s.opt = torch.optim.Adam(s.net.parameters(), lr=r["lr"]); s.V, s.r = V, r
        s.sep = {alpha.index(c) for c in (10, 32) if c in alpha}; s.hist = [V]; s.fw = 0; s.h = None; s.n = 0
        s.ng = [NGramV(k, V) for k in r.get("mix", [])]; s.W = {}; s.P = None
    def __call__(s, prev):
        t, r = s.t, s.r
        if prev is not None:
            if s.P is not None:
                w = s.W[s.b]
                if r.get("mixer") == "geo": s.W[s.b] = w + r["mlr"] * (s.L[:, prev] - s.L @ s.q)
                else: w = w * s.P[:, prev]; w = w / w.sum(); a = r.get("share", 0.02); s.W[s.b] = (1 - a) * w + a / len(w)
            for g in s.ng: g.update(prev)
            s.hist.append(prev); s.n += 1; s.fw = 0 if prev in s.sep else s.fw + 1
            if s.n % r["block"] == 0:
                if r.get("lrd"):
                    for pg in s.opt.param_groups: pg["lr"] = r["lr"] * max(r.get("lrmin", 0.0), (1 + s.n / r["lrd"]) ** -0.5)
                w = t.tensor(s.hist[-r["window"] - 1:])[None]
                for _ in range(r.get("steps", 1)):
                    logits, _ = s.net(w[:, :-1]); loss = t.nn.functional.cross_entropy(logits[0], w[0, 1:]); s.opt.zero_grad(); loss.backward(); s.opt.step()
                with t.no_grad():
                    _, s.h = s.net(w[:, 1:-1]) if w.shape[1] > 2 else (None, None)
        with t.no_grad():
            logits, s.h = s.net(t.tensor([[s.hist[-1]]]), s.h)
        z = logits[0, 0].double().numpy(); z = z - z.max(); p = np.exp(z); p = p / p.sum()
        if not s.ng: return p
        s.P = P = np.stack([p] + [g.probs() for g in s.ng]); s.b = b = min(s.fw, 7)
        if r.get("mixer") == "geo":
            if b not in s.W: s.W[b] = np.r_[1.0, np.zeros(len(P) - 1)]
            s.L = np.log(np.maximum(P, 1e-12)); y = s.W[b] @ s.L; y = np.exp(y - y.max()); s.q = y / y.sum(); return s.q
        if b not in s.W: s.W[b] = np.full(len(P), 1 / len(P))
        q = s.W[b] @ P; return q / q.sum()

def compress(r, data):
    alpha = sorted(set(data)); ix = {b: i for i, b in enumerate(alpha)}; V = len(alpha); rj = json.dumps(r, separators=(",", ":")).encode()
    head = MAGIC + struct.pack(">H", len(rj)) + rj + bytes([V - 1]) + bytes(alpha)
    t0 = time.time(); payload = AC.code_stream(bytes(ix[b] for b in data), Step(V, r, alpha))
    return head + payload, dict(weights_bytes=0, payload_bytes=len(payload), header_bytes=len(head), code_s=round(time.time() - t0, 1))

def decompress(blob):
    n = struct.unpack(">H", blob[4:6])[0]; r = json.loads(blob[6:6 + n]); p = 6 + n; V = blob[p] + 1; alpha = blob[p + 1:p + 1 + V]
    return bytes(alpha[i] for i in AC.decode_stream(blob[p + 1 + V:], Step(V, r, list(alpha))))

# ---------------- tooling (not shipped)
D = R / "data/cscatter"; SHIP = D / "ship3"; LOG = R / "reports/cscatter_tuning_log2.jsonl"; OUT = D / "out_part2d.json"
def ship():
    """decode-only stripped copies (no docstrings) of the two decoder files; these are what the round trip runs and what is counted."""
    import ast
    SHIP.mkdir(parents=True, exist_ok=True)
    KEEP = {"cscatter_nn3.py": {"build", "NGramV", "Step", "decompress"}, "cscatter_ac.py": {"Dec", "quantize", "decode_stream"}}
    for f in KEEP:
        t = ast.parse(open(R / "scripts" / f).read())
        t.body = [n for n in t.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.Assign) and f != "cscatter_nn3.py") or (isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant)) or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in KEEP[f])]
        if f == "cscatter_nn3.py": t.body += ast.parse("open(sys.argv[3], 'wb').write(decompress(open(sys.argv[2], 'rb').read()))").body
        for n in ast.walk(t):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
        txt = ast.unparse(t) + "\n"
        if not (SHIP / f).exists() or (SHIP / f).read_text() != txt:
            tmp = SHIP / (f + ".tmp" + str(os.getpid())); tmp.write_text(txt); os.replace(tmp, SHIP / f)
def code_size():
    ship(); return sum(len(lzma.compress((SHIP / f).read_bytes(), preset=9 | lzma.PRESET_EXTREME)) for f in ("cscatter_nn3.py", "cscatter_ac.py"))
def roundtrip(blob, data, tag):
    w = D / "nnwork"; w.mkdir(exist_ok=True); a, b = w / f"{tag}.vnn", w / f"{tag}.out"; a.write_bytes(blob)
    t0 = os.times(); ship(); subprocess.run(["nice", "-n", "10", sys.executable, "-I", str(SHIP / "cscatter_nn3.py"), "d", str(a), str(b)], check=True); t1 = os.times()
    out = b.read_bytes(); return dict(lossless=out == data, sha_in=hashlib.sha256(data).hexdigest()[:16], sha_out=hashlib.sha256(out).hexdigest()[:16],
                                      dec_cpu_s=round((t1.children_user - t0.children_user) + (t1.children_system - t0.children_system), 1))
def total(info, n):
    cs = code_size(); arch = info["payload_bytes"] + info["header_bytes"]
    return dict(info, code_bytes=cs, archive_bytes=arch, total_bytes=arch + cs, bpc_total=(arch + cs) * 8 / n, bpc_archive=arch * 8 / n)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "c":
        blob, info = compress(json.load(open(a[1])), open(a[2], "rb").read()); open(a[3], "wb").write(blob); print(json.dumps(info))
    elif a[0] == "d":
        open(a[2], "wb").write(decompress(open(a[1], "rb").read()))
    elif a[0] == "size":
        print(code_size())
    elif a[0] in ("dev", "final"):
        from cscatter_nn2 import split
        r = json.load(open(a[1])); name = "VMS-eva" if a[0] == "dev" else a[2]; full, dev, held = split(name)
        out = dict(mode=a[0], scheme="O3", recipe=r, text=name, when=time.strftime("%F %T"), label="tuned", codec="cscatter_nn3")
        if a[0] == "dev":
            blob, info = compress(r, dev); out.update(total(info, len(dev)), n=len(dev)); out.update(roundtrip(blob, dev, "dev_O3_" + str(os.getpid())))
            with open(LOG, "a") as f: f.write(json.dumps(out) + "\n")
        else:
            st = subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--untracked-files=all", "--", "scripts/cscatter_nn3.py", "scripts/cscatter_ac.py", "reports/cscatter_recipes", "data/cscatter/manifest.json"], capture_output=True, text=True).stdout
            if st.strip(): raise SystemExit("final needs a clean committed tree (fence 1): " + st)
            out["commit"] = subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            done = json.load(open(OUT)) if OUT.exists() else []
            if any(d["text"] == name for d in done): raise SystemExit(f"already done: {name}")
            tag = name.replace(" ", "_").replace("(", "").replace(")", "") + "_O3"
            blob, info = compress(r, full); out["full"] = dict(total(info, len(full)), n=len(full), **roundtrip(blob, full, "full_" + tag))
            alpha = sorted(set(full)); ix = {c: i for i, c in enumerate(alpha)}; fn = Step(len(alpha), r, alpha); prev = None
            for c in dev: fn(prev); prev = ix[c]
            bits = 0.0
            for c in held:
                f = AC.quantize(fn(prev)); bits -= np.log2(f[ix[c]] / f.sum()); prev = ix[c]
            out["held"] = dict(n=len(held), ideal_bpc=bits / len(held))
            import fcntl
            with open(D / "out_part2d.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX); allr = json.load(open(OUT)) if OUT.exists() else []; allr.append(out); json.dump(allr, open(OUT, "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "recipe"}))

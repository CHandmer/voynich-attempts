"""Pre-registered (NOTES 2026-11-25): pretraining-transfer test. Pythia-410M pretrained vs the same architecture from random weights,
fine-tuned on each text (28k words train, 5k held out), every text through a per-seed random character cipher onto a fixed 62-symbol
alphabet (except the planted plain-text cases). Gain G = bpc(random) - bpc(pretrained) on held-out text.
Usage: python -I ft_transfer.py time | run.  Results per run -> ~/nvme-8tb-4/VoynichManuscript/ft_out/*.json. VMS numbers are not printed here;
ft_analyse.py reads them only after the control gates pass."""
import sys, json, random, pathlib, collections, time, string, os
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
ROOT = pathlib.Path.home() / "nvme-8tb-4/VoynichManuscript"; W = ROOT / "weights/pythia-410m"; OUT = ROOT / "ft_out"; OUT.mkdir(parents=True, exist_ok=True)
BLK, NBLK, HOLD = 500, 69, 7; SEEDS = (0, 1, 2); STEPS, BS, CTX, LR, WARM, EVAL = 500, 8, 512, 2e-4, 50, 50; DUTY = 1.15   # sleep DUTY x step time: keeps SM share under ~50% (Casey's GPU cap)   # 34.5k words; every 7th 500-word block held out
SYM = string.ascii_lowercase + string.ascii_uppercase + string.digits
NAT_SEEN = ["English", "German", "French", "Spanish", "Italian", "Latin", "Russian", "Finnish"]
NAT_LOW = ["Achuar-NT", "Shona", "Wolaytta-NT", "K'iche'-NT", "eb:peg", "Ojibwa-NT", "Shuar-NT", "Uspanteco-NT"]
GEN = ["gen:gemini_best", "gen:G2x"]; BASE = ["VMS"] + GEN + NAT_SEEN + NAT_LOW
TEXTS = BASE + ["shuf:" + t for t in BASE] + ["plain:English", "plain:Latin"]
def words(name):
    base = name.split(":", 1)[1] if name.split(":", 1)[0] in ("shuf", "plain") else name
    if base == "VMS":
        import byear_curB2 as B2; ws = B2.flat(B2.ZL)
    elif base.startswith("gen:"):
        import zipf_rep_profile as Z
        ws = Z.gen_stream("gemini_best|42") if base == "gen:gemini_best" else Z.gen_stream("G2x|0")
    else:
        import port_languages as PL; ws, _ = PL.load(base); ws = list(ws)
    ws = list(ws[:BLK * NBLK]); assert len(ws) == BLK * NBLK, (name, len(ws))
    blocks = [ws[i * BLK:(i + 1) * BLK] for i in range(NBLK)]
    tr = [w for i, b in enumerate(blocks) if i % HOLD != 3 for w in b]; ho = [w for i, b in enumerate(blocks) if i % HOLD == 3 for w in b]
    if name.startswith("shuf:"): random.Random(0).shuffle(tr); random.Random(1).shuffle(ho)
    return tr, ho
def render(tw, hw, name, seed):
    lines = lambda xs: "\n".join(" ".join(xs[i:i + 10]) for i in range(0, len(xs), 10))
    tr, ho = lines(tw), lines(hw)
    if name.startswith("plain:"): return tr, ho
    cnt = collections.Counter(c for c in tr + ho if c not in " \n"); order = [c for c, _ in cnt.most_common()]
    sym = list(SYM); random.Random(1000 + seed).shuffle(sym); mp = {c: sym[min(i, len(sym) - 1)] for i, c in enumerate(order)}; mp[" "] = " "; mp["\n"] = "\n"
    f = lambda s: "".join(mp[c] for c in s); return f(tr), f(ho)
def run(name, init, seed):
    import torch
    from transformers import AutoTokenizer, AutoConfig, GPTNeoXForCausalLM
    torch.cuda.set_per_process_memory_fraction(0.45); dev = "cuda"; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(W); tr, ho = render(*words(name), name, seed)
    if init == "pre": model = GPTNeoXForCausalLM.from_pretrained(W, use_safetensors=True, dtype=torch.float32)
    else: model = GPTNeoXForCausalLM(AutoConfig.from_pretrained(W))
    model.to(dev).train()
    T = torch.tensor(tok(tr)["input_ids"]); H = torch.tensor(tok(ho)["input_ids"]); hch = len(ho)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARM) * 0.5 * (1 + np.cos(np.pi * min(s, STEPS) / STEPS)))
    def evalbpc():
        model.eval(); tot = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(H) - 1, CTX):
                x = H[i:i + CTX + 1].to(dev)
                if len(x) < 2: break
                lo = model(x[None, :-1]).logits.float(); tot += torch.nn.functional.cross_entropy(lo[0], x[1:], reduction="sum").item()
        model.train(); return tot / np.log(2) / hch
    curve = [(0, evalbpc())]; t0 = time.time()
    for s in range(1, STEPS + 1):
        ts = time.time()
        ix = rng.integers(0, len(T) - CTX - 1, BS); x = torch.stack([T[i:i + CTX + 1] for i in ix]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(x[:, :-1]).logits.float()
        loss = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), x[:, 1:].reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); time.sleep(DUTY * (time.time() - ts))
        if s % EVAL == 0: te = time.time(); curve.append((s, evalbpc())); time.sleep(DUTY * (time.time() - te))
    r = dict(name=name, init=init, seed=seed, curve=curve, bpc_min=min(b for _, b in curve), bpc_final=curve[-1][1], train_tok=len(T), ho_tok=len(H), ho_chars=hch,
             secs=time.time() - t0)
    del model, opt; torch.cuda.empty_cache(); return r
def fn(name, init, seed): return OUT / f"{name.replace(':', '_').replace(chr(39), '')}__{init}__{seed}.json"
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "time":
        r = run(sys.argv[2], sys.argv[3], 9); json.dump(r, open(OUT / f"smoke_{sys.argv[2]}_{sys.argv[3]}.json", "w")); print("TIME secs", round(r["secs"], 1), "tok", r["train_tok"], "bpc0", round(r["curve"][0][1], 3), "bpcmin", round(r["bpc_min"], 3), flush=True)
    else:
        jobs = [(n, i, s) for s in SEEDS for n in TEXTS for i in ("pre", "rand")]
        for n, i, s in jobs:
            if fn(n, i, s).exists(): continue
            while int(os.popen("sensors | awk '/Tctl/{gsub(/[+°C]/,\"\",$2); print int($2)}'").read().strip() or 0) > 85: time.sleep(60)
            r = run(n, i, s); json.dump(r, open(fn(n, i, s), "w"))
            print("done", "VMS-run" if "VMS" in n else n, i, s, round(r["secs"]), "s", "" if "VMS" in n else round(r["bpc_min"], 3), flush=True)

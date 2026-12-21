"""Learned glyph mapping for pretrained-LLM compression (registration: reports/llm_compress_registration.md).
  llm_search.py search NAME [--variant units] [--exclude LANG] [--steps N]   learn the mapping on NAME's dev pages -> data/llm/map_<tag>.json, log
  llm_search.py test NAME [--variant units] [--exclude LANG] [--model DIR]   held-back ideal bits: learned, 10 random, controls -> data/llm/test_*.json
python -I. Heavy GPU work: duty-cycled to stay under 50% SM."""
import sys, os, json, time, hashlib, random, collections, pathlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import llmc as L
D = R / "data/cscatter"; OUT = R / "data/llm"; OUT.mkdir(exist_ok=True); LOG = R / "reports/llm_search_log.jsonl"
M1 = R / "data/hf/Qwen3-1.7B-Base"
FILE = {"VMS-eva": "VMS_eva", "Latin Bible": "Latin_Bible", "Finnish Bible": "Finnish_Bible", "Dante verse (it)": "Dante_verse_it", "Timm port (seed 301)": "Timm_port_seed_301", "dice-ideal D0 (seed 301)": "dice_ideal_D0_seed_301"}
LOWER = "abcdefghijklmnopqrstuvwxyz"; RARE = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" + "!#$%&()*+,-./:;<=>?@[]^_{|}~'\"" + "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞ"
UNITS = [b"cth", b"ckh", b"cph", b"cfh", b"ch", b"sh"]          # glyph-unit variant (EVA-alphabet streams only): each -> one byte 0xF0+
UNIT_STREAMS = {"VMS-eva", "Timm port (seed 301)", "dice-ideal D0 (seed 301)"}
PROFILE_LANGS = ["Latin", "Italian", "Finnish", "English", "German", "Spanish", "French"]
DUTY = 1.0   # sleep this many times the compute time after each GPU call (keeps SM use near or below half)

def units(data):
    """greedy longest-first merge of the EVA glyph units within lines (reversible: each unit byte expands back)."""
    out = bytearray(); i = 0
    while i < len(data):
        for k, u in enumerate(UNITS):
            if data.startswith(u, i): out.append(0xF0 + k); i += len(u); break
        else: out.append(data[i]); i += 1
    return bytes(out)

def stream(name, variant=""):
    """bytes, per-byte held-back flag (line level), dev text (bytes). variant 'units' merges EVA glyph units."""
    man = json.load(open(D / "manifest.json"))["texts"][name]; f = FILE[name]
    data = (D / "texts" / (f + ".txt")).read_bytes(); keys = (D / "texts" / (f + ".pages")).read_text().split("\n")[:-1]
    if variant == "units":
        assert name in UNIT_STREAMS and not any(b >= 0xF0 for b in data); data = units(data)
    lines = data.split(b"\n")[:-1]; assert len(lines) == len(keys); hb = set(man["held_back"]); flag = []
    for l, k in zip(lines, keys): flag += [k in hb] * (len(l) + 1)
    flag = np.array(flag); dev = b"".join(l + b"\n" for l, k in zip(lines, keys) if k not in hb)
    return data, flag, dev

def scramble(name, syms):
    """seeded relabelling of the stream's symbols; the search only ever sees these labels (ties and random starts use them)."""
    rng = random.Random(int(hashlib.sha256(("llm-scramble:" + name).encode()).hexdigest(), 16)); lab = list(range(len(syms))); rng.shuffle(lab)
    return {s: l for s, l in zip(syms, lab)}

def profile(lang):
    """letter-frequency ranking of a-z from the latter half of that language's Bible (disjoint from the comparison streams)."""
    import bible_families as BF
    vs = list(BF.verses(BF.RAW / f"{lang}.xml")); c = collections.Counter()
    for v in vs[len(vs) // 2:]:
        for w in BF.words(lang, v): c.update(ch for ch in w if ch in LOWER)
    return [ch for ch, _ in c.most_common()] + [ch for ch in LOWER if ch not in c]

class Scorer:
    def __init__(s, tok, m, rare_chars):
        import torch
        s.t, s.tok, s.m = torch, tok, m; cs = sorted(set(LOWER) | set(rare_chars) | {" ", "\n"})
        key = OUT / ("allowed_" + hashlib.sha256((str(m.config._name_or_path) + "".join(cs)).encode()).hexdigest()[:12] + ".npy")
        if key.exists(): s.al = np.load(key)
        else: s.al = L.allowed_ids(tok, cs); np.save(key, s.al)
        s.alt = torch.tensor(s.al).cuda(); s.pos = torch.full((len(tok),), -1, dtype=torch.long).cuda(); s.pos[s.alt] = torch.arange(len(s.al)).cuda()
        s.pre = tok.encode("\n")
    def bits_tokens(s, ids, ctx=None):
        """teacher-forced -log2 p over the allowed set for each token in ids, given ctx (list of ids) before them."""
        t = s.t; ctx = s.pre if ctx is None else ctx; x = t.tensor([ctx + ids]).cuda(); t0 = time.time()
        with t.no_grad():
            lg = s.m(x).logits[0, len(ctx) - 1:-1].float()[:, s.alt]; lp = t.log_softmax(lg.double(), 1)
            b = -lp.gather(1, s.pos[x[0, len(ctx):]][:, None])[:, 0] / np.log(2)
        out = b.cpu().numpy(); time.sleep(DUTY * (time.time() - t0)); return out
    def stream_bits(s, text):
        """the coder's window schedule (W, KEEP) as teacher forcing: per token bits, plus each token's start character offset."""
        ids = s.tok.encode(text); assert s.tok.decode(ids) == text; bits = np.empty(len(ids))
        # Step predicts ids[0:W] with the prefix as context; then each reset re-primes with the last KEEP tokens and predicts W-KEEP+1 more
        first = min(len(ids), L.W); bits[:first] = s.bits_tokens(ids[:first]); i = first
        while i < len(ids):
            j = min(len(ids), i + L.W - L.KEEP + 1); bits[i:j] = s.bits_tokens(ids[i:j], ids[i - L.KEEP:i]); i = j
        starts = np.cumsum([0] + [len(s.tok.decode([k])) for k in ids[:-1]]); return bits, starts

def render(data, mp): return "".join(" " if b == 32 else "\n" if b == 10 else mp[b] for b in data)

def setup(name, variant=""):
    data, flag, dev = stream(name, variant); c = collections.Counter(b for b in dev if b not in (10, 32))
    for b in set(data) - {10, 32}: c.setdefault(b, 0)
    lab = scramble(name, sorted(c)); order = sorted(c, key=lambda b: (-c[b], lab[b]))
    freq, rare = order[:26], order[26:]; fixed = {b: RARE[k] for k, b in enumerate(rare)}
    n = len(dev); blocks = []
    for f in (1 / 6, 1 / 2, 5 / 6):
        a = dev.rfind(b"\n", 0, int(f * n)) + 1; blocks.append(dev[a:a + 2000])
    return data, flag, dev, freq, fixed, blocks, lab

def tag(name, variant="", exclude=""): return FILE[name] + (f"_{variant}" if variant else "") + (f"_minus{exclude}" if exclude else "")

def search(name, variant="", exclude="", model=M1, steps=20000, passes=3):
    """amended search (2026-11-27): stage 1 anneals one candidate per eligible language against its 4-gram table; stage 2 picks the
    candidate with the best registered LLM dev-sample objective; stage 3 polishes it with exhaustive single-swap passes (LLM)."""
    import llm_ngram as NG
    data, flag, dev, freq, fixed, blocks, lab = setup(name, variant); k = len(freq); si = {b: i for i, b in enumerate(freq)}
    cs = [si.get(b, k) for b in dev]                                     # newline and rare symbols act as space in stage 1
    q, cnt = NG.cipher_counts(cs, k); langs = [l for l in NG.languages() if l != exclude]
    rng = random.Random(int(hashlib.sha256(("llm-search2:" + tag(name, variant, exclude)).encode()).hexdigest(), 16))
    inits = [[NG.rank_init(l, None), rng.sample(range(26), 26)] for l in langs]
    t0 = time.time(); cand = NG.anneal(q, cnt, k, langs, inits, steps=steps, seed=rng.randrange(1 << 30)); t_ng = time.time() - t0
    tok, m = L.load(str(model)); sc = Scorer(tok, m, "".join(fixed.values())); nch = sum(len(b) for b in blocks); cache = {}
    def obj(slots):
        key = tuple(slots[:k])
        if key not in cache:
            mp = {**fixed, **{b: chr(97 + slots[i]) for i, b in enumerate(freq)}}; cache[key] = sum(sc.bits_tokens(tok.encode(render(bl, mp))).sum() for bl in blocks) / nch
        return cache[key]
    c = collections.Counter(b for b in dev if b not in (10, 32)); tot = sum(c.values())
    def acc(slots):   # comparison texts only: share of dev letters mapped back to their real spelling
        return None if name == "VMS-eva" else sum(n for b, n in c.items() if b in si and chr(97 + slots[si[b]]) == chr(b)) / tot
    rows = sorted(((obj(sl), l, ng, acc(sl)) for l, (ng, sl) in cand.items()), key=lambda r: r[0])
    for r in rows[:8]: print(f"  {r[1]:14s} llm {r[0]:.4f}  ngram {r[2]:.4f} nats/char  acc {r[3]}", flush=True)
    v, lg = rows[0][0], rows[0][1]; best = list(cand[lg][1])
    for ps in range(passes):
        improved = False
        for i in range(k):
            for j in range(i + 1, 26):
                b2 = list(best); b2[i], b2[j] = b2[j], b2[i]; v2 = obj(b2)
                if v2 < v - 1e-9: best, v, improved = b2, v2, True
        print(f"  polish pass {ps + 1}: {v:.4f} acc {acc(best)}", flush=True)
        if not improved: break
    mp = {**fixed, **{b: chr(97 + best[i]) for i, b in enumerate(freq)}}
    rec = dict(when=time.strftime("%F %T"), method="ngram-anneal + LLM select + swap polish", name=name, variant=variant, exclude=exclude, model=model.name,
               steps=steps, languages=len(langs), ngram_seconds=round(t_ng), selected_language=lg, objective=v, letter_accuracy=acc(best),
               selected_before_polish=dict(llm=rows[0][0], acc=rows[0][3]),
               candidates=[dict(lang=r[1], llm=round(r[0], 4), ngram=round(r[2], 4), acc=None if r[3] is None else round(r[3], 4)) for r in rows],
               evals_done=len(cache), mapping={str(b): ch for b, ch in sorted(mp.items())})
    json.dump(rec, open(OUT / f"map_{tag(name, variant, exclude)}_{model.name}.json", "w"), indent=0)
    with open(LOG, "a") as f: f.write(json.dumps({k2: v2 for k2, v2 in rec.items() if k2 not in ("mapping", "candidates")}) + "\n")
    print(json.dumps({k2: v2 for k2, v2 in rec.items() if k2 not in ("mapping", "candidates")}))

def test(name, variant="", exclude="", model=M1, K=10, mapmodel=M1):
    tok, m = L.load(str(model), "float32" if "1.7B" in model.name else "bfloat16"); data, flag, dev, freq, fixed, blocks, lab = setup(name, variant)
    sc = Scorer(tok, m, "".join(fixed.values())); learned = {int(b): ch for b, ch in json.load(open(OUT / f"map_{tag(name, variant, exclude)}_{mapmodel.name}.json"))["mapping"].items()}
    maps = {"learned": learned}
    rng = random.Random(int(hashlib.sha256(("llm-random:" + name).encode()).hexdigest(), 16))
    for r in range(K): maps[f"random{r}"] = {**fixed, **{b: ch for b, ch in zip(freq, rng.sample(LOWER, len(freq)))}}
    if name == "VMS-eva" and not variant:   # contamination control: EVA's own letters; '?' and the 0x80+ glyphs among the top 26 get the unused letters in order
        spare = iter(ch for ch in LOWER if ch not in {chr(b) for b in freq}); maps["eva_labels"] = {**fixed, **{b: chr(b) if chr(b) in LOWER else next(spare) for b in freq}}
    elif name not in UNIT_STREAMS: maps["real_spelling"] = {**fixed, **{b: chr(b) for b in freq}}    # reference: the text unenciphered
    out = {}
    for k, mp in maps.items():
        bits, starts = sc.stream_bits(render(data, mp)); held = flag[np.minimum(starts, len(flag) - 1)]
        out[k] = dict(full_bpc=float(bits.sum() / len(data)), held_bpc=float(bits[held].sum() / flag.sum()), dev_bpc=float(bits[~held].sum() / (~flag).sum()))
        print(k, {a: round(v, 4) for a, v in out[k].items()}, flush=True)
    rnd = np.array([out[f"random{r}"]["held_bpc"] for r in range(K)])
    summ = dict(name=name, variant=variant, exclude=exclude, model=model.name, mapmodel=mapmodel.name, when=time.strftime("%F %T"), gain_held=float(np.median(rnd) - out["learned"]["held_bpc"]), sd_random_held=float(rnd.std(ddof=1)), results=out)
    if "eva_labels" in maps:
        c = collections.Counter(b for b in dev if b not in (10, 32)); summ["eva_agreement"] = sum(n for b, n in c.items() if learned.get(b) == chr(b)) / sum(c.values())
        summ["eva_gain_held"] = float(np.median(rnd) - out["eva_labels"]["held_bpc"])
    json.dump(summ, open(OUT / f"test_{tag(name, variant, exclude)}_{model.name}.json", "w"), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != "results"}))

if __name__ == "__main__":
    a = sys.argv[1:]; kw = {}
    for f in ("--variant", "--exclude"):
        if f in a: kw[f[2:]] = a[a.index(f) + 1]
    if "--steps" in a: kw["steps"] = int(a[a.index("--steps") + 1])
    model = pathlib.Path(a[a.index("--model") + 1]) if "--model" in a else M1
    if a[0] == "search": search(a[1], model=model, **kw)
    elif a[0] == "test": kw.pop("steps", None); test(a[1], model=model, **kw)

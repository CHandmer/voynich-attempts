"""Compression scatter part 1 (registration: reports/compress_scatter_registration.md). Every method x every stream in
data/cscatter/manifest.json: compress, decompress in a separate process, byte-compare, record sha256, bits/char, decompressor
size and decompression CPU time. -> data/cscatter/out_part1.json (incremental). Two workers; cmix jobs one at a time.
usage: cscatter_run.py [method-substring ...]   python -I."""
import sys, os, json, time, hashlib, lzma, pathlib, subprocess, resource, glob, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data/cscatter"; W = D / "work"; OUT = D / "out_part1.json"
EXT = pathlib.Path("data/ext_compressors")
PY = str(R / ".venv/bin/python"); NICE = ["nice", "-n", "10"]
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
SITE = glob.glob(str(R / ".venv/lib/python3*/site-packages"))[0]
def so(pat): return sorted(glob.glob(os.path.join(SITE, pat)))
def xzsize(p): return len(lzma.compress(open(p, "rb").read(), preset=9 | lzma.PRESET_EXTREME))
LIB = "/lib/x86_64-linux-gnu/"
# name -> (compress argv with {i} {o}, decompress argv with {i} {o}, decompressor files [(path, how)], note)
def cli(name, c, d, files, note=""): return name, (c, d, files, note)
M = dict([
    *[cli(f"gzip -{l}", ["gzip", f"-{l}", "-n", "-c", "{i}"], ["gzip", "-d", "-c", "{i}"], [("/usr/bin/gzip", "bin")]) for l in (1, 6, 9)],
    *[cli(f"bzip2 -{l}", ["bzip2", f"-{l}", "-c", "{i}"], ["bzip2", "-d", "-c", "{i}"], [("/usr/bin/bzip2", "bin"), (LIB + "libbz2.so.1.0", "bin")]) for l in (1, 9)],
    *[cli(f"xz -{l}", ["xz", f"-{l}", "-c", "{i}"], ["xz", "-d", "-c", "{i}"], [("/usr/bin/xz", "bin"), (LIB + "liblzma.so.5", "bin")]) for l in ("0", "6", "9e")],
    *[cli(f"zstd {a}", ["zstd", "-q", "-c", *a.split(), "{i}"], ["zstd", "-q", "-d", "-c", *(["--long=27"] if "long" in a else []), "{i}"], [("/usr/bin/zstd", "bin")], "zstd CLI binary contains its codec")
      for a in ("-1", "-3", "-9", "-19", "--ultra -22", "-19 --long=27", "--ultra -22 --long=27")],
    *[cli(f"brotli q{q}", [PY, "-I", "-c", f"import brotli,sys;sys.stdout.buffer.write(brotli.compress(open(sys.argv[1],'rb').read(),quality={q},lgwin=24))", "{i}"],
          [PY, "-I", "-c", "import brotli,sys;sys.stdout.buffer.write(brotli.decompress(open(sys.argv[1],'rb').read()))", "{i}"],
          [(p, "bin") for p in so("_brotli*.so")], "brotli's .so includes its built-in ~120 kB (English/web) dictionary; CPU time includes Python start-up") for q in (1, 5, 11)],
    *[cli(f"PPMd {v} o{o}", [PY, "-I", str(R / "scripts/cscatter_ppmd.py"), "c", v, str(o), "{i}", "{o}"], [PY, "-I", str(R / "scripts/cscatter_ppmd.py"), "d", v, str(o), "{i}", "{o}"],
          [(p, "bin") for p in so("pyppmd/c/_ppmd*.so")], "PPMd var. " + v + " (pyppmd), 64 MB; 4-byte length header; order and memory are decoder parameters; CPU time includes Python start-up")
      for v, o in (("H", 4), ("H", 6), ("H", 8), ("H", 12), ("I", 6), ("I", 16))],   # H o16 dropped: pyppmd decoder bug (deviation 2026-11-26)
    cli("paq8px -8", [str(EXT / "paq8px/paq8px.bin"), "-8", "{i}", "{o}"], [str(EXT / "paq8px/paq8px.bin"), "-d", "{i}", "{o}"], [(str(EXT / "paq8px/paq8px.bin"), "bin")],
        "static binary (includes the C/C++ runtime); no T flag (no pretrained dictionary)"),
    cli("paq8px -8L", [str(EXT / "paq8px/paq8px.bin"), "-8L", "{i}", "{o}"], [str(EXT / "paq8px/paq8px.bin"), "-d", "{i}", "{o}"], [(str(EXT / "paq8px/paq8px.bin"), "bin")],
        "static binary (includes the C/C++ runtime); LSTM on; no T flag"),
    cli("cmix", [str(EXT / "cmix/cmix.bin"), "-c", "{i}", "{o}"], [str(EXT / "cmix/cmix.bin"), "-d", "{i}", "{o}"], [(str(EXT / "cmix/cmix.bin"), "bin")], "no dictionary argument"),
    *[cli(f"ladder n-gram k={k}", [PY, "-I", str(R / "scripts/cscatter_ac.py"), "c", str(k), "{i}", "{o}"], [PY, "-I", str(R / "scripts/cscatter_ac.py"), "d", str(k), "{i}", "{o}"],
          [(str(R / "scripts/cscatter_ac.py"), "xz")], "our adaptive Witten-Bell n-gram + arithmetic coder (Python); size = xz -9e of its source") for k in (3, 5)],
])
SIZE_NOTE = "decompressor size = stripped binary + its codec library (native tools), extension .so (Python modules) or xz -9e of the source (our coders); interpreter, PyTorch, libc/libstdc++ excluded"
def stripped(p):
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        q = os.path.join(t, "s"); subprocess.run(["strip", "--strip-unneeded", "-o", q, p], check=True); return os.path.getsize(q)
def dsize(files): return sum(stripped(p) if how == "bin" else xzsize(p) for p, how in files)
def run(argv, i, o):
    """returns child CPU seconds (user+sys). Output to {o} if the tool takes it, else stdout -> o."""
    a = [x.replace("{i}", str(i)).replace("{o}", str(o)) for x in argv]
    t0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    with open(os.devnull, "wb") as dn:
        if "{o}" in argv: p = subprocess.run(NICE + a, env=ENV, stdout=dn, stderr=subprocess.PIPE)
        else:
            with open(o, "wb") as f: p = subprocess.run(NICE + a, env=ENV, stdout=f, stderr=subprocess.PIPE)
    t1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if p.returncode: raise RuntimeError(f"{a[0]} exit {p.returncode}: {p.stderr[-300:]!r}")
    return (t1.ru_utime - t0.ru_utime) + (t1.ru_stime - t0.ru_stime)
LOCK = threading.Lock(); CMIX = threading.Lock()
def job(text, fn, meth):
    c, d, files, note = M[meth]; wd = W / fn.replace(".txt", "") / meth.replace(" ", "_").replace("-", "").replace("=", ""); wd.mkdir(parents=True, exist_ok=True)
    src = D / "texts" / fn; comp, back = wd / "comp.bin", wd / "back.txt"
    for f in (comp, back):
        if f.exists(): f.unlink()
    ct = run(c, src, comp); dt = run(d, comp, back)
    a, b = src.read_bytes(), back.read_bytes()
    same = a == b; match = sum(x == y for x, y in zip(a, b)) / len(a) if not same else 1.0
    return dict(text=text, method=meth, input_bytes=len(a), comp_bytes=comp.stat().st_size, bpc=comp.stat().st_size * 8 / len(a),
                lossless=same, match=match, sha_in=hashlib.sha256(a).hexdigest()[:16], sha_out=hashlib.sha256(b).hexdigest()[:16],
                dec_size=dsize(files), dec_cpu_s=round(dt, 3), comp_cpu_s=round(ct, 3), note=note, when=time.strftime("%F %T"))
if __name__ == "__main__":
    man = json.load(open(D / "manifest.json")); res = json.load(open(OUT)) if OUT.exists() else {"rows": []}
    pick = sys.argv[1:]; done = {(r["text"], r["method"]) for r in res["rows"] if r["lossless"]}
    todo = [(t, v["file"], m) for m in M for t, v in man["texts"].items() if (not pick or any(s in m for s in pick)) and (t, m) not in done]
    print(len(todo), "jobs", flush=True)
    # two workers: one runs the heavy context-mixing jobs (cmix, paq8px) serially, the other everything else
    heavy = ThreadPoolExecutor(1); light = ThreadPoolExecutor(1)
    if True:
        fs = {(heavy if j[2].startswith(("cmix", "paq8px")) else light).submit(job, *j): j for j in todo}
        for f in as_completed(fs):
            t, fn, m = fs[f]
            try: r = f.result()
            except Exception as e: print("FAIL", t, m, repr(e)[:300], flush=True); continue
            with LOCK:
                res["rows"] = [x for x in res["rows"] if (x["text"], x["method"]) != (t, m)] + [r]; res["size_note"] = SIZE_NOTE
                json.dump(res, open(OUT, "w"), indent=1)
            print(f"{t:26s} {m:24s} {r['bpc']:.4f} bpc lossless={r['lossless']} dec {r['dec_size']} B {r['dec_cpu_s']} s", flush=True)
    print("PART1-DONE", flush=True)

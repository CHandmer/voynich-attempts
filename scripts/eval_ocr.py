"""Evaluate a kraken recognition model on held-out folio lines.
Usage: eval_ocr.py MODEL SPLITLIST OUTJSON
Reports: CER (with spaces), glyph CER (spaces removed), the same for ZL-vs-Takahashi labels (human ceiling),
and per-word char-accuracy by ZL corpus frequency band (does the model read pixels or its prior?)."""
import sys, os, re, json, subprocess, pathlib, tempfile
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse, words
sys.path.insert(0, str(R / "scripts")); from build_lines import label

def lev_align(a, b):
    n, m = len(a), len(b); D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    # backtrace: for each position in a, whether it was matched exactly
    i, j, ok = n, m, [False] * n
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]): ok[i - 1] = a[i - 1] == b[j - 1]; i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return D[n, m], ok

def main(model, lst, outj):
    paths = [p for p in open(lst).read().split() if p]
    tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    args = []
    for p in paths: args += ["-i", p, str(tmp / (pathlib.Path(p).stem + ".txt"))]
    subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", model, "-B", "32"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    it = {}
    for line in open(R / "data/raw/IT2a-n.txt", encoding="latin-1"):
        m = re.match(r"^<(f\w+)\.(\w+),.(\w+)>\s*(.*)$", line.rstrip("\n"))
        if m: it[f"{m.group(1)}_{m.group(2)}"] = label(m.group(4))
    freq = Counter(words(parse(R / "data/raw/ZL3b-n.txt")))
    tot = Counter(); bands = {}; per = []
    for p in paths:
        st = pathlib.Path(p).stem; ref = open(p[:-4] + ".gt.txt").read().strip()
        hyp = " ".join(open(tmp / f"{st}.txt").read().split())
        e, ok = lev_align(ref, hyp); eg, _ = lev_align(ref.replace(" ", ""), hyp.replace(" ", ""))
        tot["chars"] += len(ref); tot["err"] += e; tot["gchars"] += len(ref.replace(" ", "")); tot["gerr"] += eg
        h = it.get(st)
        if h is not None and "?" not in h:
            e2, _ = lev_align(ref, h); eg2, _ = lev_align(ref.replace(" ", ""), h.replace(" ", ""))
            tot["h_chars"] += len(ref); tot["h_err"] += e2; tot["h_gchars"] += len(ref.replace(" ", "")); tot["h_gerr"] += eg2
            e3, _ = lev_align(ref, hyp); tot["m_chars_on_h"] += len(ref); tot["m_err_on_h"] += e3
        k = 0
        for w in ref.split(" "):
            f = freq.get(w, 0); b = "hapax(<=1)" if f <= 1 else "rare(2-5)" if f <= 5 else "mid(6-49)" if f < 50 else "freq(>=50)"
            acc = np.mean(ok[k:k + len(w)]); bands.setdefault(b, []).append(acc); k += len(w) + 1
        per.append(dict(line=st, ref=ref, hyp=hyp, it=h, err=int(e)))
    res = dict(model=model, list=lst, n_lines=len(paths), CER=tot["err"] / tot["chars"], glyphCER=tot["gerr"] / tot["gchars"],
               human_ZL_vs_IT_CER=tot["h_err"] / max(tot["h_chars"], 1), human_glyphCER=tot["h_gerr"] / max(tot["h_gchars"], 1),
               model_CER_same_lines=tot["m_err_on_h"] / max(tot["m_chars_on_h"], 1),
               word_char_acc_by_freq={b: (float(np.mean(v)), len(v)) for b, v in sorted(bands.items())})
    print(json.dumps(res, indent=1))
    json.dump(dict(summary=res, lines=per), open(outj, "w"), indent=0)

if __name__ == "__main__":
    main(*sys.argv[1:4])

"""Owed (NOTES_pending 2026-11-23): transformer (2 seeds) on the vms.streams test string, compared word by word with the v3 mixture (online after train+val).
Grouped by line position, paragraph-first, frequency class (times seen before), word length, line index on page. -> data/out_residual_v3_tf.json"""
import sys, json, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, longrange as LR
from vms.streams import vms, _sp
hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]; split0 = json.load(open(D / "ocr/split/folio_split.json")); out = {}
for lang in (None, "A", "B"):
    d = vms(lang); pg = IL.vms_pages()
    if lang: pg = [(p, s, ls) for p, s, ls in pg if s.startswith(lang + "|")]
    tr = [x for x in pg if _sp(x[0], split0) != "test"]; te = [(p, s, [(ws, ps, "T") for ws, ps, _ in ls]) for p, s, ls in pg if _sp(p, split0) == "test"]
    log = []; IL.code3(tr + te, IL.ALL3, log=log, **hp)
    tf = np.nanmean([LR.transformer_bpc(d["train"], d["val"], d["test"], seed=s, per_char=True)["per_char"] for s in range(2)], axis=0)
    # per-word transformer bits: chars of the word plus the following separator
    t = d["test"]; words, i = [], 0
    for line in t.split("\n")[:-1]:
        for j, w in enumerate(line.split(" ")):
            n = len(w) + 1; words.append((w, float(np.nansum(tf[i:i + n])), int(np.isnan(tf[i:i + n]).sum()))); i += n
    assert len(words) == len(log), (len(words), len(log))
    assert all(a[0] == b["w"] for a, b in zip(words, log)), "word order mismatch"
    tot_tf = float(np.nansum(tf)); tot_mx = sum(x["bits"] for x in log)
    rows = [dict(b, tf=a[1], nan=a[2], d=b["bits"] - a[1]) for a, b in zip(words, log)]
    def grp(key):
        g = collections.defaultdict(list)
        for r in rows: g[key(r)].append(r["d"])
        return {str(k): dict(n=len(v), mean_gap=float(np.mean(v)), total_gap=float(np.sum(v))) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
    res = dict(tf_bpc=tot_tf / len(t), mix_word_bits=tot_mx, tf_word_bits=sum(r["tf"] for r in rows), chars=len(t), words=len(rows),
               by_pos=grp(lambda r: r["pos"] + ("P" if r["pfirst"] else "")), by_seen=grp(lambda r: min(r["seen"], 5) if r["seen"] < 5 else ("5-49" if r["seen"] < 50 else "50+")),
               by_len=grp(lambda r: min(len(r["w"]), 9)), by_line=grp(lambda r: min(r["line"], 12)))
    out[str(lang)] = res
    print(f"{lang or 'all'}: transformer {res['tf_bpc']:.3f} bits/char; word bits mixture {tot_mx:,.0f} vs transformer {res['tf_word_bits']:,.0f} (gap {tot_mx - res['tf_word_bits']:,.0f})", flush=True)
    for k in ("by_pos", "by_seen", "by_len"): print("  ", k, {a: (b["n"], round(b["mean_gap"], 2)) for a, b in res[k].items()})
json.dump(out, open(D / "out_residual_v3_tf.json", "w"), indent=1)

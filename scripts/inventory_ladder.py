"""POST-HOC (after review): is the small-automaton result just the glyph bigram, and is it EVA digraph spelling?
1. pruned/rounded glyph-bigram automaton with ~94 numbers vs hand_v1 (same floor EPS=0.03).
2. VMS stream N under inventories T0/T1/T3: unigram, KN-2, best KN, HMM-16, transformer (1 seed) -> C(16), C_bigram.
-> data/out_inventory_ladder.json"""
import sys, json, pathlib, math, re
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import corpora, nospace
from vms import automaton as AU, hmm
import longrange as LR
INV = {"T0": [], "T1": ["cth", "ckh", "cph", "cfh", "ch", "sh"],
       "T3": ["cth", "ckh", "cph", "cfh", "ch", "sh", "aiiin", "aiin", "ain", "aiir", "air", "iiin", "iin", "in", "iir", "ir", "eee", "ee", "qo", "dy"]}
PRIV = [chr(0x4E00 + i) for i in range(64)]
def tokenize(text, units):
    m = {u: PRIV[i] for i, u in enumerate(units)}; out = []
    for line in text.split("\n"):
        ws = []
        for w in line.split(" "):
            i, t = 0, ""
            while i < len(w):
                for u in units:
                    if w.startswith(u, i): t += m[u]; i += len(u); break
                else: t += w[i]; i += 1
            ws.append(t)
        out.append("".join(ws))
    return "\n".join(out)
def bigram_automaton(train, V, path, thr):
    c = Counter(zip(train, train[1:])); tot = Counter(train[:-1]); n = 0
    lab = lambda g: "⏎" if g == "\n" else g
    with open(path, "w") as f:
        for g in V:
            nx = {h: c[(g, h)] / tot[g] for h in V if tot[g] and c[(g, h)] / tot[g] >= thr}
            nx = {h: round(p * 20) / 20 for h, p in nx.items() if round(p * 20) / 20 > 0}
            f.write(f"STATE G{ord(g)} : emits {lab(g)}=1.0 ; next " + " ".join(f"G{ord(h)}={p}" for h, p in nx.items()) + "\n")
if __name__ == "__main__":
    out = {}; AU.EPS = 0.03
    v0 = corpora()["VMS"]; d0 = nospace(v0); V0 = sorted(set("".join(d0.values())))
    for thr in (0.05, 0.08, 0.1, 0.15):
        p = f"grammars/bigram_VMS_N_thr{thr}.txt"; bigram_automaton(d0["train"], V0, p, thr)
        b, nums, k = AU.bits(p, V0, d0["test"]); out[f"bigram_thr{thr}"] = dict(test=b, numbers=nums)
        print("pruned bigram thr", thr, "test", round(b, 3), "numbers", nums, flush=True)
    for inv, units in INV.items():
        d = {k: tokenize(v, units) for k, v in v0.items()}; V = sorted(set("".join(d.values()))); ix = {c: i for i, c in enumerate(V)}
        E = {k: [ix[c] for c in v] for k, v in d.items()}
        c1 = Counter(d["train"]); n1 = sum(c1.values()); h1 = -np.mean([math.log2((c1[ch] + 0.5) / (n1 + 0.5 * len(V))) for ch in d["test"]])
        kn = {n: LR.KN(d["train"], n).bpc(d["test"], prefix=d["train"][-(n - 1):] if n > 1 else "") for n in range(2, 7)}
        m, _ = hmm.fit(E["train"], E["val"], len(V), 16, seed=0, steps=1500); h16 = hmm.bits(m, E["test"])
        tf = LR.transformer_bpc(d["train"], d["val"], d["test"], seed=0)["test"]
        r = dict(alphabet=len(V), test_glyphs=len(d["test"]), unigram=h1, kn=kn, hmm16=h16, tf=tf,
                 C_bigram=(h1 - kn[2]) / (h1 - tf), C16=(h1 - h16) / (h1 - tf), C_kn=(h1 - min(kn.values())) / (h1 - tf))
        out[inv] = r; json.dump(out, open(R / "data/out_inventory_ladder.json", "w"), indent=1)
        print(inv, f"V={len(V)} H1 {h1:.3f} KN2 {kn[2]:.3f} KNbest {min(kn.values()):.3f} HMM16 {h16:.3f} TF {tf:.3f}  C_bigram {r['C_bigram']:.2f} C16 {r['C16']:.2f} C_kn {r['C_kn']:.2f}", flush=True)

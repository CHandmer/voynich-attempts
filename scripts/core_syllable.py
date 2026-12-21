"""Pre-registered (NOTES 2026-11-22, Casey): VMS cores as European syllables; affixes as noise or as a junction modifier.
Part A: where affix information lives (MI within vs across words). Part B: six unit streams vs European syllable streams, controls gate first.
-> data/out_core_syllable.json"""
import sys, json, random, pathlib, collections, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import genre_wordorder as GW, verse_lines as VL, ga_scheme as GS, multilang_stats as M
from genre_wordorder import OWN
UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh", "q", "o", "a", "i", "n", "r", "l", "s", "d", "y", "e", "k", "t", "p", "f", "m", "g", "x"]
PRE = ["qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
SUF = ["aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
UK = ["U0 core", "U1 word", "U2 core+suf+nextpre", "U3 prevsuf+pre+core", "U4 core+suf", "U5 pre+core"]
def dec(w):
    p = next((x for x in PRE if w.startswith(x) and len(w) > len(x)), ""); rest = w[len(p):]
    s = next((x for x in SUF if rest.endswith(x) and len(rest) > len(x)), ""); return p, rest[:len(rest) - len(s)], s
def streams(pages):
    """pages: {k: [[word,...],...]} -> {unit key: {k: [[unit,...]]}}"""
    out = {u: {} for u in UK}
    for k, ls in pages.items():
        for u in UK: out[u][k] = []
        for l in ls:
            d = [dec(w) for w in l]; n = len(d)
            out["U0 core"][k].append([c for p, c, s in d]); out["U1 word"][k].append(list(l))
            out["U2 core+suf+nextpre"][k].append([f"{d[i][1]}|{d[i][2]}+{d[i + 1][0] if i + 1 < n else '#'}" for i in range(n)])
            out["U3 prevsuf+pre+core"][k].append([f"{d[i - 1][2] if i else '#'}+{d[i][0]}|{d[i][1]}" for i in range(n)])
            out["U4 core+suf"][k].append([f"{c}|{s}" for p, c, s in d]); out["U5 pre+core"][k].append([f"{p}|{c}" for p, c, s in d])
    return out
def lay(tokens, n):
    tokens = tokens[:n]; pages, i, li, pi = {}, 0, 0, 0
    while i < len(tokens):
        pg = []
        for _ in range(GW.PL[pi % len(GW.PL)]):
            if i >= len(tokens): break
            m = GW.LL[li % len(GW.LL)]; pg.append(tokens[i:i + m]); i += m; li += 1
        pages[f"p{pi}"] = pg; pi += 1
    return pages
def boot1(a):
    pages, ntok, seed = a; rng = random.Random(seed); keys = list(pages); out, n, i = {}, 0, 0
    while n < ntok:
        k = rng.choice(keys); out[f"b{i}"] = pages[k]; n += sum(map(len, pages[k])); i += 1
    return battery_inv(out, seed=seed)
def bat(a): return battery_inv(a, seed=0)
def reftol(ex, pages):
    ntok = sum(len(l) for v in pages.values() for l in v); ref = battery_inv(pages)
    B = list(ex.map(boot1, [(pages, ntok, s) for s in range(100)])); return ref, {k: 2 * float(np.nanstd([b[k] for b in B])) for k in INVU}, ntok
def score(st, ref, tol): return [k for k in INVU if abs(st[k] - ref[k]) <= tol[k]]
# ---------------------------------------------------------------- plaintexts
def syl_words(words): return [s for w in words for s in GS.syllables(w)]
def texts():
    C = M.corpora(10 ** 6); lat = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])
    T = {"Latin herbal": lat}
    for k in ("Dante (it)", "Dalimil (ces_old)", "Chaucer (enm)", "Wolfram (gmh)", "Old French couplets (fro)", "Occitan laisses (oci_old)", "Maerlant (dum)"):
        T[k] = [w for l in VL.lines_of(VL.SRC[k], 200000) for w in GS.clean(l)]
    return T
# ---------------------------------------------------------------- part A
def mi(pairs):
    n = len(pairs); a = collections.Counter(x for x, _ in pairs); b = collections.Counter(y for _, y in pairs); j = collections.Counter(pairs)
    return sum(c / n * math.log2(c * n / (a[x] * b[y])) for (x, y), c in j.items())
def partA(lines, name, rng):
    T = [[dec(w) for w in l] for l in lines] if name.startswith("VMS") else [[(w[0], w[1:-2] if len(w) >= 4 else w[1:-1], w[-2:] if len(w) >= 4 else w[-1:]) if len(w) >= 2 else (w, "", "") for w in l] for l in lines]
    within = {"pre;core": (0, 1), "core;suf": (1, 2), "pre;suf": (0, 2)}
    cross = {"suf;nextpre": (2, 0), "core;nextpre": (1, 0), "suf;nextcore": (2, 1), "suf;nextsuf": (2, 2), "core;nextcore": (1, 1)}
    toks = [t for l in T for t in l]; out = {}
    for nm, (x, y) in within.items():
        real = mi([(t[x], t[y]) for t in toks]); nl = []
        for _ in range(20): ys = [t[y] for t in toks]; rng.shuffle(ys); nl.append(mi([(t[x], v) for t, v in zip(toks, ys)]))
        out[nm] = real - float(np.mean(nl))
    for nm, (x, y) in cross.items():
        real = mi([(l[i][x], l[i + 1][y]) for l in T for i in range(len(l) - 1)]); nl = []
        for _ in range(20):
            S = [rng.sample(l, len(l)) for l in T]; nl.append(mi([(l[i][x], l[i + 1][y]) for l in S for i in range(len(l) - 1)]))
        out[nm] = real - float(np.mean(nl))
    out["junction_rule"] = bool(out["suf;nextpre"] >= out["pre;suf"] and out["core;nextpre"] >= 0.5 * out["core;suf"]); return out
# ---------------------------------------------------------------- plants
def rankmap(src_counts, tgt_list):
    L = len(tgt_list); return {s: (tgt_list[k] if k < L else tgt_list[k % L] + tgt_list[k // L]) for k, (s, _) in enumerate(src_counts.most_common())}
def onset_rest(s):
    i = 0
    while i < len(s) and s[i] not in GS.VOW: i += 1
    return s[:i], s[i:]
def plant(sylls, kind, vms_dec, seed):
    rng = random.Random(seed); cores = [c for c, _ in collections.Counter(c for p, c, s in vms_dec).most_common() if c]
    P = [p for p, c, s in vms_dec]; S = [s for p, c, s in vms_dec]
    if kind == "C0":
        m = rankmap(collections.Counter(sylls), cores); return [rng.choice(P) + m[x] + rng.choice(S) for x in sylls]
    on = [onset_rest(x) for x in sylls]; mo = rankmap(collections.Counter(o for o, _ in on), cores)
    J = [jp for jp, _ in VMSJ.most_common()]; mr = {r: J[k % len(J)] for k, (r, _) in enumerate(collections.Counter(r for _, r in on).most_common())}
    words, nextpre = [], rng.choice(P)
    for o, r in on:
        s, p2 = mr[r]; words.append(nextpre + mo[o] + s); nextpre = p2
    return words
VMSJ = collections.Counter()
for v in OWN.values():
    for l in v:
        d = [dec(w) for w in l]; VMSJ.update((d[i][2], d[i + 1][0]) for i in range(len(d) - 1))
def plain_pages(sy, n): return lay(sy, n)
if __name__ == "__main__":
    rng = random.Random(0); OUT = {"partA": {}}
    TX = texts(); SY = {k: syl_words(v) for k, v in TX.items()}
    for k, v in SY.items(): print(f"{k:28s} words {len(TX[k]):6d} syllables {len(v):6d} syllable types (first 35k) {len(set(v[:34985]))}")
    # Part A
    vms_lines = [l for v in OWN.values() for l in v]; OUT["partA"]["VMS own OCR"] = partA(vms_lines, "VMS", rng)
    for k in ("Latin herbal", "Dante (it)", "Dalimil (ces_old)", "Chaucer (enm)"):
        w = TX[k][:34985]; ls = [l for v in lay(w, 34985).values() for l in v]; OUT["partA"][k] = partA(ls, k, rng)
    print("\n== Part A: MI excess over shuffle (bits)"); keys = [k for k in OUT["partA"]["VMS own OCR"] if k != "junction_rule"]
    print(f"{'':20s} " + " ".join(f"{k:>13s}" for k in keys) + "  junction?")
    for nm, r in OUT["partA"].items(): print(f"{nm[:20]:20s} " + " ".join(f"{r[k]:13.3f}" for k in keys) + f"  {r['junction_rule']}")
    RC = json.load(open(D / "out_robust_checks.json")); DL = {"pooled": OWN, "A": {k: OWN[k] for k in RC["dialect_A"]["pages"]}, "B": {k: OWN[k] for k in RC["dialect_B"]["pages"]}}
    with ProcessPoolExecutor(8) as ex:
        # plaintext stats at each size
        sizes = {d: sum(len(l) for v in p.values() for l in v) for d, p in DL.items()}
        names = list(SY); PS = {}
        for d, n in sizes.items():
            PS[d] = dict(zip(names, ex.map(bat, [plain_pages(SY[k], n) for k in names])))
        # controls gate
        vdec = [dec(w) for l in vms_lines for w in l]; lat_hold = SY["Latin herbal"][34985:2 * 34985]; assert len(lat_hold) == 34985, len(lat_hold)
        OUT["controls"] = {}; valid = {}
        for kind, unit in (("C0", "U0 core"), ("C2", "U2 core+suf+nextpre")):
            pw = plant(lat_hold, kind, vdec, 1); pp = lay(pw, 34985); st = streams(pp)[unit]; ref, tol, _ = reftol(ex, st)
            rows = sorted(((k, score(PS["pooled"][k], ref, tol)) for k in names), key=lambda x: -len(x[1]))
            ok = rows[0][0] == "Latin herbal" and len(dict(rows)["Latin herbal"]) >= 5 and sum(len(r[1]) == len(rows[0][1]) for r in rows) == 1
            valid[unit] = ok; OUT["controls"][kind] = dict(unit=unit, ref=ref, tol=tol, scores={k: v for k, v in rows}, valid=ok)
            print(f"\n== control {kind} ({unit}): " + ", ".join(f"{k[:14]} {len(v)}/6" for k, v in rows) + f"  -> {'VALID' if ok else 'FAILED'}")
        # VMS
        OUT["vms"] = {}
        for d, pages in DL.items():
            S = streams(pages)
            for u in UK:
                ref, tol, n = reftol(ex, S[u]); sc = {k: score(PS[d][k], ref, tol) for k in names}
                OUT["vms"][f"{d}|{u}"] = dict(ref=ref, tol=tol, tokens=n, types=len({x for v in S[u].values() for l in v for x in l}), scores=sc)
    print("\n== Part B: VMS unit streams vs European syllable streams (best text per unit and reference)")
    print(f"{'':32s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU))
    for key, r in OUT["vms"].items():
        best = max(r["scores"].items(), key=lambda x: len(x[1])); d = key.split("|")[0]
        print(f"{key:32s} " + " ".join(f"{r['ref'][k]:7.3f}" for k in INVU) + f"  types {r['types']:5d} | best {best[0][:16]} {len(best[1])}/6 {best[1]}")
    for k in names:
        st = PS["pooled"][k]; print(f"  syllables {k[:22]:22s} " + " ".join(f"{st[x]:7.3f}" for x in INVU))
    lead = []
    for u in UK:
        if u in ("U0 core", "U2 core+suf+nextpre") and not valid.get(u): continue
        if u not in ("U0 core", "U2 core+suf+nextpre") and not any(valid.values()): continue
        for k in names:
            if len(OUT["vms"][f"pooled|{u}"]["scores"][k]) >= 5 and max(len(OUT["vms"][f"{d}|{u}"]["scores"][k]) for d in ("A", "B")) >= 5: lead.append((u, k))
    OUT["valid"] = valid; OUT["lead"] = lead; print("\ncontrols valid:", valid, "| leads:", lead)
    json.dump(OUT, open(D / "out_core_syllable.json", "w"), indent=1, default=float)

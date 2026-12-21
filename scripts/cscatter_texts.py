"""Compression scatter (registration: reports/compress_scatter_registration.md): build the byte streams.
-> data/cscatter/texts/<name>.txt (single-byte, latin-1) + data/cscatter/manifest.json. python -I.

VMS streams are built here from data/raw/ZL3b-n.txt with in-repo code (not the shared ivtff_parser, which drops uncertain words):
  VMS-lit  the transcription payload itself: every locus (prose, labels, circles, radii), locus tag removed, all markup kept.
  VMS-eva  prose loci (type P) in file order, one transcribed line per text line; markup resolved (rules + counts in manifest);
           uncertain glyphs KEPT ('?' as '?', each rare glyph @nnn; as its own byte 0x80+k).
Comparison texts (rendered the same way as VMS-eva: words separated by one space, lines by newline), cut by characters, at a line
boundary, to the VMS-eva length; a text that cannot reach it is left out."""
import sys, re, json, pathlib, hashlib, collections, random
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
OUT = R / "data/cscatter"; (OUT / "texts").mkdir(parents=True, exist_ok=True)
ZL = R / "data/raw/ZL3b-n.txt"
LOC = re.compile(r"^<(f[0-9a-z]+)\.([^,>]+),(.)([^>]*)>\s*(.*)$")

def vms():
    lit, eva, cnt, rare = [], [], collections.Counter(), {}
    for raw in open(ZL, encoding="latin-1"):
        raw = raw.rstrip("\n")
        m = LOC.match(raw)
        if not m: continue
        folio, _, _, typ, body = m.group(1), m.group(2), m.group(3), m.group(4)[:1], m.group(5)
        lit.append((folio, body))
        if typ != "P": continue
        s = body
        cnt["comments removed"] += len(re.findall(r"<!.*?>", s)); s = re.sub(r"<!.*?>", "", s)
        for tag in re.findall(r"<[^>]*>", s): cnt[f"marker {tag} removed"] += 1
        s = re.sub(r"<[^>]*>", "", s)
        def alt(mm): cnt["[a:b] alternatives -> first reading"] += 1; return mm.group(1).split(":")[0]
        s = re.sub(r"\[([^\]]*)\]", alt, s)
        cnt["ligature braces {} removed"] += s.count("{"); s = s.replace("{", "").replace("}", "")
        cnt["apostrophes (in ligatures) removed"] += s.count("'"); s = s.replace("'", "")
        def rg(mm):
            k = mm.group(0)
            if k not in rare: rare[k] = 0x80 + len(rare)
            cnt["rare glyphs @nnn; kept as one byte each"] += 1; return chr(rare[k])
        s = re.sub(r"@\d+;", rg, s)
        cnt["uncertain spaces ',' -> space"] += s.count(","); cnt["certain spaces '.'"] += s.count(".")
        s = re.sub(r"[.,]+", " ", s).strip(); s = re.sub(r" +", " ", s)
        cnt["illegible glyphs '?' kept"] += s.count("?")
        bad = set(s) - set("abcdefghijklmnopqrstuvwxyz? ") - {chr(v) for v in rare.values()}
        assert not bad, (folio, body, bad)
        if s: eva.append((folio, s))
    return lit, eva, dict(cnt), rare

def cut(lines, n):
    """lines: list of (page_key, text). Keep whole lines while total length (with newlines) <= n."""
    out, t = [], 0
    for k, l in lines:
        if t + len(l) + 1 > n: break
        out.append((k, l)); t += len(l) + 1
    return out, t

def comparisons(n):
    import census as C
    V = C.vms_pages("ZL"); big = V * 2   # twice the VMS layout, so every builder can exceed the VMS length
    mk = lambda P, tag: [(f"{tag}{i // C.LPP}", " ".join(l)) for i, l in enumerate(l for p in P for l in p["lines"])]
    src = {"Latin Bible": mk(C.bible("Latin", big), "p"), "Finnish Bible": mk(C.bible("Finnish", big), "p"),
           "Dante verse (it)": mk(C.verse("Dante (it)", big), "p"), "Timm port (seed 301)": mk(C.timm(301, big), "p"),
           "dice-ideal D0 (seed 301)": mk(C.dice("D0", 301, big), "p")}
    out = {}
    for k, L in src.items():
        c, t = cut(L, n)
        out[k] = dict(lines=c, ok=t >= n - 200, avail=sum(len(l) + 1 for _, l in L))
    return out

def held_back(keys, frac=0.2):
    """Registered split for part 2: a page is held back if sha256('cscatter-hb:' + key) falls in the lowest 20%."""
    ks = sorted(set(keys), key=lambda k: hashlib.sha256(("cscatter-hb:" + k).encode()).hexdigest())
    return sorted(ks[:round(frac * len(ks))])

if __name__ == "__main__":
    lit, eva, cnt, rare = vms()
    man = dict(source="data/raw/ZL3b-n.txt (Landini-Zandbergen ZL, IVTFF 2.0, version 3b), sha256 " + hashlib.sha256(ZL.read_bytes()).hexdigest()[:16],
               vms_eva_rules=cnt, rare_glyph_bytes={k: f"0x{v:02x}" for k, v in rare.items()}, texts={})
    def put(name, lines, note):
        b = ("\n".join(l for _, l in lines) + "\n").encode("latin-1")
        fn = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".txt"; (OUT / "texts" / fn).write_bytes(b)
        (OUT / "texts" / fn.replace(".txt", ".pages")).write_text("\n".join(k for k, _ in lines) + "\n")   # page key of each line
        man["texts"][name] = dict(file=fn, bytes=len(b), lines=len(lines), alphabet=len(set(b)), sha256=hashlib.sha256(b).hexdigest()[:16], note=note,
                                  pages=sorted({k for k, _ in lines}), held_back=held_back([k for k, _ in lines]))
        return len(b)
    put("VMS-lit", lit, "transcription payload, every locus, all IVTFF markup kept; locus tags and # comment lines removed")
    n = put("VMS-eva", eva, "prose loci; markup resolved; uncertain glyphs kept")
    for k, d in comparisons(n).items():
        if d["ok"]: put(k, d["lines"], f"cut to the VMS-eva length at a line boundary (source had {d['avail']} chars)")
        else: man.setdefault("left_out", {})[k] = f"only {d['avail']} chars available"
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    for k, v in man["texts"].items(): print(f"{k:28s} {v['bytes']:7d} B {v['lines']:5d} lines alphabet {v['alphabet']:3d} pages {len(v['pages'])} held {len(v['held_back'])}")
    print(json.dumps(cnt, indent=0)); print("left out:", man.get("left_out"))

"""Casey 2026-12-08: glyph frequencies and one-letter-word counts in ZL, plus every non-key sign that appears as a one-letter word. -> reports/letter_freq.json"""
import re, json, collections, pathlib
R = pathlib.Path(__file__).resolve().parents[3]
KEY = {"o": "1", "l": "2", "d": "3", "r": "4/12", "v": "5", "x": "6", "k": "7", "m": "8", "f": "9", "p": "9", "@169": "10", "t": "11", "@170": "13", "@171": "14", "y": "15", "c": "16", "@172": "17"}
def scan(definite):
    tot = collections.Counter(); alone = collections.defaultdict(list); nw = 0
    for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
        m = re.match(r"<(f\w+)\.(\d+),[@+*=&~]?(\w)\w?>\s*(.*)", line)
        if not m: continue
        f, ln, t, b = m.groups()
        b = re.sub(r"<[^>]*>", "", b); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$?]", "", b)
        if definite: b = b.replace(",", "")
        ws = [w for w in re.split(r"[.,]", b) if w]
        for i, w in enumerate(ws):
            nw += 1; u = [x.rstrip(";") for x in re.findall(r"@\d+;|.", w)]; tot.update(u)
            if len(u) == 1: alone[u[0]].append(dict(loc=f"{f}.{ln}", type=t, pos=i, n=len(ws), prev=ws[i - 1] if i else "", next=ws[i + 1] if i + 1 < len(ws) else ""))
    return tot, alone, nw
tot, alone, nw = scan(False); _, alone_d, _ = scan(True)
T = sum(tot.values())
freq = [dict(g=g, n=n, pct=round(100 * n / T, 2), key=KEY.get(g, "")) for g, n in tot.most_common() if n >= 5 or g in KEY]
single = [dict(g=g, n=len(v), n_def=len(alone_d.get(g, [])), share=round(100 * len(v) / tot[g], 1), key=KEY.get(g, "")) for g, v in sorted(alone.items(), key=lambda kv: -len(kv[1]))]
common = set("syoldrktamxfvpecnhiq") | {"@169", "@170", "@171", "@172"}
other = {g: v for g, v in alone.items() if g not in common}
out = dict(glyphs=T, words=nw, single_words=sum(len(v) for v in alone.values()), single_words_definite=sum(len(v) for v in alone_d.values()),
           freq=freq, single=single, other_single=other)
json.dump(out, open(R / "reports/letter_freq.json", "w"), indent=1)
print(T, nw, out["single_words"], out["single_words_definite"])
for g, v in other.items(): print(g, tot[g], len(v), sum(x["pos"] == x["n"] - 1 for x in v), "line-final")

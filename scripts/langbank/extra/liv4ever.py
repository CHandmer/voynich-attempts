"""Hugging Face tartuNLP/liv4ever (train/dev/test JSON, fetched directly, no login) -> liv_liv4ever.txt.
Livonian side only ('liv' field); Latvian/Estonian/English sides discarded. Exact-duplicate Livonian sentences removed
(the same sentence recurs across language pairs). Order: connected texts first (Vaari book, poetry, constitution,
Trilium, Stalte primer, Facebook posts, livones.net, ESUKA/JEFUL abstracts, songs), then dictionary example sentences,
until the 300k cap. One sentence per line."""
import sys, pathlib, json, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units

D = rawdir("liv4ever")
B = "https://huggingface.co/datasets/tartuNLP/liv4ever/resolve/main/"
by, seen = collections.OrderedDict(), set()
for f in ("train.json", "dev.json", "test.json"):
    for g in json.loads(fetch(B + f, D / f).read_text(encoding="utf-8")):
        for s in g["sentences"]:
            l = (s.get("liv") or "").strip()
            if not l or l in seen: continue
            seen.add(l); by.setdefault(g["source"], []).append(l)
order = ["vaari", "luule", "satversme", "trilium", "stalte", "facebook", "livones.net", "esuka", "jeful", "songs", "dictionary"]
order += [k for k in by if k not in order]
units = [(k, "\n".join(by[k])) for k in order if k in by]
text, used = cap_units(units)
wc = {k: len("\n".join(by[k]).split()) for k in order if k in by}
emit("liv", "liv4ever", "Livonian", "liv4ever parallel corpus (Livonian side)", "modern", "other",
     "https://huggingface.co/datasets/tartuNLP/liv4ever", "CC BY-NC-SA 4.0", False,
     f"Livonian side only, sentence-aligned (one sentence per line, not continuous prose); duplicates removed. Orthography "
     f"normalised by the corpus authors. Sources in order: {', '.join(used)}; available words per source {wc}. "
     f"Dictionary example sentences fill most of the file (isolated short sentences).", text)

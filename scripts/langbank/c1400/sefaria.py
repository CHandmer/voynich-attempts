"""Zohar (Sulam Edition text, Sefaria bulk export on public GCS) -> Aramaic c1400 file, capped at 300k words in book order.
HTML tags (page overlays) removed, parenthesised variant readings (נ"א etc.) removed, niqqud/cantillation stripped; one line per segment."""
import sys, pathlib, re, json, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit

URL = "https://storage.googleapis.com/sefaria-export/json/Kabbalah/Zohar/Zohar/Hebrew/Sulam%20Edition%2C%20Jerusalem%201945.json"


def walk(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for y in x:
            yield from walk(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from walk(y)


if __name__ == "__main__":
    d = json.loads(fetch(URL, rawdir("sefaria") / "zohar_sulam.json").read_text(encoding="utf-8"))
    out = []
    for s in walk(d["text"]):
        t = html.unescape(re.sub(r"<[^>]+>", " ", s))
        t = re.sub(r"\([^()]*\)", " ", t)
        t = re.sub(r"[֑-ׇ]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append(t)
    emit("tmr", "zohar", "Jewish Babylonian/Zoharic Aramaic (literary)", "Sefer ha-Zohar, Sulam Edition text (Jerusalem 1945) via Sefaria export; Introduction + Torah portions in order",
         "late 13th c. (Castile)", "religious", URL, "Sefaria lists licence 'unknown' for this version", True,
         "Unvocalised Aramaic with embedded Hebrew biblical quotations; Vilna page overlays/HTML removed; parenthesised variant readings removed; "
         "niqqud stripped (none expected). iso3 'tmr' approximate (literary pseudo-archaic Aramaic). Capped in book order.", "\n".join(out))

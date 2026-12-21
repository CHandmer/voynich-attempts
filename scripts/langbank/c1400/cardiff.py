"""Welsh Prose 1300-1425 (Cardiff University) diplomatic page transcriptions -> Middle Welsh c1400 files. Polite sequential crawl (2 s).
Medical file: Cardiff 3.242 (Hafod 16) + medical-text pages of BL Add. 14,912, Rawlinson B 467 and Jesus 111 (Red Book) fols 228-239.
General file: other c.1375-1425 MSS (non-medical pages), capped. Latin spans (data-lang=la), text markers, deletions, gaps dropped;
'|' word-joins joined; expansions/supplied/additions kept."""
import sys, pathlib, re, html as H, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, CAP
import lxml.html

BASE = "http://rhyddiaithganoloesol.cardiff.ac.uk/en/"
GEN_MSS = ["BLAdd14912", "Rawl467", "Jesus20", "Pen15", "Shrewsxi", "Pen38", "Pen11", "Llst27", "Pen12", "Phil8680", "Jesus57", "Pen32", "Pen190", "Pen19", "Llst4", "Pen33"]
MED_FULL = ["Crd3242"]
MED_PART = ["BLAdd14912", "Rawl467"]
D = rawdir("cardiff")


def get(url, name):
    return fetch(url, D / name, delay=2.0).read_bytes().decode("utf-8", errors="replace")


def medical_names():
    s = get(BASE + "texts.php?genre=medical", "texts_medical.html")
    doc = lxml.html.fromstring(s)
    names = set()
    for el in doc.iter():
        t = (el.text or "").strip()
        if t and el.tag in ("b", "strong", "td", "div", "p", "li", "span", "h3", "h4") and "MS." not in t and len(t) < 90:
            names.add(t)
    return names


def pages_of(ms):
    s = get(BASE + f"ms-home.php?ms={ms}", f"{ms}_home.html")
    m = re.search(r"ms-page\.php\?ms=" + re.escape(ms) + r"&(?:amp;)?page=([^&\"]+)", s)
    first = H.unescape(m.group(1))
    p = get(BASE + f"ms-page.php?ms={ms}&page={first}", f"{ms}_p_{first}.html")
    return [H.unescape(o) for o in re.findall(r"<option[^>]*>([^<]+)", p)]


def page_text(ms, pg):
    s = get(BASE + f"ms-page.php?ms={ms}&page={pg}", f"{ms}_p_{pg}.html")
    doc = lxml.html.fromstring(s)
    texts = " | ".join(x.text_content().strip() for x in doc.xpath("//div[@class='texts']"))
    for el in doc.xpath("//span[@data-lang='la'] | //span[contains(@class,'text')][@data-text] | //*[contains(@class,'linenum')] | "
                        "//*[starts-with(@class,'del')] | //*[contains(@class,' del')] | //*[contains(@class,'gap')] | //h2 | //h3"):
        el.drop_tree()
    for el in doc.xpath("//span[contains(@class,'nospace')]"):
        el.text = ""
    lines = []
    for ln in doc.xpath("//div[contains(@class,'line')]"):
        t = re.sub(r"\s+", " ", ln.text_content().replace("\xa0", " ")).strip()
        t = t.replace("&gt;", "").replace(">", "").replace("*", "")
        t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t).strip().lstrip(".·;: ").strip()
        if re.search(r"[^\W\d_]{2,}", t):
            lines.append(t)
    return texts, lines


def in_red_book_med(pg):
    m = re.match(r"(\d+)([rv])", pg)
    return bool(m) and 228 <= int(m.group(1)) <= 239


def tidy(lines):
    """Join words split across MS lines (line-final '+'), drop insertion/bracket marks."""
    out = []
    for ln in lines:
        ln = re.sub(r"\+?\[", "", ln).replace("]", "").replace("˄", "")
        ln = re.sub(r"\s+", " ", ln).strip()
        if out and out[-1].endswith("+"):
            out[-1] = out[-1][:-1] + ln
        elif ln:
            out.append(ln)
    return [l.rstrip("+") for l in out]


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    med_names = medical_names()
    med, gen, med_used, gen_used = [], [], {}, {}
    if which in ("both", "med"):
        for ms in MED_FULL + MED_PART + ["Jesus111"]:
            for pg in pages_of(ms):
                if ms == "Jesus111" and not in_red_book_med(pg):
                    continue
                texts, lines = page_text(ms, pg)
                is_med = ms in MED_FULL or ms == "Jesus111" or any(n in texts for n in med_names)
                if is_med:
                    med.extend(lines); med_used[ms] = med_used.get(ms, 0) + 1
        emit("wlm", "welsh_prose_medical", "Middle Welsh", "Welsh Prose 1300-1425: medical texts (Cardiff 3.242/Hafod 16; medical sections of BL Add. 14,912, Rawlinson B 467, Red Book of Hergest)",
             "c.1375-1425 (MSS)", "medical", BASE + "texts.php?genre=medical", "Copyright Cardiff University (2007-2013); no reuse licence", True,
             "Diplomatic page transcriptions; Latin spans, text-start markers, deletions, gaps, "
             "line/column numbers dropped; expansions kept; one MS line per line except that words split across lines (line-final '+') joined; insertion marks and brackets removed. Pages used per MS: " + json.dumps(med_used), "\n".join(tidy(med)))
    if which in ("both", "gen"):
        total = 0
        for ms in GEN_MSS:
            if total > CAP * 1.05:
                break
            for pg in pages_of(ms):
                texts, lines = page_text(ms, pg)
                if ms in MED_PART and any(n in texts for n in med_names):
                    continue
                gen.extend(lines); total += sum(len(l.split()) for l in lines)
                gen_used[ms] = gen_used.get(ms, 0) + 1
                if total > CAP * 1.05:
                    break
        emit("wlm", "welsh_prose_general", "Middle Welsh", "Welsh Prose 1300-1425: c.1375-1425 manuscripts (non-medical; law, history, religious, tales)",
             "c.1375-1425 (MSS)", "other", BASE + "manuscripts.php", "Copyright Cardiff University (2007-2013); no reuse licence", True,
             "Diplomatic page transcriptions of c.1375-1425 MSS (Huws' dating) in listed order until the cap; medical texts excluded; one MS line per line (lines ending in a split word are joined to the next); "
             "Latin spans, markers, deletions, gaps, numbers dropped; includes duplicate witnesses of some texts (law). Pages per MS: "
             + json.dumps(gen_used) + ". Words split across lines (line-final '+') joined; insertion marks and brackets removed.", "\n".join(tidy(gen)))

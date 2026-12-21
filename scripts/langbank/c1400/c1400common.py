"""Shared helpers for langbank c.1400 sources (sources_c1400.jsonl, ocr_needed == false, non-scan).
fetch(): polite sequential curl with a generic UA into raw/c1400/{source}/.  emit(): cap, write text, upsert manifest line.
Downloads are untrusted data: only parsed, never executed or imported."""
import fcntl, hashlib, json, pathlib, re, subprocess, time, unicodedata

R = pathlib.Path(__file__).resolve().parents[3]
LB = R / "data/langbank"
RAW = LB / "raw/c1400"
OUT = LB / "text/extra"
MAN = LB / "_meta/manifest_extra_c1400.jsonl"
LOCK = LB / "_meta/.manifest_extra_c1400.lock"
CAT = LB / "_meta/sources_c1400.jsonl"
UA = "langbank-fetch/0.1"
CAP = 300_000
OUT.mkdir(parents=True, exist_ok=True)


def cat_row(i):
    return json.loads(CAT.read_text(encoding="utf-8").splitlines()[i])


def rawdir(source):
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(url, dest, delay=1.0, timeout=600, force=False, extra=()):
    """Download url to dest unless already there. Returns dest or None on failure."""
    dest = pathlib.Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    p = subprocess.run(["curl", "-sS", "-f", "-L", "-A", UA, "--max-time", str(timeout), "--retry", "2",
                        *extra, "-o", str(tmp), url], capture_output=True)
    time.sleep(delay)
    if p.returncode != 0:
        tmp.unlink(missing_ok=True)
        print("FETCH FAIL", url, p.stderr.decode(errors="replace")[:200], flush=True)
        return None
    tmp.rename(dest)
    return dest


WS = re.compile(r"[ \t  -   　]+")


def clean_lines(text):
    out = []
    for ln in text.splitlines():
        ln = unicodedata.normalize("NFC", WS.sub(" ", ln.replace("­", ""))).strip()
        if ln:
            out.append(ln)
    return out


def cap_text(text, cap=CAP):
    """Clean lines; truncate at a line boundary once the cap would be crossed. Returns (text, truncated)."""
    lines, n = [], 0
    for ln in clean_lines(text):
        w = len(ln.split())
        if n + w > cap:
            return "\n".join(lines) + "\n", True
        lines.append(ln)
        n += w
    return "\n".join(lines) + "\n", False


GENRES = {"medical", "herbal", "astro", "bible", "religious", "literary", "verse", "law", "chronicle", "letters",
          "merchant", "recipe", "other"}


def disk_ok(min_gb=4):
    import shutil
    free = shutil.disk_usage(RAW).free / 1e9
    if free < min_gb:
        raise SystemExit(f"LOW DISK: {free:.1f} GB free under {RAW}")
    return free


PUNCT_NOTE = " Standalone punctuation-only tokens (virgules, dividers, isolated marks) removed."


WORDSIGNS = "\u204a&\u2125\u2108\u2114"   # Tironian et, ampersand, ounce, scruple, lb signs count as words (abbreviations)
import collections
REMOVED = collections.Counter()


def drop_punct_tokens(text):
    """Remove whitespace-separated tokens containing no letter or digit (e.g. ' / ', ' . ', isolated combining marks)."""
    import unicodedata
    out, n = [], 0
    for ln in text.split("\n"):
        toks = ln.split()
        keep = [t for t in toks if any(unicodedata.category(c)[0] in "LN" or c in WORDSIGNS for c in t)]
        REMOVED.update(t for t in toks if t not in keep)
        n += len(toks) - len(keep)
        if keep:
            out.append(" ".join(keep))
    return "\n".join(out), n


def emit(iso3, slug, language, work, date, genre, source_url, licence, private_only, notes, text, cap=CAP):
    assert genre in GENRES, genre
    assert isinstance(private_only, bool)
    REMOVED.clear()
    text, npunct = drop_punct_tokens(text)
    if npunct:
        print("  removed punct tokens:", REMOVED.most_common(8), flush=True)
    if npunct and PUNCT_NOTE.strip() not in notes:
        notes = notes + PUNCT_NOTE
    text, trunc = cap_text(text, cap)
    if trunc:
        notes = notes + f" Capped at {cap} words (truncated at a line boundary)."
    fn = OUT / f"c1400_{iso3}_{slug}.txt"
    fn.write_text(text, encoding="utf-8")
    b = fn.read_bytes()
    rec = dict(id=f"extra:c1400_{iso3}_{slug}", file=str(fn.relative_to(LB)), iso3=iso3, language=language, work=work,
               date=date, period="historical", genre=genre, source_url=source_url, licence=licence,
               private_only=private_only, words=len(text.split()), sha256=hashlib.sha256(b).hexdigest(), notes=notes)
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        old = []
        if MAN.exists():
            old = [l for l in MAN.read_text(encoding="utf-8").splitlines()
                   if l.strip() and json.loads(l)["id"] != rec["id"]]
        MAN.write_text("\n".join(old + [json.dumps(rec, ensure_ascii=False)]) + "\n", encoding="utf-8")
    print("EMIT", rec["id"], rec["words"], "words", flush=True)
    return rec


def html_text(html_bytes_or_str, drop_xpath=()):
    """Parse HTML with lxml, drop script/style and given xpaths, return text with block breaks as newlines."""
    import lxml.html
    doc = lxml.html.fromstring(html_bytes_or_str)
    for bad in doc.xpath("//script|//style|//noscript"):
        bad.drop_tree()
    for xp in drop_xpath:
        for bad in doc.xpath(xp):
            bad.drop_tree()
    for br in doc.xpath("//br"):
        br.tail = "\n" + (br.tail or "")
    for el in doc.xpath("//p|//div|//li|//tr|//h1|//h2|//h3|//h4|//h5|//h6|//dd|//dt|//blockquote|//table"):
        el.tail = "\n" + (el.tail or "")
        if el.text is not None or len(el):
            el.text = "\n" + (el.text or "")
    return doc.text_content()


def pdftotext(pdf, first=None, last=None, layout=False):
    args = ["pdftotext", "-enc", "UTF-8"]
    if layout:
        args.append("-layout")
    if first:
        args += ["-f", str(first)]
    if last:
        args += ["-l", str(last)]
    p = subprocess.run(args + [str(pdf), "-"], capture_output=True)
    return p.stdout.decode("utf-8", errors="replace")


LATIN_SW = set("""et in est non ad de quod qui quae cum sed ut per a ab ex sunt enim autem vel nec quia sicut eius ejus
hoc super dominus domini deus dei sancti sancta sanctus ac atque eum eam ipse ipsa tamen ergo vero etiam sine pro inter
quam quo qua quibus omnia omnes erat esse fuit ille illa nobis vobis tibi mihi ego tu nos vos secundum ibi ita iam
dixit dicit autem nisi ubi apud propter contra post ante usque ideo unde cui hic haec""".split())


def latin_share(line):
    toks = [t.strip(".,;:!?()[]/·").lower() for t in line.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0.0
    return sum(t in LATIN_SW for t in toks) / len(toks)


def join_hyphens(lines, marks=("-", "=", "¬", "⸗")):
    """Join lines ending in a hyphen mark with the next line (word continued)."""
    out = []
    carry = ""
    for ln in lines:
        ln = ln.strip()
        if carry:
            ln = carry + ln.lstrip("-")
            carry = ""
        elif out and len(ln) > 1 and ln[0] == "-" and ln[1].isalpha() and out[-1] and out[-1][-1].isalpha():
            out[-1] = out[-1] + ln[1:]
            continue
        if ln and ln[-1] in marks and len(ln) > 1 and ln[-2].isalpha():
            carry = ln[:-1]
            continue
        out.append(ln)
    if carry:
        out.append(carry)
    return out


def paragraphs(lines):
    """Merge consecutive non-empty lines into paragraphs (blank line = break)."""
    paras, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            paras.append(" ".join(cur)); cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras


_LATV = None


def _latnorm(t):
    return t.lower().replace("v", "u").replace("j", "i").replace("ſ", "s").replace("æ", "ae").replace("œ", "oe")


def latin_vocab():
    global _LATV
    if _LATV is None:
        import collections
        c = collections.Counter()
        for f in ("text/bible100/Latin.txt", "text/ebible/lat.txt"):
            p = LB / f
            if p.exists():
                c.update(_latnorm(w) for w in re.findall(r"[^\W\d_]+", p.read_text(encoding="utf-8")))
        _LATV = {w for w, n in c.items() if n >= 2 and len(w) >= 3}
    return _LATV


def latin_score(line, exclude=frozenset()):
    """Share of tokens (>=3 letters, not in exclude) that are known Latin Bible words. Returns (score, ntok)."""
    V = latin_vocab()
    toks = [_latnorm(t) for t in re.findall(r"[^\W\d_]+", line)]
    toks = [t for t in toks if len(t) >= 3 and t not in exclude]
    if not toks:
        return 0.0, 0
    return sum(t in V for t in toks) / len(toks), len(toks)


def is_latin(line, thresh=0.5, mintok=3, exclude=frozenset()):
    s, n = latin_score(line, exclude)
    return n >= mintok and s >= thresh


def strip_latin_sentences(line, thresh=0.45, mintok=3, exclude=frozenset()):
    """Split a long line at sentence punctuation and drop Latin sentences. Returns (line, n_dropped)."""
    parts = re.split(r"(?<=[.;:!?·])\s+", line)
    keep, nd = [], 0
    for p in parts:
        if is_latin(p, thresh, mintok, exclude):
            nd += 1
        else:
            keep.append(p)
    return " ".join(keep), nd


def join_linebreak_splits(lines, min_joined=2):
    """Rejoin words split across line breaks without a hyphen: join last token of a line with the first token of the next
    when the joined form occurs inside lines >= min_joined times (or >= 1 time and one part never occurs alone).
    Returns (lines, n_joined). Lines keep their identity (the joined word goes to the first line)."""
    import collections
    tok = lambda s: s.split()
    freq = collections.Counter()
    for ln in lines:
        t = tok(ln)
        freq.update(t[1:-1])
    out = [list(tok(l)) for l in lines]
    nj = 0
    for i in range(len(out) - 1):
        if not out[i] or not out[i + 1]:
            continue
        a, b = out[i][-1], out[i + 1][0]
        if not (a.isalpha() and b.isalpha() and b[0].islower()):
            continue
        j = a + b
        f = freq.get(j, 0)
        if f >= min_joined or (f >= 1 and (freq.get(a, 0) == 0 or freq.get(b, 0) == 0)):
            out[i][-1] = j
            out[i + 1] = out[i + 1][1:]
            nj += 1
    return [" ".join(t) for t in out], nj

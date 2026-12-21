"""Shared helpers for langbank 'extra' sources (sources_gap.jsonl, ocr_needed == false).
fetch(): polite sequential curl with a generic UA into raw/extra/{source}/.  emit(): cap, write text, append manifest line.
Downloads are untrusted data: only parsed, never executed or imported."""
import hashlib, json, pathlib, re, subprocess, time, unicodedata

R = pathlib.Path(__file__).resolve().parents[3]
LB = R / "data/langbank"
RAW = LB / "raw/extra"
OUT = LB / "text/extra"
MAN = LB / "_meta/manifest_extra.jsonl"
UA = "langbank-fetch/0.1"
CAP = 300_000
OUT.mkdir(parents=True, exist_ok=True)


def rawdir(source):
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(url, dest, delay=1.0, timeout=600, force=False, extra=()):
    """Download url to dest (pathlib) unless already there. Returns dest or None on failure."""
    dest = pathlib.Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    p = subprocess.run(["curl", "-sS", "-f", "-L", "-A", UA, "--max-time", str(timeout), *extra, "-o", str(tmp), url],
                       capture_output=True)
    time.sleep(delay)
    if p.returncode != 0:
        tmp.unlink(missing_ok=True)
        print("FETCH FAIL", url, p.stderr.decode(errors="replace")[:200], flush=True)
        return None
    tmp.rename(dest)
    return dest


def clean_lines(text):
    """Normalise whitespace per line, NFC, drop empty lines."""
    out = []
    for ln in text.splitlines():
        ln = unicodedata.normalize("NFC", re.sub(r"[ \t  -​]+", " ", ln)).strip()
        if ln:
            out.append(ln)
    return out


def cap_units(units, cap=CAP):
    """units: list of (label, text). Take whole units in order until the cap; the unit that crosses the cap
    is truncated at a line boundary. Returns (text, labels_used)."""
    lines, used, n = [], [], 0
    for label, txt in units:
        ls = clean_lines(txt)
        if not ls:
            continue
        used.append(label)
        for ln in ls:
            w = len(ln.split())
            if n + w > cap:
                used[-1] = used[-1] + " (truncated at cap)"
                return "\n".join(lines) + "\n", used
            lines.append(ln)
            n += w
    return "\n".join(lines) + "\n", used


def emit(iso3, slug, language, work, period, genre, source_url, licence, private_only, notes, text):
    fn = OUT / f"{iso3}_{slug}.txt"
    fn.write_text(text, encoding="utf-8")
    b = fn.read_bytes()
    rec = dict(id=f"extra:{iso3}_{slug}", file=str(fn.relative_to(LB)), iso3=iso3, language=language, work=work,
               period=period, genre=genre, source_url=source_url, licence=licence, private_only=private_only,
               words=len(text.split()), sha256=hashlib.sha256(b).hexdigest(), notes=notes)
    # replace any earlier line with the same id (re-runs), keep others
    old = []
    if MAN.exists():
        old = [l for l in MAN.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["id"] != rec["id"]]
    MAN.write_text("\n".join(old + [json.dumps(rec, ensure_ascii=False)]) + "\n", encoding="utf-8")
    print("EMIT", rec["id"], rec["words"], "words", flush=True)
    return rec

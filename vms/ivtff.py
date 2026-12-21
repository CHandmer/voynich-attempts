"""Minimal IVTFF 2.0 parser for EVA transliterations (ZL, IT, VT, RF files from voynich.nu)."""
import re
from dataclasses import dataclass, field

@dataclass
class Line:
    page: str; locus: str; ltype: str; text: str; words: list; props: dict = field(default_factory=dict); mark: str = ''; para_start: bool = False

PAGE_RE = re.compile(r"^<(f\w+)>\s*<!(.*)>")
LOC_RE = re.compile(r"^<(f\w+)\.(\w+),([@+*=&~/!])(\w+)>\s*(.*)$")

def clean(t, alt="first"):
    t = re.sub(r"<![^>]*>", "", t)            # inline comments
    t = re.sub(r"<[%$\-@~]?[^>]*>", lambda m: "." if m.group(0) == "<->" else "", t)  # markers; <-> = drawing break
    t = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", t) if alt == "first" else t   # [a:b] alternates
    t = re.sub(r"\[([^\]]*)\]", lambda m: m.group(1).split(":")[0], t)
    t = re.sub(r"@\d+;", "?", t)               # high-ascii/rare glyphs -> unknown
    t = t.replace("{", "").replace("}", "").replace("'", "")
    return t

def parse(path, uncertain_space_is_space=True):
    lines, props = [], {}
    page = None
    for raw in open(path, encoding="latin-1"):
        raw = raw.rstrip("\n")
        if not raw or raw.startswith("#"): continue
        m = PAGE_RE.match(raw)
        if m:
            page = m.group(1)
            props = dict((kv.split("=")[0].lstrip("$"), kv.split("=")[1]) for kv in m.group(2).split() if "=" in kv)
            continue
        m = LOC_RE.match(raw)
        if not m: continue
        pg, loc, mark, ltype, txt = m.groups()
        t = clean(txt)
        sep = r"[.,]+" if uncertain_space_is_space else r"\.+"
        if not uncertain_space_is_space: t = t.replace(",", "")
        words = [w for w in re.split(sep, t) if w]
        lines.append(Line(pg, loc, ltype, t, words, props, mark, '<%>' in txt))
    return lines

def words(lines, filt=None, drop_unknown=True):
    out = []
    for L in lines:
        if filt and not filt(L): continue
        out += [w for w in L.words if not (drop_unknown and ("?" in w or "*" in w))]
    return out

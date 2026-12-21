"""
Independent IVTFF 2.0 parser and comparison corpus loader for Gemini's
Voynich Manuscript investigation.
Reads strictly from raw inputs in data/raw/ and data/corpora/.
"""
from __future__ import annotations

import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CORPORA_DIR = ROOT / "data" / "corpora"


@dataclass
class Locus:
    folio: str
    line_id: str
    pos_marker: str       # '@', '*', '+', '=', '&', etc.
    locus_type: str       # 'P', 'L', 'R', 'C', 'X', ...
    locus_subtype: str    # e.g. 'P0', 'Pt', 'L0', 'Ln', ...
    is_para_start: bool
    is_para_end: bool
    words: List[str]
    raw_text: str


@dataclass
class Folio:
    folio_id: str
    meta: Dict[str, str] = field(default_factory=dict)
    loci: List[Locus] = field(default_factory=list)

    @property
    def quire(self) -> str:
        return self.meta.get("Q", "?")

    @property
    def section(self) -> str:
        return self.meta.get("I", "?")

    @property
    def language(self) -> str:
        return self.meta.get("L", "?")

    @property
    def hand(self) -> str:
        return self.meta.get("H", "?")

    @property
    def currier_hand(self) -> str:
        return self.meta.get("C", "?")

    def paragraph_words(self) -> List[str]:
        out: List[str] = []
        for loc in self.loci:
            if loc.locus_type == "P":
                out.extend(loc.words)
        return out

    def label_words(self) -> List[str]:
        out: List[str] = []
        for loc in self.loci:
            if loc.locus_type == "L":
                out.extend(loc.words)
        return out

    def all_words(self) -> List[str]:
        out: List[str] = []
        for loc in self.loci:
            out.extend(loc.words)
        return out


_FOLIO_RE = re.compile(r"^<([a-zA-Z0-9]+)>\s*(?:<!\s*(.*?)\s*>)?")
_LOCUS_RE = re.compile(r"^<([a-zA-Z0-9]+)\.([^,>]+),([^>]+)>\s*(.*)$")
_META_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9?]+)")
_INLINE_COMMENT_RE = re.compile(r"<!.*?>")
_ALT_RE = re.compile(r"\[([^\]:]+):[^\]]*\]")
_HIGH_ASCII_RE = re.compile(r"@(\d+);")


def _clean_ivtff_line(
    raw: str,
    alphabet: str = "eva",
    split_uncertain_space: bool = True,
    drop_uncertain_words: bool = True,
    alt_choice: int = 0,
) -> Tuple[List[str], bool, bool]:
    """
    Clean a single IVTFF locus payload into a list of word tokens.
    For 'v101' (GC2a-n.txt), preserves v101 glyph characters (including digits/uppercase/symbols)
    and collapses @nnn; to a single private-use unicode codepoint so each glyph has length 1.
    For 'eva' (ZL3b-n, IT2a-n, RF1b-e, VT0e-n), preserves lowercase a-z (and maps @nnn; or drops).
    """
    is_para_start = "<%>" in raw
    is_para_end = "<$>" in raw

    # Remove inline comments <! ... >
    s = _INLINE_COMMENT_RE.sub("", raw)
    # Remove paragraph / drawing / gap markup tags like <%>, <$>, <->, <~>
    s = re.sub(r"<[^>]*>", " ", s)
    # Resolve alternatives [a:b]
    def _pick_alt(m: re.Match) -> str:
        full = m.group(0)[1:-1]
        parts = full.split(":")
        idx = min(alt_choice, len(parts) - 1)
        return parts[idx]

    s = re.sub(r"\[[^\]]+\]", _pick_alt, s)
    # Remove ligature braces { ... } and apostrophes inside braces
    s = s.replace("{", "").replace("}", "").replace("'", "")

    # Map high-ascii @nnn; into single unicode private-use chars so glyph length is 1
    if alphabet == "v101":
        s = _HIGH_ASCII_RE.sub(lambda m: chr(0xE000 + int(m.group(1))), s)
    else:
        # In EVA, @nnn; denotes rare/weirdo glyphs; mark with '?' if dropping uncertain
        if drop_uncertain_words:
            s = _HIGH_ASCII_RE.sub("?", s)
        else:
            s = _HIGH_ASCII_RE.sub(lambda m: chr(0xE000 + int(m.group(1))), s)

    # Space delimiters: '.' is certain space; ',' is uncertain space; '-' or '=' sometimes appears
    if split_uncertain_space:
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")

    # Also treat whitespace as separator
    raw_tokens = re.split(r"[.\s]+", s.strip())
    words: List[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        if drop_uncertain_words and ("?" in tok or "*" in tok):
            continue
        if alphabet == "eva":
            tok = tok.lower()
            if drop_uncertain_words:
                if not all("a" <= ch <= "z" for ch in tok):
                    continue
            else:
                tok = "".join(ch for ch in tok if ("a" <= ch <= "z") or (0xE000 <= ord(ch) <= 0xF8FF))
        else:
            # v101 uses printable ASCII (except '.', ',', '?', '*', whitespace) plus private-use chars
            tok = "".join(ch for ch in tok if (ch not in ".,?*") and (not ch.isspace()))
        if tok:
            words.append(tok)
    return words, is_para_start, is_para_end


def parse_ivtff(
    filepath: str | Path,
    alphabet: Optional[str] = None,
    split_uncertain_space: bool = True,
    drop_uncertain_words: bool = True,
    alt_choice: int = 0,
) -> List[Folio]:
    """Parse an IVTFF 2.0 transliteration file into a list of Folio objects."""
    path = Path(filepath)
    if alphabet is None:
        alphabet = "v101" if "GC" in path.name else "eva"

    folios: List[Folio] = []
    folio_map: Dict[str, Folio] = {}
    current_folio: Optional[Folio] = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            m_loc = _LOCUS_RE.match(line)
            if m_loc:
                fid, line_id, spec, payload = m_loc.groups()
                if fid not in folio_map:
                    fol = Folio(folio_id=fid)
                    folio_map[fid] = fol
                    folios.append(fol)
                current_folio = folio_map[fid]

                # spec looks like '@P0', '+P0', '*P0', '=Pt', '&L0', etc.
                if len(spec) >= 2 and not spec[0].isalnum():
                    pos_marker = spec[0]
                    subtype = spec[1:]
                else:
                    pos_marker = ""
                    subtype = spec
                ltype = subtype[0] if subtype else "?"
                words, p_start, p_end = _clean_ivtff_line(
                    payload,
                    alphabet=alphabet,
                    split_uncertain_space=split_uncertain_space,
                    drop_uncertain_words=drop_uncertain_words,
                    alt_choice=alt_choice,
                )
                if pos_marker in ("@", "*"):
                    p_start = True
                if pos_marker == "=":
                    p_end = True
                current_folio.loci.append(
                    Locus(
                        folio=fid,
                        line_id=line_id,
                        pos_marker=pos_marker,
                        locus_type=ltype,
                        locus_subtype=subtype,
                        is_para_start=p_start,
                        is_para_end=p_end,
                        words=words,
                        raw_text=payload,
                    )
                )
                continue

            m_fol = _FOLIO_RE.match(line)
            if m_fol:
                fid, meta_str = m_fol.groups()
                if fid not in folio_map:
                    fol = Folio(folio_id=fid)
                    folio_map[fid] = fol
                    folios.append(fol)
                current_folio = folio_map[fid]
                if meta_str:
                    for k, v in _META_RE.findall(meta_str):
                        current_folio.meta[k] = v

    return folios


def tokenize_plain_text(text: str, strip_diacritics: bool = False) -> List[str]:
    """
    Clean natural-language text into lowercase alphabetic word tokens.
    Works across Latin, Greek, Arabic, Hebrew, Cyrillic, etc.
    """
    if strip_diacritics:
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    words: List[str] = []
    cur: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            cur.append(ch)
        else:
            if cur:
                words.append("".join(cur))
                cur = []
    if cur:
        words.append("".join(cur))
    return words


def load_text_corpus(filepath: Path, strip_diacritics: bool = True) -> List[str]:
    text = filepath.read_text(encoding="utf-8", errors="replace")
    return tokenize_plain_text(text, strip_diacritics=strip_diacritics)


def load_bible_xml(filepath: Path, strip_diacritics: bool = True) -> List[str]:
    """Extract verse text from a CES XML Bible file."""
    words: List[str] = []
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
        chunks = []
        for elem in root.iter():
            if elem.tag.endswith("seg") or elem.tag == "seg":
                if elem.text:
                    chunks.append(elem.text)
        text = " ".join(chunks)
        words = tokenize_plain_text(text, strip_diacritics=strip_diacritics)
    except Exception:
        # Fallback regex extraction of <seg ...>...</seg>
        raw = filepath.read_text(encoding="utf-8", errors="replace")
        segs = re.findall(r"<seg[^>]*>(.*?)</seg>", raw, flags=re.DOTALL)
        words = tokenize_plain_text(" ".join(segs), strip_diacritics=strip_diacritics)
    return words


def load_comparison_corpora(min_tokens: int = 12000) -> Dict[str, Tuple[str, List[str]]]:
    """
    Load comparison corpora from data/corpora/{medieval,genre,bible/raw}.
    Returns dict: name -> (category, word_list).
    """
    corpora: Dict[str, Tuple[str, List[str]]] = {}

    # 1. Medieval corpora
    med_dir = CORPORA_DIR / "medieval"
    if med_dir.exists():
        for p in sorted(med_dir.glob("*.txt")):
            words = load_text_corpus(p, strip_diacritics=True)
            if len(words) >= min_tokens:
                corpora[f"med:{p.stem}"] = ("medieval", words)

    # 2. Genre corpora (herbals, recipes, medical, litanies, glossaries)
    gen_dir = CORPORA_DIR / "genre"
    if gen_dir.exists():
        for p in sorted(gen_dir.glob("*.txt")):
            words = load_text_corpus(p, strip_diacritics=True)
            if len(words) >= min_tokens:
                corpora[f"genre:{p.stem}"] = ("genre", words)

    # 3. Typologically diverse Bible translations (curated diverse set)
    bible_dir = CORPORA_DIR / "bible" / "raw"
    diverse_bibles = [
        "Latin.xml",
        "Italian.xml",
        "German.xml",
        "English.xml",
        "Arabic.xml",
        "Hebrew.xml",
        "Turkish.xml",
        "Finnish.xml",
        "Hungarian.xml",
        "Basque-NT.xml",
        "Maori.xml",
        "Vietnamese.xml",
        "Indonesian.xml",
        "Tagalog.xml",
        "Swahili-NT.xml",
        "Russian.xml",
        "Greek.xml",
        "Esperanto.xml",
        "Nahuatl-NT.xml",
        "Quechua-NT.xml",
    ]
    if bible_dir.exists():
        for fname in diverse_bibles:
            p = bible_dir / fname
            if p.exists():
                words = load_bible_xml(p, strip_diacritics=True)
                if len(words) >= min_tokens:
                    corpora[f"bible:{p.stem}"] = ("bible", words)

    return corpora


if __name__ == "__main__":
    print("=== IVTFF Raw Transliterations Summary ===")
    for fname in ["ZL3b-n.txt", "GC2a-n.txt", "IT2a-n.txt", "RF1b-e.txt", "VT0e-n.txt"]:
        p = RAW_DIR / fname
        folios = parse_ivtff(p)
        all_w = [w for f in folios for w in f.all_words()]
        para_w = [w for f in folios for w in f.paragraph_words()]
        lbl_w = [w for f in folios for w in f.label_words()]
        chars = set("".join(all_w))
        print(
            f"{fname:12s} | folios={len(folios):3d} | all_tok={len(all_w):6d} | "
            f"para_tok={len(para_w):6d} | lbl_tok={len(lbl_w):5d} | "
            f"types={len(set(all_w)):5d} | glyphs={len(chars):3d}"
        )

    zl = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    from collections import Counter
    sec_tok = Counter()
    lang_tok = Counter()
    hand_tok = Counter()
    for f in zl:
        n = len(f.paragraph_words())
        sec_tok[f.section] += n
        lang_tok[f.language] += n
        hand_tok[f.hand] += n
    print("ZL paragraph tokens by Section ($I):", dict(sec_tok.most_common()))
    print("ZL paragraph tokens by Language ($L):", dict(lang_tok.most_common()))
    print("ZL paragraph tokens by Davis Hand ($H):", dict(hand_tok.most_common()))

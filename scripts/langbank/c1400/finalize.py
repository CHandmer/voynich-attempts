"""Re-apply the shared post-processing (drop punctuation-only tokens) to already-emitted c1400 files and refresh manifest words/sha256.
Idempotent; only touches files listed in manifest_extra_c1400.jsonl."""
import sys, pathlib, json, hashlib, fcntl, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import MAN, LOCK, LB, drop_punct_tokens, PUNCT_NOTE

# Per-file editorial-number residue found by qc (digit_lines): (id prefixes, regex, note)
ALL_DIGITS = (r"\d+", "Editorial numbers (section/verse/footnote numbers, often glued to words) removed: all Arabic digit runs deleted.")
FIXES = [
    (("pol_", "chu_histdict_", "hrv_", "lmo_bonvesin"), *ALL_DIGITS),
    (("gmh_nuernberg_chron", "gmh_augsburg_chron", "gmh_justinger_bern", "dan_mandeville", "dan_laesebog"),
     r"(?<!\S)\d+(?:\.?\)|°\)?|%)", "OCR footnote-reference markers (e.g. '1°', '2%', '1)') removed; plain numbers kept."),
    (("swe_fsv_law",), r"(?<!\S)(?:§\.?)?\d+\.(?:\d+\.)*", "Section numbers ('1.', '§.1.') removed."),
    (("ghc_rosa_anglica",), r"\d+[abrv]\}?|\}", "Folio references ('9b}') removed."),
]


def fix(rid, text):
    notes = []
    for prefixes, rx, note in FIXES:
        if any(rid.startswith("extra:c1400_" + p) for p in prefixes):
            new = re.sub(rx, "", text)
            if new != text:
                text = new; notes.append(note)
    return text, notes


if __name__ == "__main__":
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        recs = [json.loads(l) for l in MAN.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in recs:
            fn = LB / r["file"]
            text = fn.read_text(encoding="utf-8")
            new, fnotes = fix(r["id"], text)
            new, n = drop_punct_tokens(new)
            for fn_ in fnotes:
                if fn_ not in r["notes"]:
                    r["notes"] += " " + fn_
            new = new.rstrip("\n") + "\n"
            if new != text:
                fn.write_text(new, encoding="utf-8")
            if n and PUNCT_NOTE.strip() not in r["notes"]:
                r["notes"] += PUNCT_NOTE
            r["words"] = len(new.split())
            r["sha256"] = hashlib.sha256(fn.read_bytes()).hexdigest()
            if n or fnotes:
                print(f"{r['id']}: fixes={len(fnotes)} removed {n} punctuation-only tokens -> {r['words']} words")
        MAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    print("records", len(recs))

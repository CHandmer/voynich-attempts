"""langbank tokeniser (deviation 2026-12-19): multilang_stats.norm_words split Brahmic words at every spacing vowel sign (Mc, and Mn with
combining class 0), because those are neither letters nor stripped. Here a word is a run of letters and marks (L*, M*) after NFKD lower-casing,
and then marks with nonzero combining class are removed. For Latin, Greek, Cyrillic, Hebrew, Arabic this equals norm_words (their diacritics
have nonzero class); for abugidas it keeps vowel signs inside the word."""
import unicodedata
def words(text):
    t = unicodedata.normalize("NFKD", text.lower()); out = []; cur = []
    for c in t:
        cat = unicodedata.category(c)
        if cat[0] in "LM":
            if not unicodedata.combining(c): cur.append(c)
        elif cur: out.append("".join(cur)); cur = []
    if cur: out.append("".join(cur))
    return out

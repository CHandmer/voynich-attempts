"""Ending/beginning classes of the word map, copied verbatim from word_structure.py (which runs its whole analysis on import)."""
from zodiac_variants import units
PRE = ["qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
SUF = ["aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
def dec(u):
    w = "".join(u); p = next((x for x in PRE if w.startswith(x) and len(w) > len(x)), "")
    rest = w[len(p):]; s = next((x for x in SUF if rest.endswith(x) and len(rest) > len(x)), "")
    return p or "-", tuple(units(rest[:len(rest) - len(s)])) if rest[:len(rest) - len(s)] else (), s or "-"
def endcls(w):
    s = dec(units(w))[2]
    return {"y": "-y", "dy": "-dy", "edy": "-edy", "eedy": "-edy", "ey": "-ey", "eey": "-ey", "aiin": "-aiin/-ain", "ain": "-aiin/-ain", "aiiin": "-aiin/-ain",
            "ol": "-ol/-or", "or": "-ol/-or", "al": "-al/-ar", "ar": "-al/-ar"}.get(s, "other")
def precls(w):
    p = dec(units(w))[0]; return {"qo": "qo-", "o": "o-", "ch": "ch-", "sh": "sh-", "d": "d-", "y": "y-"}.get(p, "other")

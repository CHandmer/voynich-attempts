"""Port of Glyph.java, Substitution.java and GlyphGroup.java."""
from .jcompat import hashmap_key_order, string_hash


class Substitution:
    __slots__ = ("tokens", "probability")

    def __init__(self, tokens, probability):
        if not tokens:
            raise ValueError("tokens.length == 0")
        self.tokens = list(tokens)
        self.probability = probability

    def count(self):
        return len(self.tokens)

    def get(self, pos):
        return self.tokens[pos]

    def first(self):
        return self.tokens[0]

    def last(self):
        return self.tokens[-1]


def _S(tokens, p):
    if isinstance(tokens, str):
        tokens = [tokens]
    return Substitution(tokens, p)


iGlyph = "i"
dyGlyph = "dy"
yGlyph = "y"
dGlyph = "d"
qGlyph = "q"
oGlyph = "o"
lGlyph = "l"
chGlyph = "ch"
shGlyph = "sh"
xGlyph = "x"
eGlyph = "e"
aGlyph = "a"

eGlyphList = ["e", "ee"]
inGlyphList = ["in", "iin", "iiin"]
olGlyphList = ["ol", "al", "or", "ar"]

gallowGlyphs = ["k", "t", "p", "f"]
lineInitialGlyphs = ["o", "y", "d", "s"]
lineFinalGlyphs = ["m", "g"]

substitutionMap = {
    "k": [_S("t", 77), _S("p", 94), _S("f", 100)],
    "t": [_S("k", 84), _S("p", 96), _S("f", 100)],
    "p": [_S("k", 59), _S("t", 97), _S("f", 100)],
    "f": [_S("k", 56), _S("t", 92), _S("p", 100)],

    "in": [_S("n", 8), _S("iin", 84), _S("iiin", 87), _S("ir", 97), _S("iir", 98), _S("iis", 99), _S("il", 100)],
    "iin": [_S("n", 13), _S("in", 70), _S("iiin", 74), _S("ir", 92), _S("iir", 97), _S("is", 99), _S("il", 100)],
    "iiin": [_S("n", 6), _S("in", 31), _S("iin", 90), _S("ir", 98), _S("iir", 100)],

    "ir": [_S("r", 6), _S("in", 33), _S("iin", 95), _S("iiin", 97), _S("iir", 99), _S("iiir", 100)],
    "iir": [_S("r", 6), _S("in", 30), _S("iin", 89), _S("iiin", 91), _S("ir", 99), _S("iiir", 100)],
    "iiir": [_S("ir", 90), _S("iir", 100)],

    "is": [_S("in", 50), _S("iis", 100)],
    "iis": [_S("iin", 50), _S("is", 100)],

    "il": [_S("in", 50), _S("iil", 100)],
    "iil": [_S("iin", 50), _S("il", 99), _S("iiil", 100)],
    "iiil": [_S("il", 66), _S("iil", 100)],

    "im": [_S("in", 30), _S("iin", 100)],
    "iim": [_S("in", 30), _S("iin", 100)],
    "iiim": [_S("in", 30), _S("iin", 100)],

    "om": [_S("ol", 45), _S("or", 94), _S("og", 98), _S("omg", 100)],
    "am": [_S("al", 45), _S("ar", 94), _S("ag", 98), _S("amg", 100)],
    "og": [_S("or", 30), _S("al", 63), _S("ar", 100)],
    "ag": [_S("ol", 48), _S("or", 72), _S("ar", 100)],

    "ol": [_S("or", 30), _S("al", 63), _S("ar", 100)],
    "or": [_S("ol", 47), _S("al", 73), _S("ar", 100)],
    "al": [_S("ol", 48), _S("or", 72), _S("ar", 100)],
    "ar": [_S("ol", 49), _S("or", 73), _S("al", 100)],

    "e": [_S("e", 50), _S("ee", 99), _S("eee", 100)],
    "ee": [_S("ch", 40), _S(["ch", "e"], 50), _S("e", 98), _S("eee", 100)],
    "eee": [_S("ch", 10), _S(["ch", "e"], 20), _S("ee", 65), _S("e", 100)],

    "ch": [_S("ee", 10), _S(["ch", "e"], 20), _S("sh", 90), _S("ckh", 97), _S("cth", 100)],
    "sh": [_S("ee", 10), _S("ch", 90), _S("ckh", 97), _S("cth", 100)],

    "ckh": [_S("cth", 30), _S(["k", "ch"], 50), _S(["t", "ch"], 70), _S("eke", 72), _S("ete", 74), _S("cph", 78), _S("ch", 100)],
    "cth": [_S("ckh", 30), _S(["k", "ch"], 50), _S(["t", "ch"], 70), _S("eke", 72), _S("ete", 74), _S("cph", 78), _S("cfh", 80), _S("ch", 100)],

    "cs": [_S("sh", 100)],

    "ckhh": [_S("ckh", 100)],
    "cthh": [_S("cth", 100)],

    "ikh": [_S("ckh", 100)],
    "ith": [_S("cth", 100)],
    "iph": [_S("cph", 100)],
    "ifh": [_S("cfh", 100)],

    "eke": [_S("ckh", 30), _S("cth", 50), _S(["k", "ee"], 56), _S(["t", "ee"], 60), _S("ete", 65), _S("ee", 100)],
    "ete": [_S("ckh", 30), _S("cth", 50), _S(["k", "ee"], 56), _S(["t", "ee"], 60), _S("eke", 65), _S("ee", 100)],

    "cph": [_S("ckh", 40), _S("cth", 75), _S("cfh", 80), _S("ch", 100)],
    "cfh": [_S("ckh", 40), _S("cth", 75), _S("cph", 80), _S("ch", 100)],

    "y": [_S("o", 100)],
    "o": [_S("y", 100)],

    "n": [_S("r", 50), _S("in", 63), _S("iin", 100)],
    "l": [_S("r", 100)],
    "r": [_S("r", 50), _S("s", 100)],
    "g": [_S("m", 100)],
    "s": [_S("r", 75), _S("d", 100)],
    "d": [_S("d", 90), _S("s", 100)],
    "a": [_S("a", 98), _S("o", 100)],
    "qo": [_S("o", 80), _S("y", 100)],
}

combinableFinalSubstitutionMap = {
    "om": [_S("o", 8), _S("y", 30), _S("ol", 75), _S("or", 100)],
    "am": [_S("o", 4), _S("y", 30), _S("al", 70), _S("ar", 100)],
    "og": [_S("o", 8), _S("y", 30), _S("or", 55), _S("al", 80), _S("ar", 100)],
    "ag": [_S("o", 4), _S("y", 30), _S("ol", 65), _S("or", 80), _S("ar", 100)],

    "ol": [_S("o", 8), _S("y", 30), _S("or", 54), _S("al", 81), _S("ar", 100)],
    "or": [_S("o", 8), _S("y", 30), _S("ol", 63), _S("al", 81), _S("ar", 100)],
    "al": [_S("o", 4), _S("y", 30), _S("ol", 64), _S("or", 81), _S("ar", 100)],
    "ar": [_S("o", 4), _S("y", 30), _S("ol", 64), _S("or", 82), _S("al", 100)],

    "y": [_S("o", 20), _S("ol", 44), _S("or", 60), _S("al", 75), _S("ar", 100)],
    "o": [_S("y", 20), _S("ol", 44), _S("or", 60), _S("al", 75), _S("ar", 100)],

    "d": [_S("dy", 70), _S("d", 100)],
    "dy": [_S("d", 10), _S("dy", 100)],
}

gallowGlyphDictionary = {"k": False, "t": False, "p": True, "f": True}

prefixGlyphs = {
    lGlyph: ["k", "t", "p", "f", "d", "ch", "sh", "o", "a", "e", "i", "o"],
    oGlyph: ["k", "t", "p", "f", "d", "ch", "sh"],
    yGlyph: ["k", "t", "p", "f", "d", "ch", "sh"],
    chGlyph: ["k", "t", "p", "f", "d", "ol", "or", "al", "ar"],
    shGlyph: ["k", "t", "p", "f", "d", "ol", "or", "al", "ar"],
    qGlyph: [],
    dGlyph: ["a"],
    xGlyph: ["ol", "or", "al", "ar"],
}

_ligatureStrings = [
    "ol", "or", "al", "ar", "dy", "qo", "ch", "sh", "cs", "eee", "ee", "cth", "cthh", "ckh", "ckhh",
    "cph", "cfh", "ith", "ikh", "iph", "ifh", "eke", "ete", "in", "iin", "iiin", "ir", "iir", "iiir",
    "is", "iis", "iiis", "il", "iil", "iiil", "im", "iim", "iiim", "om", "am", "og", "ag",
]
# Converter.constructBooleanMap: new HashMap<>(array.length); keySet() iteration order matters
LIGATURE_ORDER = hashmap_key_order(_ligatureStrings, len(_ligatureStrings))
ligature = set(_ligatureStrings)

_combinable = ["ol", "al", "or", "ar"]
combinableLigature = {k: ["l", "r", "s"] for k in _combinable}
COMBINABLE_LIGATURE_ORDER = hashmap_key_order(_combinable, len(_combinable))

_allCombinable = ["ol", "al", "or", "ar", "om", "am"]
allCombinableLigature = {k: ["l", "r", "s"] for k in _allCombinable}
ALL_COMBINABLE_LIGATURE_ORDER = hashmap_key_order(_allCombinable, len(_allCombinable))

finalLineReplacements = {
    "ol": "om", "or": "om", "al": "am", "ar": "am", "om": "og", "am": "ag",
    "im": "mg", "in": "n", "iin": "im", "iiin": "im",
}
ingroupGlyphReplacements = {"y": "o", "m": "r", "g": "r", "n": "r", "in": "ir", "iin": "iir", "dy": "da"}
groupFinalGlyphReplacements = {"o": "y", "a": "y", "k": "t", "t": "k", "p": "f", "f": "p"}


def startsWithGallow(s):
    for g in gallowGlyphs:
        if s.startswith(g):
            return True
    return False


def startsWithLineInitialGlyph(s):
    for g in lineInitialGlyphs:
        if s.startswith(g):
            return True
    return False


def replaceLineFinalGlyph(token):
    return finalLineReplacements.get(token, token)


def replaceGroupFinalGlyph(token):
    return groupFinalGlyphReplacements.get(token, token)


def replaceIngroupGlyph(token):
    return ingroupGlyphReplacements.get(token, token)


def containsFirstLineGallow(s):
    for g in gallowGlyphs:
        if gallowGlyphDictionary[g] and g in s:
            return True
    return False


def replaceFirstLineGallow(s, newGallow):
    ret = s
    for g in gallowGlyphs:
        if gallowGlyphDictionary[g] and g in s:
            ret = ret.replace(g, newGallow)
    return ret


def replaceGallows(s, newGallow):
    ret = s
    for g in gallowGlyphs:
        if g in s:
            ret = ret.replace(g, newGallow)
    return ret


def containsGallow(s):
    for g in gallowGlyphs:
        if g in s:
            return True
    return False


def containsGallowArr(arr):
    for s in arr:
        if containsGallow(s):
            return True
    return False


_start_lig_cache = {}


def determineStartLigature(s):
    if s.startswith("eee"):
        return "eee"
    for lig in LIGATURE_ORDER:
        if s.startswith(lig):
            return lig
    return None


def similarGlyph(token, isFinalToken):
    if isFinalToken and token in combinableFinalSubstitutionMap:
        return combinableFinalSubstitutionMap[token]
    return substitutionMap.get(token)


def isGallow(glyph):
    return glyph in gallowGlyphDictionary


def isCombinableLigature(token):
    return token in combinableLigature


def searchShorterGlyph(token):
    glyphLength = len(token)
    returnSubLength = glyphLength
    returnSub = None
    if glyphLength > 1:
        subs = substitutionMap.get(token)
        if subs is not None:
            for sub in subs:
                if sub.count() == 1:
                    sl = len(sub.get(0))
                    if sl < returnSubLength:
                        returnSubLength = sl
                        returnSub = sub
    return returnSub


def randomLineInitalGlyph(rng):
    r = rng.rand(100)
    if r <= 45:
        return lineInitialGlyphs[0]
    elif r <= 75:
        return lineInitialGlyphs[1]
    elif r <= 90:
        return lineInitialGlyphs[2]
    elif r <= 99:
        return lineInitialGlyphs[3]
    return lineInitialGlyphs[0]


def randomGallow(firstLine, rng):
    r = rng.rand(100)
    if r <= 34:
        return gallowGlyphs[0]
    elif r <= 49:
        return gallowGlyphs[1]
    elif r <= 89:
        return gallowGlyphs[2] if firstLine else gallowGlyphs[0]
    elif r <= 99:
        return gallowGlyphs[3] if firstLine else gallowGlyphs[1]
    return gallowGlyphs[0]


# ---------------------------------------------------------------- GlyphGroup

INITIAL, ADD, DELETE, REPLACE, COMBINE, SPLIT, SHORTEN = (
    "INITIAL", "ADD", "DELETE", "REPLACE", "COMBINE", "SPLIT", "SHORTEN")

_parse_cache = {}


def _parse(s):
    r = _parse_cache.get(s)
    if r is None:
        toks = []
        pos = 0
        n = len(s)
        temp = s
        while pos < n:
            lig = determineStartLigature(temp)
            if lig is not None:
                toks.append(lig)
                pos += len(lig)
            else:
                toks.append(temp[0:1])
                pos += 1
            temp = s[pos:]
        r = tuple(toks)
        _parse_cache[s] = r
    return r


class GlyphGroup:
    """GlyphGroup. Constructed from a str or from a token list.

    Java's GlyphGroup(List<String>) stores the caller's list object and then re-parses
    into it (tokens.clear(); tokens.add(...)), i.e. it mutates the caller's list.
    That aliasing is reproduced here because the Java code relies on it in places.
    """

    __slots__ = ("glyphGroup", "tokens", "generateType", "_h")

    def __init__(self, src, generateType):
        self.generateType = generateType
        if isinstance(src, str):
            self.glyphGroup = src
            self.tokens = list(_parse(src))
        else:
            self.glyphGroup = "".join(src)
            src[:] = _parse(self.glyphGroup)
            self.tokens = src
        self._h = None

    def getTokenCount(self):
        return len(self.tokens)

    def length(self):
        return len(self.glyphGroup)

    def getToken(self, pos):
        return self.tokens[pos]

    def copyTokens(self):
        return list(self.tokens)

    def startsWithGallow(self):
        return startsWithGallow(self.glyphGroup)

    def startsWithLineInitialGlyph(self):
        return startsWithLineInitialGlyph(self.glyphGroup)

    def hasPrefix(self, prefix):
        return self.tokens[0] == prefix

    def containsCombinableLigature(self):
        for lig in COMBINABLE_LIGATURE_ORDER:
            if lig in self.tokens:
                return True
        return False

    def getFirstCombinableLigature(self):
        for lig in COMBINABLE_LIGATURE_ORDER:
            for t in self.tokens:
                if t == lig:
                    return t
        return None

    def contains(self, search):
        return search in self.tokens

    def containsGallow(self):
        return containsGallow(self.glyphGroup)

    def isTypeI(self):
        return "i" in self.glyphGroup

    def isTypeOl(self):
        for s in olGlyphList:
            if s in self.tokens:
                return True
        return False

    def isTypeDy(self):
        if dyGlyph in self.tokens:
            return True
        last = self.glyphGroup[-1:]
        return last == yGlyph or last == dGlyph

    def endsWithDyToken(self):
        return self.tokens[-1] == dyGlyph

    def java_hash(self):
        h = self._h
        if h is None:
            h = self._h = string_hash(self.glyphGroup)
        return h

    def __hash__(self):
        return hash(self.glyphGroup)

    def __eq__(self, other):
        return isinstance(other, GlyphGroup) and self.glyphGroup == other.glyphGroup

    def equals(self, other):
        return isinstance(other, GlyphGroup) and self.glyphGroup == other.glyphGroup

    def __repr__(self):
        return f"GG({self.glyphGroup!r},{self.generateType})"

    def __str__(self):
        return self.glyphGroup

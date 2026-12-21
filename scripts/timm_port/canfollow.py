"""Port of the canfollow package: CurveLineCanFollow, DummyCanFollow, StatisticCanFollow,
VoynichCanFollow, and vms/FollowMatrix + VoynichGroups (tables read from vms_groups.tsv)."""
from pathlib import Path

from . import glyph as G
from .glyph import GlyphGroup, INITIAL
from .jcompat import JHashSet, f32

# ---------------------------------------------------------------- VMS tables

_TSV = Path(__file__).with_name("vms_groups.tsv")
_rows = None


def vms_rows():
    global _rows
    if _rows is None:
        _rows = []
        for line in _TSV.read_text().splitlines():
            if line:
                src, word, cnt = line.split("\t")
                _rows.append((word, cnt))
    return _rows


_voynich_dict = None


def getVoynichDictionary():
    global _voynich_dict
    if _voynich_dict is None:
        s = JHashSet(8500)
        for word, _ in vms_rows():
            s.add(GlyphGroup(word, INITIAL))
        _voynich_dict = s
    return _voynich_dict


_percent_matrix = None


def getPercentMatrix():
    """FollowMatrix.getPercentMatrix(): only map lookups are used, so plain dicts suffice."""
    global _percent_matrix
    if _percent_matrix is None:
        count = {}
        for word, cnt in vms_rows():
            c = int(cnt)
            gg = GlyphGroup(word, INITIAL)
            n = gg.getTokenCount()
            for i in range(-1, n):
                cur = "." if i == -1 else gg.getToken(i)
                nxt = "." if i + 1 >= n else gg.getToken(i + 1)
                m = count.setdefault(cur, {})
                m[nxt] = m.get(nxt, 0) + c
        pm = {}
        for cur, m in count.items():
            overall = sum(m.values())
            for nxt, c in m.items():
                percent = f32(f32(f32(100.0) * f32(float(c))) / f32(float(overall)))
                pm.setdefault(cur, {})[nxt] = int(percent)  # Float.longValue() truncates
        _percent_matrix = pm
    return _percent_matrix


# ---------------------------------------------------------------- CurveLine

GALLOW, CURVE_TYPE, LINE_TYPE, EMPTY, NONE, FINAL_TYPE = range(6)

startGlyphList = ["qo", "a", "o", "y", "c", "s", "d", "k", "t", "p", "f", "x"]
finalGlyphList = ["y", "n", "l", "r", "s", "d", "m", "g", "x"]
ccTokenList = ["e", "h", "d", "s", "y", "o", "ch", "sh", "ckh", "cth", "cph", "cfh", "al", "ol", "x", "l"]
cFinalTokenList = ["d", "g", "o", "y", "dy", "s", "om", "am", "og", "ag", "al", "ar", "ol", "or", "x"]
clTokenList = ["a"]
lcTokenList = ["ikh", "ith", "iph", "ifh"]
llTokenList = ["i"]
lFinalTokenList = ["n", "in", "iin", "iiin", "r", "ir", "iir", "iiir", "m", "im", "iiil", "iil", "il", "iis", "is"]
gallowTokenList = ["k", "t", "p", "f"]
afterGallowTokenList = ["a", "e", "o", "y", "h", "ch", "sh"]
beforeGallowTokenList = ["", "a", "e", "o", "l", "y", "h"]
aoyTokenList = ["a", "o", "y"]
rmngTokenList = ["r", "m", "n", "g"]

_lFinalSet = set(lFinalTokenList)
_cFinalSet = set(cFinalTokenList)
_startSet = set(startGlyphList)


def _sw(s, lst):
    for x in lst:
        if s.startswith(x):
            return True
    return False


def _ew(s, lst):
    for x in lst:
        if s.endswith(x):
            return True
    return False


class CurveLineCanFollow:
    def __init__(self, config):
        self.config = config  # needs config.useWordFinalSubstitutions

    @staticmethod
    def isCombinableLigature(token):
        return token in G.allCombinableLigature

    @staticmethod
    def determineEndTokenType(token):
        if token == "":
            return EMPTY
        if _ew(token, clTokenList):
            return LINE_TYPE
        if _ew(token, llTokenList):
            return LINE_TYPE
        if _ew(token, ccTokenList):
            return CURVE_TYPE
        if _ew(token, lcTokenList):
            return CURVE_TYPE
        if _ew(token, finalGlyphList):
            return FINAL_TYPE
        if _ew(token, gallowTokenList):
            return GALLOW
        return NONE

    @staticmethod
    def determineStartTokenType(token):
        if token == "":
            return EMPTY
        if _sw(token, llTokenList):
            return LINE_TYPE
        if _sw(token, lcTokenList):
            return LINE_TYPE
        if _sw(token, lFinalTokenList):
            return LINE_TYPE
        if _sw(token, ccTokenList):
            return CURVE_TYPE
        if _sw(token, clTokenList):
            return CURVE_TYPE
        if _sw(token, cFinalTokenList):
            return CURVE_TYPE
        if _sw(token, gallowTokenList):
            return GALLOW
        return NONE

    def canFollowEachOtherBefore(self, glyphToAdd, group2, resulting):
        if self.isCombinableLigature(glyphToAdd):
            if _sw(group2, aoyTokenList):
                return True
        if _sw(group2, G.ALL_COMBINABLE_LIGATURE_ORDER):
            if _ew(glyphToAdd, rmngTokenList):
                return True
        if glyphToAdd != "" and group2.startswith(glyphToAdd):
            return False
        group2Type = self.determineEndTokenType(group2)
        if self.config.useWordFinalSubstitutions and group2Type == EMPTY:
            return glyphToAdd in _lFinalSet or glyphToAdd in _cFinalSet
        t = self.determineEndTokenType(glyphToAdd)
        if t == EMPTY:
            return _sw(group2, startGlyphList)
        if t == LINE_TYPE:
            return _sw(group2, lcTokenList) or _sw(group2, lFinalTokenList) or _sw(group2, llTokenList)
        if t == CURVE_TYPE:
            return (_sw(group2, ccTokenList) or _sw(group2, clTokenList)
                    or _sw(group2, cFinalTokenList) or _sw(group2, gallowTokenList))
        if t == GALLOW:
            return _sw(group2, afterGallowTokenList)
        if t == FINAL_TYPE:
            return group2 == ""
        return False

    def canFollowEachOtherAfter(self, group1, glyphToAdd, resulting):
        if self.isCombinableLigature(glyphToAdd):
            if _ew(group1, rmngTokenList):
                return True
        if _ew(group1, G.ALL_COMBINABLE_LIGATURE_ORDER):
            if _sw(glyphToAdd, aoyTokenList):
                return True
        if glyphToAdd != "" and group1.endswith(glyphToAdd):
            return False
        group1Type = self.determineEndTokenType(group1)
        if self.config.useWordFinalSubstitutions and group1Type == EMPTY:
            return glyphToAdd in _startSet
        t = self.determineStartTokenType(glyphToAdd)
        if t == EMPTY:
            return _ew(group1, finalGlyphList)
        if t == LINE_TYPE:
            return _ew(group1, llTokenList) or _ew(group1, clTokenList)
        if t == CURVE_TYPE:
            return _ew(group1, ccTokenList) or _ew(group1, lcTokenList) or _ew(group1, gallowTokenList)
        if t == GALLOW:
            for s in beforeGallowTokenList:
                if (s == "" and group1 == s) or (s != "" and group1.endswith(s)):
                    return True
            return False
        return False

    def canFollowToInitalGlyph(self, glyphToAdd, group2, resulting):
        return self.canFollowEachOtherBefore(glyphToAdd, group2, resulting)

    def isValid(self, gg):
        return _isValid(gg, self)

    def hasValidStartGlyph(self, gg):
        if gg.generateType == INITIAL:
            return True
        return gg.getTokenCount() > 0 and self.canFollowEachOtherBefore("", gg.glyphGroup, gg)


def _isValid(gg, cf):
    if not cf.hasValidStartGlyph(gg):
        return False
    for i in range(1, gg.getTokenCount()):
        prev = gg.getToken(i - 1)
        nxt = gg.getToken(i)
        lastOk = cf.canFollowEachOtherAfter(prev, nxt, gg)
        nextOk = cf.canFollowEachOtherBefore(prev, nxt, gg)
        if not lastOk or not nextOk:
            return False
    return True


# ---------------------------------------------------------------- Dummy

class DummyCanFollow:
    def __init__(self, config=None):
        pass

    def canFollowEachOtherBefore(self, glyphToAdd, group2, resulting):
        return group2 != "" and glyphToAdd != group2

    def canFollowEachOtherAfter(self, group1, glyphToAdd, resulting):
        return group1 != "" and glyphToAdd != group1

    def canFollowToInitalGlyph(self, glyphToAdd, group2, resulting):
        return group2 != "" and glyphToAdd != group2

    def isValid(self, gg):
        return gg.getTokenCount() > 0

    def hasValidStartGlyph(self, gg):
        return gg.getTokenCount() > 0


# ---------------------------------------------------------------- Statistic

class StatisticCanFollow:
    def __init__(self, config=None):
        self.percentMatrix = getPercentMatrix()
        self.rng = None

    def setRandomNumberGenerator(self, rng):
        self.rng = rng

    def canFollowEachOtherBefore(self, glyphToAdd, group2, resulting):
        pm = self.percentMatrix.get("." if glyphToAdd == "" else glyphToAdd)
        if pm is None:
            return False
        percent = pm.get("." if group2 == "" else group2)
        if percent is None:
            return False
        if percent >= 50:
            return True
        r = self.rng.rand(100)
        if percent >= 40:
            return r <= 50
        if percent >= 30:
            return r <= 40
        if percent >= 20:
            return r <= 30
        if percent >= 10:
            return r <= 20
        if percent >= 1:
            return r <= 10
        return False

    def canFollowEachOtherAfter(self, group1, glyphToAdd, resulting):
        pm = self.percentMatrix.get("." if group1 == "" else group1)
        if pm is None:
            return False
        return pm.get("." if glyphToAdd == "" else glyphToAdd) is not None

    def canFollowToInitalGlyph(self, glyphToAdd, group2, resulting):
        return self.canFollowEachOtherBefore(glyphToAdd, group2, resulting)

    def isValid(self, gg):
        n = gg.getTokenCount()
        for i in range(-1, n):
            cur = "." if i == -1 else gg.getToken(i)
            nxt = "." if i + 1 >= n else gg.getToken(i + 1)
            pm = self.percentMatrix.get(cur)
            if pm is None:
                return False
            p = pm.get(nxt)
            if p is None or p < 1:
                return False
        return True

    def hasValidStartGlyph(self, gg):
        return self.canFollowEachOtherBefore("", gg.getToken(0), gg)


# ---------------------------------------------------------------- Voynich

_gallow_set = None


class VoynichCanFollow:
    def __init__(self, config=None):
        global _gallow_set
        self.voynichGroups = getVoynichDictionary()
        if _gallow_set is None:
            hs = JHashSet()
            for gg in self.voynichGroups:
                if gg.startsWithGallow():
                    hs.add(gg)
            _gallow_set = hs
        self.voynichGroupsStartingWithGallows = _gallow_set

    def canFollowEachOtherBefore(self, glyphToAdd, group2, resulting):
        return self.isValid(resulting)

    def canFollowEachOtherAfter(self, group1, glyphToAdd, resulting):
        return self.isValid(resulting)

    def canFollowToInitalGlyph(self, glyphToAdd, group2, resulting):
        return self.isValid(resulting)

    def isValid(self, gg):
        return gg in self.voynichGroups

    def hasValidStartGlyph(self, gg):
        return self.isValid(gg)

    def getGallowVariant(self, gg, rng):
        items = list(self.voynichGroupsStartingWithGallows)
        for g in items:
            if gg.glyphGroup in g.glyphGroup:
                return g
        pos = rng.rand(len(items) - 1)
        return items[pos]

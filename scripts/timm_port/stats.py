"""Port of StatisticHelper.java."""
from . import glyph as G
from .canfollow import VoynichCanFollow
from .glyph import GlyphGroup, INITIAL, COMBINE
from .jcompat import JHashMap, JHashSet, f32_div, f32, java_number_format

TOP_TOKEN, DAIIN_OL_CHEDY, RANDOM, NONE = "TOP_TOKEN", "DAIIN_OL_CHEDY", "RANDOM", "NONE"

DAIIN_GLYPH_GROUP = GlyphGroup("daiin", INITIAL)
CHOL_GLYPH_GROUP = GlyphGroup("chol", INITIAL)
OL_GLYPH_GROUP = GlyphGroup("ol", INITIAL)
CHEDY_GLYPH_GROUP = GlyphGroup("chedy", INITIAL)
CHEODY_GLYPH_GROUP = GlyphGroup("cheody", INITIAL)


class StatisticHelper:
    def __init__(self, config, currierType, rng, canFollow, suggestMethod, suggestionsProbability):
        self.config = config
        self.vmsCanFollow = VoynichCanFollow()
        self.currierType = currierType
        self.rng = rng
        self.canFollow = canFollow
        self.suggestMethod = suggestMethod
        self.suggestionsProbability = suggestionsProbability

        self.validGroupDictionary = JHashMap()
        self.allGroupMap = JHashMap()

        self.linesInPage = 0
        self.linesInParagraph = 0
        self.statTokens = 0
        self.statTokensI = 0
        self.statTokensDy = 0
        self.statTokensOl = 0
        self.repeatedTokensI = 0
        self.repeatedTokensDy = 0
        self.repeatedTokensOl = 0
        self.repeatedTokensUnknown = 0
        self.existsNotInVmsCount = 0
        self.existsInVmsCount = 0

        self.groupIListForDoc = JHashSet()
        self.groupDyListForDoc = JHashSet()
        self.groupOlListForDoc = JHashSet()
        self.usageOlMapForDoc = JHashMap()
        self.usageDyMapForDoc = JHashMap()
        self.usageIMapForDoc = JHashMap()
        self.groupOlListForPage = JHashSet()
        self.groupDyListForPage = JHashSet()
        self.groupIListForPage = JHashSet()
        self.usageOlMapForPage = JHashMap()
        self.usageDyMapForPage = JHashMap()
        self.usageIMapForPage = JHashMap()

    def getPercentageDy(self):
        return f32_div(self.statTokensDy, self.statTokens)

    def getPercentageI(self):
        return f32_div(self.statTokensI, self.statTokens)

    def getPercentageOl(self):
        return f32_div(self.statTokensOl, self.statTokens)

    def newLine(self):
        self.linesInPage += 1
        self.linesInParagraph += 1

    def newPage(self):
        self.linesInPage = 0
        self.linesInParagraph = 0
        self.groupIListForPage.clear()
        self.groupDyListForPage.clear()
        self.groupOlListForPage.clear()
        self.usageIMapForPage.clear()
        self.usageDyMapForPage.clear()
        self.usageOlMapForPage.clear()

    def newParagraph(self):
        self.linesInParagraph = 0

    def countGlyphGroup(self, gg):
        if not self.vmsCanFollow.isValid(gg):
            self.existsNotInVmsCount += 1
        else:
            self.existsInVmsCount += 1

    def remember(self, gg):
        if gg.generateType == INITIAL or (self.canFollow.isValid(gg) and gg.getTokenCount() < 8
                                          and gg.generateType != COMBINE):
            self._addToDictionary(gg, self.validGroupDictionary)
        self._addToDictionary(gg, self.allGroupMap)
        self.countGlyphGroup(gg)

        self.statTokens += 1
        if gg.isTypeI():
            self._addToUsageMap(gg, self.usageIMapForDoc)
            self._addToUsageMap(gg, self.usageIMapForPage)
            self.groupIListForDoc.add(gg)
            self.groupIListForPage.add(gg)
            self.repeatedTokensDy = 0
            self.repeatedTokensOl = 0
            self.repeatedTokensUnknown = 0
            self.statTokensI += 1
            self.repeatedTokensI += 1
        elif gg.isTypeDy():
            self._addToUsageMap(gg, self.usageDyMapForDoc)
            self._addToUsageMap(gg, self.usageDyMapForPage)
            self.groupDyListForDoc.add(gg)
            self.groupDyListForPage.add(gg)
            self.repeatedTokensUnknown = 0
            self.repeatedTokensI = 0
            self.repeatedTokensOl = 0
            self.statTokensDy += 1
            self.repeatedTokensDy += 1
        elif gg.isTypeOl():
            self._addToUsageMap(gg, self.usageOlMapForDoc)
            self._addToUsageMap(gg, self.usageOlMapForPage)
            self.groupOlListForDoc.add(gg)
            self.groupOlListForPage.add(gg)
            self.repeatedTokensUnknown = 0
            self.repeatedTokensI = 0
            self.repeatedTokensDy = 0
            self.statTokensOl += 1
            self.repeatedTokensOl += 1
        else:
            self.repeatedTokensI = 0
            self.repeatedTokensDy = 0
            self.repeatedTokensOl = 0
            self.repeatedTokensUnknown += 1

    @staticmethod
    def _addToDictionary(gg, d):
        d.put(gg, d.get(gg, 0) + 1)

    @staticmethod
    def _addToUsageMap(gg, d):
        d.put(gg, d.get(gg, 0) + 1)

    def _below(self, which):
        c = self.config
        if which == "I":
            return self.getPercentageI() < c.I_MIN_PERCENTAGE
        if which == "Dy":
            return self.getPercentageDy() < c.DY_MIN_PERCENTAGE
        return self.getPercentageOl() < c.OL_MIN_PERCENTAGE

    def hasSuggestedGroups(self):
        if self.suggestMethod == NONE:
            return False
        if self.currierType == "B":
            if self._below("I"):
                return True
            elif self._below("Dy"):
                return True
        else:  # A
            if self._below("I"):
                return True
            elif self._below("Ol"):
                return True
        return False

    def suggestGroups(self):
        ret = []
        if self.currierType == "B":
            if self._below("I"):
                ret.append(self.chooseIGroup())
            elif self._below("Dy"):
                ret.append(self.chooseDyGroup())
        else:
            if self._below("I"):
                ret.append(self.chooseIGroup())
            elif self._below("Ol"):
                ret.append(self.chooseOlGroup())
        return ret

    def suggestGroupsForce(self, tryCount):
        if tryCount < 12:
            ret = self.suggestGroups()
            if len(ret) > 0:
                return ret
        else:
            ret = []
        m = tryCount % 3
        if self.currierType == "B":
            if m == 0:
                ret.append(self.chooseIGroup()); ret.append(self.chooseDyGroup())
            elif m == 1:
                ret.append(self.chooseDyGroup()); ret.append(self.chooseIGroup())
            else:
                ret.append(self.chooseOlGroup()); ret.append(self.chooseIGroup())
        else:
            if m == 0:
                ret.append(self.chooseIGroup()); ret.append(self.chooseOlGroup())
            elif m == 1:
                ret.append(self.chooseOlGroup()); ret.append(self.chooseIGroup())
            else:
                ret.append(self.chooseDyGroup()); ret.append(self.chooseIGroup())
        return ret

    def _choose(self, default, setPage, setDoc, mapPage, mapDoc):
        if self.suggestMethod == RANDOM:
            if len(setPage) > 0:
                return self.chooseOneElementRandomly(setPage)
            return self.chooseOneElementRandomly(setDoc)
        if self.suggestMethod == TOP_TOKEN:
            # Java: `if (usageMap.size() >= 0)` is always true -> page map only
            return self.chooseTopGroup(default, mapPage)
        return default

    def chooseOlGroup(self):
        return self._choose(CHOL_GLYPH_GROUP, self.groupOlListForPage, self.groupOlListForDoc,
                            self.usageOlMapForPage, self.usageOlMapForDoc)

    def chooseDyGroup(self):
        default = CHEODY_GLYPH_GROUP if self.currierType == "A" else CHEDY_GLYPH_GROUP
        return self._choose(default, self.groupDyListForPage, self.groupDyListForDoc,
                            self.usageDyMapForPage, self.usageDyMapForDoc)

    def chooseIGroup(self):
        return self._choose(DAIIN_GLYPH_GROUP, self.groupIListForPage, self.groupIListForDoc,
                            self.usageIMapForPage, self.usageIMapForDoc)

    @staticmethod
    def chooseTopGroup(default, usageMap):
        best = default
        maxCount = 0
        for k, v in usageMap.entries():
            if v > maxCount:
                maxCount = v
                best = k
        return best

    def chooseOneElementRandomly(self, s):
        lst = list(s)
        r = self.rng.rand(len(s))
        return lst[r]

    def getSuggestionsProbability(self):
        return self.suggestionsProbability

    def getVmsGroupPercent(self):
        a = self.existsInVmsCount
        tot = self.existsNotInVmsCount + self.existsInVmsCount
        v = f32(f32(100.0) * f32(float(a)))
        v = f32_div_f(v, f32(float(tot)))
        return int(v)

    def vmsCountAsString(self, upper=True):
        ratio = self.getVmsGroupPercent()
        label = "None VMS token count: " if upper else "None vms token count: "
        return (f"{label}{self.existsNotInVmsCount} ({100 - ratio} %)\n"
                f"VMS tokens count: {self.existsInVmsCount} ({ratio} %)\n")

    def toString(self):
        pI = self.getPercentageI()
        pDy = self.getPercentageDy()
        pOl = self.getPercentageOl()
        return (f"Proportion of i-Types: {java_number_format(pI)} %\n"
                f"Proportion of ol-Types: {java_number_format(pOl)} %\n"
                f"Proportion of dy-Types: {java_number_format(pDy)} %\n")


def f32_div_f(a, b):
    if b == 0.0:
        return float("nan") if a == 0.0 else float("inf")
    return f32(a / b)

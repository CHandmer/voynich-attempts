"""Port of morph/AbstractBaseGroupMorpher.java + morph/SlimGroupMorpher.java."""
from . import glyph as G
from .canfollow import VoynichCanFollow
from .glyph import GlyphGroup, COMBINE, ADD, DELETE, REPLACE, SPLIT

PARAGRAPH_STARTS_WITH_GALLOW_PROPABILITY = 94

ADD_REMOVE, COMBINE_SPLIT, REPLACE_M = "add_remove", "combine_split", "replace"


def _jget(lst, i):
    if i < 0:
        raise IndexError(f"Index {i} out of bounds")
    return lst[i]


class SlimGroupMorpher:
    def __init__(self, config, currierType, canFollow, methodCanFollowErrorRate):
        self.config = config
        self.currierType = currierType
        self.canFollow = canFollow
        self.methodCanFollowErrorRate = methodCanFollowErrorRate
        self.combineSplitProbability = 10
        self.addRemoveProbability = 30
        self.replaceProbability = 60
        self.morphReusedProbability = 50
        self.minReplaceProbbility = 20
        self.rng = None

    # ------------------------------------------------------------ base class

    def setRandomNumberGenerator(self, rng):
        self.rng = rng

    def setProbabilities(self, addRemoveProbability, combineSplitProbability):
        maxAR = 100 - self.minReplaceProbbility
        self.addRemoveProbability = min(addRemoveProbability, maxAR)
        if (self.addRemoveProbability + combineSplitProbability) > maxAR:
            self.combineSplitProbability = min(combineSplitProbability, maxAR - self.addRemoveProbability)
        else:
            self.combineSplitProbability = combineSplitProbability
        self.replaceProbability = 100 - self.addRemoveProbability - self.combineSplitProbability

    def getReplacePropability(self):
        return str(self.replaceProbability)

    def getAddRemovePropability(self):
        return str(self.addRemoveProbability)

    def getCombineSplitPropability(self):
        return str(self.combineSplitProbability)

    def canFollowEachOtherBefore(self, glyphToAdd, group2, resulting):
        cf = self.canFollow.canFollowEachOtherBefore(
            glyphToAdd, group2, resulting if resulting is not None else GlyphGroup(glyphToAdd + group2, COMBINE))
        if not cf and self.methodCanFollowErrorRate > 0:
            if self.rng.rand(100) <= self.methodCanFollowErrorRate:
                return True
        return cf

    def canFollowEachOtherAfter(self, group1, glyphToAdd, resulting):
        cf = self.canFollow.canFollowEachOtherAfter(
            group1, glyphToAdd, resulting if resulting is not None else GlyphGroup(group1 + glyphToAdd, COMBINE))
        if not cf and self.methodCanFollowErrorRate > 0:
            if self.rng.rand(100) <= self.methodCanFollowErrorRate:
                return True
        return cf

    def canFollowToInitalGlyph(self, glyphToAdd, group2, resulting):
        return self.canFollow.canFollowToInitalGlyph(
            glyphToAdd, group2, resulting if resulting is not None else GlyphGroup(glyphToAdd + group2, COMBINE))

    def isReplacable(self, substitution, gg, pos, removeNext):
        last = "" if pos == 0 else gg.getToken(pos - 1)
        nextPos = pos + 2 if removeNext else pos + 1
        nxt = "" if nextPos >= gg.getTokenCount() else gg.getToken(nextPos)
        lastOk = self.canFollowEachOtherAfter(last, substitution.first(),
                                              GlyphGroup(last + substitution.first(), COMBINE))
        nextOk = self.canFollowEachOtherBefore(substitution.last(), nxt,
                                               GlyphGroup(substitution.last() + nxt, COMBINE))
        if lastOk and nextOk and gg.contains(substitution.first()) and not G.isCombinableLigature(substitution.first()):
            compareValue = 80
            if substitution.first() == last or substitution.last() == nxt:
                compareValue = 100 - self.methodCanFollowErrorRate
            if self.rng.rand(100) < compareValue:
                return False
        return lastOk and nextOk

    def handleGallows(self, isParagraphInitial, isLineInitial, ret):
        rng = self.rng
        if isinstance(self.canFollow, VoynichCanFollow):
            if isLineInitial and isParagraphInitial:
                ret[0] = self.canFollow.getGallowVariant(ret[0], rng)
        else:
            if isLineInitial:
                r = rng.rand(100)
                if isParagraphInitial and r < PARAGRAPH_STARTS_WITH_GALLOW_PROPABILITY:
                    ret[0] = self.addGallow(ret[0], True, True)
                else:
                    ret[0] = self.addLineInitalGlyph(ret[0])
            else:
                if ret[0].startsWithLineInitialGlyph():
                    r = rng.rand(len(G.prefixGlyphs))
                    if r < 3 and ret[0].getTokenCount() > 3:
                        ret[0] = self.removeLineInitalGlyph(ret[0])
            if ret[0].containsGallow():
                if not isParagraphInitial:
                    if rng.rand(100) < PARAGRAPH_STARTS_WITH_GALLOW_PROPABILITY:
                        ret[0] = self.replaceFirstLineGallows(ret[0])
                else:
                    ret[0] = self.replaceWithFirstLineGallows(ret[0])

    def addLineInitalGlyph(self, gg):
        rng = self.rng
        if not gg.startsWithLineInitialGlyph():
            if rng.rand(100) < 30:
                length = gg.getTokenCount()
                glyph = G.randomLineInitalGlyph(rng)
                newTokens = gg.copyTokens()
                if length > 2 and (glyph == "o" or glyph == "y") and (gg.getToken(0) == "d" or gg.getToken(0) == "ch"):
                    if rng.rand(100) < 90:
                        gallow = G.randomGallow(False, rng)
                        if self.canFollowEachOtherBefore(gallow, newTokens[1], None):
                            newTokens[0] = gallow
                newTokens.insert(0, glyph)
                g = GlyphGroup(newTokens, gg.generateType)  # re-parses newTokens in place
                if self.canFollowToInitalGlyph(glyph, newTokens[0], g):
                    return g
        return gg

    def combineGlyphgroups_base(self, sourceGroups):
        rng = self.rng
        g1 = sourceGroups[0]
        g2 = sourceGroups[1]
        if g1.getTokenCount() == 2 or (g1.getTokenCount() == 1 and G.isCombinableLigature(g1.glyphGroup)):
            if rng.rand(100) < 60:
                ng = self.selfCombine(g1)
                if not ng.equals(g1):
                    return ng
        newTokens2 = self.chooseSubgroups(g2)
        if len(newTokens2) > 0:
            newTokens1 = g1.copyTokens()
            lastToken1 = newTokens1[-1]
            if G.isCombinableLigature(lastToken1):
                tokensToRemove = G.allCombinableLigature.get(lastToken1)
                if tokensToRemove is not None:
                    for token in tokensToRemove:
                        if len(newTokens2) > 0 and token == newTokens2[0]:
                            del newTokens2[0]
            newLength = len(newTokens1) + len(newTokens2)
            if len(newTokens2) > 0 and newLength < 9:
                for t in newTokens2:
                    newTokens1.append(t)
                gg = GlyphGroup(newTokens1, COMBINE)
                if (self.canFollowEachOtherBefore(lastToken1, newTokens2[0], gg)
                        and self.canFollowEachOtherAfter(newTokens2[-1], "", gg)):
                    return gg
        if g1.getTokenCount() <= 2:
            return self.selfCombine(g1)
        return g1

    def chooseSubgroups(self, gg):
        rng = self.rng
        r = rng.rand(100)
        if r <= 39:
            ret = []
            if gg.getTokenCount() > 1:
                r = rng.rand(gg.getTokenCount() - 1) + 1
                for i in range(r):
                    ret.append(gg.getToken(i))
            return ret
        elif r <= 59:
            nt = gg.copyTokens()
            del nt[gg.getTokenCount() - 1]
            return nt
        else:
            sub = gg.getFirstCombinableLigature()
            if sub is not None:
                return [sub]
            nt = gg.copyTokens()
            del nt[gg.getTokenCount() - 1]
            return nt

    def selfCombine(self, gg):
        rng = self.rng
        if gg.getTokenCount() > 0:
            firstToken = gg.getToken(0)
            lastToken = gg.getToken(gg.getTokenCount() - 1)
            if self.canFollowEachOtherBefore(lastToken, firstToken, None):
                newTokens = gg.copyTokens()
                newTokens1 = gg.copyTokens()
                lastTokenNew = newTokens[-1]
                inGroupReplacement = G.replaceIngroupGlyph(lastTokenNew)
                finalReplacement = G.replaceGroupFinalGlyph(lastTokenNew)
                if lastTokenNew != finalReplacement:
                    if rng.rand(100) < 80:
                        newTokens[-1] = finalReplacement
                if lastTokenNew != inGroupReplacement:
                    newTokens1[len(newTokens) - 1] = inGroupReplacement
                if (self.canFollowEachOtherBefore(G.gallowGlyphs[0], firstToken, None)
                        and self.canFollowEachOtherBefore(lastTokenNew, G.gallowGlyphs[0], None)):
                    if rng.rand(100) < 30:
                        gallow = G.randomGallow(False, rng)
                        _jinsert(newTokens, 1, gallow)
                for i in range(len(newTokens1)):
                    _jinsert(newTokens, i, newTokens1[i])
                return GlyphGroup(newTokens, COMBINE)
        return gg

    def splitGlyphgroup(self, gg):
        ret = []
        pos = self.calcSplitPosition(gg)
        if pos >= 0:
            ret = self.splitAtPosition(gg, pos)
        if len(ret) == 0:
            ret.append(gg)
        return ret

    def calcSplitPosition(self, gg):
        for i in range(1, gg.getTokenCount()):
            last = gg.getToken(i - 1)
            nxt = gg.getToken(i)
            if (not self.canFollowEachOtherBefore(last, nxt, None)) or G.isCombinableLigature(last) or G.isGallow(nxt):
                if i > 1 or len(last) > 1:
                    return i
        return -1

    def tryToDeletePrefix(self, gg):
        rng = self.rng
        groupLength = gg.getTokenCount()
        startToken = gg.getToken(0)
        newTokens = gg.copyTokens()
        del newTokens[0]
        if groupLength > 2 and self.canFollowEachOtherBefore("", startToken, GlyphGroup(newTokens, gg.generateType)):
            firstToken = newTokens[0]
            secondToken = newTokens[1]
            if G.isGallow(firstToken):
                r = rng.rand(100)
                if secondToken.startswith(G.aGlyph) and r < 50:
                    newTokens[0] = G.dGlyph
                if (secondToken.startswith(G.eGlyph) or secondToken.startswith(G.oGlyph)) and r < 50:
                    newTokens[0] = "ch"
            return GlyphGroup(newTokens, DELETE)
        return gg

    def splitAtPosition(self, gg, pos):
        newTokens = gg.copyTokens()
        nt1, nt2 = [], []
        for i, t in enumerate(newTokens):
            (nt1 if i < pos else nt2).append(t)
        ret = []
        group1 = GlyphGroup(nt1, SPLIT)
        if ((group1.getTokenCount() > 1 or G.isCombinableLigature(group1.glyphGroup))
                and self.canFollowEachOtherAfter(group1.getToken(group1.getTokenCount() - 1), "", group1)):
            ret.append(group1)
        group2 = GlyphGroup(nt2, SPLIT)
        if group2.getTokenCount() > 1:
            ret.append(group2)
        return ret

    def replaceFirstLineGallows(self, gg):
        nt = gg.copyTokens()
        for i in range(len(nt)):
            token = nt[i]
            if G.containsFirstLineGallow(token):
                newGallow = G.randomGallow(False, self.rng)
                nt[i] = G.replaceFirstLineGallow(token, newGallow)
        return GlyphGroup(nt, gg.generateType)

    def replaceWithFirstLineGallows(self, gg):
        nt = gg.copyTokens()
        for i in range(len(nt)):
            token = nt[i]
            if G.containsGallow(token):
                newGallow = G.randomGallow(True, self.rng)
                nt[i] = G.replaceGallows(token, newGallow)
        return GlyphGroup(nt, gg.generateType)

    def reuseLastMorphedGroup(self, isParagraphInitial, ret):
        rng = self.rng
        if len(ret) > 1:
            return
        if rng.rand(100) < self.config.methodReuseLastProbability:
            lastGroup = ret[0]
            if lastGroup.containsCombinableLigature():
                lig = lastGroup.getFirstCombinableLigature()
                groupToAdd = GlyphGroup(lig, SPLIT)
                if rng.rand(100) < self.morphReusedProbability:
                    groupToAdd = self.replaceRandomToken(groupToAdd, isParagraphInitial)
                ret.append(groupToAdd)
            else:
                morphed = self.tryToDeletePrefix(lastGroup)
                if not lastGroup.equals(morphed):
                    if rng.rand(100) < self.morphReusedProbability:
                        morphed = self.replaceRandomToken(morphed, isParagraphInitial)
                    ret.append(morphed)

    # ------------------------------------------------------------ SlimGroupMorpher

    def morphGroup(self, sourceGlyphGroups, previousGroup, isParagraphInitial, isLineInitial):
        rng = self.rng
        src = sourceGlyphGroups[0]
        length = src.length()
        ret = []
        r = 0 if (isParagraphInitial and isLineInitial) else rng.rand(100)
        if r <= self.addRemoveProbability and src.generateType != COMBINE:
            method = ADD_REMOVE
        elif r <= (self.combineSplitProbability + self.addRemoveProbability):
            method = COMBINE_SPLIT
        else:
            method = REPLACE_M

        if method == ADD_REMOVE:
            morphed = self.addRandomGlyph(src, previousGroup, isParagraphInitial, isLineInitial) if length < 6 else src
            if not morphed.equals(src):
                ret.append(morphed)
            else:
                morphed = self.tryToDeletePrefix(src)
                if not morphed.equals(src):
                    ret.append(morphed)
        elif method == COMBINE_SPLIT:
            r = rng.rand(100)
            if src.generateType != COMBINE:
                if length < 6:
                    combineGroups = length <= 2 or r < 96
                else:
                    combineGroups = r < 4 and length <= 8
            else:
                combineGroups = False
            if combineGroups and len(sourceGlyphGroups) > 1:
                morphed = self.combineGlyphgroups(sourceGlyphGroups)
                if not morphed.equals(src):
                    ret.append(morphed)
            else:
                ret.extend(self.splitGlyphgroup(src))
        else:
            r = rng.rand(100)
            if r <= 30:
                temp = self.replaceRandomToken(src, isParagraphInitial)
                if src.equals(temp):
                    temp = self.replaceRandomToken(src, isParagraphInitial)
                if not src.equals(temp):
                    ret.append(temp)
            elif r <= 40:
                temp = self.replaceRandomToken(src, isParagraphInitial)
                temp2 = self.replaceRandomToken(temp, isParagraphInitial)
                if src.equals(temp2):
                    temp2 = temp
                temp3 = self.replaceRandomToken(temp2, isParagraphInitial)
                if src.equals(temp3):
                    temp3 = temp2
                if not src.equals(temp3):
                    ret.append(temp3)
            else:
                temp = self.replaceRandomToken(src, isParagraphInitial)
                temp2 = self.replaceRandomToken(temp, isParagraphInitial)
                if src.equals(temp2):
                    temp2 = temp
                if not src.equals(temp2):
                    ret.append(temp2)

        if not ret:
            return ret
        self.handleGallows(isParagraphInitial, isLineInitial, ret)
        if self.config.methodReuseLastProbability > 0:
            self.reuseLastMorphedGroup(isParagraphInitial, ret)
        return ret

    def addRandomGlyph(self, gg, previousGroup, isParagraphInitial, isLineInitial):
        r = self.rng.rand(100)
        if isParagraphInitial:
            if r < 80:
                return self.addGallow(gg, isParagraphInitial, isLineInitial)
            return self.tryToAddPrefix(gg, previousGroup, isLineInitial)
        if r < 8:
            return self.addGallow(gg, isParagraphInitial, isLineInitial)
        return self.tryToAddPrefix(gg, previousGroup, isLineInitial)

    def tryToAddPrefix(self, gg, previousGroup, isLineInitial):
        rng = self.rng
        tried = []
        for j in range(7):
            prefix = self.choosePrefix(j, previousGroup, tried)
            tried.append(prefix)
            if prefix == G.qGlyph:
                startToken = gg.getToken(0)
                if startToken == G.oGlyph or startToken == G.yGlyph:
                    nt = gg.copyTokens()
                    nt[0] = "qo"
                    return GlyphGroup(nt, self.determinGenerateType(ADD, gg))
            elif prefix == G.xGlyph:
                allowed = G.prefixGlyphs.get(prefix)
                if allowed is not None:
                    for glyph in allowed:
                        if gg.hasPrefix(glyph):
                            nt = gg.copyTokens()
                            nt.insert(0, prefix)
                            return GlyphGroup(nt, self.determinGenerateType(ADD, gg))
            else:
                allowed = G.prefixGlyphs.get(prefix)
                if allowed is not None:
                    for glyph in allowed:
                        if gg.hasPrefix(glyph):
                            length = gg.getTokenCount()
                            nt = gg.copyTokens()
                            startToken = gg.getToken(0)
                            if length > 2 and (startToken == G.dGlyph or startToken == G.chGlyph or startToken == G.shGlyph):
                                gallow = G.randomGallow(False, rng)
                                if (self.canFollowEachOtherBefore(gallow, nt[1], None)
                                        and self.canFollowEachOtherAfter(prefix, gallow, None)):
                                    if rng.rand(100) < 70:
                                        nt[0] = gallow
                            nt.insert(0, prefix)
                            return GlyphGroup(nt, self.determinGenerateType(ADD, gg))
        return gg

    def addGallow(self, gg, isParagraphInitial, isLineInitial):
        rng = self.rng
        length = gg.getTokenCount()
        if isParagraphInitial and isLineInitial:
            gallow = G.randomGallow(isParagraphInitial, rng)
            returnGroup = self.tryToPlaceGallow(gallow, gg, 0)
            if returnGroup.getToken(0) != gallow:
                nt = returnGroup.copyTokens()
                if self.canFollowEachOtherBefore(G.oGlyph, returnGroup.glyphGroup, None):
                    nt.insert(0, G.oGlyph)
                elif self.canFollowEachOtherBefore(G.aGlyph, returnGroup.glyphGroup, None):
                    nt.insert(0, G.aGlyph)
                nt.insert(0, gallow)
                returnGroup = GlyphGroup(nt, returnGroup.generateType)
            return returnGroup
        elif length > 1:
            doit = True
            if gg.containsGallow():
                if rng.rand(100) < 90:
                    doit = False
            if doit:
                for j in range(5):
                    if isParagraphInitial:
                        pos = rng.rand(length)
                    else:
                        pos = 1 if length == 2 else (rng.rand(length - 2) + 1)
                    gallow = G.randomGallow(isParagraphInitial, rng)
                    returnGroup = self.tryToPlaceGallow(gallow, gg, pos)
                    if not returnGroup.equals(gg):
                        return returnGroup
        return gg

    def tryToPlaceGallow(self, gallow, gg, pos):
        token = gg.getToken(pos)
        if G.isGallow(token):
            nt = gg.copyTokens()
            nt[pos] = gallow
            return GlyphGroup(nt, gg.generateType)
        last = "" if pos == 0 else gg.getToken(pos - 1)
        nxt = "" if pos == gg.getTokenCount() else gg.getToken(pos)
        lastOk = self.canFollowEachOtherAfter(last, gallow, None)
        nextOk = self.canFollowEachOtherBefore(gallow, nxt, None)
        if lastOk and nextOk:
            nt = gg.copyTokens()
            nt.insert(pos, gallow)
            return GlyphGroup(nt, gg.generateType)
        nt = gg.copyTokens()
        if lastOk:
            altSuffix = gg.getToken(pos + 1) if gg.getTokenCount() > pos + 1 else "-"
            if gg.getTokenCount() > pos + 1:
                nt[pos] = gallow
                g = GlyphGroup(nt, gg.generateType)
                if self.canFollowEachOtherBefore(gallow, altSuffix, g):
                    return g
                return gg
            return gg
        elif nextOk:
            ntl = gg.getToken(pos - 2) if pos - 2 > 0 else "-"
            if pos - 2 > 0:
                nt[pos - 1] = gallow
                g = GlyphGroup(nt, gg.generateType)
                if self.canFollowEachOtherAfter(ntl, gallow, g):
                    return g
                return gg
            return gg
        return gg

    def combineGlyphgroups(self, sourceGroups):
        g1 = sourceGroups[0]
        g2 = sourceGroups[1]
        nt1 = self.chooseSubgroupsForCombine(g1, True)
        if len(nt1) > 0 and self.calcLength(nt1) > 1:
            lastToken1 = nt1[-1]
            nt2 = self.chooseSubgroupsForCombine(g2, False)
            tokensToRemove = G.allCombinableLigature.get(lastToken1)
            if tokensToRemove is not None:
                for token in tokensToRemove:
                    if len(nt2) > 0 and token == nt2[0]:
                        del nt2[0]
            if len(nt2) > 0 and self.calcLength(nt2) > 1:
                for t in nt2:
                    nt1.append(t)
                if self.calcLength(nt1) < 9:
                    gg = GlyphGroup(nt1, COMBINE)
                    if ((G.isCombinableLigature(lastToken1) or self.canFollowEachOtherBefore(lastToken1, nt2[0], gg))
                            and self.canFollowEachOtherAfter(nt2[-1], "", gg)):
                        return gg
        return self.combineGlyphgroups_base(sourceGroups)

    @staticmethod
    def calcLength(tokens):
        return sum(len(t) for t in tokens)

    def chooseSubgroupsForCombine(self, gg, isFirstGroup):
        tokenList = []
        if (isFirstGroup and gg.getTokenCount() <= 2) or (not isFirstGroup and gg.getTokenCount() <= 3):
            tokenList = gg.copyTokens()
        else:
            pos = self.calcSplitPosition(gg)
            if pos >= 0:
                sl = self.splitAtPosition(gg, pos)
                if len(sl) > 0:
                    if isFirstGroup or len(sl) == 1:
                        tokenList = sl[0].copyTokens()
                    else:
                        tokenList = sl[1].copyTokens()
        return tokenList

    @staticmethod
    def determinGenerateType(suggested, gg):
        return gg.generateType if gg.generateType == COMBINE else suggested

    def choosePrefix(self, j, previousGroup, tried):
        r = self.rng.rand(100)
        if j == 0 and previousGroup is not None and previousGroup.endsWithDyToken() and r < 90:
            return G.qGlyph
        if r < 5 and G.lGlyph not in tried:
            return G.lGlyph
        elif r < 34 and G.oGlyph not in tried:
            return G.oGlyph
        elif r < 40 and G.yGlyph not in tried:
            return G.yGlyph
        elif r < 61 and G.chGlyph not in tried:
            return G.chGlyph
        elif r < 72 and G.shGlyph not in tried:
            return G.shGlyph
        elif r < 88 and G.qGlyph not in tried:
            return G.qGlyph
        elif r < 99:
            return G.dGlyph
        elif j == 0:
            return G.xGlyph
        return G.oGlyph

    def removeLineInitalGlyph(self, gg):
        length = gg.getTokenCount()
        if gg.startsWithLineInitialGlyph() and length > 2:
            nt = gg.copyTokens()
            del nt[0]
            first = nt[0]
            second = nt[1]
            if G.isGallow(first):
                if second.startswith(G.aGlyph):
                    nt[0] = G.dGlyph
                if second.startswith(G.eGlyph):
                    nt[0] = G.chGlyph
            return GlyphGroup(nt, gg.generateType)
        return gg

    def replaceRandomToken(self, gg, isParagraphInitial):
        rng = self.rng
        posToTryList = []
        for i in range(gg.getTokenCount()):
            posToTryList.append(i)
            posToTryList.append(i)
        j = 0
        # Java: for (int j = 0; j < posToTryList.size(); j++) with the list shrinking inside
        while j < len(posToTryList):
            posToTry = rng.rand(len(posToTryList)) if len(posToTryList) > 1 else 0
            pos = gg.getTokenCount() - 1 if not posToTryList else posToTryList.pop(posToTry)
            subGroup = gg.getToken(pos)
            subs = G.similarGlyph(subGroup, self.config.useWordFinalSubstitutions and j > 0
                                  and pos == gg.getTokenCount() - 1)
            if subs is not None:
                substitute = self.choose(subs)
                newTokens = gg.copyTokens()
                nextToken = newTokens[pos + 1] if len(newTokens) > pos + 1 else ""
                removeNext = False
                if G.containsGallowArr(substitute.tokens):
                    if G.isGallow(nextToken):
                        removeNext = True
                if self.isReplacable(substitute, gg, pos, removeNext):
                    del newTokens[pos]
                    if removeNext:
                        del newTokens[pos]
                    for i in range(substitute.count()):
                        _jinsert(newTokens, pos + i, substitute.get(i))
                    gt = gg.generateType if gg.generateType == COMBINE else REPLACE
                    x = GlyphGroup(newTokens, gt)
                    if not gg.equals(x):
                        return x
            j += 1
        return gg

    def choose(self, subs):
        r = self.rng.rand(100)
        for s in subs:
            if s.probability > r:
                return s
        raise RuntimeError("maxProbability < 100")


def _jinsert(lst, index, value):
    """Java List.add(index, value): IndexOutOfBounds if index > size."""
    if index > len(lst) or index < 0:
        raise IndexError(f"Index: {index}, Size: {len(lst)}")
    lst.insert(index, value)

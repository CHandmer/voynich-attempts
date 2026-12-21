"""Port of the sourcechooser package (ChooserHelper, Page/Position/Random choosers)."""
from .glyph import GlyphGroup

PARAGRAPH_INITIAL_PROBABILITY = 70
RANDOM, LOCALY, PARAGRAPH_INITIAL, SUGGESTION = "RANDOM", "LOCALY", "PARAGRAPH_INITIAL", "SUGGESTION"


def chooseRandomly(groupDictionary, rng):
    ret = []
    arr = groupDictionary.keys()
    ret.append(arr[rng.rand(len(groupDictionary))])
    ret.append(arr[rng.rand(len(groupDictionary))])
    return ret


def calcLinePosition(actualLineList, sourceLineList):
    writingPos = 0
    for g in actualLineList:
        writingPos = writingPos + g.length() + 1
    sourcePos = 0
    for i, g in enumerate(sourceLineList):
        sourcePos += g.length() + 1
        if writingPos <= sourcePos:
            return i
    return min(len(sourceLineList) - 1, len(actualLineList))


def removeInitialGallow(ret):
    for i in range(len(ret)):
        if ret[i].startsWithGallow():
            newTokens = ret[i].copyTokens()
            del newTokens[0]
            if len(newTokens) > 0:
                ret[i] = GlyphGroup(newTokens, ret[i].generateType)


def _jget(lst, i):
    """Java List.get: negative indices throw (Python would wrap)."""
    if i < 0:
        raise IndexError(f"Index {i} out of bounds")
    return lst[i]


class PageSourceGroupChooser:
    def __init__(self, config, currierType):
        self.rng = None
        self.samePositionProbability = config.methodSourceChooserSamePositionProbability
        self.lineInitialSamePositionProbability = max(10, int(self.samePositionProbability / 2)
                                                      if self.samePositionProbability >= 0
                                                      else -((-self.samePositionProbability) // 2))
        self.paragraphInitialProbability = PARAGRAPH_INITIAL_PROBABILITY

    def setRandomNumberGenerator(self, rng):
        self.rng = rng

    def chooseSourceGroup(self, generatedLinesList, paragraphInitialLinesList, actualLineList, statistics,
                          isParagraphInitialLine, isLineInitial, initialLineCount):
        rng = self.rng
        mode = LOCALY
        if len(generatedLinesList) < initialLineCount:
            mode = RANDOM
        r = rng.rand(100)
        if isParagraphInitialLine and len(paragraphInitialLinesList) > 1 and (
                isLineInitial or (len(actualLineList) > 1 and r < self.paragraphInitialProbability)):
            mode = PARAGRAPH_INITIAL
        if statistics.hasSuggestedGroups():
            r = rng.rand(100)
            if r < statistics.getSuggestionsProbability():
                mode = SUGGESTION

        if mode == RANDOM:
            ret = chooseRandomly(statistics.validGroupDictionary, rng)
        elif mode == LOCALY:
            ret = self.chooseFromPage(generatedLinesList, actualLineList, statistics.linesInPage, isLineInitial)
        elif mode == PARAGRAPH_INITIAL:
            ret = self.chooseFromParagraphInitialLines(paragraphInitialLinesList)
        else:
            ret = self.chooseSuggestion(statistics.validGroupDictionary, statistics)
        removeInitialGallow(ret)
        return ret

    def chooseSuggestion(self, groupDictionary, statistics):
        ret = statistics.suggestGroups()
        if len(ret) == 1:
            ret.append(chooseRandomly(groupDictionary, self.rng)[0])
        return ret

    def chooseFromPage(self, generatedLinesList, actualLineList, linesInPage, isLineInitial):
        rng = self.rng
        ret = []
        line = len(generatedLinesList) - (1 + rng.rand(max(2, linesInPage) - 2))
        if line < 0:
            line = len(generatedLinesList) - 1
        sourceLine = _jget(generatedLinesList, line)
        r = rng.rand(100)
        probability = self.lineInitialSamePositionProbability if isLineInitial else self.samePositionProbability
        if r <= probability:
            pos = calcLinePosition(actualLineList, sourceLine)
        else:
            pos = rng.rand(len(sourceLine))
        ret.append(_jget(sourceLine, pos))
        if pos < len(sourceLine) - 1:
            ret.append(sourceLine[pos + 1])
        elif pos > 0:
            ret.append(sourceLine[pos - 1])
        else:
            ret.append(sourceLine[pos])
        return ret

    def chooseFromParagraphInitialLines(self, paragraphInitialLinesList):
        rng = self.rng
        ret = []
        sourceLine = paragraphInitialLinesList[rng.rand(len(paragraphInitialLinesList))]
        pos = rng.rand(len(sourceLine))
        ret.append(_jget(sourceLine, pos))
        if pos < len(sourceLine) - 1:
            ret.append(sourceLine[pos + 1])
        elif pos > 0:
            ret.append(sourceLine[pos - 1])
        else:
            ret.append(sourceLine[pos])
        return ret


class RandomSourceGroupChooser:
    def __init__(self, config=None, currierType=None):
        self.rng = None

    def setRandomNumberGenerator(self, rng):
        self.rng = rng

    def chooseSourceGroup(self, generatedLinesList, paragraphInitialLinesList, actualLineList, statistics,
                          isParagraphInitialLine, isLineInitial, initialLineCount):
        return chooseRandomly(statistics.validGroupDictionary, self.rng)


class PositionSourceGroupChooser:
    def __init__(self, config, currierType):
        self.rng = None
        self.startSamePositionProbability = config.methodSourceChooserSamePositionProbability
        self.samePositionProbability = 80

    def setRandomNumberGenerator(self, rng):
        self.rng = rng

    def chooseSourceGroup(self, lineArrays, paragraphInitialLineArrays, actualLineList, statistics,
                          isParagraphInitialLine, isLineInitial, initialLineCount):
        rng = self.rng
        r = rng.rand(100)
        if len(lineArrays) < initialLineCount:
            mode = RANDOM
        elif isParagraphInitialLine and r < 70 and len(paragraphInitialLineArrays) > 1:
            mode = PARAGRAPH_INITIAL
        else:
            mode = LOCALY

        groupDictionary = statistics.validGroupDictionary
        ret = []
        if mode == RANDOM:
            r = rng.rand(len(groupDictionary))
            arr = groupDictionary.keys()
            ret.append(arr[r])
            r = rng.rand(len(groupDictionary))
            ret.append(arr[r])
        elif mode == LOCALY:
            r = rng.rand(100)
            n = len(actualLineList)
            if n <= 3 and r <= 10:
                if n == 2:
                    if rng.rand(100) < 60:
                        r = 11
                elif n == 3:
                    if rng.rand(100) < 40:
                        r = 11
                else:
                    r = 11
            if r <= 2:
                ret.append(actualLineList[-1])
                if n - 1 > 0:
                    ret.append(actualLineList[-2])
                else:
                    ret.append(actualLineList[-1])
            elif r <= 10:
                r = rng.rand(n)
                ret.append(actualLineList[r])
                if r > 0:
                    ret.append(actualLineList[r - 1])
                elif r < n - 1:
                    ret.append(actualLineList[r + 1])
                else:
                    ret.append(actualLineList[r])
            elif r <= 75:
                line = len(lineArrays) - 1
                r = rng.rand(min(10, len(lineArrays)))
                if 5 <= r <= 10:
                    line = len(lineArrays) - (1 + rng.rand(max(2, statistics.linesInPage) - 2))
                    if line < 0:
                        line = len(lineArrays) - 1
                elif r == 4:
                    line = len(lineArrays) - 4
                elif r == 3:
                    line = len(lineArrays) - 3
                elif r == 2:
                    line = len(lineArrays) - 2
                else:
                    line = len(lineArrays) - 1
                sourceLine = _jget(lineArrays, line)
                pos = calcLinePosition(actualLineList, sourceLine)
                r = rng.rand(100)
                if (r <= self.startSamePositionProbability) or (pos > 2 and r <= self.samePositionProbability):
                    if pos < 0 or pos >= len(sourceLine):
                        if line == len(lineArrays) - 1:
                            pos = len(sourceLine) - 1
                        else:
                            pos = rng.rand(len(sourceLine))
                else:
                    pos = rng.rand(len(sourceLine))
                ret.append(_jget(sourceLine, pos))
                if pos > 0:
                    ret.append(sourceLine[pos - 1])
                elif pos < len(sourceLine) - 1:
                    ret.append(sourceLine[pos + 1])
                else:
                    ret.append(sourceLine[pos])
            else:
                ret = statistics.suggestGroups()
                if len(ret) == 0:
                    r = rng.rand(len(groupDictionary))
                    ret.append(groupDictionary.keys()[r])
                if len(ret) == 1:
                    r = rng.rand(len(groupDictionary))
                    ret.append(groupDictionary.keys()[r])
        else:  # PARAGRAPH_INITIAL
            r = rng.rand(100)
            if not isLineInitial and r <= 20:
                r = 21
            n = len(actualLineList)
            if n <= 3 and r <= 20:
                if n == 2:
                    if rng.rand(100) < 60:
                        r = 21
                elif n == 3:
                    if rng.rand(100) < 40:
                        r = 21
                else:
                    r = 21
            if r <= 5:
                ret.append(actualLineList[-1])
                if n - 1 > 0:
                    ret.append(actualLineList[-2])
                else:
                    ret.append(actualLineList[-1])
            elif r <= 20:
                r = rng.rand(n)
                ret.append(actualLineList[r])
                if r > 0:
                    ret.append(actualLineList[r - 1])
                elif r < n - 1:
                    ret.append(actualLineList[r + 1])
                else:
                    ret.append(actualLineList[r])
            else:
                sourceLine = paragraphInitialLineArrays[rng.rand(len(paragraphInitialLineArrays))]
                if isLineInitial:
                    pos = rng.rand(3)
                    if pos >= len(sourceLine):
                        pos = rng.rand(len(sourceLine))
                else:
                    pos = rng.rand(len(sourceLine))
                ret.append(_jget(sourceLine, pos))
                if pos > 0:
                    ret.append(sourceLine[pos - 1])
                elif pos < len(sourceLine) - 1:
                    ret.append(sourceLine[pos + 1])
                else:
                    ret.append(sourceLine[pos])
        removeInitialGallow(ret)
        return ret

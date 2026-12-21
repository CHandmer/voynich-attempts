"""Port of SelfCitationTextGenerator.java."""
from . import glyph as G
from .glyph import GlyphGroup, INITIAL, COMBINE, SHORTEN
from .config import split_as_array
from .stats import DAIIN_GLYPH_GROUP, OL_GLYPH_GROUP, CHEODY_GLYPH_GROUP, CHEDY_GLYPH_GROUP


class SelfCitationTextGenerator:
    def __init__(self, config):
        self.config = config
        self.generatedText = []
        self.lineArrays = []
        self.paragraphInitialLineArrays = []

    def run(self):
        c = self.config
        self.initStatistics()
        self.generateText(c.linesToCreate, len(c.initialLines))
        return self.generatedText

    def initStatistics(self):
        c = self.config
        self.generatedText.clear()
        self.lineArrays.clear()
        self.paragraphInitialLineArrays.clear()
        c.init()
        wordCount = 0
        for line in c.initialLines:
            textArray = split_as_array(line, " ")
            wordCount += len(textArray)
            for group in textArray:
                c.statistics.remember(GlyphGroup(group, INITIAL))
            if len(line) > c.maxLineLength:
                self.generatedText.append(self.trimInitialLine(textArray))
            else:
                self.generatedText.append(line)
        if wordCount < 6:
            c.statistics.remember(DAIIN_GLYPH_GROUP)
            c.statistics.remember(OL_GLYPH_GROUP)
            if c.currierType == "A":
                c.statistics.remember(CHEODY_GLYPH_GROUP)
            else:
                c.statistics.remember(CHEDY_GLYPH_GROUP)

    def trimInitialLine(self, textArray):
        s = ""
        for group in textArray:
            if len(s) < self.config.maxLineLength:
                s = group if len(s) == 0 else s + " " + group
        return s

    def generateText(self, linesToCreate, initialLineCount):
        c = self.config
        st = c.statistics
        st.linesInParagraph = len(self.generatedText)
        st.linesInPage = len(self.generatedText)
        i = st.linesInParagraph
        while i < linesToCreate:
            isParagraphInitial = st.linesInParagraph == 0
            isParagraphFinal = False
            st.newLine()
            if st.linesInPage == c.pageLength or i == linesToCreate - 1:
                isParagraphFinal = True
                st.newPage()
            else:
                if st.linesInPage < c.pageLength - 2 and st.linesInParagraph > 3 and i < linesToCreate - 2:
                    r = c.randomNumberGenerator.rand(100)
                    if r < st.linesInParagraph * 10:
                        isParagraphFinal = True
                        st.newParagraph()
            self.generatedText.append(self.generateLine(isParagraphInitial, isParagraphFinal, initialLineCount))
            i += 1

    def generateLine(self, isParagraphInitial, isParagraphFinal, initialLineCount):
        c = self.config
        st = c.statistics
        rng = c.randomNumberGenerator
        isLineInitial = True
        line = []  # pieces; length tracked separately
        lineLen = 0

        maxLineLength = c.maxLineLength
        if isParagraphFinal:
            maxLineLength = rng.rand(maxLineLength)
            if maxLineLength < c.minLineLength:
                maxLineLength = c.minLineLength

        count = 0
        tries = 0
        glyphGroupList = []
        lastSourceGroups = None  # never assigned in the Java code either
        lastGeneratedGroup = None
        while lineLen + max(tries - 3, 0) < maxLineLength:
            count += 1
            availablePlaceInLine = maxLineLength - lineLen

            sourceGroups = c.sourceGroupChooser.chooseSourceGroup(
                self.lineArrays, self.paragraphInitialLineArrays, glyphGroupList, st,
                isParagraphInitial, isLineInitial, initialLineCount)

            useSourceGroups = False
            if sourceGroups[0].getTokenCount() > 5:
                r = rng.rand(4)
                if sourceGroups[0].length() < 4 + r:
                    useSourceGroups = True
            else:
                useSourceGroups = True
            if useSourceGroups and lastSourceGroups is not None and lastSourceGroups[0].equals(sourceGroups[0]):
                useSourceGroups = False
            if c.methodCombinedGroupsDismissAsSourceProbability > 0:
                if useSourceGroups and sourceGroups[0].generateType == COMBINE:
                    if sourceGroups[1].generateType == COMBINE:
                        useSourceGroups = False
                    else:
                        r = rng.rand(100)
                        if r < c.methodCombinedGroupsDismissAsSourceProbability:
                            useSourceGroups = False

            forceUsage = False
            if (not useSourceGroups and count > 100) or count > 105:
                sourceGroups = st.suggestGroupsForce(count - 100)
                useSourceGroups = True
                if count > 110:
                    forceUsage = True
            if count > 130:
                raise RuntimeError(f"ERROR! source={sourceGroups[0]} line={''.join(line)}")

            if useSourceGroups:
                morphedGroups = c.groupMorpher.morphGroup(sourceGroups, lastGeneratedGroup, isParagraphInitial,
                                                          isLineInitial)
                if len(morphedGroups) > 0:
                    firstGroup = morphedGroups[0]
                    useMorphed = c.canFollow.hasValidStartGlyph(firstGroup)
                    equalLast = len(glyphGroupList) > 0 and firstGroup.equals(glyphGroupList[-1])
                    if equalLast:
                        r = rng.rand(100)
                        useMorphed = r < 50
                    else:
                        isI = firstGroup.isTypeI()
                        isDy = firstGroup.isTypeDy()
                        isOl = firstGroup.isTypeOl()
                        if isI and st.repeatedTokensI > c.maxRepeatCount:
                            useMorphed = False
                        if isDy and st.repeatedTokensDy > c.maxRepeatCount:
                            useMorphed = False
                        if isOl and st.repeatedTokensOl > c.maxRepeatCount:
                            useMorphed = False
                        if not isI and not isDy and not isOl and st.repeatedTokensUnknown > c.maxRepeatCount:
                            useMorphed = False

                    if useMorphed or forceUsage:
                        count = 0
                        for k in range(len(morphedGroups)):
                            mg = morphedGroups[k]
                            if availablePlaceInLine - mg.length() <= 0:
                                mg = self.tryToTrim(mg, availablePlaceInLine)
                            if availablePlaceInLine - mg.length() >= 0:
                                if k == 0:
                                    if isLineInitial:
                                        isLineInitial = False
                                    else:
                                        line.append(" "); lineLen += 1
                                        availablePlaceInLine -= 1
                                else:
                                    line.append(" "); lineLen += 1
                                    availablePlaceInLine -= 1
                                glyphGroupList.append(mg)
                                st.remember(mg)
                                lastGeneratedGroup = mg
                                line.append(mg.glyphGroup); lineLen += mg.length()
                                availablePlaceInLine -= mg.length()
                                tries = 0
                            else:
                                tries += 1

        self.lineArrays.append(glyphGroupList)
        if isParagraphInitial:
            self.paragraphInitialLineArrays.append(glyphGroupList)
        return "".join(line)

    def tryToTrim(self, gg, availableLength):
        length = gg.length()
        changed = False
        newTokens = gg.copyTokens()
        lastToken = newTokens[-1]
        newToken = G.replaceLineFinalGlyph(lastToken)
        if lastToken != newToken:
            length -= len(lastToken)
            length += len(newToken)
            newTokens[-1] = newToken
            changed = True
        for i in range(len(newTokens)):
            if availableLength < length:
                token = newTokens[i]
                sub = G.searchShorterGlyph(token)
                if sub is not None:
                    s = sub.first()
                    newTokens[i] = s
                    length -= len(token)
                    length += len(s)
                    changed = True
        while availableLength < length and len(newTokens) > 2:
            first = newTokens.pop(0)
            length -= len(first)
            changed = True
        if changed:
            return GlyphGroup(newTokens, SHORTEN)
        return gg

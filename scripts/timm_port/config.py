"""Port of util/Config.java (+ java.util.Properties parsing, StringUtil helpers)."""
import re

from . import canfollow as CF
from . import sourcechooser as SC
from .jcompat import JavaRandom, f32
from .morph import SlimGroupMorpher
from .stats import StatisticHelper, TOP_TOKEN, DAIIN_OL_CHEDY, RANDOM, NONE

SAMPLE_CURRIER_B_TEXT_LINE = "pchal shal shorchdy okeor okain shedy pchedy qotchedy qotar ol lkar"
NEW_LINE_SEPEARTOR = "#"
RANDOM_SEED_DEFAULT = 19
SUGGESTIONS_PROBABILITY_DEFAULT = 40
MAX_LINE_LENGTH_DEFAULT = 55
MIN_LINE_LENGTH_DEFAULT = 15
LINES_TO_CREATE_DEFAULT = 500
LINES_PER_PAGE_DEFAULT = 29
MAX_REPEAT_COUNT_DEFAULT = 3
METHOD_REUSE_LAST_PROBABILITY_DEFAULT = 10
METHOD_DISMISS_COMBINED_GROUPS_AS_SOURCE_PROBABILITY = 30
SAME_POSITION_PROBABILITY_DEFAULT = 28


# ---------------------------------------------------------------- java.util.Properties

def _unescape(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            i += 1
            c = s[i]
            if c == "u" and i + 4 < n + 0:
                try:
                    out.append(chr(int(s[i + 1:i + 5], 16)))
                    i += 5
                    continue
                except ValueError:
                    pass
            out.append({"t": "\t", "n": "\n", "r": "\r", "f": "\f"}.get(c, c))
        else:
            out.append(c)
        i += 1
    return "".join(out)


def load_properties(text):
    """Parse the java.util.Properties text format (ISO-8859-1 semantics simplified to str)."""
    props = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].lstrip(" \t\f")
        i += 1
        if not line or line[0] in "#!":
            continue
        # continuation lines: odd number of trailing backslashes
        while True:
            m = re.search(r"(\\*)$", line)
            if len(m.group(1)) % 2 == 1 and i <= len(lines):
                line = line[:-1] + (lines[i].lstrip(" \t\f") if i < len(lines) else "")
                i += 1
                if i > len(lines):
                    break
            else:
                break
        # key ends at first unescaped '=', ':' or whitespace
        k = 0
        n = len(line)
        while k < n:
            c = line[k]
            if c == "\\":
                k += 2
                continue
            if c in "=: \t\f":
                break
            k += 1
        key = line[:k]
        rest = line[k:]
        rest = rest.lstrip(" \t\f")
        if rest[:1] in ("=", ":"):
            rest = rest[1:].lstrip(" \t\f")
        props[_unescape(key)] = _unescape(rest)
    return props


def is_parsable_as_number(v):
    if v is None or v.strip() == "":
        return False
    return re.fullmatch(r"[+-]?[0-9]+", v) is not None


def _int(v, default):
    # (int) Long.parseLong(v)
    if is_parsable_as_number(v):
        x = int(v) & 0xFFFFFFFF
        return x - (1 << 32) if x & 0x80000000 else x
    return default


def split_as_array(source, delimiter):
    if delimiter in source:
        return source.split(delimiter)
    return [source]


class Config:
    def __init__(self, props):
        self.props = props
        self.maxLineLength = MAX_LINE_LENGTH_DEFAULT
        self.minLineLength = MIN_LINE_LENGTH_DEFAULT
        self.methodReuseLastProbability = METHOD_REUSE_LAST_PROBABILITY_DEFAULT
        self.methodCombinedGroupsDismissAsSourceProbability = METHOD_DISMISS_COMBINED_GROUPS_AS_SOURCE_PROBABILITY
        self.methodSourceChooserSamePositionProbability = SAME_POSITION_PROBABILITY_DEFAULT
        self.linesToCreate = LINES_TO_CREATE_DEFAULT
        self.randomSeed = RANDOM_SEED_DEFAULT
        self.initialLines = [SAMPLE_CURRIER_B_TEXT_LINE]
        self.maxRepeatCount = MAX_REPEAT_COUNT_DEFAULT
        self.methodCanFollowErrorRate = 0
        self.useWordFinalSubstitutions = True
        self.I_MIN_PERCENTAGE = f32(0.20)
        self.OL_MIN_PERCENTAGE = f32(0.25)
        self.DY_MIN_PERCENTAGE = f32(0.25)
        self.currierType = "A"
        self.randomNumberGenerator = None
        self.statistics = None
        self.canFollow = None
        self._readConfig()

    def getProperty(self, key):
        v = self.props.get(key)
        return "" if v is None else v

    def _readConfig(self):
        gp = self.getProperty
        linesToCreateString = gp("text.lines_to_create")
        maxRepeatCountString = gp("text.max_repeat_count")
        maxLineLengthString = gp("text.max_line_length")
        minLineLengthString = gp("text.min_line_length")
        linesPerPageString = gp("text.lines_per_page")
        initialSourceLineString = gp("text.initial_line")
        self.methodRandomString = gp("method.random")
        randomSeedString = gp("method.random.pseudo.seed")
        methodCanFollowString = gp("method.canFollow")
        methodCanFollowErrorRateString = gp("method.canFollow.error_rate")
        methodSourceChooserString = gp("method.sourceChooser")
        samePosString = gp("method.sourceChooser.same_position_probability")
        methodMorphString = gp("method.morph")
        combineSplitProbabilityString = gp("method.morph.combine_split.probability")
        addRemoveProbabilityString = gp("method.morph.add_remove.probability")
        replaceProbabilityString = gp("method.morph.replace.probability")
        methodSuggestionsString = gp("method.suggestions")
        suggestionsProbabilityString = gp("method.suggestions.probability")
        iMinString = gp("method.suggestions.iType_min_percentage")
        olMinString = gp("method.suggestions.olType_min_percentage")
        dyMinString = gp("method.suggestions.dyType_min_percentage")
        reuseLastString = gp("method.morph.reuse_last.probability")
        useWordFinalString = gp("method.morph.use_word_final_substitutions")
        dismissString = gp("method.morph.combined.dismiss_as_source_probability")

        self.filePattern = gp("save.filename")
        self.save_path = gp("save.path")
        self.saveGephiDictionary = gp("save.gephi.nodes") == "true"
        self.save_properties_in_separate_file = gp("save.properties_in_seperate_file") == "true"

        if initialSourceLineString != "":
            self.initialLines = split_as_array(initialSourceLineString, NEW_LINE_SEPEARTOR)
            for line in self.initialLines:
                if "ed" in line:
                    self.currierType = "B"

        combineSplitProbability = _int(combineSplitProbabilityString, 15)
        addRemoveProbability = _int(addRemoveProbabilityString, 20)
        self.replaceProbabilityConf = _int(replaceProbabilityString, 65)

        # NB: Java falls back to METHOD_REUSE_LAST_PROBABILITY_DEFAULT (10) here, not 28
        self.methodSourceChooserSamePositionProbability = _int(samePosString, METHOD_REUSE_LAST_PROBABILITY_DEFAULT)
        self.methodReuseLastProbability = _int(reuseLastString, METHOD_REUSE_LAST_PROBABILITY_DEFAULT)
        self.methodCombinedGroupsDismissAsSourceProbability = _int(
            dismissString, METHOD_DISMISS_COMBINED_GROUPS_AS_SOURCE_PROBABILITY)

        self.maxLineLength = max(40, _int(maxLineLengthString, MAX_LINE_LENGTH_DEFAULT))
        self.minLineLength = max(5, _int(minLineLengthString, MIN_LINE_LENGTH_DEFAULT))
        self.maxRepeatCount = max(1, min(5, _int(maxRepeatCountString, MAX_REPEAT_COUNT_DEFAULT)))
        self.linesToCreate = max(1, _int(linesToCreateString, LINES_TO_CREATE_DEFAULT))
        self.pageLength = max(1, _int(linesPerPageString, LINES_PER_PAGE_DEFAULT))
        self.methodCanFollowErrorRate = max(0, min(10, _int(methodCanFollowErrorRateString, 0)))
        self.suggestionsProbability = max(0, min(100, _int(suggestionsProbabilityString,
                                                           SUGGESTIONS_PROBABILITY_DEFAULT)))
        self.randomSeed = _int(randomSeedString, RANDOM_SEED_DEFAULT)
        self.useWordFinalSubstitutions = not (useWordFinalString == "false")

        if is_parsable_as_number(olMinString):
            self.OL_MIN_PERCENTAGE = f32(f32(float(_int(olMinString, 0))) / f32(100.0))
        if is_parsable_as_number(dyMinString):
            self.DY_MIN_PERCENTAGE = f32(f32(float(_int(dyMinString, 0))) / f32(100.0))
        if is_parsable_as_number(iMinString):
            self.I_MIN_PERCENTAGE = f32(f32(float(_int(iMinString, 0))) / f32(100.0))

        cf = methodCanFollowString.lower()
        if cf == "none":
            self.canFollow = CF.DummyCanFollow(self)
        elif cf in ("statistic", "percent"):
            self.canFollow = CF.StatisticCanFollow(self)
        elif cf in ("vms", "voynich"):
            self.canFollow = CF.VoynichCanFollow(self)
        else:
            self.canFollow = CF.CurveLineCanFollow(self)

        sm = methodSuggestionsString.lower()
        self.suggestMethod = {"daiin": DAIIN_OL_CHEDY, "random": RANDOM, "none": NONE}.get(sm, TOP_TOKEN)

        sc = methodSourceChooserString.lower()
        if sc == "random":
            self.sourceGroupChooser = SC.RandomSourceGroupChooser(self, self.currierType)
        elif sc == "position":
            self.sourceGroupChooser = SC.PositionSourceGroupChooser(self, self.currierType)
        else:
            self.sourceGroupChooser = SC.PageSourceGroupChooser(self, self.currierType)

        self.groupMorpher = SlimGroupMorpher(self, self.currierType, self.canFollow, self.methodCanFollowErrorRate)
        self.groupMorpher.setProbabilities(addRemoveProbability, combineSplitProbability)

    def init(self):
        if self.methodRandomString.lower() == "real":
            import secrets
            self.randomNumberGenerator = RealRNG(secrets.randbits(64))
        else:
            self.randomNumberGenerator = PseudoRNG(self.randomSeed)
        self.statistics = StatisticHelper(self, self.currierType, self.randomNumberGenerator, self.canFollow,
                                          self.suggestMethod, self.suggestionsProbability)
        if isinstance(self.canFollow, CF.StatisticCanFollow):
            self.canFollow.setRandomNumberGenerator(self.randomNumberGenerator)
        self.sourceGroupChooser.setRandomNumberGenerator(self.randomNumberGenerator)
        self.groupMorpher.setRandomNumberGenerator(self.randomNumberGenerator)

    def toString(self):
        L = []
        L.append(f"text.lines_to_create={self.linesToCreate}")
        L.append(f"text.max_repeat_count={self.maxRepeatCount}")
        L.append(f"text.max_line_length={self.maxLineLength}")
        L.append(f"text.min_line_length={self.minLineLength}")
        L.append(f"text.lines_per_page={self.pageLength}")
        L.append(f"text.initial_line={self.initialLines[0]}")
        if isinstance(self.randomNumberGenerator, RealRNG):
            L.append("method.random=real")
        else:
            L.append("method.random=pseudo")
            L.append(f"method.random.pseudo.seed={self.randomSeed}")
        cf = self.canFollow
        if isinstance(cf, CF.DummyCanFollow):
            L.append("method.canFollow=none")
        elif isinstance(cf, CF.VoynichCanFollow):
            L.append("method.canFollow=voynich")
        elif isinstance(cf, CF.StatisticCanFollow):
            L.append("method.canFollow=statistic")
        else:
            L.append("method.canFollow=curveline")
        L.append(f"method.canFollow.error_rate={self.methodCanFollowErrorRate}")
        L.append(f"method.morph.use_word_final_substitutions={'true' if self.useWordFinalSubstitutions else 'false'}")
        L.append("method.suggestions=" + {DAIIN_OL_CHEDY: "daiin", RANDOM: "random", NONE: "none",
                                          TOP_TOKEN: "top"}[self.statistics.suggestMethod])
        L.append(f"method.suggestions.probability={self.statistics.suggestionsProbability}")
        L.append(f"method.suggestions.iType_min_percentage={int(f32(self.I_MIN_PERCENTAGE * 100))}")
        L.append(f"method.suggestions.olType_min_percentage={int(f32(self.OL_MIN_PERCENTAGE * 100))}")
        L.append(f"method.suggestions.dyType_min_percentage={int(f32(self.DY_MIN_PERCENTAGE * 100))}")
        sc = self.sourceGroupChooser
        if isinstance(sc, SC.RandomSourceGroupChooser):
            L.append("method.sourceChooser=random")
        elif isinstance(sc, SC.PositionSourceGroupChooser):
            L.append("method.sourceChooser=position")
        else:
            L.append("method.sourceChooser=page")
        L.append("method.morph=slim")
        gm = self.groupMorpher
        L.append(f"method.morph.combine_split.probability={gm.getCombineSplitPropability()}")
        L.append(f"method.morph.add_remove.probability={gm.getAddRemovePropability()}")
        L.append(f"method.morph.replace.probability={gm.getReplacePropability()}")
        L.append(f"method.morph.reuse_last.probability={self.methodReuseLastProbability}")
        return "\n".join(L) + "\n"

    def render_output(self, generatedText):
        """Config.saveGeneratedText() with save.properties_in_seperate_file=false."""
        st = self.statistics
        sb = ("Properties\n----------\n" + self.toString() + "\n" + "Statistics\n-----\n"
              + f"Line count: {len(generatedText)}\n" + st.vmsCountAsString() + st.toString() + "\n")
        out = "#" + sb.replace("\n", "\n#") + "\n"
        return out + "".join(line + "\n" for line in generatedText)


class PseudoRNG:
    """PseudoRandomNumberGenerator: rand(max) = max == 0 ? 0 : new Random(seed).nextInt(max)."""

    def __init__(self, seed):
        self.r = JavaRandom(seed)
        self.n_calls = 0

    def rand(self, mx):
        self.n_calls += 1
        if mx == 0:
            return 0
        return self.r.next_int(mx)


class RealRNG(PseudoRNG):
    """method.random=real: Java uses SecureRandom; here a randomly seeded java.util.Random."""

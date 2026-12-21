"""EVA -> speakable respelling for the read-aloud audio. An arbitrary, fixed convention so the voice model says each glyph group the
same way every time. It is NOT a claimed phonetic value of the script."""
import re
RULES = [("qo", "ko"), ("cth", "kt"), ("ckh", "kh"), ("cph", "p"), ("cfh", "f"), ("sh", "sh"), ("ch", "ch"),
         ("aiiin", "ayeeen"), ("aiin", "ayeen"), ("ain", "ayn"), ("air", "ayr"), ("iiin", "eeen"), ("iin", "een"), ("ii", "ee"),
         ("eee", "eh-ee"), ("eey", "ee-ay"), ("ey", "ay"), ("ee", "ee"), ("e", "eh"), ("dy", "dee"), ("y", "ee"), ("i", "ee"), ("a", "ah"),
         ("o", "o"), ("d", "d"), ("k", "k"), ("t", "t"), ("p", "p"), ("f", "f"), ("l", "l"), ("r", "r"), ("s", "s"),
         ("m", "m"), ("n", "n"), ("g", "g"), ("x", "x"), ("h", "h"), ("c", "k"), ("q", "k"), ("v", "v"), ("z", "z"), ("b", "b"), ("j", "j"), ("u", "u")]
def word(w):
    w = re.sub(r"[^a-z]", "", w.lower()); out, i = [], 0
    while i < len(w):
        for a, b in RULES:
            if w.startswith(a, i): out.append(b); i += len(a); break
        else: i += 1
    s = "".join(out).replace("eheh", "eh-eh")
    return s
def line(t):
    return " ".join(x for x in (word(w) for w in re.split(r"[\s.,]+", t)) if x)
if __name__ == "__main__":
    for w in "daiin chedy qokeedy shedy chol cthy okaiin ytchaiin otedy dar qokain sheey".split(): print(w, "->", word(w))

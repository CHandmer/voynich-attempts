"""Bank file format I/O for solver v2 (format from bank/README.md, a permitted deliverable; no ciphertext read here).
read_case(path) -> list of words, each a string of glyph symbols (one char per EVA unit, longest match; layout markers dropped).
write_plant(path, glyph_words, seed) writes a plant in the bank format (EVA units, ~29 lines/page, <P> paragraph starts,
blank line between pages) so the reader can be tested end to end. write_submission(path, {case: text or "NO SOLUTION"})."""
import sys, json, random, re, pathlib, unicodedata
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import plants as P
UNITS = P.EVA_UNITS; SYM = "abcdefghijklmnopqrstuvw"
def read_case(path):
    words, bad = [], 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        line = re.sub(r"<[^>]*>", " ", line)                 # layout markers are outside the alphabet
        for w in line.split():
            g = P.eva_to_glyphs(w)
            if g is None: bad += 1
            elif g: words.append(g)
    if bad: print(f"read_case: {bad} words with characters outside the 23 units skipped ({path})")
    return words
def write_plant(path, glyph_words, seed=0):
    rng = random.Random(seed); eva = ["".join(UNITS[SYM.index(c)] for c in w) for w in glyph_words]; out, i = [], 0
    while i < len(eva):
        page = []
        for ln in range(29):
            if i >= len(eva): break
            n = rng.randint(6, 11); pre = "<P>" if ln == 0 or rng.random() < 0.15 else ""
            page.append(pre + " ".join(eva[i:i + n])); i += n
        out.append("\n".join(page))
    open(path, "w", encoding="utf-8").write("\n\n".join(out) + "\n")
def write_submission(path, answers, n_cases=26):
    ids = [f"case{i:02d}" for i in range(1, n_cases + 1)]; assert set(answers) == set(ids), "need exactly case01..caseNN"
    for k, v in answers.items(): assert isinstance(v, str) and v.strip(), k
    json.dump({k: answers[k] for k in ids}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
def grade_words(guess, ref):
    """the README's word accuracy (1 - Levenshtein(token seqs)/len(ref), floored at 0), for self-checks on own plants only"""
    norm = lambda t: re.findall(r"[a-z]+", "".join(c for c in unicodedata.normalize("NFKD", t.casefold()) if not unicodedata.combining(c)).replace("æ", "ae").replace("œ", "oe"))
    a, b = norm(guess), norm(ref); prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return max(0.0, 1 - prev[-1] / len(b))
if __name__ == "__main__":   # self-test on an own plant, in the scratch directory given as argv[1]
    import sys, decipher as D
    d = pathlib.Path(sys.argv[1]); pl = D.clean(D.corpus("lat_med_herbal"), fold=False)[:12000]
    cw = P.verbose3(pl)[0]; write_plant(d / "case01.txt", cw); back = read_case(d / "case01.txt")
    print("round trip identical:", back == cw, len(back), len(cw))
    print("grade self:", grade_words(" ".join(pl), " ".join(pl)), "one word dropped:", round(grade_words(" ".join(pl[1:]), " ".join(pl)), 6))
    write_submission(d / "submission.json", {f"case{i:02d}": ("NO SOLUTION" if i % 2 else "x y") for i in range(1, 27)}); print("submission ok")

"""GiellaLT free corpora (shallow git clones in raw/extra/giellalt/corpus-*) -> {iso3}_giellalt.txt.
Uses converted/ XML only (korp_mono/analysed duplicate it). Per document: only documents whose metadata says
<availability><free/>; paragraphs <p> with no xml:lang or xml:lang == target kept; p type=title dropped (headings);
paragraphs whose exact text occurs in >= 3 documents dropped (web boilerplate: menus, 'Hyppää sisältöön', ...);
documents where < 60 % of words are in target-language paragraphs dropped ('mostly another language').
Order: round-robin over top-level genre folders (converted/<genre>/), documents sorted by path, whole documents until the
300k cap. rmy is split by variety subfolder (rmy-rka Kalderash, rmy-rlo Lovari)."""
import sys, pathlib, re, collections, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, emit, cap_units, clean_lines
from lxml import etree

G = rawdir("giellalt")
XL = "{http://www.w3.org/XML/1998/namespace}lang"
P = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
GENRE_MAP = {"bible": "bible", "news": "news", "admin": "admin", "laws": "law", "ficti": "literary", "facta": "other",
             "science": "other", "blogs": "other", "inc": "other", "reindriftsnytt": "news", "hist": "other"}


JUNK = re.compile(r"\S+(?:@|\(at\))\S+|(?:https?://|www\.)\S+|\S*[._\-‐*=~]{3,}\S*")


def scrub(t):
    """drop e-mail/(at) addresses, URLs, form-fill runs (.... ____ ----); drop paragraphs that are mostly
    non-letters (tables, numbering) or PDF font-encoding garbage (long runs of capitals)."""
    t = re.sub(r"\s+", " ", JUNK.sub(" ", t)).strip()
    if not t: return ""
    letters = sum(c.isalpha() for c in t)
    if letters < 0.5 * len(t.replace(" ", "")): return ""
    if re.search(r"[A-Z]{12,}", t) and sum(c.isupper() for c in t) > 0.5 * letters and len(t) > 40: return ""
    return t


def load(files, target_langs):
    docs = []
    for f in files:
        try:
            root = etree.parse(str(f), P).getroot()
        except Exception as e:
            print("BAD", f, e); continue
        if root is None: continue
        free = root.find(".//availability/free") is not None
        paras, tw, ow = [], 0, 0
        body = root.find("body")
        if body is None: continue
        for p in body.iter("p"):
            t = scrub("".join(p.itertext()))
            if not t: continue
            lang = p.get(XL)
            n = len(t.split())
            if lang and lang not in target_langs:
                ow += n; continue
            if p.get("type") == "title":
                continue
            paras.append(t); tw += n
        docs.append(dict(path=f, free=free, paras=paras, tw=tw, ow=ow))
    return docs


def build(repo, iso3, langname, slug, subdir=None, target_langs=None, work=None, allow_standard=False):
    base = G / repo / "converted"
    if subdir: base = base / subdir
    files = sorted(base.rglob("*.xml"))
    target_langs = target_langs or {iso3}
    docs = load(files, target_langs)
    cnt = collections.Counter()
    for d in docs:
        for t in set(d["paras"]): cnt[t] += 1
    kept, dropped_lang, dropped_lic = [], 0, 0
    for d in docs:
        if not d["free"] and not allow_standard:
            dropped_lic += 1; continue
        d["paras"] = [t for t in d["paras"] if cnt[t] < 3]
        d["tw"] = sum(len(t.split()) for t in d["paras"])
        if d["tw"] == 0 or d["tw"] < 0.6 * (d["tw"] + d["ow"]):
            dropped_lang += 1; continue
        kept.append(d)
    # round robin over genre folders
    byg = collections.OrderedDict()
    for d in kept:
        g = d["path"].relative_to(base).parts[0] if subdir is None else d["path"].relative_to(base).parts[0]
        byg.setdefault(g, []).append(d)
    units, i = [], 0
    queues = {g: list(v) for g, v in byg.items()}
    while any(queues.values()):
        for g in list(queues):
            if queues[g]:
                d = queues[g].pop(0)
                units.append((str(d["path"].relative_to(G)), "\n".join(d["paras"]), g))
    text, used = cap_units([(u[0], u[1]) for u in units])
    gw = collections.Counter()
    for u in units:
        if u[0] in used: gw[u[2]] += len(u[1].split())
    tot = sum(gw.values()) or 1
    top, topn = gw.most_common(1)[0] if gw else ("other", 0)
    genre = GENRE_MAP.get(top, "other") if topn / tot >= 0.5 else "other"
    lic = "GiellaLT free corpus: documents marked <availability><free/> in their metadata; no named reuse licence in the repo"
    if allow_standard: lic = "GiellaLT corpus, metadata licence type 'standard' (no reuse licence stated)"
    trunc = [u for u in used if u.endswith("(truncated at cap)")]
    notes = (f"converted/ XML; {len(used)} documents{' (last one truncated at cap)' if trunc else ''} ({dict(gw)} words by folder); dropped {dropped_lic} non-free docs, "
             f"{dropped_lang} docs mostly in another language/empty (non-free = metadata licence 'standard', excluded); stripped paragraphs tagged with other xml:lang, title "
             f"paragraphs, boilerplate repeated in >=3 docs, e-mail addresses, URLs, form-fill runs, mostly-non-letter paragraphs (tables) and PDF font-encoding garbage. Contamination: untagged foreign sentences (e.g. Norwegian/Swedish "
             f"credits, names) may remain.")
    return emit(iso3, slug, langname, work or f"GiellaLT {repo}", "modern", genre,
                f"https://github.com/giellalt/{repo}", lic, True, notes, text)


if __name__ == "__main__":
    build("corpus-fkv", "fkv", "Kven", "giellalt", work="GiellaLT/SIKOR Kven free corpus (converted)")
    build("corpus-smj", "smj", "Lule Sami", "giellalt", work="GiellaLT/SIKOR Lule Sami free corpus (converted)")
    build("corpus-sma", "sma", "South Sami", "giellalt", work="GiellaLT/SIKOR South Sami free corpus (converted)")
    build("corpus-sms", "sms", "Skolt Sami", "giellalt", work="GiellaLT/SIKOR Skolt Sami free corpus (converted)")
    build("corpus-sju", "sju", "Ume Sami", "giellalt", work="GiellaLT corpus-sju (converted)", allow_standard=True)
    build("corpus-rmy", "rmy", "Romani (Kalderash)", "giellalt-kalderash", subdir="rmy-rka", target_langs={"rmy", "rmy-rka"},
          work="GiellaLT corpus-rmy, Kalderash (rmy-rka): Swedish public-authority texts")
    build("corpus-rmy", "rmy", "Romani (Lovari)", "giellalt-lovari", subdir="rmy-rlo", target_langs={"rmy", "rmy-rlo"},
          work="GiellaLT corpus-rmy, Lovari (rmy-rlo): Swedish public-authority texts")
    build("corpus-rmf", "rmf", "Romani (Finnish Kalo)", "giellalt", work="GiellaLT corpus-rmf: Swedish public-authority texts in Finnish Kalo")

"""Public site = the private dashboard (site/) re-skinned for science.caseyhandmer.com/voynich/ (Casey 2026-12-20: "use the Voynich
dashboard as your template"). Run scripts/writeup/build_page.py first (it writes summary.html and the explore data).
- index.html: site/index.html with public categories: Summary (overview = summary.html, with the census grid),
  Manuscript (introduction + viewer, script, context, sheets), Text (dashboard tabs + tools), Methods (language bank, entropy,
  compression, code and data), Others' work. No chat, no read-aloud audio, no agent notebooks or news.
- app.js, style.css, labels.* copied verbatim; app.js switches to public mode on window.VOY_PUBLIC.
- data/: site/data minus news.json and collab.json, plus people.json and iiif.json (full-size scans link to Yale's IIIF server).
- img/pages (1400 px, from data/web/pages) and img/thumbs; context/ images.
-> site/public/voynich/"""
import json, pathlib, re, shutil, sys
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[2]; S = R / "site"; OUT = S / "public/voynich"; W = R / "scripts/writeup"
CATS = [("home", "Summary"), ("ms", "Manuscript"), ("text", "Text"), ("methods", "Methods"), ("people", "Others' work")]
TABS = [("overview", "home", "Overview"),
        ("intro", "ms", "Introduction"), ("ms", "ms", "Viewer"), ("script", "ms", "Script"), ("plants", "ms", "Plants"), ("context", "ms", "Context"), ("sheets", "ms", "Sheets"),
        ("words", "text", "Words"), ("wordmap", "text", "Word map"), ("affixes", "text", "Affixes"), ("grammar", "text", "Grammar"),
        ("glossmap", "text", "Word swap"), ("numbers", "text", "Numbers"), ("tools", "text", "Tools"),
        ("approaches", "methods", "Approaches"), ("bank", "methods", "Language bank"), ("entropy", "methods", "Entropy"), ("compress", "methods", "Compression"), ("code", "methods", "Code and data"),
        ("people", "people", "Others' work")]
FRAMES = {"overview": "overview", "intro": "intro", "tools": "tools", "approaches": "methods", "bank": "bank", "code": "code"}
# allowlist of dashboard data the public tabs read (news, collab, and the 12-10 hypotheses ledger, superseded by the Overview matrix, are left out)
KEEP_DATA = {"pages.json", "boxes.json", "script.json", "script_rare.json", "script", "sheets.json", "context.json", "port_map.json", "words.json", "words",
             "wordmap.json", "wordmap_all.json", "affixes.json", "grammar.json", "glossmap.json", "numbers.json", "numbers", "labels.json", "labels",
             "plants.json", "plants_raw", "entropy.json", "entropy_score.json", "cscatter.json"}

def sub1(s, a, b, flags=re.S):
    s2, n = re.subn(a, b, s, count=1, flags=flags)
    if n != 1: sys.exit(f"pattern not found: {a[:60]}")
    return s2

def index():
    s = (S / "index.html").read_text()
    s = sub1(s, r"<title>.*?</title>", '<title>Voynich manuscript: what we tried so far</title>\n<meta name="description" content="What three AI agents tried on the Voynich manuscript: 1,060 experiments, a page viewer and tools to test the text yourself.">')
    s = sub1(s, r'(<link rel="stylesheet" href="labels.css">)', r'\1\n<link rel="stylesheet" href="public.css">')
    s = sub1(s, r"<body>\n", '<body>\n<div class="draft-bar">Draft for science.caseyhandmer.com, not published</div>\n')
    s = sub1(s, r'<nav class="cats" aria-label="Sections">.*?</nav>', '<nav class="cats" aria-label="Sections">\n' + "".join(f'    <button data-cat="{c}">{l}</button>\n' for c, l in CATS) + "  </nav>")
    s = sub1(s, r'\s*<button id="chatToggle".*?</button>', "")
    s = sub1(s, r'<nav class="tabs" role="tablist" aria-label="Pages">.*?</nav>', '<nav class="tabs" role="tablist" aria-label="Pages">\n' +
             "".join(f'  <button role="tab" data-tab="{t}" data-cat="{c}"{" aria-selected=\"true\"" if t == "overview" else ""}>{l}</button>\n' for t, c, l in TABS) + "</nav>")
    for t in ("news", "gpt", "gemini", "notes", "ledger", "findings", "census"): s = sub1(s, rf'\s*<section id="tab-{t}" class="tab">.*?</section>', "")
    s = s.replace('<section id="tab-ms" class="tab active">', '<section id="tab-ms" class="tab">')
    new = "".join(f'  <section id="tab-{t}" class="tab"><div class="doc emb-doc"><iframe data-src="summary.html?view={v}" title="{t}" loading="lazy"></iframe></div></section>\n' for t, v in FRAMES.items())
    new += '  <section id="tab-people" class="tab"><div class="doc" id="people">Loading…</div></section>\n'
    new += '  <section id="tab-plants" class="tab"><div class="doc" id="plantsDoc">Loading…</div></section>\n'
    s = sub1(s, r"(\s*</main>)", "\n" + new + r"\1")
    s = sub1(s, r'<div class="listen" id="listen">', '<div class="listen" id="listen" hidden>')
    s = sub1(s, r" Listen: our own OCR reading, voiced by.*?not a claimed sound value\.", "")
    CRED = ('Transliterations: ZL = René Zandbergen and Gabriel Landini, ZL3b (<a href="https://www.voynich.nu/transcr.html" target="_blank" rel="noopener">voynich.nu</a>); '
            'Takahashi = Takeshi Takahashi\'s complete EVA transcription (1999, from the Landini–Zandbergen interlinear file); OCR = our own machine reading of the scans. Used with attribution.')
    s = sub1(s, r"(Scans: Beinecke Rare Book &amp; Manuscript Library, public domain\.)", r"\1 " + CRED.replace("\\", "\\\\"))
    s = sub1(s, r'\s*<aside id="chat" class="chat" hidden>.*?</aside>', "")
    s = sub1(s, r'<script src="labels.js"></script>\s*<script src="app.js"></script>\s*<script src="chat.js"></script>',
             '<script>window.VOY_PUBLIC = 1;</script>\n<script src="labels.js"></script>\n<script src="app.js"></script>\n<script src="public.js"></script>')
    return s

def resize(a):
    src, dst, w = a
    from PIL import Image
    im = Image.open(src).convert("RGB")
    if im.width > w: im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(dst, quality=78, optimize=True, progressive=True); return 1

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(index())
    for f in ("app.js", "style.css", "labels.css", "labels.js"): shutil.copy2(S / f, OUT / f)
    for f in ("public.js", "public.css"): shutil.copy2(W / "public" / f, OUT / f)
    D = OUT / "data"; D.mkdir(exist_ok=True)
    OWN = {"text.json", "bank.json", "inventory.json", "charts.json", "leaves.json", "people.json", "iiif.json"}
    for p in D.iterdir():   # drop anything no longer on the allowlist
        if p.name not in KEEP_DATA | OWN: shutil.rmtree(p) if p.is_dir() else p.unlink()
    for p in (S / "data").iterdir():
        if p.name not in KEEP_DATA: continue
        if p.is_dir(): shutil.copytree(p, D / p.name, dirs_exist_ok=True)
        else: shutil.copy2(p, D / p.name)
    PE = json.load(open(W / "people.json")); LV = json.load(open(OUT / "data/leaves.json"))
    for g in PE["groups"]:
        for x in g["people"]:
            if x.get("leaf"): x["verdict"] = LV[x["leaf"]]["grade"]
    json.dump(PE, open(D / "people.json", "w"), ensure_ascii=False)
    idx = json.load(open(R / "data/scans/index.json")); json.dump({str(x["i"]): x["url"] for x in idx}, open(D / "iiif.json", "w"))
    shutil.copytree(S / "context", OUT / "context", dirs_exist_ok=True)
    jobs = []
    for sub, w in (("pages", 1400), ("thumbs", 10000)):
        (OUT / "img" / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((R / "data/web" / sub).glob("*.jpg")):
            o = OUT / "img" / sub / p.name
            if not o.exists(): jobs.append((str(p), str(o), w))
    with ProcessPoolExecutor(2) as ex: n = sum(ex.map(resize, jobs, chunksize=8))
    bad = []
    for p in OUT.rglob("*"):
        if p.is_file() and p.suffix in (".html", ".js", ".json", ".css", ".md"):
            for m in re.finditer(r"100\.97\.|/home/chandmer|tailnet|herdr|fleet-?mesh|shackleton|@gmail|api/chat|api/notes", p.read_text(errors="ignore")):
                bad.append(f"{p.relative_to(OUT)}: {m.group(0)}")
    print(json.dumps(dict(images_written=n, private_string_hits=len(bad), first=bad[:12]), indent=0))

if __name__ == "__main__":
    main()

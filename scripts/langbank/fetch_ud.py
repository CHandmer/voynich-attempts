"""langbank v1, historical/minority layer from Universal Dependencies: raw sentences (# text = ...) from selected treebanks, in file order.
Selected = historical stages + European/Caucasian minority languages (regex below), repo size <= 400 MB. Repo zip from codeload (master).
Untrusted: each zip read in memory, only *.conllu members parsed as text. -> data/langbank/text/ud/{repo}.txt + manifest line."""
import re, io, json, time, zipfile, hashlib, pathlib, subprocess
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; OUT = LB / "text/ud"; OUT.mkdir(parents=True, exist_ok=True)
man_p = LB / "_meta/manifest_ud.jsonl"; done = {json.loads(l)["repo"] for l in open(man_p)} if man_p.exists() else set()
SEL = re.compile(r"Old|Middle|Classical|Ancient|Ottoman|Gothic|Church|Coptic|Akkadian|Hittite|Pali|Avestan|Umbrian|Vedic|PostRab|IcePaHC|FarPaHC|Birchbark|Ruthenian|EModSar|"
                 r"Gheg|Pomak|Griko|Cretan|Messinian|Lesbian|Cypriot|Sicilian|Ligurian|Neapolitan|Sardinian|Corsican|Low_Saxon|Bavarian|Luxembourg|Frisian|Manx|Scottish|Breton|"
                 r"Yiddish|Sami|Karelian|Livvi|Veps|Erzya|Moksha|Komi|Abaza|Abkhaz|Chechen|Zazaki|Latgalian|Faroese|Occitan|Upper_Sorbian|Maltese|Tatar|Yakut|Kyrgyz|Uyghur|Georgian|Armenian|Romani|Galician-TreeGal|Guarani")
repos = [(n, int(s)) for n, s in (l.split() for l in open(LB / "_meta/ud_repos.txt")) if n.startswith("UD_") and SEL.search(n) and int(s) <= 400_000 and n not in done]
print(len(repos), "treebanks", flush=True)
for n, size in repos:
    url = f"https://codeload.github.com/UniversalDependencies/{n}/zip/refs/heads/master"
    p = subprocess.run(["curl", "-sS", "-f", "-L", "-A", "ScienceAudit/0.1", "--max-time", "600", url], capture_output=True); time.sleep(1)
    if p.returncode != 0: print("FAIL", n, flush=True); continue
    try:
        z = zipfile.ZipFile(io.BytesIO(p.stdout)); members = sorted(m for m in z.namelist() if m.endswith(".conllu"))
        order = sorted(members, key=lambda m: (0 if "train" in m else 1 if "dev" in m else 2, m))
        sents = []
        for m in order:
            for line in z.read(m).decode("utf-8", errors="replace").splitlines():
                if line.startswith("# text = "): sents.append(line[9:].strip())
        lic = next((z.read(m).decode("utf-8", "replace") for m in z.namelist() if m.endswith("LICENSE.txt")), "")[:120].replace("\n", " ")
    except Exception as e: print("BAD", n, e, flush=True); continue
    txt = "\n".join(sents); (OUT / f"{n}.txt").write_text(txt, encoding="utf-8")
    lang = n[3:].split("-")[0].replace("_", " ")
    m = dict(repo=n, lang_name=lang, layer="native", genre="treebank", source="ud", url=url, licence=lic, sentences=len(sents), words=len(txt.split()),
             chars=len(txt), sha256=hashlib.sha256(txt.encode()).hexdigest(), fetched=time.strftime("%Y-%m-%d"))
    with open(man_p, "a") as f: f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(n, m["words"], flush=True)

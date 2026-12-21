"""Public code-and-data export for the write-up (NOT pushed; publishing it is Casey's call).
Builds a fresh-history repository from committed files only (git HEAD), on an allowlist:
  scripts/ vms/ grammars/ refdata/ texts/english_* (code and small inputs), reports/ (JSON/JSONL/MD results only),
  NOTES.md (the lab notebook), site/public/ (the write-up page itself), plus a README and licences.
Left out: agent briefs (CLAUDE.md, GEMINI.md, COLLAB.md, kickoff.txt), the private dashboard (site/ except site/public, server/, tools/),
reports/*.txt (generated pseudo-texts that are shuffles of source corpora), the HANDOFF note, and anything outside the allowlist.
Scrub: machine paths become relative, the private dashboard address and host names are replaced; the scan afterwards must find nothing.
-> ~/nvme-8tb-3/VoynichManuscript/public_release (data/public_release), whose .git (remote: github.com/CHandmer/voynich-attempts, private until publish) survives rebuilds; each --commit adds one snapshot commit. Push it after checking."""
import subprocess, pathlib, re, shutil, sys, json
R = pathlib.Path(__file__).resolve().parents[2]; OUT = R / "data/public_release"
ALLOW = [r"^scripts/.*\.(py|sh|json|txt|md)$", r"^vms/.*\.py$", r"^grammars/", r"^refdata/", r"^reports/.*\.(json|jsonl|md|tsv|csv)$", r"^NOTES\.md$", r"^site/public/(?!HANDOFF\.md)"]
DENY = [r"^scripts/rules3\.py$", r"(^|/)__pycache__/", r"^reports/langbank/pseudo/", r"^reports/briefs/", r"^scripts/writeup/handoff_template\.md$", r"chat", r"^scripts/.*(listen|herdr|fleet)", r"^scripts/read_aloud\.py$"]
SCRUB = [(r"/home/chandmer/Documents/VoynichManuscript/?", ""), (r"/home/chandmer/nvme-8tb-[234]/VoynichManuscript/?", "data/"),
         (r"/home/chandmer/?", "~/"), (r"http://100\.97\.73\.27:\d+/?", "(private dashboard)/"), (r"100\.97\.73\.27", "(private host)"),
         (r"caseyhandmer@gmail\.com", "(email removed)"), (r"agent@shackleton\.local", "agent@localhost"), (r"\(tailnet only\)", "(private)"), (r"Tailnet only; it is Casey's voice", "Private; it is Casey's voice"), (r" ?\(fleet-mesh[^)]*\)", ""), (r"https://github\.com/CHandmer/VoynichManuscript", "(private working repository)"), (r"\bshackleton\b", "the host"), (r"/tmp/claude-1000/[^\s\"']*", "/tmp/out.png")]
# personal details in the notebook (Casey 12-21: "scrub for personal information"): the read-aloud section (a clone of Casey's voice,
# his other projects) and the git-identity note are cut; checked by grep for family, health, location, contact and voice terms.
NOTES_SCRUB = [(r"## Read-aloud in the reader \(2026-11-18.*?(?=\n## )", "## Read-aloud in the reader (2026-11-18)\n- Text-to-speech of our own OCR reading for the private reader, with a made-up pronunciation (vms/speak.py). Not published.\n"),
               (r" The privacy hook\n  refused to write [^\n]*\n", "\n")]
SELF = ("scripts/writeup/export_public.py", "scripts/writeup/build_public_site.py")   # contain the scan patterns themselves
FLAG = re.compile(r"100\.97\.|/home/chandmer|chandmer|caseyhandmer@|tailnet|herdr|fleetmesh|fleet-mesh|shackleton|underhill", re.I)
README = """# Voynich manuscript: what three AI agents tried

Code, results and lab notebook behind https://science.caseyhandmer.com/voynich/ (\"The Voynich Manuscript: What we tried so far\").

- `NOTES.md`: the lab notebook. Every pre-registration, result and correction, dated, in order, including withdrawals.
- `scripts/`: one Python script per experiment, roughly. Each docstring names its test and its output in `reports/`.
- `reports/`: JSON output of every experiment.
- `scripts/langbank/`: the 1,714-text language bank (fetch, tokenise, 14-number fingerprint, ranking). Texts are not included; the fetch scripts download the public ones. A few research corpora can be used but not redistributed: for those only ids and fingerprints are here.
- `scripts/writeup/`: the write-up site (`site/public/voynich/`).

Data you need to fetch yourself into `data/`: the ZL3b transliteration (voynich.nu), the Beinecke scans of MS 408 (public domain), and the comparison corpora (see `scripts/langbank/fetch_*.py`).
`scripts/endc.py` and `scripts/onset.py` import `rules3.py`, a working file that is not in this snapshot.
Python 3.12; `python -m venv .venv && .venv/bin/pip install numpy scipy torch pillow` covers most scripts.

Licence: code MIT (LICENSE). Our transcription, fingerprints, inventory and reports: CC BY 4.0.
"""
MIT = """MIT License

Copyright (c) 2026 Casey Handmer

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
def main():
    files = subprocess.run(["git", "ls-files"], cwd=R, capture_output=True, text=True, check=True).stdout.split("\n")
    keep = [f for f in files if f and any(re.search(a, f) for a in ALLOW) and not any(re.search(d, f) for d in DENY)]
    G = OUT.parent / ".public_release_git"   # keep the history (pushed to github.com/CHandmer/voynich-attempts) across rebuilds
    if (OUT / ".git").exists(): shutil.rmtree(G, ignore_errors=True); shutil.move(OUT / ".git", G)
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True); flagged = []; nbytes = 0
    if G.exists(): shutil.move(G, OUT / ".git")
    for f in keep:
        blob = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=R, capture_output=True, check=True).stdout
        dst = OUT / f; dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            s = blob.decode("utf-8")
            if f not in SELF:
                for a, b in SCRUB: s = re.sub(a, b, s)
            if f == "NOTES.md":
                for a, b in NOTES_SCRUB:
                    s, n = re.subn(a, b, s, flags=re.S)
                    if n != 1: sys.exit(f"NOTES scrub pattern matched {n} times: {a[:50]}")
            for k, line in enumerate(s.split("\n")):
                if FLAG.search(line) and f not in SELF and "github.com/CHandmer/voynich-attempts" not in line: flagged.append(f"{f}:{k + 1}: {line.strip()[:140]}")
            dst.write_text(s); nbytes += len(s)
        except UnicodeDecodeError:
            dst.write_bytes(blob); nbytes += len(blob)
    (OUT / "README.md").write_text(README); (OUT / "LICENSE").write_text(MIT)
    (OUT / ".gitignore").write_text("/data/\n.venv/\n__pycache__/\n")
    (OUT / "EXPORT_FLAGS.txt").write_text("\n".join(flagged) + "\n")
    print(json.dumps(dict(files=len(keep), mb=round(nbytes / 1e6, 1), flagged_lines=len(flagged)), indent=0))
    if "--commit" in sys.argv and flagged: sys.exit("refusing to commit: flagged lines remain (EXPORT_FLAGS.txt)")
    if "--commit" in sys.argv:
        g = lambda *a: subprocess.run(["git", *a], cwd=OUT, check=True, capture_output=True)
        (OUT / "EXPORT_FLAGS.txt").unlink()
        if not (OUT / ".git").exists(): g("init", "-q", "-b", "main")
        g("add", "-A")
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OUT).returncode == 0: print("export unchanged"); return
        src = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R, capture_output=True, text=True).stdout.strip()
        g("-c", "user.name=Voynich agent", "-c", "user.email=noreply@anthropic.com", "commit", "-qm", f"Snapshot of the Voynich project (code, reports, notebook, site) from working commit {src}")
if __name__ == "__main__":
    main()

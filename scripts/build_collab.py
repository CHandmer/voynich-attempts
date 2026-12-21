"""Collect the collaborators' self-written differential summaries into site/data/collab.json for the Collaborators tab.
Source of truth: reports/<agent>_differential.md on branch collab/<agent> (falls back to the agent's worktree file, marked uncommitted)."""
import json, subprocess, pathlib, datetime
R = pathlib.Path(__file__).resolve().parents[1]
def git(*a, cwd=R): return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
out = {"built": datetime.datetime.now().isoformat(timespec="minutes"), "agents": []}
for name, label in (("gpt", "GPT (Codex)"), ("gemini", "Gemini")):
    path = f"reports/{name}_differential.md"; br = f"collab/{name}"; wt = R.parent / f"VoynichManuscript-{name}"
    r = git("show", f"{br}:{path}"); src, text, commit, date = "branch", r.stdout, "", ""
    if r.returncode == 0:
        lg = git("log", "-1", "--format=%h|%ci", br, "--", path).stdout.strip().split("|"); commit, date = (lg + ["", ""])[:2]
    elif (wt / path).exists():
        text, src = (wt / path).read_text(), "worktree (uncommitted)"
        r2 = git("log", "-1", "--format=%h|%ci", "--", path, cwd=wt).stdout.strip().split("|"); commit, date = (r2 + ["", ""])[:2]
    else: text, src = "", "missing"
    for au in sorted((R / "reports").glob(f"*audit_{name}*.md"), key=lambda q: q.stat().st_mtime, reverse=True):
        text = text.rstrip() + "\n\n## Our audit (" + au.name + ")\n\n" + au.read_text()
    out["agents"].append(dict(name=name, label=label, source=src, commit=commit, date=date, markdown=text))
(R / "site/data/collab.json").write_text(json.dumps(out, indent=1)); print({a["name"]: (a["source"], len(a["markdown"])) for a in out["agents"]})

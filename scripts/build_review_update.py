"""Render reports/review_update_*.md (dated addenda to the 11-29 hypothesis review) into site/data/review_update.json for the Ledger tab."""
import json, pathlib, markdown
R = pathlib.Path(__file__).resolve().parents[1]
items = []
for p in sorted(R.glob("reports/review_update_*.md"), reverse=True):
    items.append(dict(date=p.stem.split("_")[-1], file=str(p.relative_to(R)), html=markdown.markdown(p.read_text(), extensions=["tables", "sane_lists"])))
json.dump(dict(updates=items), open(R / "site/data/review_update.json", "w"))
print(len(items), "update(s)")

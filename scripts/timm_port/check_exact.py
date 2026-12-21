"""Regenerate the shipped generated_text.txt with the Python port and diff it.

Usage (from scripts/):
    python -m timm_port.check_exact [--shipped PATH] [--conf PATH]

The header of the shipped file (#key=value lines under "#Properties") lists the
properties that were printed by Config.toString(). Two properties that influence the
run are not printed there (method.sourceChooser.same_position_probability and
method.morph.combined.dismiss_as_source_probability), so the shipped conf.properties is
used as the base and the header values override it.
"""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "timm_port"

from timm_port.config import load_properties  # noqa: E402
from timm_port.run import generate  # noqa: E402

BASE = Path(__file__).resolve().parents[2] / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable"


def parse_header(text):
    props = {}
    in_props = False
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        body = line[1:]
        if body == "Properties":
            in_props = True
            continue
        if body.startswith("---"):
            continue
        if body == "" or body == "Statistics":
            in_props = False
            continue
        if in_props and "=" in body:
            k, _, v = body.partition("=")
            props[k] = v
    return props


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shipped", default=str(BASE / "generate/generated_text.txt"))
    ap.add_argument("--conf", default=str(BASE / "conf.properties"))
    ap.add_argument("--write", help="also write the regenerated file here")
    a = ap.parse_args(argv)

    shipped = Path(a.shipped).read_text(encoding="utf-8")
    header = parse_header(shipped)
    props = load_properties(Path(a.conf).read_text(encoding="latin-1"))
    props.update(header)
    print("header properties used:")
    for k, v in header.items():
        print(f"  {k}={v}")

    t0 = time.time()
    out, cfg, _ = generate(props)
    dt = time.time() - t0
    if a.write:
        Path(a.write).write_text(out, encoding="utf-8")

    sl = shipped.split("\n")
    ol = out.split("\n")
    if sl and sl[-1] == "":
        sl = sl[:-1]
    if ol and ol[-1] == "":
        ol = ol[:-1]
    first = None
    for i in range(max(len(sl), len(ol))):
        x = sl[i] if i < len(sl) else None
        y = ol[i] if i < len(ol) else None
        if x != y:
            first = (i + 1, x, y)
            break

    # identical-line share over body lines (aligned by position)
    sb = [l for l in sl if not l.startswith("#")]
    ob = [l for l in ol if not l.startswith("#")]
    n = max(len(sb), len(ob))
    same_lines = sum(1 for i in range(min(len(sb), len(ob))) if sb[i] == ob[i])
    st = " ".join(sb).split()
    ot = " ".join(ob).split()
    m = max(len(st), len(ot))
    same_tok = sum(1 for i in range(min(len(st), len(ot))) if st[i] == ot[i])

    print(f"\nregeneration time: {dt:.2f}s")
    print(f"byte-identical: {out == shipped}")
    if first is None:
        print("first differing line: none")
    else:
        print(f"first differing line: {first[0]}\n  shipped: {first[1]!r}\n  port:    {first[2]!r}")
    print(f"identical body lines (position-aligned): {same_lines}/{n} = {same_lines / max(n, 1):.4%}")
    print(f"identical tokens (position-aligned): {same_tok}/{m} = {same_tok / max(m, 1):.4%}")
    return 0 if out == shipped else 1


if __name__ == "__main__":
    sys.exit(main())

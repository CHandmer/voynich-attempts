"""One-off helper: extract the VMS word-type tables (VoynichGroups*.java) into vms_groups.tsv.

Reads the Java source files as plain text (no Java is executed). Order is preserved
(VoynichGroups, then VoynichGroupsTwo, then VoynichGroupsThree) because it is the
HashSet insertion order in VoynichGroups.getVoynichDictionary().
"""
import re
import sys
from pathlib import Path

DEFAULT_SRC = Path(__file__).resolve().parents[2] / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/source/src/main/java/de/voynich/text/canfollow/vms"


def main(src=DEFAULT_SRC):
    src = Path(src)
    pat = re.compile(r'^\s*\{\s*"([^"]*)"\s*,\s*"([^"]*)"\s*\}\s*,?\s*$')
    out = []
    for name in ("VoynichGroups.java", "VoynichGroupsTwo.java", "VoynichGroupsThree.java"):
        n = 0
        for line in (src / name).read_text().splitlines():
            m = pat.match(line)
            if m:
                out.append(f"{name[:-5]}\t{m.group(1)}\t{m.group(2)}")
                n += 1
        print(name, n, file=sys.stderr)
    (Path(__file__).with_name("vms_groups.tsv")).write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

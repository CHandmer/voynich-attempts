#!/bin/bash
# Rebuild the f57v ring unwraps and sign grids and the f66r column grid (Numbers page). Run from the repo root.
set -e; W=data/rings; P=".venv/bin/python -I"; D=scripts/explore/rings; mkdir -p $W
# centre (1727,1478) and ring radii fitted by eye on data/scans/113_57v.jpg; start angle 210 deg = the ring start mark
for spec in "2 1050 1220" "3 840 1010" "4 640 810" "5 470 650"; do set -- $spec
  Wd=$(python3 -c "import math;print(int(2*math.pi*($2+$3)/2))"); $P $D/polar.py data/scans/113_57v.jpg 1727 1478 $2 $3 210 $Wd $W/ring$1.jpg; done
$P $D/grid.py $W; cp $D/cellrow.py $W/; $P $D/ring5grid.py $W; $P $D/f66grid2.py $W; $P $D/strips.py $W; $P $D/keyrow.py $W
for f in ring3_grid.png ring5_grid.png f66r_grid.png key17.png; do $P -c "from PIL import Image; Image.open('$W/$f').convert('RGB').save('site/data/numbers/${f%.png}.jpg', quality=90)"; done
$P -c "
from PIL import Image; im=Image.open('$W/rings_rows.jpg'); im.save('site/data/numbers/f57v_rings_rows_full.jpg', quality=85)"

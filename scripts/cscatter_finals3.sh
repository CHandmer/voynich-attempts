#!/bin/bash
# phase-2d finals: frozen O3 recipe, six texts, ONE lane (the second CPU slot is Gemini's). Waits while Tctl > 85 C before each text.
cd 
for t in "VMS-eva" "Latin Bible" "Finnish Bible" "Dante verse (it)" "Timm port (seed 301)" "dice-ideal D0 (seed 301)"; do
  while [ "$(sensors | awk '/Tctl/{gsub(/[+°C]/,"",$2); print int($2)}')" -gt 85 ]; do sleep 60; done
  echo "START $t $(date +%T)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -I scripts/cscatter_nn3.py final reports/cscatter_recipes/O3_tuned.json "$t" 2>&1 | grep -v -E "^(VMS all|A T0|B T0|languages h2)"
done
echo "FINALS3-DONE"

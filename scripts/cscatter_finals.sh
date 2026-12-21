# Part 2 final runs (registration fence 1): frozen recipes in reports/cscatter_recipes/, committed tree, two workers.
cd 
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="nice -n 10 .venv/bin/python -I scripts/cscatter_nn.py final"
T=("VMS-eva" "Latin Bible" "Finnish Bible" "Dante verse (it)" "Timm port (seed 301)" "dice-ideal D0 (seed 301)")
( for t in "${T[@]}"; do $P O reports/cscatter_recipes/O_tuned.json "$t"; done; echo WORKER-A-DONE ) &
( for t in "${T[@]}"; do $P S reports/cscatter_recipes/S_tuned.json "$t"; $P S v0 "$t"; done; for t in "${T[@]}"; do $P O v0 "$t"; done; echo WORKER-B-DONE ) &
wait; echo FINALS-DONE

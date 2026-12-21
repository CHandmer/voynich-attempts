# phase-2b finals + phase-2c cache; at most 2 CPU jobs: lane 2 waits for the last phase-2 final (pid in $1) to exit
cd 
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="nice -n 10 .venv/bin/python -I scripts/cscatter_nn2.py"; RC=reports/cscatter_recipes/O2_tuned.json
( $P final O $RC "VMS-eva"; $P cache $RC data/cscatter/cache_vms_O2.npz; $P final O $RC "Latin Bible"; $P final O $RC "Finnish Bible"; echo LANE1-DONE ) &
( while kill -0 $1 2>/dev/null; do sleep 20; done; $P final O $RC "Dante verse (it)"; $P final O $RC "Timm port (seed 301)"; $P final O $RC "dice-ideal D0 (seed 301)"; echo LANE2-DONE ) &
wait; echo FINALS2-DONE

#!/bin/sh
# Sequential TITUS crawl queue (one connection, 1 s apart). Re-runnable (cached pages are skipped).
cd "$(dirname "$0")/../../.." || exit 1
PY=".venv/bin/python -I scripts/langbank/extra/crawl_next.py"
T=https://titus.uni-frankfurt.de/texte
for spec in \
  "apreu $T/etcs/balt/apreuss/apreuss/apreu001.htm" \
  "heliand $T/etcs/germ/asachs/heliand/helia001.htm" \
  "otfrid $T/etcs/germ/ahd/otfrid/otfri001.htm" \
  "tatian $T/etcs/germ/ahd/tatian/tatia001.htm" \
  "notkerps $T/etcs/germ/ahd/notkerps/notke001.htm" \
  "notkbcon $T/etcs/germ/ahd/notkbcon/notkb001.htm" \
  "notkmcap $T/etcs/germ/ahd/notkmcap/notkm001.htm" \
  "notkbcat $T/etcs/germ/ahd/notkbcat/notkb001.htm" \
  "notkbint $T/etcs/germ/ahd/notkbint/notkb001.htm" \
  "spto1 $T/etca/cauc/svan/spto1/spto1001.htm" \
  "spto2 $T/etca/cauc/svan/spto2/spto2001.htm" \
  "spto3 $T/etca/cauc/svan/spto3/spto3001.htm" \
  "spto4 $T/etca/cauc/svan/spto4/spto4001.htm" ; do
  set -- $spec
  nice -n 10 $PY titus "$1" "$2" 1.0
done
echo ALL_TITUS_DONE

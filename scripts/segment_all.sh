#!/bin/bash
# Segment every scan that has ZL text (from site/data/pages.json) with kraken blla on GPU; output data/ocr/seg_all/<canvas>.xml
cd "$(dirname "$0")/.."
mkdir -p data/ocr/seg_all
args=()
for i in $(python3 -I -c "import json;[print(f\"{p['i']:03d}\") for p in json.load(open('site/data/pages.json')) if p['folios']]"); do
  img=$(ls data/scans/${i}_*.jpg | head -1); out=data/ocr/seg_all/$i.xml
  if [ ! -s "$out" ]; then
    # reuse the earlier per-folio segmentation when it exists
    f=$(python3 -I -c "import json;p=[p for p in json.load(open('site/data/pages.json')) if p['i']==int('$i')][0];print(p['folios'][0] if len(p['folios'])==1 else '')")
    if [ -n "$f" ] && [ -s data/ocr/seg/$f.xml ]; then cp data/ocr/seg/$f.xml "$out"; else args+=(-i "$img" "$out"); fi
  fi
done
echo "segmenting $(( ${#args[@]} / 3 )) images"
[ ${#args[@]} -gt 0 ] && nice -n 10 .venv/bin/kraken -d cuda:0 -a "${args[@]}" segment -bl
echo SEG-ALL-DONE

#!/bin/bash
# Segment selected OCR pages with kraken blla (default model) on GPU. Skips pages already done / not yet downloaded.
cd "$(dirname "$0")/.."
args=()
for row in $(python3 -I -c "import json;[print(f\"{s['i']:03d}:{s['page']}\") for s in json.load(open('data/ocr_pages.json'))]"); do
  i=${row%%:*}; pg=${row#*:}; img=$(ls data/scans/${i}_*.jpg 2>/dev/null | head -1)
  [ -n "$img" ] && [ ! -s data/ocr/seg/$pg.xml ] && args+=(-i "$img" data/ocr/seg/$pg.xml)
done
echo "segmenting $(( ${#args[@]} / 3 )) pages"
[ ${#args[@]} -gt 0 ] && nice -n 10 .venv/bin/kraken -d cuda:0 -a "${args[@]}" segment -bl

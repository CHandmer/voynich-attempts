"""Collect the LLM compression finals (data/llm/final) into reports/llm_final.json: archive, payload, header, code (xz -9e of
scripts/llmc.py, encoder included, so conservative), total bits/char, lossless = separate-process decode byte-identical. python -I."""
import json, pathlib, hashlib, subprocess, sys
R = pathlib.Path(__file__).resolve().parents[1]; F = R / "data/llm/final"
NAME = {"VMS_eva": "VMS-eva", "Latin_Bible": "Latin Bible", "Finnish_Bible": "Finnish Bible", "Dante_verse_it": "Dante verse (it)", "Timm_port_seed_301": "Timm port (seed 301)", "dice_ideal_D0_seed_301": "dice-ideal D0 (seed 301)"}
code = len(subprocess.run(["xz", "-9e", "-c", str(R / "scripts/llmc.py")], capture_output=True).stdout)
timing = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
out = {}
for f, t in NAME.items():
    if not (F / f"{f}.dec").exists(): continue
    src = (R / "data/cscatter/texts" / f"{f}.txt").read_bytes(); dec = (F / f"{f}.dec").read_bytes(); arc = (F / f"{f}.vlm").stat().st_size
    e = json.loads((F / f"{f}.enc.json").read_text().strip().splitlines()[-1]); n = len(src)
    out[t] = dict(n_bytes=n, archive_bytes=arc, header_bytes=e["header_bytes"], payload_bytes=e["payload_bytes"], code_bytes=code, total_bytes=arc + code,
                  total_bpc=(arc + code) * 8 / n, payload_bpc=e["payload_bytes"] * 8 / n, ideal_bpc=e["ideal_bits"] / n, tokens=e["tokens"], allowed_tokens=e["allowed"],
                  lossless=dec == src, sha=hashlib.sha256(dec).hexdigest()[:16], dec_s=timing.get(f), model="Qwen3-1.7B-Base ea980cb0a6c2", weights_bytes=3441185608)
    print(f"{t:26s} total {out[t]['total_bpc']:.4f}  payload {out[t]['payload_bpc']:.4f}  lossless {out[t]['lossless']}")
json.dump(out, open(R / "reports/llm_final.json", "w"), indent=1)

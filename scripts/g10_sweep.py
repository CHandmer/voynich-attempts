"""POST-HOC sweep after G10's failure: does copy-and-transform at any rate match both the first-glyph line echo and the
repeat statistics? Variants: keep prefix / keep the source word exactly (pure self-citation) / mix; c in 0.3..0.9.
-> data/out_g10_sweep.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import g10_scan_transform as G
import shootout as SO
from vms.battery import battery
res = {}
for lang in ("A", "B"):
    tr, tb = G.tables(lang); ref = battery(tr); res[lang] = dict(ref_S11=ref["S11_local_repeat"], ref_S12=ref["S12_sameline_ratio"], runs=[])
    # pure copy = keep all three parts: emulate by a 4th 'part' meaning exact copy
    for c in (0.3, 0.5, 0.7, 0.9):
        for pi in ((1, 0, 0), (1, 1, 1)):
            b = battery(G.gen(lang, tb, c, pi, 0, pages=tr))
            e = G.echo(G.as_corpus(G.gen(lang, tb, c, pi, 7)))
            row = dict(c=c, pi=pi, S11=b["S11_local_repeat"], S12=b["S12_sameline_ratio"], S1=b["S1_h2"], line=e["LINE"]["gain"], se=e["LINE"]["se"], page=e["PAGE"]["gain"])
            res[lang]["runs"].append(row)
            print(f"{lang} c={c} pi={pi}: S11 {row['S11']:.2f}/{ref['S11_local_repeat']:.2f}  S12 {row['S12']:.2f}/{ref['S12_sameline_ratio']:.2f}  LINE {row['line']:+.4f}±{row['se']:.4f}  PAGE {row['page']:+.4f}", flush=True)
    json.dump(res, open(R / "data/out_g10_sweep.json", "w"), indent=1)

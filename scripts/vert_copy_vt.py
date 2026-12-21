"""Pre-registered (NOTES 2026-11-26): V2 layout-matched replication on Takahashi VT0e-n (pooled null). python -I."""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import vert_copy_own as VO
import byear_curB2  # sets the ivtff_parser path
from ivtff_parser import RAW_DIR, parse_ivtff
if __name__ == "__main__":
    VT = parse_ivtff(RAW_DIR / "VT0e-n.txt")
    pages = [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in VT]; pages = [p for p in pages if p]
    r = VO.run(pages); out = dict(vt=r, verdict="replicates" if r[1] > 0 else "does not replicate", n_tok=sum(len(l) for p in pages for l in p))
    print(out, flush=True); json.dump(out, open(R / "data/out_vert_copy_vt.json", "w"), indent=1)

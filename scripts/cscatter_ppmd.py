"""PPMd wrapper for the compression scatter: 4-byte length header (counted) + raw PPMd stream. Order and memory are decoder
parameters. usage: cscatter_ppmd.py c|d H|I ORDER IN OUT   python -I."""
import sys, struct, pyppmd
mode, var, order, src, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]; MEM = 64 << 20
data = open(src, "rb").read()
if mode == "c":
    e = pyppmd.Ppmd7Encoder(order, MEM) if var == "H" else pyppmd.Ppmd8Encoder(order, MEM)
    out = struct.pack(">I", len(data)) + e.encode(data) + e.flush()
else:
    n = struct.unpack(">I", data[:4])[0]
    d = pyppmd.Ppmd7Decoder(order, MEM) if var == "H" else pyppmd.Ppmd8Decoder(order, MEM)
    out = d.decode(data[4:], n)
open(dst, "wb").write(out)

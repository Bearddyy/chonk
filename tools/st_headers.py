#!/usr/bin/env python3
"""Dump safetensors headers of the NemoChonk shards to a JSON tensor map (reads only the header bytes)."""
import json, struct, sys, glob, os
d = sys.argv[1]
out = {}
for f in sorted(glob.glob(os.path.join(d, "consolidated-*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    for k, v in h.items():
        out[k] = {"file": os.path.basename(f), "dtype": v["dtype"], "shape": v["shape"],
                  "bytes": v["data_offsets"][1] - v["data_offsets"][0]}
json.dump(out, sys.stdout, indent=0)

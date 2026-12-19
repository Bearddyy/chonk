#!/bin/sh
# Expert e1 epilogue with fused activation quant (default) vs separate ActQuant (NEMOCHONK_FUSE_AQ=0); tokens must match.
P=$(find /work/build/nc -name nemochonk_probe -type f | head -1)
for f in hay16k hay65k; do for v in 1 0 1 0; do
  NEMOCHONK_FUSE_AQ=$v $P /work/weights --text-file /work/build/$f.txt --gen 48 --mtp 3 --screen 0 --ctx 100000 --prefill-chunk 8192 --logits /tmp/cab.bin > /tmp/cab.txt 2>&1
  echo "$f fuse=$v $(grep -E '^prefill' /tmp/cab.txt) gen=$(grep '"gen"' /tmp/cab.txt | md5sum | cut -c1-8) logits=$(md5sum < /tmp/cab.bin | cut -c1-8)"
done; done

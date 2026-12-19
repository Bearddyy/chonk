#!/bin/sh
# Single-session MTP decode A/B: early-stopped drafts vs DRAFT_ALL, on the regress prompt and batch prompts p0..p3.
P=$(find /work/build/nc -name nemochonk_probe -type f | head -1)
T=1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,14137,5750,63427,1907,3223,10337,1032,2270,1063,4
for v in 0 1; do
  if [ $v = 1 ]; then export DRAFT_ALL=1; else unset DRAFT_ALL; fi
  $P /work/weights --tokens $T --gen 128 --mtp 3 --screen 0 --prefill-chunk 4096 2>&1 | grep -E "^decode|^mtp" | sed "s/^/all=$v reg /"
  for i in 0 1 2 3; do
    $P /work/weights --text-file /work/build/bprompts/p$i.txt --gen 128 --mtp 3 --screen 0 --ctx 16384 > /tmp/sab.txt 2>&1
    grep -E "^decode|^mtp" /tmp/sab.txt | sed "s/^/all=$v p$i /"
    grep '"gen"' /tmp/sab.txt | md5sum | cut -c1-8 | sed "s/^/all=$v p$i gen-md5 /"
  done
done

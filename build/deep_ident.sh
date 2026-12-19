#!/bin/sh
# Deep decode identity: current probe vs probe_old on the 65K haystack (indexer selection active), MTP 3.
P=$(find /work/build/nc -name nemochonk_probe -type f | head -1)
for B in $P /work/build/probe_old; do
  $B /work/weights --text-file /work/build/hay65k.txt --gen 96 --mtp 3 --screen 0 --ctx 100000 --prefill-chunk 8192 > /tmp/di.txt 2>&1
  grep -E "^decode|^mtp|^prefill" /tmp/di.txt
  grep '"gen"' /tmp/di.txt | md5sum | cut -c1-8
done

#!/bin/sh
# 6 x 16K prefill, NPU GEMM loop on for runs 2,4,6 (file /work/build/npu/bench/on); cool to 50C before each.
P=$(find /work/build/nc -name nemochonk_probe -type f | head -1)
for r in 1 2 3 4 5 6; do
  COOL_C=50 sh /work/build/cool.sh
  case $r in 2|4|6) touch /work/build/npu/bench/on;; *) rm -f /work/build/npu/bench/on;; esac
  echo "wall=$(date +%s.%N) start run $r npu=$([ -e /work/build/npu/bench/on ] && echo on || echo off)"
  $P /work/weights --text-file /work/build/hay16k.txt --gen 0 --ctx 40000 --prefill-chunk 4096 --no-mtp 2>&1 | grep -E "^prefill" | while IFS= read -r l; do echo "wall=$(date +%s.%N) $l"; done
done
rm -f /work/build/npu/bench/on; touch /work/build/npu/bench/stop

#!/bin/sh
# conc.sh NPU_SLEEP NPU_SECS GPU_SECS : NPU memcpy loop + GPU read stream concurrently
cd /home/dan/repos/chonk/build/npu
rm -f bench/npu.log bench/gpu.log
./run.sh ". /w/env.sh; cd /w/bench && python3 -u npuloop.py $1 $2 2>&1 | grep --line-buffered -v aiecc" > bench/npu.log 2>&1 &
NP=$!
for i in $(seq 120); do grep -q "NPU ready" bench/npu.log 2>/dev/null && break; sleep 0.5; done
/home/dan/repos/chonk/tools/nixc.sh "cd /work/ext/gufo && nix develop .#default -c /work/build/npu/bench/gstream $3 2>/dev/null" 2>/dev/null | grep --line-buffered "gpu read" > bench/gpu.log
wait $NP
echo "== GPU"; cat bench/gpu.log; echo "== NPU"; cat bench/npu.log

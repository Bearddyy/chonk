#!/bin/sh
# usage: run.sh "cmd"  -- XRT NPU container (MAP_LOCKED stripped via LD_PRELOAD: host memlock is 8 MB)
cd /home/dan/repos/chonk/build/npu
exec podman run --rm -i -v $PWD:/w -v $PWD/xrtdata:/root/.local/share/xrt --device /dev/accel/accel0 \
  -e LD_PRELOAD=/w/nolock.so -w /w chonk-npu:base sh -c "$1"

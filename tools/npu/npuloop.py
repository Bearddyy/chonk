import sys, time, numpy as np
sys.path.insert(0, "/w/src/mlir-aie/programming_examples/getting_started/00_memcpy")
import aie.iron as iron
from memcpy import my_memcpy
from aie.utils.benchmark import run_iters
length = 67108864
x = iron.arange(length, dtype=np.int32, device="npu"); y = iron.zeros_like(x)
run_iters(my_memcpy, x, y, size=length, xfr_dtype=np.int32, warmup=2, iters=2)
print("NPU ready", flush=True)
time.sleep(float(sys.argv[1]))
t0=time.time()
while time.time()-t0 < float(sys.argv[2]):
    b = run_iters(my_memcpy, x, y, size=length, xfr_dtype=np.int32, warmup=0, iters=50)
    print(f"wall={time.time():.2f} t+{time.time()-t0:5.2f} npu r+w {2*length*4/b.npu.avg_us/1e3:.1f} GB/s", flush=True)

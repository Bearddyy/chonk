import sys, numpy as np
sys.path.insert(0, "/w/src/mlir-aie/programming_examples/getting_started/00_memcpy")
import aie.iron as iron
from memcpy import my_memcpy
from aie.utils.benchmark import run_iters
for length in [int(a) for a in sys.argv[1:]]:
    x = iron.arange(length, dtype=np.int32, device="npu"); y = iron.zeros_like(x)
    b = run_iters(my_memcpy, x, y, size=length, xfr_dtype=np.int32, warmup=2, iters=20)
    mb = length*4/1e6
    print(f"len {mb:.0f} MB  npu avg {b.npu.avg_us:.0f} us min {b.npu.min_us:.0f}  r+w {2*length*4/b.npu.avg_us/1e3:.1f} GB/s (best {2*length*4/b.npu.min_us/1e3:.1f})", flush=True)
    assert (y.numpy() == x.numpy()).all()

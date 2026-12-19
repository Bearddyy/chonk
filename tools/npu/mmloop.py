# NPU int8 GEMM loop with wall-clock stamps: mmloop.py SECONDS [M K N]
import sys, time, argparse, numpy as np
sys.path.insert(0, "/w/src/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array")
import whole_array as W
import aie.iron as iron
from aie.utils.benchmark import run_iters
secs = float(sys.argv[1]); M, K, N = (int(x) for x in (sys.argv[2:5] or [4096, 3072, 3072]))
opts = W._make_argparser().parse_args(["--dev", "npu2", "--dtype_in", "i8", "--dtype_out", "i8", "-M", str(M), "-K", str(K), "-N", str(N),
                                      "-m", "64", "-k", "128", "-n", "64", "--n-aie-cols", "8"])
d = W.whole_array.specialize(**W._compile_kwargs(opts))
A, B, C = (iron.zeros(s, dtype=dt, device="npu") for s, dt in zip(W._buffer_shapes(opts), (np.int8, np.int8, np.int8)))
rng = np.random.default_rng(1)
A.numpy_view()[:] = rng.integers(-32, 32, size=A.numpy_view().shape, dtype=np.int8)
B.numpy_view()[:] = rng.integers(-32, 32, size=B.numpy_view().shape, dtype=np.int8)
run_iters(d, A, B, C, warmup=2, iters=2)
print("NPU ready", flush=True)
import os
while not os.path.exists("/w/bench/stop"):
    if not os.path.exists("/w/bench/on"): time.sleep(0.02); continue
    b = run_iters(d, A, B, C, warmup=0, iters=20)
    print(f"wall={time.time():.2f} npu gemm {2*M*K*N/b.npu.avg_us/1e6:.2f} TOPS", flush=True)

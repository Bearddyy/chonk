#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#include <cstdlib>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) *out = acc;
}
int main(int argc, char** argv) {
  double secs = argc > 1 ? atof(argv[1]) : 10; size_t bytes = 4ull << 30;
  uint4* p; unsigned* o; hipMalloc(&p, bytes); hipMalloc(&o, 4); hipMemset(p, 1, bytes);
  size_t n = bytes / 16; hipDeviceSynchronize();
  auto t0 = std::chrono::steady_clock::now(); auto tl = t0; double moved = 0;
  for (;;) {
    rd<<<40 * 32, 256>>>(p, n, o); hipDeviceSynchronize(); moved += bytes;
    auto t = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t - tl).count();
    if (dt >= 0.5) { printf("wall=%.2f t=%5.2f gpu read %.1f GB/s\n", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(), std::chrono::duration<double>(t - t0).count(), moved / dt / 1e9); fflush(stdout); moved = 0; tl = t; }
    if (std::chrono::duration<double>(t - t0).count() > secs) break;
  }
}

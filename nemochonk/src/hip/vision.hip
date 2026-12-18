// Pixtral vision encoder kernels (see vision_ops.hpp).
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "vision_ops.hpp"

namespace nemochonk::gpu {
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
#define LAUNCH_CHECK(name) Check(hipGetLastError(), name)

__device__ __forceinline__ float Bf(bf16 h) { return __uint_as_float(static_cast<std::uint32_t>(h) << 16); }
__device__ __forceinline__ bf16 ToBf(float f) {
  std::uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<bf16>(u >> 16);
}

using Frag = __attribute__((ext_vector_type(16))) short;
using Acc = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ Frag LoadFrag(const bf16* p) {
  union {
    Frag f;
    uint4 u[2];
  } v;
  v.u[0] = reinterpret_cast<const uint4*>(p)[0];
  v.u[1] = reinterpret_cast<const uint4*>(p)[1];
  return v.f;
}

// One block (4 waves) per (64-query tile, head): wave w owns queries q0 + 16w .. + 15 with its own online softmax.
// Keys stream in chunks of 64; each chunk's K rows and transposed V are staged in LDS once for all four waves
// (coalesced loads, a quarter of the K/V traffic of 16-query blocks). S = Q K^T on WMMA (bf16 operands), f32
// softmax (base 2: scores pre-scaled by log2 e), O = P V with P as bf16 hi + lo (about 16 mantissa bits).
constexpr int kVaKeys = 64, kVaD = 128, kVaQ = 64;
__global__ __launch_bounds__(128) void VisionAttnKernel(const bf16* q, const bf16* k, const bf16* v, int ld, int N,
                                                        float scale, bf16* out, int ldo) {
  constexpr int KLD = kVaD + 8, VLD = kVaKeys + 8, PLD = kVaKeys + 8;
  constexpr int KF = kVaKeys / 16, DF = kVaD / 16, KS = kVaD / 16;
  __shared__ __attribute__((aligned(16))) bf16 Ks[kVaKeys * KLD];
  __shared__ __attribute__((aligned(16))) bf16 Vt[kVaD * VLD];
  __shared__ __attribute__((aligned(16))) bf16 Ph[4][16 * PLD];
  __shared__ __attribute__((aligned(16))) bf16 Pl[4][16 * PLD];
  const int h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, sl = lane & 15, half = lane >> 4;
  const int q0 = blockIdx.x * kVaQ + w * 16;
  const std::size_t hoff = static_cast<std::size_t>(h) * kVaD;
  const float scale2 = scale * 1.4426950408889634f;
  // This wave's Q fragments (row sl of its 16 queries), zero past N.
  Frag qa[KS];
  {
    const int qr = q0 + sl;
#pragma unroll
    for (int st = 0; st < KS; ++st) {
      if (qr < N) qa[st] = LoadFrag(q + static_cast<std::size_t>(qr) * ld + hoff + st * 16);
      else qa[st] = Frag{};
    }
  }
  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) m[i] = -FLT_MAX, l[i] = 0.0f;
  Acc o[DF];
#pragma unroll
  for (int j = 0; j < DF; ++j) o[j] = Acc{};

  for (int c0 = 0; c0 < N; c0 += kVaKeys) {
    __syncthreads();
    // K rows: 64 keys x 16 uint4.
#pragma unroll
    for (int r = 0; r < kVaKeys * (kVaD / 8) / 128; ++r) {
      const int i = tid + r * 128, kr = i / (kVaD / 8), d8 = i % (kVaD / 8), key = c0 + kr;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (key < N) val = *reinterpret_cast<const uint4*>(k + static_cast<std::size_t>(key) * ld + hoff + d8 * 8);
      *reinterpret_cast<uint4*>(&Ks[kr * KLD + d8 * 8]) = val;
    }
    // V transposed: task = (key pair, 8-wide d group).
#pragma unroll
    for (int r = 0; r < (kVaKeys / 2) * (kVaD / 8) / 128; ++r) {
      const int i = tid + r * 128, kp = i % (kVaKeys / 2), d8 = i / (kVaKeys / 2);
      const int k0 = c0 + 2 * kp, k1 = k0 + 1;
      uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
      if (k0 < N) a = *reinterpret_cast<const uint4*>(v + static_cast<std::size_t>(k0) * ld + hoff + d8 * 8);
      if (k1 < N) b = *reinterpret_cast<const uint4*>(v + static_cast<std::size_t>(k1) * ld + hoff + d8 * 8);
      const std::uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int d = d8 * 8 + 2 * e;
        *reinterpret_cast<std::uint32_t*>(&Vt[d * VLD + 2 * kp]) = __builtin_amdgcn_perm(bv[e], av[e], 0x05040100u);
        *reinterpret_cast<std::uint32_t*>(&Vt[(d + 1) * VLD + 2 * kp]) = __builtin_amdgcn_perm(bv[e], av[e], 0x07060302u);
      }
    }
    __syncthreads();
    // S: 16 queries x 64 keys; sacc[j][i]: query 2i + half, key j * 16 + sl.
    Acc sacc[KF];
#pragma unroll
    for (int j = 0; j < KF; ++j) {
      sacc[j] = Acc{};
#pragma unroll
      for (int st = 0; st < KS; ++st)
        sacc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa[st], LoadFrag(&Ks[(j * 16 + sl) * KLD + st * 16]),
                                                               sacc[j]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float cm = -FLT_MAX;
#pragma unroll
      for (int j = 0; j < KF; ++j) {
        const bool valid = c0 + j * 16 + sl < N;
        sacc[j][i] = valid ? sacc[j][i] * scale2 : -FLT_MAX;
        cm = fmaxf(cm, sacc[j][i]);
      }
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) cm = fmaxf(cm, __shfl_xor(cm, o2, 32));
      const float mn = fmaxf(m[i], cm), alpha = exp2f(m[i] - mn);
      m[i] = mn;
      float sum = 0.0f;
      const int r = 2 * i + half;
#pragma unroll
      for (int j = 0; j < KF; ++j) {
        const bool valid = c0 + j * 16 + sl < N;
        const float pv = valid ? exp2f(sacc[j][i] - mn) : 0.0f;
        sum += pv;
        const bf16 hi = ToBf(pv);
        Ph[w][r * PLD + j * 16 + sl] = hi;
        Pl[w][r * PLD + j * 16 + sl] = ToBf(pv - Bf(hi));
      }
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
      l[i] = l[i] * alpha + sum;
#pragma unroll
      for (int jd = 0; jd < DF; ++jd) o[jd][i] *= alpha;
    }
    __syncthreads();  // P is wave-private; this orders its LDS writes before the reads below
#pragma unroll
    for (int st = 0; st < kVaKeys / 16; ++st) {
      const Frag ph = LoadFrag(&Ph[w][sl * PLD + st * 16]);
      const Frag pl = LoadFrag(&Pl[w][sl * PLD + st * 16]);
#pragma unroll
      for (int jd = 0; jd < DF; ++jd) {
        const Frag vb = LoadFrag(&Vt[(jd * 16 + sl) * VLD + st * 16]);
        o[jd] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ph, vb, o[jd]);
        o[jd] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pl, vb, o[jd]);
      }
    }
  }
#pragma unroll
  for (int jd = 0; jd < DF; ++jd)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 2 * i + half, d = jd * 16 + sl;
      if (q0 + r < N) out[static_cast<std::size_t>(q0 + r) * ldo + hoff + d] = ToBf(o[jd][i] / l[i]);
    }
}

__global__ void VisionRopeKernel(bf16* q, bf16* k, int ld, int H, const float2* cs) {
  const int n = blockIdx.x, i = threadIdx.x;  // i: head * 64 + pair
  if (i >= H * 64) return;
  const int hh = i / 64, p = i % 64;
  const float2 c = cs[static_cast<std::size_t>(n) * 64 + p];
  for (int which = 0; which < 2; ++which) {
    bf16* x = (which ? k : q) + static_cast<std::size_t>(n) * ld + hh * 128 + 2 * p;
    const float re = Bf(x[0]), im = Bf(x[1]);
    x[0] = ToBf(re * c.x - im * c.y);
    x[1] = ToBf(re * c.y + im * c.x);
  }
}

__global__ void VisionSwiGluKernel(const bf16* gu, int F, bf16* out) {
  const int n = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= F) return;
  const float g = Bf(gu[static_cast<std::size_t>(n) * 2 * F + i]);
  const float u = Bf(gu[static_cast<std::size_t>(n) * 2 * F + F + i]);
  out[static_cast<std::size_t>(n) * F + i] = ToBf(g / (1.0f + expf(-g)) * u);
}

__global__ void VisionAddKernel(float* h, const bf16* r, std::size_t count, bool init) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) h[i] = init ? Bf(r[i]) : h[i] + Bf(r[i]);
}

__global__ void VisionMergeKernel(const bf16* x, int Wg, int D, bf16* out) {
  const int t = blockIdx.y, W2 = Wg / 2;
  const int i = t / W2, j = t % W2;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < 4 * D; e += gridDim.x * blockDim.x) {
    const int d = e / 4, s = e % 4, dy = s / 2, dx = s % 2;
    out[static_cast<std::size_t>(t) * 4 * D + e] = x[static_cast<std::size_t>((2 * i + dy) * Wg + 2 * j + dx) * D + d];
  }
}

__global__ void VisionGeluKernel(bf16* x, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = Bf(x[i]);
  x[i] = ToBf(0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))));
}

__global__ void EmbedRowsKernel(const bf16* rows, const std::int32_t* pos, int pos0, int streams, int D, bf16* S) {
  const int r = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) return;
  const bf16 val = rows[static_cast<std::size_t>(r) * D + i];
  const std::size_t t = static_cast<std::size_t>(pos[r] - pos0);
  for (int j = 0; j < streams; ++j) S[(t * streams + j) * D + i] = val;
}

}  // namespace

void VisionAttention(const bf16* q, const bf16* k, const bf16* v, int ld, int N, int H, float scale, bf16* out,
                     int ldo, hipStream_t stream) {
  if (ld % 8 != 0 || ldo % 8 != 0) throw std::invalid_argument("VisionAttention: stride");
  VisionAttnKernel<<<dim3((N + kVaQ - 1) / kVaQ, H), 128, 0, stream>>>(q, k, v, ld, N, scale, out, ldo);
  LAUNCH_CHECK("VisionAttention");
}

void VisionRope(bf16* q, bf16* k, int ld, int N, int H, const float2* cs, hipStream_t stream) {
  if (H * 64 > 1024) throw std::invalid_argument("VisionRope: heads");
  VisionRopeKernel<<<N, H * 64, 0, stream>>>(q, k, ld, H, cs);
  LAUNCH_CHECK("VisionRope");
}

void VisionSwiGlu(const bf16* gu, int N, int F, bf16* out, hipStream_t stream) {
  VisionSwiGluKernel<<<dim3((F + 255) / 256, N), 256, 0, stream>>>(gu, F, out);
  LAUNCH_CHECK("VisionSwiGlu");
}

void VisionAdd(float* h, const bf16* r, std::size_t count, bool init, hipStream_t stream) {
  VisionAddKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(h, r, count, init);
  LAUNCH_CHECK("VisionAdd");
}

void VisionMerge(const bf16* x, int Hg, int Wg, int D, bf16* out, hipStream_t stream) {
  if (Hg % 2 || Wg % 2) throw std::invalid_argument("VisionMerge: odd grid");
  VisionMergeKernel<<<dim3((4 * D + 255) / 256, (Hg / 2) * (Wg / 2)), 256, 0, stream>>>(x, Wg, D, out);
  LAUNCH_CHECK("VisionMerge");
}

void VisionGeluTanh(bf16* x, std::size_t count, hipStream_t stream) {
  VisionGeluKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(x, count);
  LAUNCH_CHECK("VisionGeluTanh");
}

void EmbedRows(const bf16* rows, const std::int32_t* pos, int count, int pos0, int streams, int D, bf16* S,
               hipStream_t stream) {
  if (count <= 0) return;
  EmbedRowsKernel<<<dim3((D + 255) / 256, count), 256, 0, stream>>>(rows, pos, pos0, streams, D, S);
  LAUNCH_CHECK("EmbedRows");
}

}  // namespace nemochonk::gpu

// NemoChonk device operators: first, correctness-oriented versions (stage 5). Rounding points follow the
// CPU reference (ref/nemochonk_ref.py), which follows Mistral's stack.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ops.hpp"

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
__device__ __forceinline__ float RoundBf(float f) { return Bf(ToBf(f)); }

// E8M0 scale 2^(e-127).
__device__ __forceinline__ float E8m0(std::uint32_t e) {
  return e ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}
// E4M3 (fn) code to float.
__device__ __forceinline__ float Fp8(std::uint32_t b) {
  const std::uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
  const float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
  return (b & 0x80u) ? -v : v;
}
__constant__ float kFp4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Round to the nearest E4M3 value, ties to even; |x| <= 448.
__device__ __forceinline__ float RoundE4m3(float x) {
  const float ax = fabsf(x);
  float r;
  if (ax < 0.015625f) {
    r = rintf(ax * 512.0f) * (1.0f / 512.0f);
  } else {
    const int e = static_cast<int>(__float_as_uint(ax) >> 23) - 127;
    const float step = __uint_as_float(static_cast<std::uint32_t>(e - 3 + 127) << 23);
    const float inv = __uint_as_float(static_cast<std::uint32_t>(127 + 3 - e) << 23);  // exact: powers of two
    r = rintf(ax * inv) * step;
  }
  return copysignf(r, x);
}
// Code of an E4M3-representable value.
__device__ __forceinline__ std::uint8_t EncodeE4m3(float r) {
  const std::uint32_t sign = (__float_as_uint(r) >> 31) << 7;
  const float ar = fabsf(r);
  if (ar == 0.0f) return static_cast<std::uint8_t>(sign);
  if (ar < 0.015625f) return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>(ar * 512.0f));
  const std::uint32_t b = __float_as_uint(ar);
  const std::uint32_t e = (b >> 23) - 127 + 7, m = (b >> 20) & 7u;
  return static_cast<std::uint8_t>(sign | (e << 3) | m);
}
// amax/448 rounded up to a power of two (sparse_mqa_fp8_cache; also 2^ceil(log2 x) for normal x).
__device__ __forceinline__ float Pow2Ceil(float s) {
  return __uint_as_float((__float_as_uint(s) + 0x7FFFFFu) & 0x7F800000u);
}

// Mistral's dynamic MXFP8 of one 32-group, in place (wide_residual._rms_norm_store).
__device__ __forceinline__ void FakeMxfp8(float* v) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const std::uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const std::uint32_t exponent = (bits >> 23) & 0xFFu, mantissa = bits & 0x7FFFFFu;
  const std::uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  std::uint32_t e8m0 = exponent + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  const float inv = e8m0 == 0u ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  const float scale = __uint_as_float(e8m0 << 23);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float q = RoundE4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f));
    v[i] = RoundBf(q * scale);
  }
}

// FakeMxfp8 of one element whose 32-group is spread one element per lane over a whole wave.
__device__ __forceinline__ float WaveMax(float v);
__device__ __forceinline__ float QuantLane(float v) {
  const float amax = WaveMax(fabsf(v));
  const std::uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const std::uint32_t exponent = (bits >> 23) & 0xFFu, mantissa = bits & 0x7FFFFFu;
  const std::uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  std::uint32_t e8m0 = exponent + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  const float inv = e8m0 == 0u ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  const float scale = __uint_as_float(e8m0 << 23);
  return RoundBf(RoundE4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)) * scale);
}

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}
__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}
// Block-wide sum for blockDim.x <= 1024; every thread gets the result.
__device__ float BlockSum(float v, float* scratch /*32*/) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
  v = WaveSum(v);
  __syncthreads();
  if (lane == 0) scratch[wave] = v;
  __syncthreads();
  float s = 0.0f;
  for (int i = 0; i < waves; ++i) s += scratch[i];
  return s;
}
__device__ float BlockMax(float v, float* scratch) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
  v = WaveMax(v);
  __syncthreads();
  if (lane == 0) scratch[wave] = v;
  __syncthreads();
  float s = -FLT_MAX;
  for (int i = 0; i < waves; ++i) s = fmaxf(s, scratch[i]);
  return s;
}

__device__ __forceinline__ void LoadBf16x32(const bf16* p, float* v) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 u = q[i];
    const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[i * 8 + j * 2] = __uint_as_float(w[j] << 16);
      v[i * 8 + j * 2 + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
  }
}

// Decodes group g of row `row` into w[32] (unscaled) and returns its scale.
template <Fmt F>
__device__ __forceinline__ float DecodeGroup(const char* wb, const char* sb, int row, int k, int g, float* w) {
  if constexpr (F == Fmt::kBf16) {
    LoadBf16x32(reinterpret_cast<const bf16*>(wb) + static_cast<std::size_t>(row) * k + g * 32, w);
    return 1.0f;
  } else if constexpr (F == Fmt::kQ8) {
    const uint4* q = reinterpret_cast<const uint4*>(wb + static_cast<std::size_t>(row) * k + g * 32);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 u = q[i];
      const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int b = 0; b < 4; ++b)
          w[i * 16 + j * 4 + b] = static_cast<float>(static_cast<std::int8_t>((x[j] >> (8 * b)) & 0xFFu));
    }
    const __half d = reinterpret_cast<const __half*>(sb)[static_cast<std::size_t>(row) * (k / 32) + g];
    return __half2float(d);
  } else if constexpr (F == Fmt::kFp8) {
    const uint4* q = reinterpret_cast<const uint4*>(wb + static_cast<std::size_t>(row) * k + g * 32);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 u = q[i];
      const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int b = 0; b < 4; ++b) w[i * 16 + j * 4 + b] = Fp8((x[j] >> (8 * b)) & 0xFFu);
    }
    return E8m0(static_cast<std::uint8_t>(sb[static_cast<std::size_t>(row) * (k / 32) + g]));
  } else {
    const uint4 u = *reinterpret_cast<const uint4*>(wb + static_cast<std::size_t>(row) * (k / 2) + g * 16);
    const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const std::uint32_t byte = (x[j] >> (8 * b)) & 0xFFu;
        w[j * 8 + b * 2] = kFp4[byte & 0xFu];
        w[j * 8 + b * 2 + 1] = kFp4[byte >> 4];
      }
    return E8m0(static_cast<std::uint8_t>(sb[static_cast<std::size_t>(row) * (k / 32) + g]));
  }
}

__device__ __forceinline__ void Store(const GemvArgs& a, std::size_t index, float v) {
  switch (a.epi) {
    case Epi::kF32:
      static_cast<float*>(a.out)[index] = v;
      return;
    case Epi::kBf16:
      static_cast<bf16*>(a.out)[index] = ToBf(v);
      return;
    case Epi::kRelu2Dense: {
      const float c = 16.0f * tanhf(RoundBf(v) / 16.0f);
      const float r = fmaxf(c, 0.0f);
      static_cast<bf16*>(a.out)[index] = ToBf(r * r);
      return;
    }
    case Epi::kRelu2Expert: {
      const float c = RoundBf(16.0f * tanhf(RoundBf(v) / 16.0f));
      const float r = fmaxf(c, 0.0f);
      static_cast<bf16*>(a.out)[index] = ToBf(r * r);
      return;
    }
  }
}

// Reference GEMV (first version, kept for tests): one wave per output row; lanes stride over the row's groups.
template <Fmt F, int T>
__global__ __launch_bounds__(256) void GemvRefKernel(GemvArgs a) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= a.m.n) return;
  const char* wb = static_cast<const char*>(a.m.w);
  const char* sb = static_cast<const char*>(a.m.s);
  const bf16* x = a.x;
  std::size_t out_row = 0;
  int tokens = a.tokens;
  if (a.m.experts) {
    const int slot = blockIdx.y;
    const std::size_t e = static_cast<std::size_t>(a.ids[slot]);
    wb += e * a.m.w_stride;
    sb += e * a.m.s_stride;
    x += static_cast<std::size_t>(slot / a.x_div) * a.ldx;
    out_row = static_cast<std::size_t>(slot);
    tokens = 1;
  }
  const int k = a.m.k, groups = k / 32;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;
  for (int g = lane; g < groups; g += 32) {
    float w[32];
    const float scale = DecodeGroup<F>(wb, sb, row, k, g, w);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < tokens) {
        float xv[32];
        LoadBf16x32(x + static_cast<std::size_t>(t) * a.ldx + g * 32, xv);
        if (a.act_quant) FakeMxfp8(xv);
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) d = fmaf(w[i], xv[i], d);
        acc[t] = fmaf(d, scale, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = WaveSum(acc[t]);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      if (t < tokens) Store(a, (out_row + t) * a.ldo + row, acc[t]);
  }
}

template <Fmt F>
void GemvRefFmt(const GemvArgs& a, hipStream_t stream) {
  const dim3 block(256);
  if (a.m.experts) {
    const dim3 grid((a.m.n + 7) / 8, a.slots);
    GemvRefKernel<F, 1><<<grid, block, 0, stream>>>(a);
    return;
  }
  const dim3 grid((a.m.n + 7) / 8);
  if (a.tokens <= 1) GemvRefKernel<F, 1><<<grid, block, 0, stream>>>(a);
  else if (a.tokens <= 2) GemvRefKernel<F, 2><<<grid, block, 0, stream>>>(a);
  else if (a.tokens <= 4) GemvRefKernel<F, 4><<<grid, block, 0, stream>>>(a);
  else GemvRefKernel<F, 8><<<grid, block, 0, stream>>>(a);
}

// ---------------------------------------------------------------- decode GEMV

using H2 = __attribute__((ext_vector_type(2))) _Float16;
__device__ __forceinline__ float Lo(std::uint32_t h) { return static_cast<float>(__builtin_bit_cast(H2, h).x); }
__device__ __forceinline__ float Hi(std::uint32_t h) { return static_cast<float>(__builtin_bit_cast(H2, h).y); }

// Raw 32-group of one row (weights + scale), loaded before any use so a lane has U*R loads in flight.
template <Fmt F>
struct Raw {
  uint4 q[F == Fmt::kBf16 ? 4 : F == Fmt::kFp4 ? 1 : 2];
  std::uint32_t s;
};

template <Fmt F>
__device__ __forceinline__ Raw<F> LoadRaw(const char* wrow, const char* srow, int g) {
  Raw<F> r;
  constexpr int n = sizeof(r.q) / sizeof(uint4);
  const uint4* q = reinterpret_cast<const uint4*>(wrow) + g * n;
#pragma unroll
  for (int i = 0; i < n; ++i) r.q[i] = q[i];
  if constexpr (F == Fmt::kQ8) r.s = reinterpret_cast<const std::uint16_t*>(srow)[g];
  else if constexpr (F != Fmt::kBf16) r.s = static_cast<std::uint8_t>(srow[g]);
  else r.s = 0;
  return r;
}

// Dot of a raw group with x (32 floats); returns the scaled partial.
template <Fmt F>
__device__ __forceinline__ float RawDot(const Raw<F>& r, const float* xv) {
  float d = 0.0f;
  if constexpr (F == Fmt::kBf16) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t w[4] = {r.q[i].x, r.q[i].y, r.q[i].z, r.q[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        d = fmaf(__uint_as_float(w[j] << 16), xv[i * 8 + j * 2], d);
        d = fmaf(__uint_as_float(w[j] & 0xFFFF0000u), xv[i * 8 + j * 2 + 1], d);
      }
    }
    return d;
  } else if constexpr (F == Fmt::kQ8) {
    const std::uint32_t w[8] = {r.q[0].x, r.q[0].y, r.q[0].z, r.q[0].w, r.q[1].x, r.q[1].y, r.q[1].z, r.q[1].w};
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b)
        d = fmaf(static_cast<float>(static_cast<std::int32_t>(w[j] << (24 - 8 * b)) >> 24), xv[j * 4 + b], d);
    return d * Lo(r.s);
  } else if constexpr (F == Fmt::kFp8) {
    // E4M3 -> f16 bits: sign to bit 15, exponent|mantissa to bits 7..13; the f16 value is 2^-8 of the E4M3 value
    // (subnormals included).
    const std::uint32_t w[8] = {r.q[0].x, r.q[0].y, r.q[0].z, r.q[0].w, r.q[1].x, r.q[1].y, r.q[1].z, r.q[1].w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint32_t lo = (w[j] & 0xFFu) | ((w[j] & 0xFF00u) << 8);
      const std::uint32_t hi = ((w[j] >> 16) & 0xFFu) | ((w[j] >> 8) & 0xFF0000u);
      const std::uint32_t hl = ((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7);
      const std::uint32_t hh = ((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7);
      d = fmaf(Lo(hl), xv[j * 4 + 0], d);
      d = fmaf(Hi(hl), xv[j * 4 + 1], d);
      d = fmaf(Lo(hh), xv[j * 4 + 2], d);
      d = fmaf(Hi(hh), xv[j * 4 + 3], d);
    }
    return d * 256.0f * E8m0(r.s);
  } else {
    // E2M1 -> f16 bits: sign to bit 15, exponent|mantissa to bits 9..11; the f16 value is 2^-14 of the E2M1 value.
    const std::uint32_t w[4] = {r.q[0].x, r.q[0].y, r.q[0].z, r.q[0].w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const std::uint32_t byte = (w[j] >> (8 * b)) & 0xFFu;
        const std::uint32_t t = (byte & 0xFu) | ((byte & 0xF0u) << 12);
        const std::uint32_t h = ((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9);
        d = fmaf(Lo(h), xv[j * 8 + b * 2], d);
        d = fmaf(Hi(h), xv[j * 8 + b * 2 + 1], d);
      }
    return d * 16384.0f * E8m0(r.s);
  }
}

__device__ __forceinline__ std::size_t RowBytes(Fmt f, int k) {
  return f == Fmt::kBf16 ? static_cast<std::size_t>(k) * 2 : f == Fmt::kFp4 ? k / 2 : k;
}

// Block = 8 waves, each R consecutive output rows. Lanes stride over 32-element groups, U groups per step with all
// U*R weight loads issued first. x is read through the cache (shared by the R rows); activation quantisation, if
// any, has already been applied (Gemv runs ActQuant first).
//
// S > 1 splits each row's groups over S waves of the block (for few, long rows), summed in order through LDS.
template <Fmt F, int T, int R, int U, int S>
__device__ __forceinline__ void GemvBody(const GemvArgs& a, int bx) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int sub = wave % S;
  const int row0 = (bx * (8 / S) + wave / S) * R;
  if constexpr (S == 1) {
    if (row0 >= a.m.n) return;
  }
  const char* wb = static_cast<const char*>(a.m.w);
  const char* sb = static_cast<const char*>(a.m.s);
  const bf16* x = a.x;
  std::size_t out_row = 0;
  int tokens = a.tokens;
  if (a.m.experts) {
    const int slot = blockIdx.y;
    const std::size_t e = static_cast<std::size_t>(a.ids[slot]);
    wb += e * a.m.w_stride;
    sb += e * a.m.s_stride;
    x += static_cast<std::size_t>(slot / a.x_div) * a.ldx;
    out_row = static_cast<std::size_t>(slot);
    tokens = 1;
  }
  const int k = a.m.k, groups = k / 32;
  const std::size_t rb = RowBytes(F, k), sbytes = F == Fmt::kQ8 ? 2 * groups : groups;
  const char* wr[R];
  const char* sr[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = min(row0 + r, a.m.n - 1);
    wr[r] = wb + static_cast<std::size_t>(row) * rb;
    sr[r] = sb + static_cast<std::size_t>(row) * sbytes;
  }
  float acc[R][T];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
  for (int g0 = lane + 32 * sub; g0 < groups; g0 += 32 * S * U) {
    Raw<F> raw[U][R];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = min(g0 + 32 * S * u, groups - 1);
#pragma unroll
      for (int r = 0; r < R; ++r) raw[u][r] = LoadRaw<F>(wr[r], sr[r], g);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = g0 + 32 * S * u;
      if (g >= groups) break;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if (t < tokens) {
          float xv[32];
          LoadBf16x32(x + static_cast<std::size_t>(t) * a.ldx + g * 32, xv);
#pragma unroll
          for (int r = 0; r < R; ++r) acc[r][t] += RawDot<F>(raw[u][r], xv);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[r][t] = WaveSum(acc[r][t]);
  if constexpr (S > 1) {
    __shared__ float part[8][R * T];
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) part[wave][r * T + t] = acc[r][t];
    }
    __syncthreads();
    if (sub != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int j = 1; j < S; ++j) acc[r][t] += part[wave + j][r * T + t];
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (row0 + r >= a.m.n) break;
#pragma unroll
      for (int t = 0; t < T; ++t)
        if (t < tokens) Store(a, (out_row + t) * a.ldo + row0 + r, acc[r][t]);
    }
  }
}

template <Fmt F, int T, int R, int U, int S>
__global__ __launch_bounds__(256) void GemvKernel(GemvArgs a) {
  GemvBody<F, T, R, U, S>(a, blockIdx.x);
}

// Two one-token projections of the same x in one launch: blocks [0, nb1) compute a1, the rest a2.
template <Fmt F1, Fmt F2>
__global__ __launch_bounds__(256) void GemvPairKernel(GemvArgs a1, GemvArgs a2, int nb1) {
  if (static_cast<int>(blockIdx.x) < nb1) GemvBody<F1, 1, 1, 1, 1>(a1, blockIdx.x);
  else GemvBody<F2, 1, 1, 1, 1>(a2, blockIdx.x - nb1);
}

template <Fmt F1>
void GemvPairF(const GemvArgs& a1, const GemvArgs& a2, hipStream_t stream) {
  const int nb1 = (a1.m.n + 7) / 8, nb2 = (a2.m.n + 7) / 8;
  const dim3 grid(nb1 + nb2);
  switch (a2.m.fmt) {
    case Fmt::kBf16: GemvPairKernel<F1, Fmt::kBf16><<<grid, 256, 0, stream>>>(a1, a2, nb1); break;
    case Fmt::kQ8: GemvPairKernel<F1, Fmt::kQ8><<<grid, 256, 0, stream>>>(a1, a2, nb1); break;
    case Fmt::kFp8: GemvPairKernel<F1, Fmt::kFp8><<<grid, 256, 0, stream>>>(a1, a2, nb1); break;
    case Fmt::kFp4: GemvPairKernel<F1, Fmt::kFp4><<<grid, 256, 0, stream>>>(a1, a2, nb1); break;
  }
}

int g_tune_r = 0, g_tune_u = 0, g_tune_s = 0;

template <Fmt F, int T, int R, int U, int S>
void GemvLaunch(const GemvArgs& a, hipStream_t stream) {
  const int slots = a.m.experts ? a.slots : 1;
  constexpr int rows_per_block = 8 / S * R;
  const dim3 grid((a.m.n + rows_per_block - 1) / rows_per_block, slots);
  GemvKernel<F, T, R, U, S><<<grid, 256, 0, stream>>>(a);
}

template <Fmt F, int T, int R, int U>
void GemvS(const GemvArgs& a, int s, hipStream_t stream) {
  if (s >= 4) GemvLaunch<F, T, R, U, 4>(a, stream);
  else if (s >= 2) GemvLaunch<F, T, R, U, 2>(a, stream);
  else GemvLaunch<F, T, R, U, 1>(a, stream);
}

template <Fmt F, int T, int R>
void GemvU(const GemvArgs& a, int u, int s, hipStream_t stream) {
  if (u >= 4) GemvS<F, T, R, 4>(a, s, stream);
  else if (u >= 2) GemvS<F, T, R, 2>(a, s, stream);
  else GemvS<F, T, R, 1>(a, s, stream);
}

template <Fmt F, int T>
void GemvRows(const GemvArgs& a, hipStream_t stream) {
  const int groups = a.m.k / 32;
  const long rows = static_cast<long>(a.m.n) * (a.m.experts ? a.slots : 1);
  // Tuned with nemochonk_gemv_bench (cold weights, gfx1151): short rows (< 32 groups, lanes idle) take two rows
  // per wave; long rows (>= 128 groups) four groups in flight per lane, or, when rows are few, split over four waves;
  // several tokens two rows, one group.
  int r = 1, u = 1, s = 1;
  if (T > 1) r = 2;
  else if (groups < 32) r = 2;
  else if (groups >= 128) {
    if (rows < 6144) s = 4;
    else u = 4;
  }
  if (g_tune_r) r = g_tune_r;
  if (g_tune_u) u = g_tune_u;
  if (g_tune_s) s = g_tune_s;
  if (r >= 4) GemvU<F, T, 4>(a, u, s, stream);
  else if (r >= 2) GemvU<F, T, 2>(a, u, s, stream);
  else GemvU<F, T, 1>(a, u, s, stream);
}

template <Fmt F>
void GemvFmt(const GemvArgs& a, hipStream_t stream) {
  if (a.m.experts || a.tokens <= 1) GemvRows<F, 1>(a, stream);
  else if (a.tokens <= 2) GemvRows<F, 2>(a, stream);
  else if (a.tokens <= 4) GemvRows<F, 4>(a, stream);
  else GemvRows<F, 8>(a, stream);
}

// ---------------------------------------------------------------- prefill GEMM (WMMA)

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

// BF16 bits of a float that is exactly representable in BF16.
__device__ __forceinline__ short ExactBf(float f) { return static_cast<short>(__float_as_uint(f) >> 16); }

// 16 weights of column (output channel) c, K step ks, as a WMMA fragment. FP8/FP4 fold their power-of-two scale.
template <Fmt F>
__device__ __forceinline__ Frag LoadWeights(const char* wb, const char* sb, int c, int k, int ks) {
  Frag f;
  if constexpr (F == Fmt::kBf16) {
    return LoadFrag(reinterpret_cast<const bf16*>(wb) + static_cast<std::size_t>(c) * k + ks * 16);
  } else if constexpr (F == Fmt::kQ8) {
    const uint4 u = *reinterpret_cast<const uint4*>(wb + static_cast<std::size_t>(c) * k + ks * 16);
    const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b)
        f[j * 4 + b] = ExactBf(static_cast<float>(static_cast<std::int8_t>((x[j] >> (8 * b)) & 0xFFu)));
    return f;
  } else if constexpr (F == Fmt::kFp8) {
    const float scale = E8m0(static_cast<std::uint8_t>(sb[static_cast<std::size_t>(c) * (k / 32) + ks / 2]));
    const uint4 u = *reinterpret_cast<const uint4*>(wb + static_cast<std::size_t>(c) * k + ks * 16);
    const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b) f[j * 4 + b] = ExactBf(Fp8((x[j] >> (8 * b)) & 0xFFu) * scale);
    return f;
  } else {
    const float scale = E8m0(static_cast<std::uint8_t>(sb[static_cast<std::size_t>(c) * (k / 32) + ks / 2]));
    const uint2 u = *reinterpret_cast<const uint2*>(wb + static_cast<std::size_t>(c) * (k / 2) + ks * 8);
    const std::uint32_t x[2] = {u.x, u.y};
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const std::uint32_t byte = (x[j] >> (8 * b)) & 0xFFu;
        f[j * 8 + b * 2] = ExactBf(kFp4[byte & 0xFu] * scale);
        f[j * 8 + b * 2 + 1] = ExactBf(kFp4[byte >> 4] * scale);
      }
    return f;
  }
}

__device__ __forceinline__ void StoreOut(Epi epi, void* out, std::size_t index, float v) {
  switch (epi) {
    case Epi::kF32:
      static_cast<float*>(out)[index] = v;
      return;
    case Epi::kBf16:
      static_cast<bf16*>(out)[index] = ToBf(v);
      return;
    case Epi::kRelu2Dense: {
      const float c = 16.0f * tanhf(RoundBf(v) / 16.0f);
      const float r = fmaxf(c, 0.0f);
      static_cast<bf16*>(out)[index] = ToBf(r * r);
      return;
    }
    case Epi::kRelu2Expert: {
      const float c = RoundBf(16.0f * tanhf(RoundBf(v) / 16.0f));
      const float r = fmaxf(c, 0.0f);
      static_cast<bf16*>(out)[index] = ToBf(r * r);
      return;
    }
  }
}

// Block: NW waves over output channels, each WN fragments of 16 channels; all waves share WT fragments of 16 rows
// (tokens or expert slots). WMMA operand a = activations (rows), b = weights (channels): accumulator element l of
// lane holds row 2l + lane/16, channel lane%16.
template <Fmt F, int WT, int WN, int NW, bool Expert>
__global__ __launch_bounds__(NW * 32) void GemmKernel(GemmArgs a) {
  constexpr int RowsPerBlock = WT * 16, ColsPerBlock = NW * WN * 16;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, sl = lane & 15;
  const char* wb = static_cast<const char*>(a.m.w);
  const char* sb = static_cast<const char*>(a.m.s);
  int rows, first;
  std::int32_t base = 0;
  if constexpr (Expert) {
    if (static_cast<int>(blockIdx.x) >= *a.work_count) return;
    const ExpertWork w = a.work[blockIdx.x];
    wb += static_cast<std::size_t>(w.expert) * a.m.w_stride;
    sb += static_cast<std::size_t>(w.expert) * a.m.s_stride;
    rows = w.count;
    first = 0;
    base = w.first;
  } else {
    rows = a.tokens;
    first = blockIdx.x * RowsPerBlock;
  }
  const int n = a.m.n, k = a.m.k;
  const int c0 = blockIdx.y * ColsPerBlock + wave * WN * 16;
  // Source rows of this lane's a-fragments.
  const bf16* xr[WT];
#pragma unroll
  for (int i = 0; i < WT; ++i) {
    const int r = min(first + i * 16 + sl, rows - 1);
    std::int32_t src = r;
    if constexpr (Expert) src = a.order[base + r] / a.x_div;
    xr[i] = a.x + static_cast<std::size_t>(src) * a.ldx;
  }
  int cw[WN];
#pragma unroll
  for (int j = 0; j < WN; ++j) cw[j] = min(c0 + j * 16 + sl, n - 1);
  Acc acc[WT][WN];
#pragma unroll
  for (int i = 0; i < WT; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = Acc{};
  const int groups = k / 32;
  for (int g = 0; g < groups; ++g) {
    Acc part[WT][WN];
    if constexpr (F == Fmt::kQ8) {
#pragma unroll
      for (int i = 0; i < WT; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j) part[i][j] = Acc{};
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int ks = g * 2 + h;
      Frag xa[WT], wf[WN];
#pragma unroll
      for (int i = 0; i < WT; ++i) xa[i] = LoadFrag(xr[i] + ks * 16);
#pragma unroll
      for (int j = 0; j < WN; ++j) wf[j] = LoadWeights<F>(wb, sb, cw[j], k, ks);
#pragma unroll
      for (int i = 0; i < WT; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j) {
          if constexpr (F == Fmt::kQ8)
            part[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xa[i], wf[j], part[i][j]);
          else
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xa[i], wf[j], acc[i][j]);
        }
    }
    if constexpr (F == Fmt::kQ8) {
#pragma unroll
      for (int j = 0; j < WN; ++j) {
        const float d = __half2float(reinterpret_cast<const __half*>(sb)[static_cast<std::size_t>(cw[j]) * groups + g]);
#pragma unroll
        for (int i = 0; i < WT; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) acc[i][j][l] = fmaf(part[i][j][l], d, acc[i][j][l]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < WT; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int c = c0 + j * 16 + sl;
      if (c >= n) continue;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int r = first + i * 16 + 2 * l + (lane >> 4);
        if (r >= rows) continue;
        std::size_t out_row = static_cast<std::size_t>(r);
        if constexpr (Expert) out_row = static_cast<std::size_t>(a.order[base + r]);
        StoreOut(a.epi, a.out, out_row * a.ldo + c, acc[i][j][l]);
      }
    }
}

template <Fmt F>
void GemmFmt(const GemmArgs& a, hipStream_t stream) {
  if (a.m.experts) {
    constexpr int WT = kExpertTile / 16, WN = 4, NW = 4;
    const dim3 grid(a.max_work, (a.m.n + NW * WN * 16 - 1) / (NW * WN * 16));
    GemmKernel<F, WT, WN, NW, true><<<grid, NW * 32, 0, stream>>>(a);
    return;
  }
  constexpr int WT = 4, WN = 2, NW = 4;
  const dim3 grid((a.tokens + WT * 16 - 1) / (WT * 16), (a.m.n + NW * WN * 16 - 1) / (NW * WN * 16));
  GemmKernel<F, WT, WN, NW, false><<<grid, NW * 32, 0, stream>>>(a);
}

// One block: count slots per expert, lay out work items, scatter slots into expert order.
__global__ __launch_bounds__(1024) void ExpertPlanKernel(const std::int32_t* ids, int slots, int experts,
                                                         std::int32_t* order, ExpertWork* work,
                                                         std::int32_t* work_count) {
  __shared__ int count[1024], cursor[1024];
  for (int e = threadIdx.x; e < experts; e += blockDim.x) count[e] = 0;
  __syncthreads();
  for (int s = threadIdx.x; s < slots; s += blockDim.x) atomicAdd(&count[ids[s]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int offset = 0, items = 0;
    for (int e = 0; e < experts; ++e) {
      cursor[e] = offset;
      for (int f = 0; f < count[e]; f += kExpertTile)
        work[items++] = ExpertWork{e, offset + f, min(kExpertTile, count[e] - f), 0};
      offset += count[e];
    }
    *work_count = items;
  }
  __syncthreads();
  for (int s = threadIdx.x; s < slots; s += blockDim.x) order[atomicAdd(&cursor[ids[s]], 1)] = s;
}

__global__ void ActQuantKernel(const bf16* x, int ldx, int k, bf16* out, int ldo) {
  const int t = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= k / 32) return;
  float v[32];
  LoadBf16x32(x + static_cast<std::size_t>(t) * ldx + g * 32, v);
  FakeMxfp8(v);
  bf16* o = out + static_cast<std::size_t>(t) * ldo + g * 32;
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = ToBf(v[i]);
}

// ---------------------------------------------------------------- residual streams

// One block per row; each thread keeps its kWidePer mixed values in registers (D <= 1024 * kWidePer).
constexpr int kWidePer = 4;
__global__ __launch_bounds__(1024) void WideReadKernel(const bf16* S, int streams, int D, const float* f,
                                                       const bf16* w, float eps, bf16* out) {
#pragma clang fp contract(off)  // the reference's rounding: no FMA in residual reads/writes
  __shared__ float scratch[32];
  const int t = blockIdx.x;
  const bf16* s = S + static_cast<std::size_t>(t) * streams * D;
  float m[kWidePer];
  float ss = 0.0f;
#pragma unroll
  for (int p = 0; p < kWidePer; ++p) {
    const int i = threadIdx.x + p * blockDim.x;
    m[p] = 0.0f;
    if (i < D) {
      for (int j = 0; j < streams; ++j) m[p] += Bf(s[j * D + i]) * f[j];
      m[p] = RoundBf(m[p]);
      ss += m[p] * m[p];
    }
  }
  const float r = rsqrtf(BlockSum(ss, scratch) / static_cast<float>(D) + eps);
#pragma unroll
  for (int p = 0; p < kWidePer; ++p) {
    const int i = threadIdx.x + p * blockDim.x;
    if (i < D) out[static_cast<std::size_t>(t) * D + i] = ToBf(m[p] * r * Bf(w[i]));
  }
}
__global__ void WideWriteKernel(bf16* S, int streams, int D, const bf16* u, const bf16* u2, const float* ret,
                                const float* wr) {
#pragma clang fp contract(off)  // the reference's rounding: no FMA in residual reads/writes
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) return;
  float uv = Bf(u[static_cast<std::size_t>(t) * D + i]);
  if (u2) uv += Bf(u2[static_cast<std::size_t>(t) * D + i]);
  bf16* s = S + static_cast<std::size_t>(t) * streams * D;
  for (int j = 0; j < streams; ++j) s[j * D + i] = ToBf(Bf(s[j * D + i]) * ret[j] + uv * wr[j]);
}

// WideWrite then up to two WideReads of the updated streams, one block per row, values kept in registers.
__global__ __launch_bounds__(1024) void WideStepKernel(WideStepArgs a) {
#pragma clang fp contract(off)  // the reference's rounding: no FMA in residual reads/writes
  __shared__ float scratch[32];
  const int t = blockIdx.x, D = a.D, NS = a.streams;
  bf16* s = a.S + static_cast<std::size_t>(t) * NS * D;
  float v[kWidePer][kMaxStreams];
#pragma unroll
  for (int p = 0; p < kWidePer; ++p) {
    const int i = threadIdx.x + p * blockDim.x;
    if (i >= D) continue;
    float uv = 0.0f;
    if (a.u) {
      uv = Bf(a.u[static_cast<std::size_t>(t) * D + i]);
      if (a.u2) uv += Bf(a.u2[static_cast<std::size_t>(t) * D + i]);
    }
#pragma unroll
    for (int j = 0; j < kMaxStreams; ++j) {
      if (j >= NS) break;
      float x = Bf(s[j * D + i]);
      if (a.u) {
        const bf16 h = ToBf(x * a.ret[j] + uv * a.wr[j]);
        s[j * D + i] = h;
        x = Bf(h);
      }
      v[p][j] = x;
    }
  }
  for (int r = 0; r < a.reads; ++r) {
    const WideOut& o = a.out[r];
    float m[kWidePer];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < kWidePer; ++p) {
      const int i = threadIdx.x + p * blockDim.x;
      m[p] = 0.0f;
      if (i < D) {
#pragma unroll
        for (int j = 0; j < kMaxStreams; ++j) {
          if (j >= NS) break;
          m[p] += v[p][j] * o.f[j];
        }
        m[p] = RoundBf(m[p]);
        ss += m[p] * m[p];
      }
    }
    const float rr = rsqrtf(BlockSum(ss, scratch) / static_cast<float>(D) + a.eps);
#pragma unroll
    for (int p = 0; p < kWidePer; ++p) {
      const int i = threadIdx.x + p * blockDim.x;
      if (i >= D) continue;  // wave-uniform: D and blockDim are multiples of 32
      float y = RoundBf(m[p] * rr * Bf(o.w[i]));
      if (o.quant) y = QuantLane(y);
      o.out[static_cast<std::size_t>(t) * D + i] = ToBf(y);
    }
  }
}

__global__ void EmbedKernel(const bf16* emb, const std::int32_t* tokens, int streams, int D, bf16* S) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) return;
  const bf16 v = emb[static_cast<std::size_t>(tokens[t]) * D + i];
  for (int j = 0; j < streams; ++j) S[(static_cast<std::size_t>(t) * streams + j) * D + i] = v;
}

__global__ void RmsF32Kernel(const float* x, int D, const bf16* w, float eps, bf16* out) {
  __shared__ float scratch[32];
  const int t = blockIdx.x;
  const float* r = x + static_cast<std::size_t>(t) * D;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += r[i] * r[i];
  const float s = rsqrtf(BlockSum(ss, scratch) / static_cast<float>(D) + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) out[static_cast<std::size_t>(t) * D + i] = ToBf(r[i] * s * Bf(w[i]));
}

__global__ void LayerNormKernel(const bf16* x, int ldx, int D, const bf16* w, const bf16* b, float eps, bf16* out,
                                int ldo) {
  __shared__ float scratch[32];
  const int t = blockIdx.x;
  const bf16* r = x + static_cast<std::size_t>(t) * ldx;
  float s = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) s += Bf(r[i]);
  const float mean = BlockSum(s, scratch) / static_cast<float>(D);
  float v = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float d = Bf(r[i]) - mean;
    v += d * d;
  }
  const float rs = rsqrtf(BlockSum(v, scratch) / static_cast<float>(D) + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    out[static_cast<std::size_t>(t) * ldo + i] = ToBf((Bf(r[i]) - mean) * rs * Bf(w[i]) + Bf(b[i]));
}

// ---------------------------------------------------------------- GDP

__global__ void GdpConvKernel(const bf16* proj, int ldp, int T, int C, const float* cw, bf16* state, bf16* y) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float s0 = Bf(state[c]), s1 = Bf(state[C + c]), s2 = Bf(state[2 * C + c]);
  const float w0 = cw[c * 4], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
  for (int t = 0; t < T; ++t) {
    const float x = Bf(proj[static_cast<std::size_t>(t) * ldp + c]);
    float v = 0.0f;
    v += s0 * w0;
    v += s1 * w1;
    v += s2 * w2;
    v += x * w3;
    y[static_cast<std::size_t>(t) * C + c] = ToBf(v / (1.0f + expf(-v)));
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
  state[c] = ToBf(s0);
  state[C + c] = ToBf(s1);
  state[2 * C + c] = ToBf(s2);
}

// One block (256 threads) per head. Thread t owns state row t/4, columns (t%4)*32..+32.
template <int K, int V, int U>
__global__ __launch_bounds__(256) void GdpRecurrenceKernel(GdpArgs a) {
  static_assert(V * 4 == 256 && K == 128, "layout");
  __shared__ float qn[K];
  __shared__ float kn[U][K];
  __shared__ float vv[U][V];
  __shared__ float red[8][U + 1];
  const int h = blockIdx.x, tid = threadIdx.x, r = tid >> 2, c0 = (tid & 3) * 32;
  const int H = a.H;
  const int C = H * K + H * U * K + H * U * V;
  float* st = a.state + static_cast<std::size_t>(h) * V * K + r * K + c0;
  float S[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S[i] = st[i];
  const float nexpA = a.nexpA[h], dtb = a.dt_bias[h];
  for (int t = 0; t < a.T; ++t) {
    const bf16* y = a.y + static_cast<std::size_t>(t) * C;
    // squares for the L2 norms: threads 0..127 own one element of q and of each k
    float part[U + 1];
    if (tid < K) {
      const float qv = Bf(y[h * K + tid]);
      part[0] = qv * qv;
#pragma unroll
      for (int j = 0; j < U; ++j) {
        const float kv = Bf(y[H * K + (h * U + j) * K + tid]);
        part[j + 1] = kv * kv;
      }
#pragma unroll
      for (int j = 0; j <= U; ++j) part[j] = WaveSum(part[j]);
      if ((tid & 31) == 0)
#pragma unroll
        for (int j = 0; j <= U; ++j) red[tid >> 5][j] = part[j];
    }
    if (tid < U * V) vv[tid / V][tid % V] = Bf(y[H * K + H * U * K + (h * U) * V + tid]);
    __syncthreads();
    if (tid < K) {
      float ss[U + 1];
#pragma unroll
      for (int j = 0; j <= U; ++j) ss[j] = red[0][j] + red[1][j] + red[2][j] + red[3][j];
      const float qv = Bf(y[h * K + tid]);
      qn[tid] = RoundBf(qv * rsqrtf(ss[0] + 1e-6f)) * a.q_scale;
#pragma unroll
      for (int j = 0; j < U; ++j) {
        const float kv = Bf(y[H * K + (h * U + j) * K + tid]);
        kn[j][tid] = RoundBf(kv * rsqrtf(ss[j + 1] + 1e-6f));
      }
    }
    __syncthreads();
    const bf16* db = a.db + static_cast<std::size_t>(t) * a.ldd;
    const float x = Bf(db[h]) + dtb;
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    const float decay = expf(nexpA * sp);
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] *= decay;
#pragma unroll
    for (int j = 0; j < U; ++j) {
      const float beta = 1.0f / (1.0f + expf(-Bf(db[H + h * U + j])));
      float p = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) p = fmaf(S[i], kn[j][c0 + i], p);
      p += __shfl_xor(p, 1, 32);
      p += __shfl_xor(p, 2, 32);
      const float d = beta * (vv[j][r] - p);
#pragma unroll
      for (int i = 0; i < 32; ++i) S[i] = fmaf(d, kn[j][c0 + i], S[i]);
    }
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) o = fmaf(S[i], qn[c0 + i], o);
    o += __shfl_xor(o, 1, 32);
    o += __shfl_xor(o, 2, 32);
    if ((tid & 3) == 0) a.out[static_cast<std::size_t>(t) * H * V + h * V + r] = ToBf(o);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) st[i] = S[i];
}

__global__ void GdpGateNormKernel(const bf16* o, const bf16* z, int ldz, int H, int V, const float* w, float eps,
                                  bf16* out) {
  __shared__ float scratch[32];
  const int t = blockIdx.x / H, h = blockIdx.x % H, i = threadIdx.x;
  const float zv = Bf(z[static_cast<std::size_t>(t) * ldz + h * V + i]);
  const float v = Bf(o[static_cast<std::size_t>(t) * H * V + h * V + i]) * (zv / (1.0f + expf(-zv)));
  const float ms = BlockSum(v * v, scratch) / static_cast<float>(V);
  out[static_cast<std::size_t>(t) * H * V + h * V + i] = ToBf(v * rsqrtf(ms + eps) * w[h * V + i]);
}

// ---------------------------------------------------------------- MoE

__global__ void RouterKernel(const float* logits, int E, const float* bias, int topk, float scale, std::int32_t* ids,
                             float* weights) {
  __shared__ float key[1024];
  __shared__ float score[1024];
  __shared__ float bv[32];
  __shared__ int bi[32];
  __shared__ int chosen[32];
  const int t = blockIdx.x, e = threadIdx.x;
  if (e < E) {
    const float s = 1.0f / (1.0f + expf(-logits[static_cast<std::size_t>(t) * E + e]));
    score[e] = s;
    key[e] = s + bias[e];
  }
  __syncthreads();
  for (int k = 0; k < topk; ++k) {
    float v = e < E ? key[e] : -FLT_MAX;
    int idx = e;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor(v, o, 32);
      const int oi = __shfl_xor(idx, o, 32);
      if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    if ((e & 31) == 0) bv[e >> 5] = v, bi[e >> 5] = idx;
    __syncthreads();
    if (e == 0) {
      float best = -FLT_MAX;
      int bidx = 0;
      for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w)
        if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) best = bv[w], bidx = bi[w];
      chosen[k] = bidx;
      key[bidx] = -FLT_MAX;
    }
    __syncthreads();
  }
  if (e == 0) {
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += score[chosen[k]];
    for (int k = 0; k < topk; ++k) {
      ids[t * topk + k] = chosen[k];
      weights[t * topk + k] = score[chosen[k]] / sum * scale;
    }
  }
}

__global__ void ExpertCombineKernel(const bf16* eo, const std::int32_t* ids, const float* weights, int topk, int D,
                                    const bf16* norm, float eps, bf16* y) {
  __shared__ float scratch[32];
  __shared__ int order[32];
  const int t = blockIdx.x;
  if (threadIdx.x == 0) {
    for (int s = 0; s < topk; ++s) order[s] = s;
    for (int i = 1; i < topk; ++i)
      for (int j = i; j > 0 && ids[t * topk + order[j]] < ids[t * topk + order[j - 1]]; --j) {
        const int tmp = order[j];
        order[j] = order[j - 1];
        order[j - 1] = tmp;
      }
  }
  __syncthreads();
  constexpr int kMax = 8;
  float v[kMax];
  float ss = 0.0f;
  int n = 0;
  for (int i = threadIdx.x; i < D; i += blockDim.x, ++n) {
    float acc = 0.0f;
    for (int s = 0; s < topk; ++s) {
      const int slot = t * topk + order[s];
      acc += Bf(eo[static_cast<std::size_t>(slot) * D + i]) * weights[slot];
    }
    v[n] = RoundBf(acc);
    ss += v[n] * v[n];
  }
  const float r = rsqrtf(BlockSum(ss, scratch) / static_cast<float>(D) + eps);
  n = 0;
  for (int i = threadIdx.x; i < D; i += blockDim.x, ++n)
    y[static_cast<std::size_t>(t) * D + i] = ToBf(v[n] * r * Bf(norm[i]));
}

// ---------------------------------------------------------------- DSA

// One block of 128 threads per (token, 128-group).
__global__ void KvStoreKernel(const bf16* x, int ldx, int D, std::uint8_t* codes, float* scales, int pos0) {
  __shared__ float scratch[32];
  const int t = blockIdx.y, g = blockIdx.x, i = threadIdx.x;
  const float v = Bf(x[static_cast<std::size_t>(t) * ldx + g * 128 + i]);
  const float amax = BlockMax(fabsf(v), scratch);
  const float scale = Pow2Ceil(amax / 448.0f);
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  const float q = RoundE4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f));
  const std::size_t pos = static_cast<std::size_t>(pos0 + t);
  codes[pos * D + g * 128 + i] = EncodeE4m3(q);
  if (i == 0) scales[pos * (D / 128) + g] = scale;
}

// ue8m0 group quant (per 128) of one row of Di; returns the scale, sets q (rounded values).
__device__ float Ue8m0Quant(float v, float* scratch, float* q) {
  const float amax = fmaxf(BlockMax(fabsf(v), scratch), 1e-10f);
  const float scale = Pow2Ceil(amax / 448.0f);
  *q = RoundE4m3(fminf(fmaxf(v / scale, -448.0f), 448.0f));
  return scale;
}

__global__ void IndexerQueryKernel(const bf16* q, int ldq, const bf16* w, int ldw, int H, int Di, float wscale,
                                   float* q8, float* w_eff) {
  __shared__ float scratch[32];
  const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
  float qv;
  const float scale = Ue8m0Quant(Bf(q[static_cast<std::size_t>(t) * ldq + h * Di + i]), scratch, &qv);
  q8[(static_cast<std::size_t>(t) * H + h) * Di + i] = qv;
  if (i == 0) w_eff[t * H + h] = Bf(w[static_cast<std::size_t>(t) * ldw + h]) * scale * wscale;
}

__global__ void IndexerKeyKernel(const bf16* k, int ldk, int Di, std::uint8_t* codes, float* scales, int pos0) {
  __shared__ float scratch[32];
  const int t = blockIdx.x, i = threadIdx.x;
  float qv;
  const float scale = Ue8m0Quant(Bf(k[static_cast<std::size_t>(t) * ldk + i]), scratch, &qv);
  const std::size_t pos = static_cast<std::size_t>(pos0 + t);
  codes[pos * Di + i] = EncodeE4m3(qv);
  if (i == 0) scales[pos] = scale;
}

template <int H, int Di>
__global__ void IndexerScoresKernel(const float* q8, const float* w_eff, const std::uint8_t* codes,
                                    const float* scales, int ctx, float* scores) {
  __shared__ float q[H * Di];
  __shared__ float w[H];
  for (int i = threadIdx.x; i < H * Di; i += blockDim.x) q[i] = q8[i];
  if (threadIdx.x < H) w[threadIdx.x] = w_eff[threadIdx.x];
  __syncthreads();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= ctx) return;
  const uint4* row = reinterpret_cast<const uint4*>(codes + static_cast<std::size_t>(n) * Di);
  const float ks = scales[n];
  float dot[H];
#pragma unroll
  for (int h = 0; h < H; ++h) dot[h] = 0.0f;
#pragma unroll
  for (int c = 0; c < Di / 16; ++c) {
    const uint4 u = row[c];
    const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float kv = Fp8((x[j] >> (8 * b)) & 0xFFu) * ks;
        const int d = c * 16 + j * 4 + b;
#pragma unroll
        for (int h = 0; h < H; ++h) dot[h] = fmaf(q[h * Di + d], kv, dot[h]);
      }
  }
  float s = 0.0f;
#pragma unroll
  for (int h = 0; h < H; ++h) s += fmaxf(dot[h], 0.0f) * w[h];
  scores[n] = s;
}

__device__ __forceinline__ std::uint32_t OrderKey(float f) {
  const std::uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Single-block radix select of the k largest keys; writes exactly k indices.
__global__ __launch_bounds__(1024) void TopKKernel(const float* scores, int n, int k, std::int32_t* sel) {
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t prefix, mask, need;
  __shared__ std::uint32_t n_gt, n_eq;
  if (threadIdx.x == 0) prefix = 0, mask = 0, need = static_cast<std::uint32_t>(k);
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const std::uint32_t key = OrderKey(scores[i]);
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t acc = 0;
      int d = 255;
      for (; d > 0; --d) {
        if (acc + hist[d] >= need) break;
        acc += hist[d];
      }
      need -= acc;
      prefix |= static_cast<std::uint32_t>(d) << shift;
      mask |= 0xFFu << shift;
    }
    __syncthreads();
  }
  // prefix is the k-th largest key; take every key above it and `need` keys equal to it.
  if (threadIdx.x == 0) n_gt = 0, n_eq = 0;
  __syncthreads();
  const std::uint32_t above = static_cast<std::uint32_t>(k) - need;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const std::uint32_t key = OrderKey(scores[i]);
    if (key > prefix) {
      sel[atomicAdd(&n_gt, 1u)] = i;
    } else if (key == prefix) {
      const std::uint32_t j = atomicAdd(&n_eq, 1u);
      if (j < need) sel[above + j] = i;
    }
  }
}

constexpr int kAttnChunk = 128;

template <int D>
__global__ __launch_bounds__(kAttnChunk) void AttnChunkKernel(AttnArgs a) {
  __shared__ float q[D];
  __shared__ float p[kAttnChunk];
  __shared__ int pos[kAttnChunk];
  __shared__ float scratch[32];
  const int c = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  for (int i = j; i < D; i += kAttnChunk) q[i] = Bf(a.q[h * D + i]);
  const int idx = c * kAttnChunk + j;
  const bool valid = idx < a.count;
  pos[j] = valid ? (a.sel ? a.sel[idx] : idx) : 0;
  __syncthreads();
  float s = -FLT_MAX;
  if (valid) {
    const std::uint8_t* kr = a.kc + static_cast<std::size_t>(pos[j]) * D;
    float acc = 0.0f;
    for (int g = 0; g < D / 128; ++g) {
      const float ks = a.ks[static_cast<std::size_t>(pos[j]) * (D / 128) + g];
      float dg = 0.0f;
      const uint4* r = reinterpret_cast<const uint4*>(kr + g * 128);
      for (int cc = 0; cc < 8; ++cc) {
        const uint4 u = r[cc];
        const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int b = 0; b < 4; ++b)
            dg = fmaf(q[g * 128 + cc * 16 + jj * 4 + b], Fp8((x[jj] >> (8 * b)) & 0xFFu), dg);
      }
      acc = fmaf(dg, ks, acc);
    }
    s = acc * a.scale;
  }
  const float m = BlockMax(s, scratch);
  const float pv = valid ? expf(s - m) : 0.0f;
  p[j] = pv;
  const float l = BlockSum(pv, scratch);
  __syncthreads();
  const int chunks = gridDim.x;
  float* out = a.partial + (static_cast<std::size_t>(h) * chunks + c) * (D + 2);
  const int n = min(kAttnChunk, a.count - c * kAttnChunk);
  for (int d = j; d < D; d += kAttnChunk) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
      const std::size_t ps = static_cast<std::size_t>(pos[i]);
      acc = fmaf(p[i], Fp8(a.vc[ps * D + d]) * a.vs[ps * (D / 128) + d / 128], acc);
    }
    out[2 + d] = acc;
  }
  if (j == 0) out[0] = m, out[1] = l;
}

__global__ void AttnCombineKernel(AttnArgs a, int chunks) {
  const int h = blockIdx.x, D = a.D;
  const float* base = a.partial + static_cast<std::size_t>(h) * chunks * (D + 2);
  float M = -FLT_MAX;
  for (int c = 0; c < chunks; ++c) M = fmaxf(M, base[c * (D + 2)]);
  float L = 0.0f;
  for (int c = 0; c < chunks; ++c) L += base[c * (D + 2) + 1] * expf(base[c * (D + 2)] - M);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) acc += base[c * (D + 2) + 2 + d] * expf(base[c * (D + 2)] - M);
    a.out[h * D + d] = ToBf(acc / L);
  }
}

__global__ __launch_bounds__(1024) void ArgmaxKernel(const float* x, int n, std::int32_t* idx) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  float v = -FLT_MAX;
  int id = 0x7FFFFFFF;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (x[i] > v) v = x[i], id = i;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(id, o, 32);
    if (ov > v || (ov == v && oi < id)) v = ov, id = oi;
  }
  if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = id;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 32; ++w)
      if (bv[w] > v || (bv[w] == v && bi[w] < id)) v = bv[w], id = bi[w];
    *idx = id;
  }
}

}  // namespace

void Gemv(const GemvArgs& in, hipStream_t stream) {
  if (in.m.k % 32 != 0) throw std::invalid_argument("Gemv: k must be a multiple of 32");
  if (!in.m.experts && in.tokens > 8) throw std::invalid_argument("Gemv: at most 8 tokens");
  static const bool use_ref = std::getenv("NEMOCHONK_GEMV_REF") != nullptr;  // A/B against the first version
  if (use_ref) {
    GemvReference(in, stream);
    return;
  }
  GemvArgs a = in;
  if (a.act_quant) {
    if (!a.xq) throw std::invalid_argument("Gemv: act_quant needs xq scratch");
    const int rows = a.m.experts ? (a.slots + a.x_div - 1) / a.x_div : a.tokens;
    ActQuant(a.x, a.ldx, rows, a.m.k, a.xq, a.m.k, stream);
    a.x = a.xq;
    a.ldx = a.m.k;
    a.act_quant = false;
  }
  switch (a.m.fmt) {
    case Fmt::kBf16: GemvFmt<Fmt::kBf16>(a, stream); break;
    case Fmt::kQ8: GemvFmt<Fmt::kQ8>(a, stream); break;
    case Fmt::kFp8: GemvFmt<Fmt::kFp8>(a, stream); break;
    case Fmt::kFp4: GemvFmt<Fmt::kFp4>(a, stream); break;
  }
  LAUNCH_CHECK("Gemv");
}

void GemvPair(const GemvArgs& a1, const GemvArgs& a2, hipStream_t stream) {
  const bool pair_ok = a1.tokens == 1 && a2.tokens == 1 && !a1.m.experts && !a2.m.experts && !a1.act_quant &&
                       !a2.act_quant && a1.m.k % 32 == 0 && a2.m.k % 32 == 0 && a1.m.k / 32 < 128 &&
                       a2.m.k / 32 < 128 && a1.m.k / 32 >= 32 && a2.m.k / 32 >= 32 &&
                       std::getenv("NEMOCHONK_GEMV_REF") == nullptr;
  if (!pair_ok) {  // shapes where the tuned single launches differ from R=U=S=1
    Gemv(a1, stream);
    Gemv(a2, stream);
    return;
  }
  switch (a1.m.fmt) {
    case Fmt::kBf16: GemvPairF<Fmt::kBf16>(a1, a2, stream); break;
    case Fmt::kQ8: GemvPairF<Fmt::kQ8>(a1, a2, stream); break;
    case Fmt::kFp8: GemvPairF<Fmt::kFp8>(a1, a2, stream); break;
    case Fmt::kFp4: GemvPairF<Fmt::kFp4>(a1, a2, stream); break;
  }
  LAUNCH_CHECK("GemvPair");
}

void GemvTune(int rows_per_wave, int groups_per_step, int waves_per_row) {
  g_tune_r = rows_per_wave;
  g_tune_u = groups_per_step;
  g_tune_s = waves_per_row;
}

void GemvReference(const GemvArgs& a, hipStream_t stream) {
  switch (a.m.fmt) {
    case Fmt::kBf16: GemvRefFmt<Fmt::kBf16>(a, stream); break;
    case Fmt::kQ8: GemvRefFmt<Fmt::kQ8>(a, stream); break;
    case Fmt::kFp8: GemvRefFmt<Fmt::kFp8>(a, stream); break;
    case Fmt::kFp4: GemvRefFmt<Fmt::kFp4>(a, stream); break;
  }
  LAUNCH_CHECK("GemvReference");
}

void Gemm(const GemmArgs& a, hipStream_t stream) {
  if (a.m.k % 32 != 0) throw std::invalid_argument("Gemm: k must be a multiple of 32");
  if (a.m.experts ? (!a.order || !a.work || !a.work_count || a.max_work <= 0) : a.tokens <= 0)
    throw std::invalid_argument("Gemm: no rows");
  switch (a.m.fmt) {
    case Fmt::kBf16: GemmFmt<Fmt::kBf16>(a, stream); break;
    case Fmt::kQ8: GemmFmt<Fmt::kQ8>(a, stream); break;
    case Fmt::kFp8: GemmFmt<Fmt::kFp8>(a, stream); break;
    case Fmt::kFp4: GemmFmt<Fmt::kFp4>(a, stream); break;
  }
  LAUNCH_CHECK("Gemm");
}

void ExpertPlan(const std::int32_t* ids, int slots, int experts, std::int32_t* order, ExpertWork* work,
                std::int32_t* work_count, hipStream_t stream) {
  if (experts > 1024) throw std::invalid_argument("ExpertPlan: experts");
  ExpertPlanKernel<<<1, 1024, 0, stream>>>(ids, slots, experts, order, work, work_count);
  LAUNCH_CHECK("ExpertPlan");
}

void ActQuant(const bf16* x, int ldx, int T, int k, bf16* out, int ldo, hipStream_t stream) {
  if (k % 32 != 0) throw std::invalid_argument("ActQuant: k");
  const int groups = k / 32;
  ActQuantKernel<<<dim3((groups + 63) / 64, T), 64, 0, stream>>>(x, ldx, k, out, ldo);
  LAUNCH_CHECK("ActQuant");
}

void WideRead(const bf16* S, int T, int streams, int D, const float* f, const bf16* w, float eps, bf16* out,
              hipStream_t stream) {
  if (D > 1024 * kWidePer) throw std::invalid_argument("WideRead: D too large");
  const int threads = std::min(1024, ((D + kWidePer - 1) / kWidePer + 31) / 32 * 32);
  WideReadKernel<<<T, threads, 0, stream>>>(S, streams, D, f, w, eps, out);
  LAUNCH_CHECK("WideRead");
}

void WideStep(const WideStepArgs& a, int T, hipStream_t stream) {
  if (a.D > 1024 * kWidePer || a.D % 32 != 0 || a.streams > kMaxStreams || a.reads > 2)
    throw std::invalid_argument("WideStep: shape");
  const int threads = std::min(1024, ((a.D + kWidePer - 1) / kWidePer + 31) / 32 * 32);
  WideStepKernel<<<T, threads, 0, stream>>>(a);
  LAUNCH_CHECK("WideStep");
}

void WideWrite(bf16* S, int T, int streams, int D, const bf16* u, const bf16* u2, const float* ret, const float* wr,
               hipStream_t stream) {
  WideWriteKernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(S, streams, D, u, u2, ret, wr);
  LAUNCH_CHECK("WideWrite");
}

void Embed(const bf16* emb, const std::int32_t* tokens, int T, int streams, int D, bf16* S, hipStream_t stream) {
  EmbedKernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(emb, tokens, streams, D, S);
  LAUNCH_CHECK("Embed");
}

void RmsNormF32(const float* x, int T, int D, const bf16* w, float eps, bf16* out, hipStream_t stream) {
  RmsF32Kernel<<<T, 256, 0, stream>>>(x, D, w, eps, out);
  LAUNCH_CHECK("RmsNormF32");
}

void LayerNorm(const bf16* x, int ldx, int T, int D, const bf16* w, const bf16* b, float eps, bf16* out, int ldo,
               hipStream_t stream) {
  LayerNormKernel<<<T, 256, 0, stream>>>(x, ldx, D, w, b, eps, out, ldo);
  LAUNCH_CHECK("LayerNorm");
}

void GdpConv(const bf16* proj, int ldp, int T, int C, const float* cw, bf16* conv_state, bf16* y, hipStream_t stream) {
  GdpConvKernel<<<(C + 255) / 256, 256, 0, stream>>>(proj, ldp, T, C, cw, conv_state, y);
  LAUNCH_CHECK("GdpConv");
}

void GdpRecurrence(const GdpArgs& a, hipStream_t stream) {
  if (a.K != 128 || a.V != 64 || a.U != 3) throw std::invalid_argument("GdpRecurrence: unsupported shape");
  GdpRecurrenceKernel<128, 64, 3><<<a.H, 256, 0, stream>>>(a);
  LAUNCH_CHECK("GdpRecurrence");
}

void GdpGateNorm(const bf16* o, const bf16* z, int ldz, int T, int H, int V, const float* w, float eps, bf16* out,
                 hipStream_t stream) {
  GdpGateNormKernel<<<T * H, V, 0, stream>>>(o, z, ldz, H, V, w, eps, out);
  LAUNCH_CHECK("GdpGateNorm");
}

void Router(const float* logits, int T, int E, const float* bias, int topk, float scale, std::int32_t* ids,
            float* weights, hipStream_t stream) {
  if (E > 1024 || topk > 32) throw std::invalid_argument("Router: shape");
  RouterKernel<<<T, E, 0, stream>>>(logits, E, bias, topk, scale, ids, weights);
  LAUNCH_CHECK("Router");
}

void ExpertCombine(const bf16* eo, const std::int32_t* ids, const float* weights, int T, int topk, int D,
                   const bf16* norm, float eps, bf16* y, hipStream_t stream) {
  if (D > 256 * 8) throw std::invalid_argument("ExpertCombine: D");
  ExpertCombineKernel<<<T, 256, 0, stream>>>(eo, ids, weights, topk, D, norm, eps, y);
  LAUNCH_CHECK("ExpertCombine");
}

void KvStore(const bf16* x, int ldx, int T, int D, std::uint8_t* codes, float* scales, int pos0, hipStream_t stream) {
  KvStoreKernel<<<dim3(D / 128, T), 128, 0, stream>>>(x, ldx, D, codes, scales, pos0);
  LAUNCH_CHECK("KvStore");
}

void IndexerQuery(const bf16* q, int ldq, const bf16* w, int ldw, int T, int H, int Di, float wscale, float* q8,
                  float* w_eff, hipStream_t stream) {
  IndexerQueryKernel<<<dim3(H, T), Di, 0, stream>>>(q, ldq, w, ldw, H, Di, wscale, q8, w_eff);
  LAUNCH_CHECK("IndexerQuery");
}

void IndexerKeyStore(const bf16* k, int ldk, int T, int Di, std::uint8_t* codes, float* scales, int pos0,
                     hipStream_t stream) {
  IndexerKeyKernel<<<T, Di, 0, stream>>>(k, ldk, Di, codes, scales, pos0);
  LAUNCH_CHECK("IndexerKeyStore");
}

void IndexerScores(const float* q8, const float* w_eff, int H, int Di, const std::uint8_t* codes, const float* scales,
                   int ctx, float* scores, hipStream_t stream) {
  if (H != 4 || Di != 128) throw std::invalid_argument("IndexerScores: shape");
  IndexerScoresKernel<4, 128><<<(ctx + 255) / 256, 256, 0, stream>>>(q8, w_eff, codes, scales, ctx, scores);
  LAUNCH_CHECK("IndexerScores");
}

void TopK(const float* scores, int n, int k, std::int32_t* sel, std::uint32_t*, hipStream_t stream) {
  TopKKernel<<<1, 1024, 0, stream>>>(scores, n, k, sel);
  LAUNCH_CHECK("TopK");
}

std::size_t AttentionScratchFloats(int count, int H, int D) {
  const int chunks = (count + kAttnChunk - 1) / kAttnChunk;
  return static_cast<std::size_t>(chunks) * H * (D + 2);
}

void SparseAttention(const AttnArgs& a, hipStream_t stream) {
  if (a.D != 256) throw std::invalid_argument("SparseAttention: D");
  const int chunks = (a.count + kAttnChunk - 1) / kAttnChunk;
  AttnChunkKernel<256><<<dim3(chunks, a.H), kAttnChunk, 0, stream>>>(a);
  AttnCombineKernel<<<a.H, 256, 0, stream>>>(a, chunks);
  LAUNCH_CHECK("SparseAttention");
}

void Argmax(const float* logits, int n, std::int32_t* idx, hipStream_t stream) {
  ArgmaxKernel<<<1, 1024, 0, stream>>>(logits, n, idx);
  LAUNCH_CHECK("Argmax");
}

}  // namespace nemochonk::gpu

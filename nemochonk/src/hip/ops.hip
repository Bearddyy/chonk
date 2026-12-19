// NemoChonk device operators: first, correctness-oriented versions (stage 5). Rounding points follow the
// CPU reference (ref/nemochonk_ref.py), which follows Mistral's stack.
#include <cstring>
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
// MXFP8 group scale from the group's absolute maximum: x -> RoundBf(RoundE4m3(clamp(x * inv)) * scale).
__device__ __forceinline__ void Mxfp8Scale(float amax, float& inv, float& scale) {
  const std::uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const std::uint32_t exponent = (bits >> 23) & 0xFFu, mantissa = bits & 0x7FFFFFu;
  const std::uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
  std::uint32_t e8m0 = exponent + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  inv = e8m0 == 0u ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  scale = __uint_as_float(e8m0 << 23);
}
__device__ __forceinline__ float Mxfp8Value(float x, float inv, float scale) {
  return RoundBf(RoundE4m3(fminf(fmaxf(x * inv, -448.0f), 448.0f)) * scale);
}

__device__ __forceinline__ void FakeMxfp8(float* v) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  float inv, scale;
  Mxfp8Scale(amax, inv, scale);
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] = Mxfp8Value(v[i], inv, scale);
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
    case Epi::kRelu2Expert:
    case Epi::kRelu2ExpertQ: {  // (Q is refused for GEMV)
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
//
// P > 1: P waves share each wave's rows, wave p taking tokens [p * c, p * c + c), c = ceil(tokens / P) <= T (the rows' weights come
// from the cache for all but one): fewer accumulators per wave, the same sums.
template <Fmt F, int T, int R, int U, int S, int P = 1>
__device__ __forceinline__ void GemvBody(const GemvArgs& a, int bx) {
  static_assert(S * P <= 8, "waves per block");
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int sub = wave % S;  // waves (row set, part, sub)
  const int row0 = (bx * (8 / S / P) + wave / (S * P)) * R;
  if constexpr (S == 1) {
    if (row0 >= a.m.n) return;
  }
  const char* wb = static_cast<const char*>(a.m.w);
  const char* sb = static_cast<const char*>(a.m.s);
  const bf16* x = a.x;
  std::size_t out_row = 0;
  int tokens = a.tokens;
  if constexpr (P > 1) {
    const int per = (a.tokens + P - 1) / P;  // balanced parts (<= T: the dispatch keeps a.tokens <= P * T)
    const int t0 = (wave / S % P) * per;
    tokens = min(per, a.tokens - t0);
    if constexpr (S == 1) {
      if (tokens <= 0) return;
    } else {  // no early return: S > 1 waves meet at a barrier
      tokens = max(tokens, 0);
    }
    x += static_cast<std::size_t>(min(t0, a.tokens - 1)) * a.ldx;
    out_row = static_cast<std::size_t>(t0);
  }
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
    int row = min(row0 + r, a.m.n - 1);
    if (a.row_ids) row = a.row_ids[row];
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

// MXFP4 experts in the tiled layout (m.tile = 256: per expert [n/256][groups][256][16 B], scales
// [n/256][groups][256]). Lane = output row (a wave reads 32 consecutive rows' group g as one 512-byte run); the
// block's S waves per 32-row chunk take groups sub, sub + S, ... and sum in order through LDS. x (one slot's row)
// is staged in LDS. Summation order depends only on S (fixed per shape), not on the slot count.
template <int S, int U>
__global__ __launch_bounds__(256) void GemvTiledExpertKernel(GemvArgs a) {
  constexpr int kChunks = 8 / S;  // 32-row chunks per block
  __shared__ float xs[4096];
  __shared__ float part[8][32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, sub = wave % S, chunk = wave / S;
  const int slot = blockIdx.y, k = a.m.k, groups = k / 32;
  const bf16* x = a.x + static_cast<std::size_t>(slot / a.x_div) * a.ldx;
  for (int i = threadIdx.x; i < k; i += 256) xs[i] = __uint_as_float(static_cast<std::uint32_t>(x[i]) << 16);
  __syncthreads();
  const int row = (blockIdx.x * kChunks + chunk) * 32 + lane;
  const bool live = row < a.m.n;
  const int r = live ? row : a.m.n - 1;
  const std::size_t e = static_cast<std::size_t>(a.ids[slot]);
  const std::size_t tile = static_cast<std::size_t>(r / 256), col = static_cast<std::size_t>(r % 256);
  const uint4* wq = reinterpret_cast<const uint4*>(static_cast<const char*>(a.m.w) + e * a.m.w_stride) +
                    tile * groups * 256 + col;
  const std::uint8_t* sq = static_cast<const std::uint8_t*>(a.m.s) + e * a.m.s_stride + tile * groups * 256 + col;
  float acc = 0.0f;
  for (int g0 = sub; g0 < groups; g0 += S * U) {
    Raw<Fmt::kFp4> raw[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = min(g0 + S * u, groups - 1);
      raw[u].q[0] = wq[static_cast<std::size_t>(g) * 256];
      raw[u].s = sq[static_cast<std::size_t>(g) * 256];
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = g0 + S * u;
      if (g >= groups) break;
      acc += RawDot<Fmt::kFp4>(raw[u], xs + g * 32);
    }
  }
  if constexpr (S > 1) {
    part[wave][lane] = acc;
    __syncthreads();
    if (sub != 0) return;
#pragma unroll
    for (int j = 1; j < S; ++j) acc += part[wave + j][lane];
  }
  if (live) Store(a, static_cast<std::size_t>(slot) * a.ldo + row, acc);
}

// GemvTiledExpertKernel over work items (ExpertPlan, tile NT): the expert's weights are read once for the item's
// slots. Each slot's sum runs in the same order as there, so results are the same bit for bit.
template <int S, int U, int NT>
__global__ __launch_bounds__(256) void GemvTiledExpertGroupKernel(GemvArgs a) {
  if (static_cast<int>(blockIdx.y) >= *a.work_count) return;
  const ExpertWork item = a.work[blockIdx.y];
  constexpr int kChunks = 8 / S;
  __shared__ float part[S > 1 ? 8 : 1][32 * NT];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, sub = wave % S, chunk = wave / S;
  const int k = a.m.k, groups = k / 32, count = item.count;
  int slot[NT];
  const bf16* xr[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    slot[j] = a.order[item.first + min(j, count - 1)];
    xr[j] = a.x + static_cast<std::size_t>(slot[j] / a.x_div) * a.ldx;
  }
  const int row = (blockIdx.x * kChunks + chunk) * 32 + lane;
  const bool live = row < a.m.n;
  const int r = live ? row : a.m.n - 1;
  const std::size_t e = static_cast<std::size_t>(item.expert);
  const std::size_t tile = static_cast<std::size_t>(r / 256), col = static_cast<std::size_t>(r % 256);
  const uint4* wq = reinterpret_cast<const uint4*>(static_cast<const char*>(a.m.w) + e * a.m.w_stride) +
                    tile * groups * 256 + col;
  const std::uint8_t* sq = static_cast<const std::uint8_t*>(a.m.s) + e * a.m.s_stride + tile * groups * 256 + col;
  float acc[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j] = 0.0f;
  for (int g0 = sub; g0 < groups; g0 += S * U) {
    Raw<Fmt::kFp4> raw[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = min(g0 + S * u, groups - 1);
      raw[u].q[0] = wq[static_cast<std::size_t>(g) * 256];
      raw[u].s = sq[static_cast<std::size_t>(g) * 256];
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int g = g0 + S * u;
      if (g >= groups) break;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        if (j < count) {
          float xv[32];
          LoadBf16x32(xr[j] + g * 32, xv);
          acc[j] += RawDot<Fmt::kFp4>(raw[u], xv);
        }
      }
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int j = 0; j < NT; ++j) part[wave][j * 32 + lane] = acc[j];
    __syncthreads();
    if (sub != 0) return;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int i = 1; i < S; ++i) acc[j] += part[wave + i][j * 32 + lane];
  }
  if (!live) return;
#pragma unroll
  for (int j = 0; j < NT; ++j)
    if (j < count) Store(a, static_cast<std::size_t>(slot[j]) * a.ldo + row, acc[j]);
}

template <Fmt F, int T, int R, int U, int S, int P = 1>
__global__ __launch_bounds__(256) void GemvKernel(GemvArgs a) {
  GemvBody<F, T, R, U, S, P>(a, blockIdx.x);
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
  // u and s set the summation order: several tokens use the one-token values, so a row's result does not depend
  // on how many rows run with it (MTP verify passes match single-token decode bit for bit).
  int r = 1, u = 1, s = 1;
  if (T > 1 || groups < 32) r = 2;
  if (groups >= 128) {
    if (rows < 6144) s = 4;
    else u = 4;
  }
  if (g_tune_r) r = g_tune_r;
  if (g_tune_u) u = g_tune_u;
  if (g_tune_s) s = g_tune_s;
  static const int split = [] {  // NEMOCHONK_GEMV_SPLIT=0: no token split (A/B)
    const char* e = std::getenv("NEMOCHONK_GEMV_SPLIT");
    return e ? std::atoi(e) : 2;
  }();
  if constexpr (T >= 4) {
    // Several tokens: two waves per row set, each with half the tokens (GemvBody P = 2; tuned with gemv_bench).
    if (split == 2 && !a.m.experts && (s == 1 || T >= 8)) {  // split rows at 4 tokens: no gain
      auto go = [&](auto kern, int rows_per_block) {
        kern<<<dim3((a.m.n + rows_per_block - 1) / rows_per_block), 256, 0, stream>>>(a);
      };
      constexpr int H = T / 2;
      if (s >= 4) {
        if (u >= 4) go(GemvKernel<F, H, 2, 4, 4, 2>, 2);
        else go(GemvKernel<F, H, 2, 1, 4, 2>, 2);
      } else if (s >= 2) {
        if (u >= 4) go(GemvKernel<F, H, 2, 4, 2, 2>, 4);
        else go(GemvKernel<F, H, 2, 1, 2, 2>, 4);
      } else if (r >= 2) {
        if (u >= 4) go(GemvKernel<F, H, 2, 4, 1, 2>, 8);
        else go(GemvKernel<F, H, 2, 1, 1, 2>, 8);
      } else {
        if (u >= 4) go(GemvKernel<F, H, 1, 4, 1, 2>, 4);
        else go(GemvKernel<F, H, 1, 1, 1, 2>, 4);
      }
      return;
    }
  }
  if (r >= 4) GemvU<F, T, 4>(a, u, s, stream);
  else if (r >= 2) GemvU<F, T, 2>(a, u, s, stream);
  else GemvU<F, T, 1>(a, u, s, stream);
}

template <Fmt F>
void GemvFmt(const GemvArgs& a, hipStream_t stream) {
  if (a.m.experts || a.tokens <= 1) GemvRows<F, 1>(a, stream);
  else if (a.tokens <= 2) GemvRows<F, 2>(a, stream);
  else if (a.tokens <= 4) GemvRows<F, 4>(a, stream);
  else if (a.tokens <= 8) GemvRows<F, 8>(a, stream);
  else if (a.tokens <= 12) GemvRows<F, 12>(a, stream);  // 9-12 rows: the token split stays balanced (6 + 6)
  else GemvRows<F, 16>(a, stream);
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
    case Epi::kRelu2Expert:
    case Epi::kRelu2ExpertQ: {  // (Q: only TileGemmKernel, which quantises before storing)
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

// ---- LDS-staged tile GEMM. Per 32-wide K group the block loads an A tile [BR][32] and decodes a weight tile
// [BC][32] into LDS once; all waves then run WMMA from LDS while the next group's raw loads are in flight.
// FP8/BF16 weights decode with their scale folded in (exact). FP4 decodes unscaled (v_perm byte tables) and Q8 as
// int8 values; their per-group column scale is applied to a per-group partial accumulator.
template <Fmt F>
inline constexpr int kRawWordsPer32 = F == Fmt::kBf16 ? 16 : F == Fmt::kFp4 ? 4 : 8;  // u32 words per 32 values
template <Fmt F>
inline constexpr bool kPartScale = F == Fmt::kQ8 || F == Fmt::kFp4;
using U32x4 = __attribute__((ext_vector_type(4))) std::uint32_t;
constexpr int kTileLd = 40;  // bf16 per LDS row (32 + 8 pad: conflict-free 16-lane fragment reads)

// 8 E2M1 codes (one u32, low nibble first) -> 8 unscaled BF16 values (4 u32, element order).
__device__ __forceinline__ void Fp4x8ToBf(std::uint32_t w, std::uint32_t* o) {
  const std::uint32_t lo = w & 0x07070707u, hi = (w >> 4) & 0x07070707u;
  const std::uint32_t hl = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, lo) | ((w & 0x08080808u) << 4);
  const std::uint32_t ll = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, lo);
  const std::uint32_t hh = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, hi) | (w & 0x80808080u);
  const std::uint32_t lh = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, hi);
  const std::uint32_t p = __builtin_amdgcn_perm(hl, ll, 0x05010400u);  // even elements 0, 2
  const std::uint32_t q = __builtin_amdgcn_perm(hl, ll, 0x07030602u);  // 4, 6
  const std::uint32_t r = __builtin_amdgcn_perm(hh, lh, 0x05010400u);  // odd 1, 3
  const std::uint32_t t = __builtin_amdgcn_perm(hh, lh, 0x07030602u);  // 5, 7
  o[0] = __builtin_amdgcn_perm(r, p, 0x05040100u);
  o[1] = __builtin_amdgcn_perm(r, p, 0x07060302u);
  o[2] = __builtin_amdgcn_perm(t, q, 0x05040100u);
  o[3] = __builtin_amdgcn_perm(t, q, 0x07060302u);
}
// 4 int8 (one u32) -> 4 BF16 integer values (2 u32).
__device__ __forceinline__ void I8x4ToBf(std::uint32_t w, std::uint32_t* o) {
  const std::uint32_t u = w ^ 0x80808080u;
  const float f0 = static_cast<float>(u & 0xFFu) - 128.0f, f1 = static_cast<float>((u >> 8) & 0xFFu) - 128.0f;
  const float f2 = static_cast<float>((u >> 16) & 0xFFu) - 128.0f, f3 = static_cast<float>(u >> 24) - 128.0f;
  o[0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
  o[1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
}
// 4 E4M3 (one u32) -> 4 BF16 values times `scale` (a power of two; exact), 2 u32.
__device__ __forceinline__ void Fp8x4ToBf(std::uint32_t w, float scale, std::uint32_t* o) {
  float f[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const std::uint32_t c = (w >> (8 * b)) & 0xFFu;
    // E4M3 bits placed in an f16 give the value times 2^-8, subnormals included; scale carries the 2^8.
    const std::uint16_t h = static_cast<std::uint16_t>(((c & 0x80u) << 8) | ((c & 0x7Fu) << 7));
    f[b] = __half2float(__ushort_as_half(h)) * scale;
  }
  o[0] = __builtin_amdgcn_perm(__float_as_uint(f[1]), __float_as_uint(f[0]), 0x07060302u);
  o[1] = __builtin_amdgcn_perm(__float_as_uint(f[3]), __float_as_uint(f[2]), 0x07060302u);
}

template <Fmt F, int VPT>
struct TileRaw {
  static constexpr int kWords = kRawWordsPer32<F> * VPT / 32;
  std::uint32_t w[kWords];
  std::uint32_t s;  // raw scale bits (E8M0 byte or f16), converted when staged
};
// Workgroup barrier that orders LDS only: unlike __syncthreads it does not wait for outstanding global loads,
// so register prefetches stay in flight across it.
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
template <Fmt F, int VPT>
__device__ __forceinline__ void TileLoadB(TileRaw<F, VPT>& r, const char* wrow, const char* scol, int g,
                                          std::size_t wgs, std::size_t sgs) {
  constexpr int W = TileRaw<F, VPT>::kWords;
  const char* p = wrow + static_cast<std::size_t>(g) * wgs;
  if constexpr (W >= 4) {
#pragma unroll
    for (int i = 0; i < W / 4; ++i) {
      const U32x4 v = reinterpret_cast<const U32x4*>(p)[i];
      r.w[i * 4] = v.x, r.w[i * 4 + 1] = v.y, r.w[i * 4 + 2] = v.z, r.w[i * 4 + 3] = v.w;
    }
  } else if constexpr (W == 2) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    r.w[0] = v.x, r.w[1] = v.y;
  } else {
    r.w[0] = *reinterpret_cast<const std::uint32_t*>(p);
  }
  if constexpr (F == Fmt::kQ8) r.s = reinterpret_cast<const std::uint16_t*>(scol)[g * sgs];
  else if constexpr (F != Fmt::kBf16) r.s = static_cast<std::uint8_t>(scol[g * sgs]);
}
template <Fmt F, int VPT>
__device__ __forceinline__ float TileScale(const TileRaw<F, VPT>& r) {
  if constexpr (F == Fmt::kQ8) return __half2float(__ushort_as_half(static_cast<std::uint16_t>(r.s)));
  else if constexpr (F == Fmt::kFp8) return E8m0(r.s) * 256.0f;
  else if constexpr (F == Fmt::kFp4) return E8m0(r.s);
  else return 1.0f;
}
template <Fmt F, int VPT>
__device__ __forceinline__ void TileStoreB(const TileRaw<F, VPT>& r, std::uint16_t* dst_row, float* sdst, bool lead) {
  constexpr int W = TileRaw<F, VPT>::kWords;
  std::uint32_t d[VPT / 2];
  if constexpr (F == Fmt::kBf16) {
#pragma unroll
    for (int i = 0; i < VPT / 2; ++i) d[i] = r.w[i];
  } else if constexpr (F == Fmt::kFp4) {
#pragma unroll
    for (int i = 0; i < W; ++i) Fp4x8ToBf(r.w[i], d + 4 * i);
  } else if constexpr (F == Fmt::kQ8) {
#pragma unroll
    for (int i = 0; i < W; ++i) I8x4ToBf(r.w[i], d + 2 * i);
  } else {
#pragma unroll
    for (int i = 0; i < W; ++i) Fp8x4ToBf(r.w[i], TileScale(r), d + 2 * i);
  }
  U32x4* dst = reinterpret_cast<U32x4*>(dst_row);
#pragma unroll
  for (int i = 0; i < VPT / 8; ++i) dst[i] = U32x4{d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]};
  if constexpr (kPartScale<F>) {
    if (lead) *sdst = TileScale(r);
  }
}

// Block tile BR = RW*WT*16 rows x BC = CW*WN*16 columns; waves in an RW x CW grid. P = groups prefetched ahead.
// ColFast (experts): blockIdx.x = column tile, blockIdx.y = work item; else the reverse.
// Tiled (experts): weights stored per expert as [n / BC][groups][BC][bytes of 32 values], scales as
// [n / BC][groups][BC], so a block's per-group weight read is one contiguous run.
template <Fmt F, int RW, int CW, int WT, int WN, int P, bool Expert, bool ColFast = false, bool Tiled = false>
__global__ __launch_bounds__(RW * CW * 32) void TileGemmKernel(GemmArgs a) {
  constexpr int NT = RW * CW * 32, BR = RW * WT * 16, BC = CW * WN * 16;
  constexpr int ACH = (BR * 4 + NT - 1) / NT;  // 16-byte A chunks per thread per group
  constexpr int VPT = BC * 32 / NT;            // weight values per thread per group
  static_assert(VPT == 8 || VPT == 16 || VPT == 32, "tile");
  constexpr bool Part = kPartScale<F>;
  __shared__ __attribute__((aligned(16))) std::uint16_t As[2][BR * kTileLd];
  __shared__ __attribute__((aligned(16))) std::uint16_t Bs[2][BC * kTileLd];
  __shared__ float Ss[2][Part ? BC : 1];

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, sl = lane & 15;
  const int wr = wave / CW, wc = wave % CW;
  const char* wb = static_cast<const char*>(a.m.w);
  const char* sb = static_cast<const char*>(a.m.s);
  int rows, first;
  std::int32_t base = 0;
  if constexpr (Expert) {
    const int item = ColFast ? blockIdx.y : blockIdx.x;
    if (item >= *a.work_count) return;
    const ExpertWork w = a.work[item];
    wb += static_cast<std::size_t>(w.expert) * a.m.w_stride;
    sb += static_cast<std::size_t>(w.expert) * a.m.s_stride;
    rows = w.count;
    first = 0;
    base = w.first;
  }
  int ctile;
  if constexpr (Expert) {
    ctile = ColFast ? blockIdx.x : blockIdx.y;
  } else {
    // 1-D grid in bands of kBand row tiles: a band sweeps every column tile, so its A rows stay cached while each
    // weight tile is read once per band.
    constexpr int kBand = 8;
    const int rt = (a.tokens + BR - 1) / BR, ct = (a.m.n + BC - 1) / BC;
    const int id = blockIdx.x, band = id / (kBand * ct), b0 = band * kBand, gr = min(kBand, rt - b0);
    const int inside = id - band * kBand * ct;
    ctile = inside / gr;
    const int rtile = b0 + inside % gr;
    rows = a.tokens - rtile * BR;
    first = rtile * BR;
  }
  const int n = a.m.n, k = a.m.k, groups = k / 32;
  const int c0 = ctile * BC;

  // A chunks: id = row * 4 + quarter (8 bf16 each). Source element offsets and LDS destinations.
  std::size_t aoff[ACH];
  int adst[ACH];
#pragma unroll
  for (int i = 0; i < ACH; ++i) {
    const int id = tid + i * NT;
    const int r = min(id >> 2, BR - 1), q = id & 3;
    const int rr = min(r, rows - 1);
    std::int32_t src = first + rr;
    if constexpr (Expert) src = a.order[base + rr] / a.x_div;
    aoff[i] = static_cast<std::size_t>(src) * a.ldx + q * 8;
    adst[i] = id < BR * 4 ? r * kTileLd + q * 8 : -1;
  }
  // Weight slice of this thread: column bcol, values [bk, bk + VPT) of each group.
  const int bcol = tid * VPT / 32, bk = tid * VPT % 32;
  const bool lead = bk == 0;
  const int gcol = min(c0 + bcol, n - 1);
  constexpr int kGB = kRawWordsPer32<F> * 4, kSB = F == Fmt::kQ8 ? 2 : 1;  // bytes per group: weights, scale
  const char* wrow;
  const char* scol;
  std::size_t wgs, sgs;  // group strides
  if constexpr (Tiled) {
    wrow = wb + static_cast<std::size_t>(ctile) * groups * BC * kGB + bcol * kGB + bk * kGB / 32;
    scol = sb + static_cast<std::size_t>(ctile) * groups * BC * kSB + bcol * kSB;
    wgs = static_cast<std::size_t>(BC) * kGB, sgs = static_cast<std::size_t>(BC);
  } else {
    wrow = wb + static_cast<std::size_t>(gcol) * (k * kRawWordsPer32<F> / 8) + bk * kRawWordsPer32<F> / 8;
    scol = sb + static_cast<std::size_t>(gcol) * groups * kSB;
    wgs = kGB, sgs = 1;
  }

  U32x4 ar[P][ACH];
  TileRaw<F, VPT> br[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {  // the host guarantees groups % P == 0
#pragma unroll
    for (int i = 0; i < ACH; ++i) ar[p][i] = *reinterpret_cast<const U32x4*>(a.x + aoff[i] + p * 32);
    TileLoadB<F, VPT>(br[p], wrow, scol, p, wgs, sgs);
  }

  Acc acc[WT][WN];
#pragma unroll
  for (int i = 0; i < WT; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = Acc{};
  const int rbase = wr * WT * 16;
  int live = 0;  // row fragments of this wave holding real rows
#pragma unroll
  for (int i = 0; i < WT; ++i) live += rbase + i * 16 < rows ? 1 : 0;

  for (int g0 = 0; g0 < groups; g0 += P) {
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int g = g0 + p;
      const int buf = p & 1;  // P is even
      // Stage group g (its loads were issued P groups ago), then refill the slot with group g + P.
#pragma unroll
      for (int i = 0; i < ACH; ++i)
        if ((BR * 4) % NT == 0 || adst[i] >= 0) *reinterpret_cast<U32x4*>(&As[buf][adst[i]]) = ar[p][i];
      TileStoreB<F, VPT>(br[p], &Bs[buf][bcol * kTileLd + bk], &Ss[buf][bcol], lead);
      // Refill unconditionally (the last P refills re-read the final group): branch-free code keeps the
      // compiler's waitcnt tracking exact, so only the oldest loads are waited for.
      const int gn = min(g + P, groups - 1);
#pragma unroll
      for (int i = 0; i < ACH; ++i) ar[p][i] = *reinterpret_cast<const U32x4*>(a.x + aoff[i] + gn * 32);
      TileLoadB<F, VPT>(br[p], wrow, scol, gn, wgs, sgs);
      LdsBarrier();
      if (live > 0) {
        Acc part[WT][WN];
        if constexpr (Part) {
#pragma unroll
          for (int i = 0; i < WT; ++i)
#pragma unroll
            for (int j = 0; j < WN; ++j) part[i][j] = Acc{};
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          Frag wf[WN];
#pragma unroll
          for (int j = 0; j < WN; ++j)
            wf[j] = LoadFrag(reinterpret_cast<const bf16*>(&Bs[buf][(wc * WN * 16 + j * 16 + sl) * kTileLd + h * 16]));
#pragma unroll
          for (int i = 0; i < WT; ++i) {
            if (i >= live) break;
            const Frag xa =
                LoadFrag(reinterpret_cast<const bf16*>(&As[buf][(rbase + i * 16 + sl) * kTileLd + h * 16]));
#pragma unroll
            for (int j = 0; j < WN; ++j) {
              if constexpr (Part)
                part[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xa, wf[j], part[i][j]);
              else
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xa, wf[j], acc[i][j]);
            }
          }
        }
        if constexpr (Part) {
#pragma unroll
          for (int j = 0; j < WN; ++j) {
            const float d = Ss[buf][wc * WN * 16 + j * 16 + sl];
#pragma unroll
            for (int i = 0; i < WT; ++i) {
              if (i >= live) break;
#pragma unroll
              for (int l = 0; l < 8; ++l) acc[i][j][l] = fmaf(part[i][j][l], d, acc[i][j][l]);
            }
          }
        }
      }
    }
  }
  if constexpr (Expert && WN == 2) {
    if (a.epi == Epi::kRelu2ExpertQ) {
      // A wave's 32 columns are one quantisation group of each row: lanes 0-15 hold rows 2l, lanes 16-31 rows
      // 2l + 1, columns sl and 16 + sl; the group maximum is a max over the 16-lane half.
#pragma unroll
      for (int i = 0; i < WT; ++i) {
        if (i >= live) break;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float y[WN], m = 0.0f;
#pragma unroll
          for (int j = 0; j < WN; ++j) {
            const float c = RoundBf(16.0f * tanhf(RoundBf(acc[i][j][l]) / 16.0f));
            const float r = fmaxf(c, 0.0f);
            y[j] = RoundBf(r * r);
            m = fmaxf(m, fabsf(y[j]));
          }
#pragma unroll
          for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
          float inv, scale;
          Mxfp8Scale(m, inv, scale);
          const int r = rbase + i * 16 + 2 * l + (lane >> 4);
          if (r >= rows) continue;
          const std::size_t out_row = static_cast<std::size_t>(a.order[base + r]);
#pragma unroll
          for (int j = 0; j < WN; ++j) {
            const int c = c0 + wc * WN * 16 + j * 16 + sl;
            if (c < n) static_cast<bf16*>(a.out)[out_row * a.ldo + c] = ToBf(Mxfp8Value(y[j], inv, scale));
          }
        }
      }
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < WT; ++i) {
    if (i >= live) break;
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int c = c0 + wc * WN * 16 + j * 16 + sl;
      if (c >= n) continue;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int r = rbase + i * 16 + 2 * l + (lane >> 4);
        if (r >= rows) continue;
        std::size_t out_row = static_cast<std::size_t>(first + r);
        if constexpr (Expert) out_row = static_cast<std::size_t>(a.order[base + r]);
        StoreOut(a.epi, a.out, out_row * a.ldo + c, acc[i][j][l]);
      }
    }
  }
}

template <Fmt F, int P>
void TileGemmP(const GemmArgs& a, hipStream_t stream) {
  if (a.m.experts) {
    constexpr int RW = 1, CW = 8, WT = kExpertTile / 16, WN = 2;
    const int tiles = (a.m.n + CW * WN * 16 - 1) / (CW * WN * 16);
    static const char* order_env = std::getenv("NEMOCHONK_EXPERT_ORDER");  // 0: work items fastest (A/B)
    if (a.m.tile == CW * WN * 16)
      TileGemmKernel<F, RW, CW, WT, WN, P, true, true, true><<<dim3(tiles, a.max_work), RW * CW * 32, 0, stream>>>(a);
    else if (a.m.tile)
      throw std::invalid_argument("Gemm: unsupported weight tile");
    else if (!(order_env && *order_env == '0'))
      TileGemmKernel<F, RW, CW, WT, WN, P, true, true><<<dim3(tiles, a.max_work), RW * CW * 32, 0, stream>>>(a);
    else
      TileGemmKernel<F, RW, CW, WT, WN, P, true><<<dim3(a.max_work, tiles), RW * CW * 32, 0, stream>>>(a);
    return;
  }
  constexpr int RW = 2, CW = 4, WT = 4, WN = 2;
  const int blocks = ((a.tokens + RW * WT * 16 - 1) / (RW * WT * 16)) * ((a.m.n + CW * WN * 16 - 1) / (CW * WN * 16));
  TileGemmKernel<F, RW, CW, WT, WN, P, false><<<blocks, RW * CW * 32, 0, stream>>>(a);
}
template <Fmt F>
void TileGemmFmt(const GemmArgs& a, hipStream_t stream) {
  const int groups = a.m.k / 32;
  if (groups % 4 == 0) TileGemmP<F, 4>(a, stream);
  else if (groups % 2 == 0) TileGemmP<F, 2>(a, stream);
  else GemmFmt<F>(a, stream);  // odd group count: first version
}

// One block: count slots per expert, lay out work items, scatter slots into expert order.
__global__ __launch_bounds__(1024) void ExpertPlanKernel(const std::int32_t* ids, int slots, int experts,
                                                         std::int32_t* order, ExpertWork* work,
                                                         std::int32_t* work_count, int tile) {
  __shared__ int count[1024], cursor[1024];
  for (int e = threadIdx.x; e < experts; e += blockDim.x) count[e] = 0;
  __syncthreads();
  for (int s = threadIdx.x; s < slots; s += blockDim.x) atomicAdd(&count[ids[s]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int offset = 0, items = 0;
    for (int e = 0; e < experts; ++e) {
      cursor[e] = offset;
      for (int f = 0; f < count[e]; f += tile) work[items++] = ExpertWork{e, offset + f, min(tile, count[e] - f), 0};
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

__global__ void RmsRowsKernel(const bf16* x, int ldx, const std::int32_t* ids, int D, const bf16* w, float eps,
                              bf16* out, int ldo) {
  __shared__ float scratch[32];
  const int t = blockIdx.x;
  const bf16* r = x + static_cast<std::size_t>(ids ? ids[t] : t) * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += Bf(r[i]) * Bf(r[i]);
  const float s = rsqrtf(BlockSum(ss, scratch) / static_cast<float>(D) + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    out[static_cast<std::size_t>(t) * ldo + i] = ToBf(Bf(r[i]) * s * Bf(w[i]));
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

template <bool G>
__global__ void GdpConvKernel(const bf16* proj, int ldp, int T, int C, const float* cw, bf16* state, bf16* y,
                              bf16* hist, GdpGroups gg) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  if constexpr (G) {
    const int i = blockIdx.y;
    const std::size_t r0 = static_cast<std::size_t>(gg.r0[i]);
    proj += r0 * ldp;
    y += r0 * C;
    T = gg.T[i];
    state = gg.conv[i];
    hist = gg.chist[i];
  }
  float s0 = Bf(state[c]), s1 = Bf(state[C + c]), s2 = Bf(state[2 * C + c]);
  if (hist) {
    for (int j = 0; j < 3; ++j) hist[static_cast<std::size_t>(j) * C + c] = state[j * C + c];
    for (int t = 0; t < T; ++t) hist[static_cast<std::size_t>(3 + t) * C + c] = proj[static_cast<std::size_t>(t) * ldp + c];
  }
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

// Prompt passes (no history): the conv is a 4-tap causal filter, so token chunks run in parallel (grid.y); each
// thread starts its window from the 3 inputs before its chunk (or the old state) and sums exactly as
// GdpConvKernel does. The new state (the last 3 inputs) is written by GdpConvStateKernel afterwards.
constexpr int kGdpConvChunk = 32;
__global__ void GdpConvChunkKernel(const bf16* proj, int ldp, int T, int C, const float* cw, const bf16* state,
                                   bf16* y) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int t0 = blockIdx.y * kGdpConvChunk, t1 = min(T, t0 + kGdpConvChunk);
  auto in = [&](int t) {
    return t < 0 ? Bf(state[(3 + t) * C + c]) : Bf(proj[static_cast<std::size_t>(t) * ldp + c]);
  };
  float s0 = in(t0 - 3), s1 = in(t0 - 2), s2 = in(t0 - 1);
  const float w0 = cw[c * 4], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
  for (int t = t0; t < t1; ++t) {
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
}

__global__ void GdpConvStateKernel(const bf16* proj, int ldp, int T, int C, bf16* state) {  // T >= 3
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  for (int j = 0; j < 3; ++j) state[j * C + c] = proj[static_cast<std::size_t>(T - 3 + j) * ldp + c];
}

// One block (256 threads) per head. Thread t owns state row t/4, columns (t%4)*32..+32.
template <int K, int V, int U, bool G>
__global__ __launch_bounds__(256) void GdpRecurrenceKernel(GdpArgs a, GdpGroups gg) {
  static_assert(V * 4 == 256 && K == 128, "layout");
  __shared__ float qn[K];
  __shared__ float kn[U][K];
  __shared__ float vv[U][V];
  __shared__ float red[8][U + 1];
  const int h = blockIdx.x, tid = threadIdx.x, r = tid >> 2, c0 = (tid & 3) * 32;
  const int H = a.H;
  const int C = H * K + H * U * K + H * U * V;
  if constexpr (G) {
    const int i = blockIdx.y;
    const std::size_t r0 = static_cast<std::size_t>(gg.r0[i]);
    a.y += r0 * C;
    a.db += r0 * a.ldd;
    a.out += r0 * H * V;
    a.T = gg.T[i];
    a.state = gg.state[i];
    a.hist = gg.hist[i];
  }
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
    if (a.hist && t + 1 < a.T) {
      float* hs = a.hist + (static_cast<std::size_t>(t) * H + h) * V * K + r * K + c0;
#pragma unroll
      for (int i = 0; i < 32; ++i) hs[i] = S[i];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) st[i] = S[i];
}

// Prefill GDP in two steps. GdpPrepKernel (one block per token and head) computes what the recurrence needs per
// token exactly as GdpRecurrenceKernel does: qn (f32, q_scale applied), kn (bf16) for the U updates, beta, decay.
// GdpRowsKernel then runs the recurrence with one wave per 8 state rows (rows are independent), with the same
// per-thread arithmetic order, so results are bit-identical to GdpRecurrenceKernel.
struct GdpPrepRec {
  float qn[128];
  std::uint16_t kn[3][128];
  float beta[3];
  float decay;
};
static_assert(sizeof(GdpPrepRec) == kGdpPrepBytes, "GdpPrepRec size");

__global__ __launch_bounds__(128) void GdpPrepKernel(GdpArgs a) {
  constexpr int K = 128, U = 3;
  __shared__ float red[4][U + 1];
  const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, H = a.H;
  const int C = H * K + H * U * K + H * U * a.V;
  const bf16* y = a.y + static_cast<std::size_t>(t) * C;
  GdpPrepRec* rec = reinterpret_cast<GdpPrepRec*>(a.prep) + static_cast<std::size_t>(t) * H + h;
  float part[U + 1];
  const float qv = Bf(y[h * K + tid]);
  float kv[U];
  part[0] = qv * qv;
#pragma unroll
  for (int j = 0; j < U; ++j) {
    kv[j] = Bf(y[H * K + (h * U + j) * K + tid]);
    part[j + 1] = kv[j] * kv[j];
  }
#pragma unroll
  for (int j = 0; j <= U; ++j) part[j] = WaveSum(part[j]);
  if ((tid & 31) == 0)
#pragma unroll
    for (int j = 0; j <= U; ++j) red[tid >> 5][j] = part[j];
  __syncthreads();
  float ss[U + 1];
#pragma unroll
  for (int j = 0; j <= U; ++j) ss[j] = red[0][j] + red[1][j] + red[2][j] + red[3][j];
  rec->qn[tid] = RoundBf(qv * rsqrtf(ss[0] + 1e-6f)) * a.q_scale;
#pragma unroll
  for (int j = 0; j < U; ++j) rec->kn[j][tid] = ToBf(RoundBf(kv[j] * rsqrtf(ss[j + 1] + 1e-6f)));
  if (tid == 0) {
    const bf16* db = a.db + static_cast<std::size_t>(t) * a.ldd;
    const float x = Bf(db[h]) + a.dt_bias[h];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    rec->decay = expf(a.nexpA[h] * sp);
#pragma unroll
    for (int j = 0; j < U; ++j) rec->beta[j] = 1.0f / (1.0f + expf(-Bf(db[H + h * U + j])));
  }
}

// One wave per (head, 8 rows). Lane owns row 8*blockIdx.y + lane/4, columns (lane%4)*32..+32.
__global__ __launch_bounds__(32) void GdpRowsKernel(GdpArgs a) {
  constexpr int K = 128, V = 64, U = 3;
  __shared__ __attribute__((aligned(16))) GdpPrepRec buf[2];
  const int h = blockIdx.x, lane = threadIdx.x, r = blockIdx.y * 8 + (lane >> 2), c0 = (lane & 3) * 32;
  const int H = a.H;
  const int C = H * K + H * U * K + H * U * V;
  float* st = a.state + static_cast<std::size_t>(h) * V * K + r * K + c0;
  float S[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) S[i] = st[i];
  constexpr int kWords = sizeof(GdpPrepRec) / 16;  // 81 x 16 bytes
  const U32x4* src = reinterpret_cast<const U32x4*>(reinterpret_cast<const GdpPrepRec*>(a.prep) + h);
  const std::size_t tstride = static_cast<std::size_t>(H) * kWords;
  U32x4 pre[3];
  float vpre[U];
  auto fetch = [&](int t) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int w = lane + i * 32;
      if (w < kWords) pre[i] = src[static_cast<std::size_t>(t) * tstride + w];
    }
    const bf16* y = a.y + static_cast<std::size_t>(t) * C + H * K + H * U * K + (h * U) * V;
#pragma unroll
    for (int j = 0; j < U; ++j) vpre[j] = Bf(y[j * V + r]);
  };
  fetch(0);
  for (int t = 0; t < a.T; ++t) {
    U32x4* dst = reinterpret_cast<U32x4*>(&buf[t & 1]);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int w = lane + i * 32;
      if (w < kWords) dst[w] = pre[i];
    }
    float vv[U];
#pragma unroll
    for (int j = 0; j < U; ++j) vv[j] = vpre[j];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    if (t + 1 < a.T) fetch(t + 1);
    const GdpPrepRec& p = buf[t & 1];
    const float decay = p.decay;
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] *= decay;
#pragma unroll
    for (int j = 0; j < U; ++j) {
      float kn[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) kn[i] = Bf(p.kn[j][c0 + i]);
      float q = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) q = fmaf(S[i], kn[i], q);
      q += __shfl_xor(q, 1, 32);
      q += __shfl_xor(q, 2, 32);
      const float d = p.beta[j] * (vv[j] - q);
#pragma unroll
      for (int i = 0; i < 32; ++i) S[i] = fmaf(d, kn[i], S[i]);
    }
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) o = fmaf(S[i], p.qn[c0 + i], o);
    o += __shfl_xor(o, 1, 32);
    o += __shfl_xor(o, 2, 32);
    if ((lane & 3) == 0) a.out[static_cast<std::size_t>(t) * H * V + h * V + r] = ToBf(o);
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
                                   float* q8, float* w_eff, std::uint16_t* q16) {
  __shared__ float scratch[32];
  const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
  float qv;
  const float scale = Ue8m0Quant(Bf(q[static_cast<std::size_t>(t) * ldq + h * Di + i]), scratch, &qv);
  q8[(static_cast<std::size_t>(t) * H + h) * Di + i] = qv;
  if (q16) q16[(static_cast<std::size_t>(t) * H + h) * Di + i] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(qv));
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

// ---------------------------------------------------------------- batched DSA (prefill and decode)
//
// Indexer top-k for T query rows without storing the T x ctx scores: the scores are recomputed by
// IdxPassKernel for four 8-bit radix digits of their order key (histograms per row, IdxSelectKernel picks
// the digit holding the k-th largest), then an emit pass marks keys above the exact threshold and ties in
// bitmasks, and IdxCompactKernel writes each row's indices in ascending order (ties: lowest index first).
// Scores: WMMA over FP8 codes as f16 (exact), f32 accumulation.

using H16 = __attribute__((ext_vector_type(16))) _Float16;

constexpr int kIdxKeys = 128, kIdxTok = 16, kIdxDi = 128, kIdxH = 4;

// 16 E4M3 codes -> 16 f16 holding 2^-8 of their values.
__device__ __forceinline__ H16 Fp8x16ToF16(uint4 u) {
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
  union {
    H16 h;
    std::uint32_t v[8];
  } r;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t lo = (w[j] & 0xFFu) | ((w[j] & 0xFF00u) << 8);
    const std::uint32_t hi = ((w[j] >> 16) & 0xFFu) | ((w[j] >> 8) & 0xFF0000u);
    r.v[2 * j] = ((lo & 0x00800080u) << 8) | ((lo & 0x007F007Fu) << 7);
    r.v[2 * j + 1] = ((hi & 0x00800080u) << 8) | ((hi & 0x007F007Fu) << 7);
  }
  return r.h;
}

enum class IdxMode : int { kHist0, kHist1, kHist2, kHist3, kEmit, kScores, kScoresHist0 };

// NJ: 4-row groups per tile (NJ < 4 only when the call has at most 4 * NJ rows: decode and verify). KI: 16-key
// sub-tiles per wave (64 * KI keys per block; 4 was slower, as was 4 for NJ = 1). Measured 2026-12-18.
template <IdxMode M, int NJ = 4, int KI = kIdxKeys / 64>
__global__ __launch_bounds__(128) void IdxPassKernel(IdxArgs a) {
  // Every pass must compute bit-identical scores: no FMA contraction that could differ between instantiations.
#pragma clang fp contract(off)
  constexpr int kKeys = 64 * KI;  // keys per block: 4 waves x KI sub-tiles of 16
  __shared__ std::uint32_t lds[kIdxTok * (kKeys > 128 ? kKeys : 128)];
  auto hist = reinterpret_cast<std::uint32_t(*)[128]>(lds);  // 256 u16 bins per row, packed in pairs
  const int lane = threadIdx.x & 31, kg = threadIdx.x >> 5;
  // Grid (row tiles, key tiles): the row tiles of one key tile run together, so its keys are read from DRAM once.
  const int n0 = blockIdx.y * kKeys, t0 = blockIdx.x * kIdxTok;
  const int last_t = min(t0 + 4 * NJ, a.T) - 1;
  if (n0 > a.pos0 + last_t) return;               // every key is in the future of every row
  if (a.pos0 + last_t + 1 <= a.topk) return;       // no row of the tile needs selection
  const int rows = last_t - t0 + 1;
  if constexpr (M != IdxMode::kEmit && M != IdxMode::kScores) {
    for (int i = threadIdx.x; i < rows * 128; i += 128) (&hist[0][0])[i] = 0;
    __syncthreads();
  }
  constexpr bool kStore = M == IdxMode::kScores || M == IdxMode::kScoresHist0;
  float(*tile)[kKeys] = reinterpret_cast<float(*)[kKeys]>(lds);  // kScores: [kIdxTok][kKeys]
  const int nmax = a.pos0 + a.T;  // keys stored so far
  Acc acc[KI][NJ];
#pragma unroll
  for (int i = 0; i < KI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j) acc[i][j] = Acc{};
  const std::uint8_t* krow[KI];
#pragma unroll
  for (int i = 0; i < KI; ++i) {
    const int n = min(n0 + kg * 16 * KI + i * 16 + (lane & 15), nmax - 1);
    krow[i] = a.codes + static_cast<std::size_t>(n) * kIdxDi;
  }
  // B columns: (token, head) = (j * 4 + c / 4, c % 4); rows past T read row T - 1 (never used).
  const std::uint16_t* qcol[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c = lane & 15, t = min(t0 + j * 4 + (c >> 2), a.T - 1), h = c & 3;
    qcol[j] = a.q16 + (static_cast<std::size_t>(t) * kIdxH + h) * kIdxDi;
  }
#pragma unroll
  for (int ks = 0; ks < kIdxDi / 16; ++ks) {
    H16 af[KI], bf[NJ];
#pragma unroll
    for (int i = 0; i < KI; ++i) af[i] = Fp8x16ToF16(*reinterpret_cast<const uint4*>(krow[i] + ks * 16));
#pragma unroll
    for (int j = 0; j < NJ; ++j) bf[j] = *reinterpret_cast<const H16*>(qcol[j] + ks * 16);
#pragma unroll
    for (int i = 0; i < KI; ++i)
#pragma unroll
      for (int j = 0; j < NJ; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], acc[i][j]);
  }
  float wv[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c = lane & 15, t = t0 + j * 4 + (c >> 2);
    wv[j] = t < a.T ? a.w_eff[t * kIdxH + (c & 3)] : 0.0f;
  }
#pragma unroll
  for (int i = 0; i < KI; ++i)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int n = n0 + kg * 16 * KI + i * 16 + 2 * l + (lane >> 4);
      const float ks = a.scales[min(n, nmax - 1)] * 256.0f;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int c = lane & 15, tl = j * 4 + (c >> 2), h = c & 3, t = t0 + tl;
        float v = fmaxf(acc[i][j][l] * ks, 0.0f) * wv[j];
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        if (h != 0 || t >= a.T || n > a.pos0 + t || a.pos0 + t + 1 <= a.topk) continue;
        const std::uint32_t key = OrderKey(v);
        if constexpr (kStore) {
          // Stored scores go through an LDS tile (written out row by row below, coalesced); hist is free here.
          if (a.debug_scores) a.debug_scores[static_cast<std::size_t>(t) * (a.pos0 + a.T) + n] = v;
          else if constexpr (M == IdxMode::kScores) tile[tl][n - n0] = v;
          else a.stored[static_cast<std::size_t>(t) * a.stored_ld + n] = v;
          if constexpr (M == IdxMode::kScoresHist0) atomicAdd(&hist[tl][(key >> 24) >> 1], 1u << (16 * ((key >> 24) & 1)));
        } else if constexpr (M == IdxMode::kEmit) {
          const std::uint32_t thr = a.prefix[t];
          std::uint32_t* m = nullptr;
          if (key > thr) m = a.above;
          else if (key == thr) m = a.ties;
          if (m) atomicOr(m + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
        } else if constexpr (M != IdxMode::kScoresHist0) {
          constexpr int d = static_cast<int>(M), shift = 24 - 8 * d;
          if (d > 0 && (key >> (shift + 8)) != a.prefix[t]) continue;
          const std::uint32_t bin = (key >> shift) & 0xFFu;
          atomicAdd(&hist[tl][bin >> 1], 1u << (16 * (bin & 1)));
        }
      }
    }
  if constexpr (M == IdxMode::kScores) {
    if (!a.debug_scores) {
      __syncthreads();
      for (int x = threadIdx.x; x < kKeys; x += 128) {
        const int n = n0 + x;
        if (n >= nmax) break;
        for (int tl = 0; tl < rows; ++tl) {
          const int t = t0 + tl;
          if (n <= a.pos0 + t && a.pos0 + t + 1 > a.topk) a.stored[static_cast<std::size_t>(t) * a.stored_ld + n] = tile[tl][x];
        }
      }
    }
  }
  if constexpr (M != IdxMode::kEmit && M != IdxMode::kScores) {
    __syncthreads();
    for (int i = threadIdx.x; i < rows * 128; i += 128) {
      const std::uint32_t v = (&hist[0][0])[i];
      const int t = t0 + i / 128, b = (i % 128) * 2;
      if (v == 0) continue;
      std::uint32_t* g = a.hist + static_cast<std::size_t>(t) * 256 + b;
      if (v & 0xFFFFu) atomicAdd(g, v & 0xFFFFu);
      if (v >> 16) atomicAdd(g + 1, v >> 16);
    }
  }
}

// Stored-score selection (few rows): the same radix passes over scores written once by IdxPassKernel<kScores>.
// Block = (1024 keys, row). D < 4: histogram of digit D of keys matching the row's prefix. D == 4: emit masks.
constexpr int kIdxScoreChunk = 1024;
template <int D>
__global__ __launch_bounds__(256) void IdxScorePassKernel(IdxArgs a) {
  __shared__ std::uint32_t hist[256];
  const int t = blockIdx.y, n0 = blockIdx.x * kIdxScoreChunk, ctx = a.pos0 + t + 1;
  if (ctx <= a.topk || n0 >= ctx) return;
  const float* sc = a.stored + static_cast<std::size_t>(t) * a.stored_ld;
  const int n1 = min(n0 + kIdxScoreChunk, ctx);
  if constexpr (D < 4) {
    hist[threadIdx.x] = 0;
    __syncthreads();
    constexpr int shift = 24 - 8 * D;
    const std::uint32_t pre = D > 0 ? a.prefix[t] : 0u;
    for (int n = n0 + threadIdx.x; n < n1; n += 256) {
      const std::uint32_t key = OrderKey(sc[n]);
      if (D > 0 && (key >> (shift + 8)) != pre) continue;
      atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    const std::uint32_t v = hist[threadIdx.x];
    if (v) atomicAdd(a.hist + static_cast<std::size_t>(t) * 256 + threadIdx.x, v);
  } else {
    const std::uint32_t thr = a.prefix[t];
    for (int n = n0 + threadIdx.x; n < n1; n += 256) {
      const std::uint32_t key = OrderKey(sc[n]);
      std::uint32_t* m = key > thr ? a.above : key == thr ? a.ties : nullptr;
      if (m) atomicOr(m + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
    }
  }
}

// List path, after digit 0 (prefix = top 8 bits of the threshold): keys above it set their above bit; keys equal
// to it are appended to the row's list and counted in the digit-1 histogram. Block = (1024 keys, row).
__global__ __launch_bounds__(256) void IdxListBuildKernel(IdxArgs a) {
  __shared__ std::uint32_t hist[256];
  const int t = blockIdx.y, n0 = blockIdx.x * kIdxScoreChunk, ctx = a.pos0 + t + 1;
  if (ctx <= a.topk || n0 >= ctx) return;
  const int lane = threadIdx.x & 31;
  const float* sc = a.stored + static_cast<std::size_t>(t) * a.stored_ld;
  std::uint32_t* list = a.list + static_cast<std::size_t>(t) * a.stored_ld;
  const std::uint32_t pre = a.prefix[t];
  hist[threadIdx.x] = 0;
  __syncthreads();
  const int n1 = min(n0 + kIdxScoreChunk, ctx);
  for (int c0 = n0; c0 < n1; c0 += 256) {
    const int n = c0 + threadIdx.x;
    bool tie = false;
    if (n < n1) {
      const std::uint32_t key = OrderKey(sc[n]);
      const std::uint32_t top = key >> 24;
      if (top > pre) atomicOr(a.above + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
      tie = top == pre;
      if (tie) atomicAdd(&hist[(key >> 16) & 0xFFu], 1u);
    }
    // Per-wave reservation in the row's list (no block barrier).
    const std::uint32_t m = static_cast<std::uint32_t>(__ballot(tie));
    if (m) {
      std::uint32_t base = 0;
      if (lane == 0) base = atomicAdd(a.list_count + t, static_cast<std::uint32_t>(__popc(m)));
      base = __shfl(base, 0, 32);
      if (tie) list[base + __popc(m & ((1u << lane) - 1u))] = static_cast<std::uint32_t>(n);
    }
  }
  __syncthreads();
  const std::uint32_t v = hist[threadIdx.x];
  if (v) atomicAdd(a.hist + static_cast<std::size_t>(t) * 256 + threadIdx.x, v);
}

// List path, digits 2 and 3 (D < 4: histogram of digit D of listed keys matching the prefix) and the emit (D == 4).
// Block = (slice, row); blocks stride over the row's list.
// With list2_count, where the pairs fit after the list (3 * count + 2 <= stored_ld): digit 2 marks listed keys above
// the 16-bit prefix, copies those equal to it as (index, key) pairs after the list, and digit 3 and the emit read
// only the pairs.
constexpr int kIdxListBlocks = 32;
template <int D>
__global__ __launch_bounds__(256) void IdxListPassKernel(IdxArgs a) {
  __shared__ std::uint32_t hist[256];
  const int t = blockIdx.y, ctx = a.pos0 + t + 1;
  if (ctx <= a.topk) return;
  const int lane = threadIdx.x & 31;
  const float* sc = a.stored + static_cast<std::size_t>(t) * a.stored_ld;
  std::uint32_t* list = a.list + static_cast<std::size_t>(t) * a.stored_ld;
  const std::uint32_t count = a.list_count[t];
  const std::uint32_t pre = a.prefix[t];
  const bool pairs = a.list2_count && 3ull * count + 2 <= a.stored_ld;
  std::uint32_t* pl = list + ((count + 1u) & ~1u);
  if constexpr (D < 4) {
    hist[threadIdx.x] = 0;
    __syncthreads();
    constexpr int shift = 24 - 8 * D;
    if (pairs && D == 3) {
      const std::uint32_t c2 = a.list2_count[t];
      for (std::uint32_t i = blockIdx.x * 256 + threadIdx.x; i < c2; i += kIdxListBlocks * 256) {
        const std::uint32_t key = pl[2 * i + 1];
        if ((key >> (shift + 8)) == pre) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      }
    } else {
      const std::uint32_t end = (count + 255u) & ~255u;  // whole waves iterate (ballot below)
      for (std::uint32_t i = blockIdx.x * 256 + threadIdx.x; i < end; i += kIdxListBlocks * 256) {
        std::uint32_t n = 0, key = 0;
        bool tie = false;
        if (i < count) {
          n = list[i];
          key = OrderKey(sc[n]);
          const std::uint32_t top = key >> (shift + 8);
          if (pairs && D == 2 && top > pre)
            atomicOr(a.above + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
          tie = top == pre;
          if (tie) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        if (pairs && D == 2) {
          const std::uint32_t m = static_cast<std::uint32_t>(__ballot(tie));
          if (m) {
            std::uint32_t base = 0;
            if (lane == 0) base = atomicAdd(a.list2_count + t, static_cast<std::uint32_t>(__popc(m)));
            base = __shfl(base, 0, 32);
            if (tie) {
              const std::uint32_t k = base + __popc(m & ((1u << lane) - 1u));
              pl[2 * k] = n;
              pl[2 * k + 1] = key;
            }
          }
        }
      }
    }
    __syncthreads();
    const std::uint32_t v = hist[threadIdx.x];
    if (v) atomicAdd(a.hist + static_cast<std::size_t>(t) * 256 + threadIdx.x, v);
  } else if (pairs) {
    const std::uint32_t c2 = a.list2_count[t];
    for (std::uint32_t i = blockIdx.x * 256 + threadIdx.x; i < c2; i += kIdxListBlocks * 256) {
      const std::uint32_t n = pl[2 * i], key = pl[2 * i + 1];
      std::uint32_t* m = key > pre ? a.above : key == pre ? a.ties : nullptr;
      if (m) atomicOr(m + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
    }
  } else {
    for (std::uint32_t i = blockIdx.x * 256 + threadIdx.x; i < count; i += kIdxListBlocks * 256) {
      const std::uint32_t n = list[i], key = OrderKey(sc[n]);
      std::uint32_t* m = key > pre ? a.above : key == pre ? a.ties : nullptr;
      if (m) atomicOr(m + static_cast<std::size_t>(t) * a.words + (n >> 5), 1u << (n & 31));
    }
  }
}

// One wave per row: the digit d holding the need-th largest key; clears the row's histogram.
__global__ __launch_bounds__(256) void IdxSelectKernel(IdxArgs a, int d) {
  const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (t >= a.T || a.pos0 + t + 1 <= a.topk) return;
  std::uint32_t* h = a.hist + static_cast<std::size_t>(t) * 256;
  std::uint32_t c[8], sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] = h[lane * 8 + i];
    h[lane * 8 + i] = 0;
    sum += c[i];
  }
  // count of keys in the bins of higher lanes
  std::uint32_t above = 0;
  for (int o = 1; o < 32; ++o) {
    const std::uint32_t v = __shfl(sum, lane + o, 32);
    if (lane + o < 32) above += v;
  }
  const std::uint32_t need = d == 0 ? static_cast<std::uint32_t>(a.topk) : a.need[t];
  // the lane whose bins hold the need-th largest: above < need <= above + sum
  const bool mine = above < need && need <= above + sum;
  if (mine) {
    std::uint32_t acc = above;
    int b = 7;
    for (; b > 0; --b) {
      if (acc + c[b] >= need) break;
      acc += c[b];
    }
    const std::uint32_t bin = static_cast<std::uint32_t>(lane * 8 + b);
    a.need[t] = need - acc;
    a.prefix[t] = d == 0 ? bin : (a.prefix[t] << 8) | bin;
  }
}

// One block per row: indices of keys above the threshold and the first `need` ties, ascending; clears masks.
__global__ __launch_bounds__(256) void IdxCompactKernel(IdxArgs a) {
  __shared__ std::uint32_t wsum[2][8];
  __shared__ std::uint32_t base_sel, base_tie;
  const int t = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int ctx = a.pos0 + t + 1;
  if (ctx <= a.topk) return;
  const int words = (ctx + 31) / 32;
  std::uint32_t* above = a.above + static_cast<std::size_t>(t) * a.words;
  std::uint32_t* ties = a.ties + static_cast<std::size_t>(t) * a.words;
  std::int32_t* sel = a.sel + static_cast<std::size_t>(t) * a.topk;
  const std::uint32_t need = a.need[t];
  if (threadIdx.x == 0) base_sel = 0, base_tie = 0;
  if (a.list_count && threadIdx.x == 0) a.list_count[t] = 0;
  if (a.list2_count && threadIdx.x == 0) a.list2_count[t] = 0;
  __syncthreads();
  for (int w0 = 0; w0 < words; w0 += 256) {
    const int w = w0 + threadIdx.x;
    std::uint32_t ab = 0, ti = 0;
    if (w < words) {
      ab = above[w];
      ti = ties[w];
      above[w] = 0;
      ties[w] = 0;
    }
    // ties taken before this word (exclusive scan of tie counts)
    const std::uint32_t nt = __popc(ti);
    std::uint32_t inc = nt;
    for (int o = 1; o < 32; o <<= 1) {
      const std::uint32_t v = __shfl_up(inc, o, 32);
      if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[0][wave] = inc;
    __syncthreads();
    std::uint32_t before = base_tie + inc - nt;
    for (int i = 0; i < wave; ++i) before += wsum[0][i];
    std::uint32_t take = before >= need ? 0u : min(need - before, nt);
    std::uint32_t tw = 0, tmp = ti;
    for (std::uint32_t k = 0; k < take; ++k) {
      const std::uint32_t low = tmp & (~tmp + 1u);
      tw |= low;
      tmp ^= low;
    }
    const std::uint32_t sw = ab | tw, ns = __popc(sw);
    std::uint32_t inc2 = ns;
    for (int o = 1; o < 32; o <<= 1) {
      const std::uint32_t v = __shfl_up(inc2, o, 32);
      if (lane >= o) inc2 += v;
    }
    if (lane == 31) wsum[1][wave] = inc2;
    __syncthreads();
    std::uint32_t pos = base_sel + inc2 - ns;
    for (int i = 0; i < wave; ++i) pos += wsum[1][i];
    for (std::uint32_t m = sw; m && pos < static_cast<std::uint32_t>(a.topk); m &= m - 1)
      sel[pos++] = w * 32 + __ffs(m) - 1;
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t s0 = 0, s1 = 0;
      for (int i = 0; i < 8; ++i) s0 += wsum[0][i], s1 += wsum[1][i];
      base_tie += s0;
      base_sel += s1;
    }
    __syncthreads();
  }
}

// IdxCompactKernel for few rows (decode, verify: one block would walk the words alone). Each thread owns a
// contiguous run of mask words; two block scans (ties before it, then selected keys before it) place its picks,
// so the indices and their order are those of a serial walk over the words.
constexpr int kIdxCompactThreads = 1024;
__device__ __forceinline__ std::uint32_t CompactExclScan(std::uint32_t v, std::uint32_t* wsum /*[33]*/) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  std::uint32_t inc = v;
  for (int o = 1; o < 32; o <<= 1) {
    const std::uint32_t u = __shfl_up(inc, o, 32);
    if (lane >= o) inc += u;
  }
  if (lane == 31) wsum[wave] = inc;
  __syncthreads();
  if (wave == 0) {
    const std::uint32_t w = lane < kIdxCompactThreads / 32 ? wsum[lane] : 0u;
    std::uint32_t wi = w;
    for (int o = 1; o < 32; o <<= 1) {
      const std::uint32_t u = __shfl_up(wi, o, 32);
      if (lane >= o) wi += u;
    }
    if (lane < kIdxCompactThreads / 32) wsum[lane] = wi - w;
  }
  __syncthreads();
  const std::uint32_t r = wsum[wave] + inc - v;
  __syncthreads();  // wsum is reused by the next scan
  return r;
}

__global__ __launch_bounds__(kIdxCompactThreads) void IdxCompactFewKernel(IdxArgs a) {
  __shared__ std::uint32_t wsum[33];
  const int t = blockIdx.x;
  const int ctx = a.pos0 + t + 1;
  if (ctx <= a.topk) return;
  const int words = (ctx + 31) / 32;
  std::uint32_t* above = a.above + static_cast<std::size_t>(t) * a.words;
  std::uint32_t* ties = a.ties + static_cast<std::size_t>(t) * a.words;
  std::int32_t* sel = a.sel + static_cast<std::size_t>(t) * a.topk;
  const std::uint32_t need = a.need[t];
  if (a.list_count && threadIdx.x == 0) a.list_count[t] = 0;
  if (a.list2_count && threadIdx.x == 0) a.list2_count[t] = 0;
  const int per = (words + kIdxCompactThreads - 1) / kIdxCompactThreads;
  const int w0 = min(words, static_cast<int>(threadIdx.x) * per), w1 = min(words, w0 + per);
  std::uint32_t nt = 0, na = 0;
  for (int w = w0; w < w1; ++w) nt += __popc(ties[w]), na += __popc(above[w]);
  const std::uint32_t tb = CompactExclScan(nt, wsum);  // ties in earlier words
  const std::uint32_t take = tb >= need ? 0u : min(need - tb, nt);
  std::uint32_t pos = CompactExclScan(na + take, wsum);  // picks in earlier words
  std::uint32_t left = take;
  for (int w = w0; w < w1; ++w) {
    const std::uint32_t ab = above[w];
    std::uint32_t ti = ties[w], tw = 0;
    above[w] = 0;
    ties[w] = 0;
    for (; left && ti; --left) {  // the lowest ties first
      const std::uint32_t low = ti & (~ti + 1u);
      tw |= low;
      ti ^= low;
    }
    for (std::uint32_t m = ab | tw; m && pos < static_cast<std::uint32_t>(a.topk); m &= m - 1)
      sel[pos++] = w * 32 + __ffs(m) - 1;
  }
}

// Few rows: IdxCompactFewKernel (one 1024-thread scan; 524K, 1 row: 92 -> 35 us). Many rows: the coalesced
// 256-thread walk (the GPU is full there, and the few-row kernel's per-thread word runs read uncoalesced).
static void IdxCompact(const IdxArgs& a, int T, hipStream_t stream) {
  if (T <= 16) IdxCompactFewKernel<<<T, kIdxCompactThreads, 0, stream>>>(a);
  else IdxCompactKernel<<<T, 256, 0, stream>>>(a);
}

// Row t's session: its caches and position (AttnRowsArgs::groups).
struct AttnRowSrc {
  const std::uint8_t* kc;
  const float* ks;
  const std::uint8_t* vc;
  const float* vs;
  int ctx;
};
__device__ __forceinline__ AttnRowSrc AttnRow(const AttnRowsArgs& a, int t) {
  if (!a.groups) return {a.kc, a.ks, a.vc, a.vs, a.pos0 + t + 1};
  int g = 0;
  while (g + 1 < a.groups && t >= a.g_r0[g + 1]) ++g;
  return {a.g_kc[g], a.g_ks[g], a.g_vc[g], a.g_vs[g], a.g_pos0[g] + (t - a.g_r0[g]) + 1};
}

// Sparse MQA attention for T rows, one block per (row, chunk of kAttnChunk keys) with all heads (shared K/V
// decode). Row t attends to keys 0..ctx-1 when ctx <= topk, else to its topk selected keys (ascending).
// Per-head arithmetic as AttnChunkKernel / AttnCombineKernel.
template <int H, int D>
__global__ __launch_bounds__(kAttnChunk) void AttnRowsKernel(AttnRowsArgs a) {
  __shared__ float q[D][H];
  __shared__ float p[H][kAttnChunk];
  __shared__ int pos[kAttnChunk];
  __shared__ float red[H][kAttnChunk / 32];
  const int c = blockIdx.x, t = blockIdx.y, j = threadIdx.x, lane = j & 31, wave = j >> 5;
  const AttnRowSrc src = AttnRow(a, t);
  const int ctx = src.ctx;
  const bool dense = ctx <= a.topk;
  const int count = dense ? ctx : a.topk;
  if (c * kAttnChunk >= count) return;
  for (int i = j; i < D * H; i += kAttnChunk) {
    const int h = i / D, d = i % D;
    q[d][h] = Bf(a.q[static_cast<std::size_t>(t) * a.ldq + h * D + d]);
  }
  const int idx = c * kAttnChunk + j;
  const bool valid = idx < count;
  pos[j] = valid ? (dense ? idx : a.sel[static_cast<std::size_t>(t) * a.topk + idx]) : 0;
  __syncthreads();
  float s[H];
#pragma unroll
  for (int h = 0; h < H; ++h) s[h] = -FLT_MAX;
  if (valid) {
    const std::uint8_t* kr = src.kc + static_cast<std::size_t>(pos[j]) * D;
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.0f;
    for (int g = 0; g < D / 128; ++g) {
      const float ks = src.ks[static_cast<std::size_t>(pos[j]) * (D / 128) + g];
      float dg[H];
#pragma unroll
      for (int h = 0; h < H; ++h) dg[h] = 0.0f;
      const uint4* r = reinterpret_cast<const uint4*>(kr + g * 128);
      for (int cc = 0; cc < 8; ++cc) {
        const uint4 u = r[cc];
        const std::uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float kv = Fp8((x[jj] >> (8 * b)) & 0xFFu);
            const float4* qq = reinterpret_cast<const float4*>(&q[g * 128 + cc * 16 + jj * 4 + b][0]);
#pragma unroll
            for (int h4 = 0; h4 < H / 4; ++h4) {
              const float4 qv = qq[h4];
              dg[h4 * 4 + 0] = fmaf(qv.x, kv, dg[h4 * 4 + 0]);
              dg[h4 * 4 + 1] = fmaf(qv.y, kv, dg[h4 * 4 + 1]);
              dg[h4 * 4 + 2] = fmaf(qv.z, kv, dg[h4 * 4 + 2]);
              dg[h4 * 4 + 3] = fmaf(qv.w, kv, dg[h4 * 4 + 3]);
            }
          }
      }
#pragma unroll
      for (int h = 0; h < H; ++h) acc[h] = fmaf(dg[h], ks, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h) s[h] = acc[h] * a.scale;
  }
  // per-head block max and sum, in BlockMax / BlockSum order
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const float m = WaveMax(s[h]);
    if (lane == 0) red[h][wave] = m;
  }
  __syncthreads();
  float mh[H];
#pragma unroll
  for (int h = 0; h < H; ++h) {
    float m = -FLT_MAX;
    for (int i = 0; i < kAttnChunk / 32; ++i) m = fmaxf(m, red[h][i]);
    mh[h] = m;
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const float pv = valid ? expf(s[h] - mh[h]) : 0.0f;
    p[h][j] = pv;
    const float l = WaveSum(pv);
    if (lane == 0) red[h][wave] = l;
  }
  __syncthreads();
  const int n = min(kAttnChunk, count - c * kAttnChunk);
  const int chunks = kMaxAttnChunks;
  for (int d = j; d < D; d += kAttnChunk) {
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.0f;
    for (int i = 0; i < n; ++i) {
      const std::size_t ps = static_cast<std::size_t>(pos[i]);
      const float v = Fp8(src.vc[ps * D + d]) * src.vs[ps * (D / 128) + d / 128];
#pragma unroll
      for (int h = 0; h < H; ++h) acc[h] = fmaf(p[h][i], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h)
      a.partial[((static_cast<std::size_t>(t) * H + h) * chunks + c) * (D + 2) + 2 + d] = acc[h];
  }
  if (j < H) {
    float l = 0.0f;
    for (int i = 0; i < kAttnChunk / 32; ++i) l += red[j][i];
    float* o = a.partial + ((static_cast<std::size_t>(t) * H + j) * chunks + c) * (D + 2);
    o[0] = mh[j];
    o[1] = l;
  }
}

// Sparse MQA attention on WMMA for many rows: one block (4 waves) per row streams its keys in chunks of
// kAwKeys with an online softmax. S = Q K^T (bf16 Q, K decoded exactly with its power-of-two scale), f32 softmax,
// O = P V with P split into bf16 hi + lo (about 16 mantissa bits) and V decoded exactly into a transposed LDS tile.
constexpr int kAwKeys = 64;
template <int H, int D>
__global__ __launch_bounds__(128) void AttnWmmaKernel(AttnRowsArgs a) {
  static_assert(H == 16 && D % 128 == 0, "AttnWmma shape");
  constexpr int KS = D / 16;        // QK k-steps
  constexpr int DFW = D / 16 / 4;   // d fragments per wave
  constexpr int QLD = D + 8, VLD = kAwKeys + 8, PLD = kAwKeys + 8;
  __shared__ __attribute__((aligned(16))) std::uint16_t Qs[H * QLD];
  __shared__ __attribute__((aligned(16))) std::uint16_t Vt[D * VLD];
  __shared__ __attribute__((aligned(16))) std::uint16_t Ph[H * PLD];
  __shared__ __attribute__((aligned(16))) std::uint16_t Pl[H * PLD];
  __shared__ float red[4][H];
  __shared__ float ms[H], ls[H], al[H];
  __shared__ int pos[kAwKeys];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, sl = lane & 15, half = lane >> 4;
  const int ctx = a.pos0 + t + 1;
  const bool dense = ctx <= a.topk;
  const int count = dense ? ctx : a.topk;
  for (int i = tid; i < H * D / 8; i += 128) {
    const int h = i / (D / 8), d8 = i % (D / 8);
    *reinterpret_cast<U32x4*>(&Qs[h * QLD + d8 * 8]) =
        *reinterpret_cast<const U32x4*>(a.q + static_cast<std::size_t>(t) * a.ldq + h * D + d8 * 8);
  }
  if (tid < H) ms[tid] = -FLT_MAX, ls[tid] = 0.0f;
  Acc o[DFW];
#pragma unroll
  for (int j = 0; j < DFW; ++j) o[j] = Acc{};

  for (int c0 = 0; c0 < count; c0 += kAwKeys) {
    const int n = min(kAwKeys, count - c0);
    if (tid < kAwKeys) {
      const int idx = c0 + tid;
      pos[tid] = tid < n ? (dense ? idx : a.sel[static_cast<std::size_t>(t) * a.topk + idx]) : 0;
    }
    __syncthreads();
    // V tile, transposed: task = (key pair, 32-wide d segment); each writes 32 (d, pair) words.
#pragma unroll
    for (int r = 0; r < (kAwKeys / 2) * (D / 32) / 128; ++r) {
      const int task = tid + r * 128, kp = task % (kAwKeys / 2), seg = task / (kAwKeys / 2);
      const int k0 = pos[2 * kp], k1 = pos[2 * kp + 1];
      const float s0 = a.vs[static_cast<std::size_t>(k0) * (D / 128) + seg * 32 / 128] * 256.0f;
      const float s1 = a.vs[static_cast<std::size_t>(k1) * (D / 128) + seg * 32 / 128] * 256.0f;
      const U32x4* v0 = reinterpret_cast<const U32x4*>(a.vc + static_cast<std::size_t>(k0) * D + seg * 32);
      const U32x4* v1 = reinterpret_cast<const U32x4*>(a.vc + static_cast<std::size_t>(k1) * D + seg * 32);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const U32x4 x0 = v0[hh], x1 = v1[hh];
        std::uint32_t d0[8], d1[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          Fp8x4ToBf(x0[q], s0, d0 + 2 * q);
          Fp8x4ToBf(x1[q], s1, d1 + 2 * q);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int d = seg * 32 + hh * 16 + 2 * e;
          *reinterpret_cast<std::uint32_t*>(&Vt[d * VLD + 2 * kp]) = __builtin_amdgcn_perm(d1[e], d0[e], 0x05040100u);
          *reinterpret_cast<std::uint32_t*>(&Vt[(d + 1) * VLD + 2 * kp]) =
              __builtin_amdgcn_perm(d1[e], d0[e], 0x07060302u);
        }
      }
    }
    // S for this wave's 16 keys: B = K rows read straight from the cache, decoded with their scale.
    const int kk = w * 16 + sl, kpos = pos[kk];
    const std::uint8_t* kr = a.kc + static_cast<std::size_t>(kpos) * D;
    Acc sacc = Acc{};
#pragma unroll 4
    for (int st = 0; st < KS; ++st) {
      const float ksc = a.ks[static_cast<std::size_t>(kpos) * (D / 128) + st / 8] * 256.0f;
      const U32x4 x = *reinterpret_cast<const U32x4*>(kr + st * 16);
      union {
        Frag f;
        std::uint32_t u[8];
      } b;
#pragma unroll
      for (int q = 0; q < 4; ++q) Fp8x4ToBf(x[q], ksc, b.u + 2 * q);
      const Frag qa = LoadFrag(reinterpret_cast<const bf16*>(&Qs[sl * QLD + st * 16]));
      sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa, b.f, sacc);
    }
    // Online softmax. sacc[l]: head 2l + half, key kk.
    const bool kvalid = kk < n;
    float sv[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      sv[l] = kvalid ? sacc[l] * a.scale : -FLT_MAX;
      float m = sv[l];
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) m = fmaxf(m, __shfl_xor(m, o2, 32));
      if (sl == 0) red[w][2 * l + half] = m;
    }
    __syncthreads();
    if (tid < H) {
      const float cm = fmaxf(fmaxf(red[0][tid], red[1][tid]), fmaxf(red[2][tid], red[3][tid]));
      const float mo = ms[tid], mn = fmaxf(mo, cm);
      al[tid] = expf(mo - mn);
      ms[tid] = mn;
    }
    __syncthreads();
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int h = 2 * l + half;
      const float pv = kvalid ? expf(sv[l] - ms[h]) : 0.0f;
      float sum = pv;
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
      if (sl == 0) red[w][h] = sum;
      const bf16 hi = ToBf(pv);
      Ph[h * PLD + kk] = hi;
      Pl[h * PLD + kk] = ToBf(pv - Bf(hi));
    }
    __syncthreads();
    if (tid < H) ls[tid] = ls[tid] * al[tid] + ((red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]));
    // O = O * alpha + P V for this wave's d fragments.
#pragma unroll
    for (int j = 0; j < DFW; ++j)
#pragma unroll
      for (int l = 0; l < 8; ++l) o[j][l] *= al[2 * l + half];
#pragma unroll
    for (int st = 0; st < kAwKeys / 16; ++st) {
      const Frag ph = LoadFrag(reinterpret_cast<const bf16*>(&Ph[sl * PLD + st * 16]));
      const Frag pl = LoadFrag(reinterpret_cast<const bf16*>(&Pl[sl * PLD + st * 16]));
#pragma unroll
      for (int j = 0; j < DFW; ++j) {
        const Frag vb = LoadFrag(reinterpret_cast<const bf16*>(&Vt[((w * DFW + j) * 16 + sl) * VLD + st * 16]));
        o[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ph, vb, o[j]);
        o[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pl, vb, o[j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < DFW; ++j)
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int h = 2 * l + half, d = (w * DFW + j) * 16 + sl;
      a.out[static_cast<std::size_t>(t) * a.ldo + h * D + d] = ToBf(o[j][l] / ls[h]);
    }
}

__global__ void AttnRowsCombineKernel(AttnRowsArgs a, int H, int D) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int ctx = AttnRow(a, t).ctx;
  const int count = ctx <= a.topk ? ctx : a.topk;
  const int chunks = (count + kAttnChunk - 1) / kAttnChunk;
  const float* base = a.partial + (static_cast<std::size_t>(t) * H + h) * kMaxAttnChunks * (D + 2);
  float M = -FLT_MAX;
  for (int c = 0; c < chunks; ++c) M = fmaxf(M, base[c * (D + 2)]);
  float L = 0.0f;
  for (int c = 0; c < chunks; ++c) L += base[c * (D + 2) + 1] * expf(base[c * (D + 2)] - M);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) acc += base[c * (D + 2) + 2 + d] * expf(base[c * (D + 2)] - M);
    a.out[static_cast<std::size_t>(t) * a.ldo + h * D + d] = ToBf(acc / L);
  }
}

__global__ void FillKernel(float* dst, int n, float v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = v;
}
__global__ void ScatterKernel(const float* src, int n, const std::int32_t* map, float* dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[map[i]] = src[i];
}

__global__ __launch_bounds__(1024) void ArgmaxKernel(const float* x, int n, std::int32_t* idx,
                                                     const std::int32_t* map, float* prob) {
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
    *idx = map ? map[id] : id;
    bv[0] = v;
  }
  if (!prob) return;
  __syncthreads();
  const float m = bv[0];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(x[i] - m);
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor(sum, o, 32);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int w = 0; w < 32; ++w) t += bv[w];
    *prob = 1.0f / t;
  }
}

}  // namespace

void Gemv(const GemvArgs& in, hipStream_t stream) {
  if (in.m.k % 32 != 0) throw std::invalid_argument("Gemv: k must be a multiple of 32");
  if (in.epi == Epi::kRelu2ExpertQ) throw std::invalid_argument("Gemv: kRelu2ExpertQ is for Gemm");
  if (!in.m.experts && in.tokens > kGemvMaxTokens) throw std::invalid_argument("Gemv: too many tokens");
  if (in.row_ids && (in.m.experts || in.tokens != 1 || in.act_quant))
    throw std::invalid_argument("Gemv: row_ids need one dense token");
  static const bool use_ref = std::getenv("NEMOCHONK_GEMV_REF") != nullptr;  // A/B against the first version
  if (use_ref && !in.row_ids && !in.m.tile) {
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
  if (a.m.experts && a.m.tile) {
    if (a.m.tile != 256 || a.m.fmt != Fmt::kFp4 || a.m.k > 4096 || a.m.n % 256)
      throw std::invalid_argument("Gemv: tiled experts need MXFP4, tile 256, k <= 4096");
    // S: waves per 32-row chunk (long rows split their groups); tuned with nemochonk_gemv_bench.
    static const int s_env = [] {
      const char* e = std::getenv("NEMOCHONK_TILED_S");
      return e ? std::atoi(e) : 0;
    }();
    const int groups = a.m.k / 32;
    (void)groups;
    const int S = s_env ? s_env : 2;  // bench: S=2 best for e1 (4096x768) and e2 (768x4096)
    auto launch = [&](auto kern, int chunks) {
      const dim3 grid((a.m.n + 32 * chunks - 1) / (32 * chunks), a.slots);
      kern<<<grid, 256, 0, stream>>>(a);
    };
    if (a.work) {  // grouped by expert
      if (!a.order || !a.work_count || a.max_work < 1) throw std::invalid_argument("Gemv: work needs order");
      const dim3 grid((a.m.n + 32 * 4 - 1) / (32 * 4), a.max_work);
      if (S != 2) throw std::invalid_argument("Gemv: grouped experts use S = 2");
      GemvTiledExpertGroupKernel<2, 4, kGemvExpertTile><<<grid, 256, 0, stream>>>(a);
      LAUNCH_CHECK("Gemv grouped experts");
      return;
    }
    if (S >= 8) launch(GemvTiledExpertKernel<8, 2>, 1);
    else if (S >= 4) launch(GemvTiledExpertKernel<4, 4>, 2);
    else if (S >= 2) launch(GemvTiledExpertKernel<2, 4>, 4);
    else launch(GemvTiledExpertKernel<1, 4>, 8);
    LAUNCH_CHECK("Gemv tiled experts");
    return;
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

static void GemmCheck(const GemmArgs& a) {
  if (a.m.k % 32 != 0) throw std::invalid_argument("Gemm: k must be a multiple of 32");
  if (a.m.experts ? (!a.order || !a.work || !a.work_count || a.max_work <= 0) : a.tokens <= 0)
    throw std::invalid_argument("Gemm: no rows");
}

void GemmReference(const GemmArgs& a, hipStream_t stream) {
  GemmCheck(a);
  if (a.epi == Epi::kRelu2ExpertQ) throw std::invalid_argument("GemmReference: kRelu2ExpertQ");
  switch (a.m.fmt) {
    case Fmt::kBf16: GemmFmt<Fmt::kBf16>(a, stream); break;
    case Fmt::kQ8: GemmFmt<Fmt::kQ8>(a, stream); break;
    case Fmt::kFp8: GemmFmt<Fmt::kFp8>(a, stream); break;
    case Fmt::kFp4: GemmFmt<Fmt::kFp4>(a, stream); break;
  }
  LAUNCH_CHECK("GemmReference");
}

void Gemm(const GemmArgs& a, hipStream_t stream) {
  static const bool use_ref = std::getenv("NEMOCHONK_GEMM_REF") != nullptr;  // A/B against the first version
  if (use_ref) return GemmReference(a, stream);
  GemmCheck(a);
  if (a.epi == Epi::kRelu2ExpertQ && (!a.m.experts || a.m.n % 32 != 0 || a.m.k % 64 != 0))
    throw std::invalid_argument("Gemm: kRelu2ExpertQ needs the tiled expert path");
  switch (a.m.fmt) {
    case Fmt::kBf16: TileGemmFmt<Fmt::kBf16>(a, stream); break;
    case Fmt::kQ8: TileGemmFmt<Fmt::kQ8>(a, stream); break;
    case Fmt::kFp8: TileGemmFmt<Fmt::kFp8>(a, stream); break;
    case Fmt::kFp4: TileGemmFmt<Fmt::kFp4>(a, stream); break;
  }
  LAUNCH_CHECK("Gemm");
}

void ExpertPlan(const std::int32_t* ids, int slots, int experts, std::int32_t* order, ExpertWork* work,
                std::int32_t* work_count, hipStream_t stream, int tile) {
  if (experts > 1024 || tile < 1) throw std::invalid_argument("ExpertPlan: experts");
  ExpertPlanKernel<<<1, 1024, 0, stream>>>(ids, slots, experts, order, work, work_count, tile);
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

void RmsNormRows(const bf16* x, int ldx, const std::int32_t* ids, int T, int D, const bf16* w, float eps, bf16* out,
                 int ldo, hipStream_t stream) {
  RmsRowsKernel<<<T, 256, 0, stream>>>(x, ldx, ids, D, w, eps, out, ldo);
  LAUNCH_CHECK("RmsNormRows");
}

void GdpConv(const bf16* proj, int ldp, int T, int C, const float* cw, bf16* conv_state, bf16* y, hipStream_t stream,
             bf16* hist) {
  static const bool chunked = [] {  // NEMOCHONK_GDP_CONV_CHUNK=0: one thread walks all T tokens (A/B)
    const char* e = std::getenv("NEMOCHONK_GDP_CONV_CHUNK");
    return !e || std::atoi(e) != 0;
  }();
  if (chunked && !hist && T >= 2 * kGdpConvChunk) {
    const dim3 grid((C + 255) / 256, (T + kGdpConvChunk - 1) / kGdpConvChunk);
    GdpConvChunkKernel<<<grid, 256, 0, stream>>>(proj, ldp, T, C, cw, conv_state, y);
    GdpConvStateKernel<<<(C + 255) / 256, 256, 0, stream>>>(proj, ldp, T, C, conv_state);
    LAUNCH_CHECK("GdpConv");
    return;
  }
  GdpConvKernel<false><<<(C + 255) / 256, 256, 0, stream>>>(proj, ldp, T, C, cw, conv_state, y, hist, GdpGroups{});
  LAUNCH_CHECK("GdpConv");
}

static void CheckGdpGroups(const GdpGroups& g) {
  if (g.n < 1 || g.n > kMaxGdpGroups) throw std::invalid_argument("GdpGroups: count");
  for (int i = 0; i < g.n; ++i)
    if (g.T[i] < 1 || g.r0[i] < 0 || !g.state[i] || !g.conv[i]) throw std::invalid_argument("GdpGroups: group");
}

void GdpConvGroups(const bf16* proj, int ldp, int C, const float* cw, bf16* y, const GdpGroups& g,
                   hipStream_t stream) {
  CheckGdpGroups(g);
  GdpConvKernel<true><<<dim3((C + 255) / 256, g.n), 256, 0, stream>>>(proj, ldp, 0, C, cw, nullptr, y, nullptr, g);
  LAUNCH_CHECK("GdpConvGroups");
}

static bool GdpPrepPath(const GdpArgs& a) {
  static const int rows_from = [] {
    const char* e = std::getenv("NEMOCHONK_GDP_ROWS_FROM");  // tokens from which the two-step path is used
    return e ? std::atoi(e) : 16;
  }();
  return a.prep && (a.T >= rows_from || a.rows_path) && !a.hist;
}

void GdpRecurrence(const GdpArgs& a, hipStream_t stream) {
  if (a.K != 128 || a.V != 64 || a.U != 3) throw std::invalid_argument("GdpRecurrence: unsupported shape");
  if (GdpPrepPath(a)) {
    GdpPrepKernel<<<dim3(a.T, a.H), 128, 0, stream>>>(a);
    GdpRowsKernel<<<dim3(a.H, a.V / 8), 32, 0, stream>>>(a);
    LAUNCH_CHECK("GdpRecurrence");
    return;
  }
  GdpRecurrenceKernel<128, 64, 3, false><<<a.H, 256, 0, stream>>>(a, GdpGroups{});
  LAUNCH_CHECK("GdpRecurrence");
}

void GdpRecurrenceGroups(const GdpArgs& a, const GdpGroups& g, hipStream_t stream) {
  if (a.K != 128 || a.V != 64 || a.U != 3) throw std::invalid_argument("GdpRecurrence: unsupported shape");
  CheckGdpGroups(g);
  const std::size_t C = static_cast<std::size_t>(a.H) * (a.K + a.U * a.K + a.U * a.V);
  bool prep = false;
  for (int i = 0; i < g.n; ++i) {
    GdpArgs b = a;
    b.T = g.T[i];
    b.hist = g.hist[i];
    prep = prep || GdpPrepPath(b);
  }
  if (prep) {  // the prep path's scratch is per launch: one group at a time
    for (int i = 0; i < g.n; ++i) {
      GdpArgs b = a;
      const std::size_t r0 = static_cast<std::size_t>(g.r0[i]);
      b.y += r0 * C;
      b.db += r0 * a.ldd;
      b.out += r0 * a.H * a.V;
      b.T = g.T[i];
      b.state = g.state[i];
      b.hist = g.hist[i];
      GdpRecurrence(b, stream);
    }
    return;
  }
  GdpRecurrenceKernel<128, 64, 3, true><<<dim3(a.H, g.n), 256, 0, stream>>>(a, g);
  LAUNCH_CHECK("GdpRecurrenceGroups");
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
                  float* w_eff, std::uint16_t* q16, hipStream_t stream) {
  IndexerQueryKernel<<<dim3(H, T), Di, 0, stream>>>(q, ldq, w, ldw, H, Di, wscale, q8, w_eff, q16);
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

template <IdxMode M>
static void IdxPass(dim3 grid, const IdxArgs& a, hipStream_t stream) {
  if (a.T <= 4) IdxPassKernel<M, 1><<<grid, 128, 0, stream>>>(a);
  else if (a.T <= 8) IdxPassKernel<M, 2><<<grid, 128, 0, stream>>>(a);
  else IdxPassKernel<M, 4><<<grid, 128, 0, stream>>>(a);
}

void IndexerTopK(const IdxArgs& a, hipStream_t stream) {
  if (a.T <= 0 || a.pos0 + a.T <= a.topk) return;  // every row attends densely
  const dim3 grid((a.T + kIdxTok - 1) / kIdxTok, (a.pos0 + a.T + kIdxKeys - 1) / kIdxKeys);
  if (a.debug_scores) {
    IdxPass<IdxMode::kScores>(grid, a, stream);
    return;
  }
  const int sel_blocks = (a.T + 7) / 8;
  static const int stored_max = [] {
    const char* e = std::getenv("NEMOCHONK_IDX_STORED");  // max rows for the stored-score path (0: never)
    return e ? std::atoi(e) : kIdxStoredRows;
  }();
  const auto stored_pass = [&](const IdxArgs& b) {
    const dim3 g((b.T + kIdxTok - 1) / kIdxTok, (b.pos0 + b.T + kIdxKeys - 1) / kIdxKeys);
    const int sb = (b.T + 7) / 8;
    const dim3 sg((b.pos0 + b.T + kIdxScoreChunk - 1) / kIdxScoreChunk, b.T);
    static const bool use_list = [] {
      const char* e = std::getenv("NEMOCHONK_IDX_LIST");
      return !(e && !std::strcmp(e, "0"));
    }();
    if (b.list && use_list) {
      const dim3 lg(kIdxListBlocks, b.T);
      IdxPass<IdxMode::kScores>(g, b, stream);
      IdxScorePassKernel<0><<<sg, 256, 0, stream>>>(b);  // (a histogram fused into the score kernel was slower)
      IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 0);
      IdxListBuildKernel<<<sg, 256, 0, stream>>>(b);
      IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 1);
      IdxListPassKernel<2><<<lg, 256, 0, stream>>>(b);
      IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 2);
      IdxListPassKernel<3><<<lg, 256, 0, stream>>>(b);
      IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 3);
      IdxListPassKernel<4><<<lg, 256, 0, stream>>>(b);
      IdxCompact(b, b.T, stream);
      return;
    }
    IdxPass<IdxMode::kScores>(g, b, stream);
    IdxScorePassKernel<0><<<sg, 256, 0, stream>>>(b);
    IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 0);
    IdxScorePassKernel<1><<<sg, 256, 0, stream>>>(b);
    IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 1);
    IdxScorePassKernel<2><<<sg, 256, 0, stream>>>(b);
    IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 2);
    IdxScorePassKernel<3><<<sg, 256, 0, stream>>>(b);
    IdxSelectKernel<<<sb, 256, 0, stream>>>(b, 3);
    IdxScorePassKernel<4><<<sg, 256, 0, stream>>>(b);
    IdxCompact(b, b.T, stream);
  };
  if (a.stored && a.T <= std::min(stored_max, kIdxStoredRows)) {
    stored_pass(a);
    LAUNCH_CHECK("IndexerTopK");
    return;
  }
  if (a.stored && a.stored_rows > 0 && stored_max != 0) {
    // Blocks of stored_rows rows: row t of block b0 is row b0 + t of the call (its own causal limit pos0 + b0 + t).
    for (int b0 = 0; b0 < a.T; b0 += a.stored_rows) {
      IdxArgs b = a;
      b.T = std::min(a.stored_rows, a.T - b0);
      b.pos0 = a.pos0 + b0;
      if (b.q8) b.q8 += static_cast<std::size_t>(b0) * 512;
      b.q16 += static_cast<std::size_t>(b0) * 512;
      b.w_eff += static_cast<std::size_t>(b0) * 4;
      b.hist += static_cast<std::size_t>(b0) * 256;
      b.prefix += b0;
      b.need += b0;
      b.above += static_cast<std::size_t>(b0) * a.words;
      b.ties += static_cast<std::size_t>(b0) * a.words;
      b.sel += static_cast<std::size_t>(b0) * a.topk;
      stored_pass(b);  // stored, list and list_count: per block (rows of the block)
    }
    LAUNCH_CHECK("IndexerTopK");
    return;
  }
  IdxPass<IdxMode::kHist0>(grid, a, stream);
  IdxSelectKernel<<<sel_blocks, 256, 0, stream>>>(a, 0);
  IdxPass<IdxMode::kHist1>(grid, a, stream);
  IdxSelectKernel<<<sel_blocks, 256, 0, stream>>>(a, 1);
  IdxPass<IdxMode::kHist2>(grid, a, stream);
  IdxSelectKernel<<<sel_blocks, 256, 0, stream>>>(a, 2);
  IdxPass<IdxMode::kHist3>(grid, a, stream);
  IdxSelectKernel<<<sel_blocks, 256, 0, stream>>>(a, 3);
  IdxPass<IdxMode::kEmit>(grid, a, stream);
  IdxCompact(a, a.T, stream);
  LAUNCH_CHECK("IndexerTopK");
}

void AttentionRows(const AttnRowsArgs& a, hipStream_t stream) {
  if (a.H != 16 || a.D != 256 || a.topk > kMaxAttnChunks * kAttnChunk)
    throw std::invalid_argument("AttentionRows: shape");
  static const char* mode = std::getenv("NEMOCHONK_ATTN");
  // NEMOCHONK_ATTN=chunks / =wmma forces one path for every T (A/B checks).
  const bool forced_wmma = mode && !std::strcmp(mode, "wmma"), forced_chunks = mode && !std::strcmp(mode, "chunks");
  if (a.groups < 0 || a.groups > kMaxAttnGroups || (a.groups && (a.g_r0[0] != 0 || a.g_r0[a.groups] != a.T)))
    throw std::invalid_argument("AttentionRows: groups");
  const bool wmma = !a.groups &&
                    (a.path == 2 || (a.path == 0 && (forced_wmma || (a.T >= kAttnWmmaRows && !forced_chunks))));
  if (wmma) {
    AttnWmmaKernel<16, 256><<<a.T, 128, 0, stream>>>(a);
    LAUNCH_CHECK("AttentionRows");
    return;
  }
  AttnRowsKernel<16, 256><<<dim3(kMaxAttnChunks, a.T), kAttnChunk, 0, stream>>>(a);
  AttnRowsCombineKernel<<<dim3(a.H, a.T), 256, 0, stream>>>(a, a.H, a.D);
  LAUNCH_CHECK("AttentionRows");
}

void SparseAttention(const AttnArgs& a, hipStream_t stream) {
  if (a.D != 256) throw std::invalid_argument("SparseAttention: D");
  const int chunks = (a.count + kAttnChunk - 1) / kAttnChunk;
  AttnChunkKernel<256><<<dim3(chunks, a.H), kAttnChunk, 0, stream>>>(a);
  AttnCombineKernel<<<a.H, 256, 0, stream>>>(a, chunks);
  LAUNCH_CHECK("SparseAttention");
}

void Argmax(const float* logits, int n, std::int32_t* idx, hipStream_t stream, const std::int32_t* map,
            float* prob) {
  ArgmaxKernel<<<1, 1024, 0, stream>>>(logits, n, idx, map, prob);
  LAUNCH_CHECK("Argmax");
}

void ExpandLogits(const float* src, int n, const std::int32_t* map, float* dst, int vocab, hipStream_t stream) {
  FillKernel<<<(vocab + 255) / 256, 256, 0, stream>>>(dst, vocab, -INFINITY);
  ScatterKernel<<<(n + 255) / 256, 256, 0, stream>>>(src, n, map, dst);
  LAUNCH_CHECK("ExpandLogits");
}

// ---------------------------------------------------------------- exact LM-head screening

// The exact score of one Q8 row: GemvBody's reduction for S = 1 (lane g, g + 32, ... in order, then WaveSum), so
// it equals the head GEMV's output bit for bit. Every lane gets the result.
__device__ __forceinline__ float ExactQ8Row(const Mat& m, const bf16* x, int row) {
  const int lane = threadIdx.x & 31, groups = m.k / 32;
  const char* wr = static_cast<const char*>(m.w) + static_cast<std::size_t>(row) * m.k;
  const char* sr = static_cast<const char*>(m.s) + static_cast<std::size_t>(row) * 2 * groups;
  float acc = 0.0f;
  for (int g = lane; g < groups; g += 32) {
    const Raw<Fmt::kQ8> raw = LoadRaw<Fmt::kQ8>(wr, sr, g);
    float xv[32];
    LoadBf16x32(x + g * 32, xv);
    acc += RawDot<Fmt::kQ8>(raw, xv);
  }
  return WaveSum(acc);
}

// One wave per row. |exact - coarse| <= |E| |x| plus the rounding of both dots (fewer than 128 roundings per
// leaf: under 8e-6 of |W| |x| and |Q| |x|, with |Q| <= |W| + |E|); both factors are inflated (as crucible does).
__global__ void HeadRadiusKernel(Mat q8, Mat fp4, float* radius) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  if (row >= q8.n) return;
  const int k = q8.k, groups = k / 32;
  const std::int8_t* w8 = static_cast<const std::int8_t*>(q8.w) + static_cast<std::size_t>(row) * k;
  const std::uint16_t* s8 = static_cast<const std::uint16_t*>(q8.s) + static_cast<std::size_t>(row) * groups;
  const std::uint8_t* w4 = static_cast<const std::uint8_t*>(fp4.w) + static_cast<std::size_t>(row) * (k / 2);
  const std::uint8_t* s4 = static_cast<const std::uint8_t*>(fp4.s) + static_cast<std::size_t>(row) * groups;
  double ee = 0.0, ww = 0.0;
  for (int g = lane; g < groups; g += 32) {
    const double a = __half2float(__ushort_as_half(s8[g]));
    const double b = E8m0(s4[g]);
    for (int i = 0; i < 32; ++i) {
      const double u = a * w8[g * 32 + i];
      const std::uint8_t byte = w4[g * 16 + i / 2];
      const double v = b * kFp4[i & 1 ? byte >> 4 : byte & 0xFu];
      ee += (u - v) * (u - v);
      ww += u * u;
    }
  }
  for (int o = 16; o; o >>= 1) {
    ee += __shfl_xor(ee, o, 32);
    ww += __shfl_xor(ww, o, 32);
  }
  if (lane == 0) {
    const double r = 1.0005 * sqrt(ee) + 0.0005 * sqrt(ww);
    radius[row] = isfinite(r) ? static_cast<float>(r * (1.0 + 1e-6)) : INFINITY;
  }
}

// One wave per shard of n / kHeadSeeds ids: the exact score of its best coarse candidate. Wave 0 of block 0 also
// writes 1.0005 |x| after the seeds.
__global__ void HeadSeedKernel(HeadScreenArgs a) {
  const int lane = threadIdx.x & 31, r = blockIdx.y;
  const int shard = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const bf16* x = a.x + static_cast<std::size_t>(r) * a.ldx;
  const int n = a.exact.n, per = (n + kHeadSeeds - 1) / kHeadSeeds;
  if (shard == 0) {
    double xx = 0.0;
    for (int i = lane; i < a.exact.k; i += 32) {
      const double v = Bf(x[i]);
      xx += v * v;
    }
    for (int o = 16; o; o >>= 1) xx += __shfl_xor(xx, o, 32);
    if (lane == 0) a.peaks[static_cast<std::size_t>(r) * (kHeadSeeds + 1) + kHeadSeeds] =
        static_cast<float>(1.0005 * sqrt(xx));
  }
  if (shard >= kHeadSeeds) return;
  const float* c = a.scratch + static_cast<std::size_t>(r) * n;
  const int first = shard * per, last = min(n, first + per);
  float best = -INFINITY;
  int id = min(first, n - 1);
  for (int i = first + lane; i < last; i += 32)
    if (c[i] > best) {
      best = c[i];
      id = i;
    }
  for (int o = 16; o; o >>= 1) {
    const float v = __shfl_xor(best, o, 32);
    const int j = __shfl_xor(id, o, 32);
    if (v > best || (v == best && j < id)) {
      best = v;
      id = j;
    }
  }
  const float score = ExactQ8Row(a.exact, x, id);
  if (lane == 0) a.peaks[static_cast<std::size_t>(r) * (kHeadSeeds + 1) + shard] = score;
}

// Keeps a row unless its upper bound is finite and below max + margin: ties, NaN and infinities are rescored.
__device__ __forceinline__ bool MayWin(float coarse, double peak, double norm, float radius, double margin) {
  const double delta = (static_cast<double>(coarse) + norm * static_cast<double>(radius)) - peak;
  return !(delta < margin && delta > -INFINITY);
}

__global__ __launch_bounds__(256) void HeadRescoreKernel(HeadScreenArgs a) {
  __shared__ float red[32];
  const int lane = threadIdx.x & 31, r = blockIdx.y, n = a.exact.n;
  const float* pk = a.peaks + static_cast<std::size_t>(r) * (kHeadSeeds + 1);
  float p = -INFINITY;
  for (int i = threadIdx.x; i < kHeadSeeds; i += blockDim.x) p = fmaxf(p, pk[i]);
  const double peak = BlockMax(p, red), norm = pk[kHeadSeeds];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int id = min(i, n - 1);
  const bool keep = i < n && MayWin(a.scratch[static_cast<std::size_t>(r) * n + id], peak, norm, a.radius[id],
                                    a.margin);
  std::uint64_t mask = __ballot(keep);
  const bf16* x = a.x + static_cast<std::size_t>(r) * a.ldx;
  float v = -INFINITY;
  if (a.kept && lane == 0 && mask) atomicAdd(a.kept + r, static_cast<std::uint32_t>(__popcll(mask)));
  while (mask) {
    const int j = __ffsll(static_cast<long long>(mask)) - 1;
    const float score = ExactQ8Row(a.exact, x, (i & ~31) + j);
    if (lane == j) v = score;
    mask &= mask - 1;
  }
  if (i < n) a.out[static_cast<std::size_t>(r) * a.ldo + i] = v;
}

void HeadRadius(const Mat& exact, const Mat& coarse, float* radius, hipStream_t stream) {
  if (exact.fmt != Fmt::kQ8 || coarse.fmt != Fmt::kFp4 || exact.n != coarse.n || exact.k != coarse.k ||
      exact.k % 32 || exact.experts || coarse.experts || coarse.tile)
    throw std::invalid_argument("HeadRadius: shapes or formats");
  HeadRadiusKernel<<<(exact.n + 7) / 8, 256, 0, stream>>>(exact, coarse, radius);
  LAUNCH_CHECK("HeadRadius");
}

void HeadScreen(const HeadScreenArgs& a, hipStream_t stream) {
  if (a.exact.fmt != Fmt::kQ8 || a.coarse.fmt != Fmt::kFp4 || a.exact.n != a.coarse.n || a.rows < 1 ||
      a.rows > kGemvMaxTokens || a.exact.n < kHeadSeeds)
    throw std::invalid_argument("HeadScreen: shapes or formats");
  GemvArgs g;
  g.m = a.coarse;
  g.x = a.x;
  g.ldx = a.ldx;
  g.out = a.scratch;
  g.ldo = a.exact.n;
  g.tokens = a.rows;
  g.epi = Epi::kF32;
  Gemv(g, stream);
  HeadSeedKernel<<<dim3(kHeadSeeds / 8, a.rows), 256, 0, stream>>>(a);
  HeadRescoreKernel<<<dim3((a.exact.n + 255) / 256, a.rows), 256, 0, stream>>>(a);
  LAUNCH_CHECK("HeadScreen");
}

}  // namespace nemochonk::gpu

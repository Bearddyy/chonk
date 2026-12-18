// GEMV check and bandwidth bench at NemoChonk's decode shapes: new Gemv vs GemvReference (first version).
// Weights are random; copies rotate so each timed call reads from DRAM, not the 32 MB cache.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "hip/ops.hpp"

using namespace nemochonk;
using gpu::Fmt;
using gpu::bf16;

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint16_t Bf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct Case {
  const char* name;
  Fmt fmt;
  int n, k;
  int experts;  // 0 = dense
  int tokens;
  bool aq;
};

std::size_t RowBytes(Fmt f, int k) { return f == Fmt::kBf16 ? 2ul * k : f == Fmt::kFp4 ? k / 2 : k; }
std::size_t ScaleBytes(Fmt f, int k) { return f == Fmt::kBf16 ? 0 : f == Fmt::kQ8 ? 2ul * (k / 32) : k / 32; }

void Fill(std::vector<std::uint8_t>& w, std::vector<std::uint8_t>& s, Fmt f, std::size_t rows, int k, std::mt19937& rng) {
  w.resize(rows * RowBytes(f, k));
  s.resize(rows * ScaleBytes(f, k));
  std::normal_distribution<float> nd(0.0f, 0.02f);
  std::uniform_int_distribution<int> byte(0, 255);
  if (f == Fmt::kBf16) {
    auto* p = reinterpret_cast<std::uint16_t*>(w.data());
    for (std::size_t i = 0; i < w.size() / 2; ++i) p[i] = Bf16(nd(rng));
    return;
  }
  for (auto& b : w) {
    int v = byte(rng);
    if (f == Fmt::kFp8 && (v & 0x7F) == 0x7F) v &= 0xFE;  // no NaN codes
    b = static_cast<std::uint8_t>(v);
  }
  if (f == Fmt::kQ8) {
    auto* p = reinterpret_cast<__half*>(s.data());
    std::uniform_real_distribution<float> ud(1e-4f, 3e-4f);
    for (std::size_t i = 0; i < s.size() / 2; ++i) p[i] = __float2half(ud(rng));
  } else {
    std::uniform_int_distribution<int> e(117, 124);
    for (auto& b : s) b = static_cast<std::uint8_t>(e(rng));
  }
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 50;
  std::string only;
  bool sweep = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!std::strcmp(argv[i], "--sweep")) sweep = true;
  }
  hipStream_t st;
  Check(hipStreamCreate(&st), "stream");
  const std::vector<Case> cases = {
      {"head q8", Fmt::kQ8, 262144, 3072, 0, 1, false},
      {"gdp qkvz q8", Fmt::kQ8, 18432, 3072, 0, 1, false},
      {"gdp wo q8", Fmt::kQ8, 3072, 1536, 0, 1, false},
      {"latent down q8", Fmt::kQ8, 768, 3072, 0, 1, false},
      {"latent up q8", Fmt::kQ8, 3072, 768, 0, 1, false},
      {"dense w1 fp8", Fmt::kFp8, 12288, 3072, 0, 1, true},
      {"dense w2 fp8", Fmt::kFp8, 3072, 12288, 0, 1, true},
      {"shared w1 fp8", Fmt::kFp8, 4096, 3072, 0, 1, true},
      {"shared w2 fp8", Fmt::kFp8, 3072, 4096, 0, 1, true},
      {"dsa qkv fp8", Fmt::kFp8, 4608, 3072, 0, 1, true},
      {"expert e1 fp4", Fmt::kFp4, 4096, 768, 512, 1, true},
      {"expert e2 fp4", Fmt::kFp4, 768, 4096, 512, 1, true},
      {"gate bf16", Fmt::kBf16, 512, 3072, 0, 1, false},
      {"gdp qkvz q8 T4", Fmt::kQ8, 18432, 3072, 0, 4, false},
      {"shared w1 fp8 T4", Fmt::kFp8, 4096, 3072, 0, 4, true},
  };
  if (argc > 1 && !std::strcmp(argv[1], "--wide")) {
    // WideStep (write + 2 reads) against WideWrite + WideRead x2, byte for byte.
    const int T = 3, NS = 3, D = 3072;
    std::mt19937 r2(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::uint16_t> hS(T * NS * D), hu(T * D), hw(D), hw2(D);
    for (auto& v : hS) v = Bf16(nd(r2));
    for (auto& v : hu) v = Bf16(nd(r2));
    for (auto& v : hw) v = Bf16(1.0f + 0.1f * nd(r2));
    for (auto& v : hw2) v = Bf16(1.0f + 0.1f * nd(r2));
    std::vector<float> hf = {0.3f, 0.5f, 0.71f}, hf2 = {0.9f, 0.13f, 0.4f}, hret = {0.97f, 0.91f, 0.99f},
                       hwr = {0.6f, 1.3f, 0.2f};
    auto up = [](const void* h, std::size_t n) {
      void* d;
      Check(hipMalloc(&d, n), "malloc");
      Check(hipMemcpy(d, h, n, hipMemcpyHostToDevice), "copy");
      return d;
    };
    bf16* S1 = static_cast<bf16*>(up(hS.data(), hS.size() * 2));
    bf16* S2 = static_cast<bf16*>(up(hS.data(), hS.size() * 2));
    bf16* u = static_cast<bf16*>(up(hu.data(), hu.size() * 2));
    bf16* w = static_cast<bf16*>(up(hw.data(), D * 2));
    bf16* w2 = static_cast<bf16*>(up(hw2.data(), D * 2));
    float* f = static_cast<float*>(up(hf.data(), 12));
    float* f2 = static_cast<float*>(up(hf2.data(), 12));
    float* ret = static_cast<float*>(up(hret.data(), 12));
    float* wr = static_cast<float*>(up(hwr.data(), 12));
    bf16 *o1, *o2, *p1, *p2;
    for (bf16** o : {&o1, &o2, &p1, &p2}) Check(hipMalloc(o, T * D * 2), "malloc");
    gpu::WideWrite(S1, T, NS, D, u, nullptr, ret, wr, st);
    gpu::WideRead(S1, T, NS, D, f, w, 1e-5f, o1, st);
    gpu::WideRead(S1, T, NS, D, f2, w2, 1e-5f, o2, st);
    gpu::WideStepArgs a;
    a.S = S2;
    a.streams = NS;
    a.D = D;
    a.eps = 1e-5f;
    a.u = u;
    a.ret = ret;
    a.wr = wr;
    a.reads = 2;
    a.out[0] = {f, w, p1, false};
    a.out[1] = {f2, w2, p2, false};
    gpu::WideStep(a, T, st);
    Check(hipStreamSynchronize(st), "sync");
    auto diff = [&](const void* x, const void* y, std::size_t n, const char* what) {
      std::vector<std::uint16_t> hx(n), hy(n);
      Check(hipMemcpy(hx.data(), x, n * 2, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(hy.data(), y, n * 2, hipMemcpyDeviceToHost), "copy");
      std::size_t bad = 0, first = n;
      for (std::size_t i = 0; i < n; ++i)
        if (hx[i] != hy[i]) {
          ++bad;
          if (first == n) first = i;
        }
      std::printf("%-6s %zu of %zu differ (first %zu)\n", what, bad, n, first);
    };
    diff(S1, S2, hS.size(), "S");
    {
      std::vector<std::uint16_t> a1(hS.size()), a2(hS.size());
      Check(hipMemcpy(a1.data(), S1, a1.size() * 2, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(a2.data(), S2, a2.size() * 2, hipMemcpyDeviceToHost), "copy");
      auto f32 = [](std::uint16_t h) {
        std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        return v;
      };
      int shown = 0;
      for (std::size_t n = 0; n < a1.size() && shown < 5; ++n) {
        if (a1[n] == a2[n]) continue;
        const int t = n / (NS * D), j = (n / D) % NS, i = n % D;
        const float sv = f32(hS[n]), uv = f32(hu[t * D + i]);
        const float e = sv * hret[j] + uv * hwr[j];
        std::printf("  t%d j%d i%d s=%.9g u=%.9g ref=%.9g (bf16 %04x) write=%04x step=%04x fma1=%.9g fma2=%.9g\n", t, j,
                    i, sv, uv, e, Bf16(e), a1[n], a2[n], std::fma(sv, hret[j], uv * hwr[j]),
                    std::fma(uv, hwr[j], sv * hret[j]));
        ++shown;
      }
    }
    diff(o1, p1, T * D, "read1");
    diff(o2, p2, T * D, "read2");
    return 0;
  }
  constexpr int kSlots = 10;
  std::mt19937 rng(1234);
  std::printf("%-18s %10s %10s %9s %9s %9s %9s\n", "case", "maxdiff", "rel", "ref us", "new us", "ref GB/s",
              "new GB/s");
  for (const Case& c : cases) {
    if (!only.empty() && std::string(c.name).find(only) == std::string::npos) continue;
    const std::size_t mats = c.experts ? c.experts : 1;
    const std::size_t one = static_cast<std::size_t>(c.n) * (RowBytes(c.fmt, c.k) + ScaleBytes(c.fmt, c.k));
    const std::size_t copies = c.experts ? 1 : std::max<std::size_t>(1, (256ul << 20) / one + 1);
    std::vector<std::uint8_t> hw, hs;
    Fill(hw, hs, c.fmt, mats * c.n, c.k, rng);
    std::vector<void*> dw(copies), ds(copies, nullptr);
    for (std::size_t i = 0; i < copies; ++i) {
      Check(hipMalloc(&dw[i], hw.size()), "malloc w");
      Check(hipMemcpy(dw[i], hw.data(), hw.size(), hipMemcpyHostToDevice), "copy w");
      if (!hs.empty()) {
        Check(hipMalloc(&ds[i], hs.size()), "malloc s");
        Check(hipMemcpy(ds[i], hs.data(), hs.size(), hipMemcpyHostToDevice), "copy s");
      }
    }
    const int xrows = c.experts ? 1 : c.tokens;
    std::vector<std::uint16_t> hx(static_cast<std::size_t>(xrows) * c.k);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : hx) v = Bf16(nd(rng));
    bf16* dx;
    Check(hipMalloc(&dx, hx.size() * 2), "malloc x");
    Check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
    // Expert ids: a fresh set of kSlots distinct experts per iteration.
    const int idsets = iters + 2;
    std::vector<std::int32_t> hid(static_cast<std::size_t>(idsets) * kSlots);
    if (c.experts) {
      std::vector<int> perm(c.experts);
      for (int i = 0; i < c.experts; ++i) perm[i] = i;
      for (int it = 0; it < idsets; ++it) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int j = 0; j < kSlots; ++j) hid[it * kSlots + j] = perm[j];
      }
    }
    std::int32_t* did;
    Check(hipMalloc(&did, hid.size() * 4), "malloc ids");
    Check(hipMemcpy(did, hid.data(), hid.size() * 4, hipMemcpyHostToDevice), "copy ids");
    const int orows = c.experts ? kSlots : c.tokens;
    bf16* dxq;
    Check(hipMalloc(&dxq, hx.size() * 2), "malloc xq");
    float *o_ref, *o_new;
    Check(hipMalloc(&o_ref, 4ul * orows * c.n), "malloc out");
    Check(hipMalloc(&o_new, 4ul * orows * c.n), "malloc out");

    auto args = [&](std::size_t copy, int it, float* out) {
      gpu::GemvArgs g;
      g.m.fmt = c.fmt;
      g.m.n = c.n;
      g.m.k = c.k;
      g.m.w = dw[copy];
      g.m.s = ds[copy];
      g.m.experts = c.experts;
      g.m.w_stride = static_cast<std::size_t>(c.n) * RowBytes(c.fmt, c.k);
      g.m.s_stride = static_cast<std::size_t>(c.n) * ScaleBytes(c.fmt, c.k);
      g.x = dx;
      g.ldx = c.k;
      g.out = out;
      g.ldo = c.n;
      g.tokens = c.tokens;
      g.ids = did + it * kSlots;
      g.slots = kSlots;
      g.x_div = kSlots;
      g.act_quant = c.aq;
      g.xq = dxq;
      g.epi = gpu::Epi::kF32;
      return g;
    };
    gpu::GemvReference(args(0, 0, o_ref), st);
    gpu::Gemv(args(0, 0, o_new), st);
    Check(hipStreamSynchronize(st), "sync");
    std::vector<float> r(static_cast<std::size_t>(orows) * c.n), q(r.size());
    Check(hipMemcpy(r.data(), o_ref, r.size() * 4, hipMemcpyDeviceToHost), "copy out");
    Check(hipMemcpy(q.data(), o_new, q.size() * 4, hipMemcpyDeviceToHost), "copy out");
    double maxdiff = 0, maxref = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
      maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(r[i] - q[i])));
      maxref = std::max(maxref, static_cast<double>(std::fabs(r[i])));
    }
    auto time = [&](bool ref) {
      hipEvent_t a, b;
      Check(hipEventCreate(&a), "event");
      Check(hipEventCreate(&b), "event");
      for (int it = 0; it < 3; ++it) {
        auto g = args(it % copies, it, ref ? o_ref : o_new);
        ref ? gpu::GemvReference(g, st) : gpu::Gemv(g, st);
      }
      Check(hipEventRecord(a, st), "record");
      for (int it = 0; it < iters; ++it) {
        auto g = args(it % copies, it, ref ? o_ref : o_new);
        ref ? gpu::GemvReference(g, st) : gpu::Gemv(g, st);
      }
      Check(hipEventRecord(b, st), "record");
      Check(hipEventSynchronize(b), "sync");
      float ms = 0;
      Check(hipEventElapsedTime(&ms, a, b), "elapsed");
      return 1000.0 * ms / iters;
    };
    const double t_ref = time(true), t_new = time(false);
    const double bytes = static_cast<double>(one) * (c.experts ? kSlots : 1);
    if (sweep) {
      for (int rr : {1, 2})
        for (int uu : {1, 2, 4})
          for (int ss : {1, 2, 4}) {
            gpu::GemvTune(rr, uu, ss);
            const double t = time(false);
            std::printf("    R=%d U=%d S=%d %9.1f us %7.1f GB/s\n", rr, uu, ss, t, bytes / t / 1e3);
          }
      gpu::GemvTune(0, 0, 0);
    }
    std::printf("%-18s %10.3g %10.3g %9.1f %9.1f %9.1f %9.1f\n", c.name, maxdiff, maxdiff / maxref, t_ref, t_new,
                bytes / t_ref / 1e3, bytes / t_new / 1e3);
    for (std::size_t i = 0; i < copies; ++i) {
      Check(hipFree(dw[i]), "free");
      if (ds[i]) Check(hipFree(ds[i]), "free");
    }
    Check(hipFree(dx), "free");
    Check(hipFree(dxq), "free");
    Check(hipFree(did), "free");
    Check(hipFree(o_ref), "free");
    Check(hipFree(o_new), "free");
  }
  return 0;
}

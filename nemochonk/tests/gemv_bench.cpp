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
  if (argc > 1 && !std::strcmp(argv[1], "--idx")) {
    // Batched indexer top-k against the per-row IndexerScores + TopK, on random FP8 data.
    const int T = argc > 2 ? std::atoi(argv[2]) : 64, pos0 = argc > 3 ? std::atoi(argv[3]) : 6000, topk = 2048;
    const int N = pos0 + T, words = (N + 31) / 32;
    std::mt19937 r2(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto e4m3 = [](float v) {  // round to an E4M3 value (|v| < 448)
      if (v == 0.0f) return 0.0f;
      const float a = std::fabs(v);
      int e;
      std::frexp(a, &e);
      const float step = std::ldexp(1.0f, std::max(e - 4, -9));
      return std::copysign(std::nearbyint(a / step) * step, v);
    };
    std::vector<float> q(T * 512), we(T * 4), ks(N);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * 128);
    for (auto& v : q) v = e4m3(nd(r2) * 60.0f);
    for (auto& v : we) v = 0.01f * nd(r2);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : codes) {
      int v = byte(r2);
      if ((v & 0x7F) == 0x7F) v &= 0xFE;
      b = static_cast<std::uint8_t>(v);
    }
    for (int n = 0; n < N; ++n) ks[n] = std::ldexp(1.0f, -(r2() % 4) - 6);
    auto up = [](const void* h, std::size_t n) {
      void* d;
      Check(hipMalloc(&d, n), "malloc");
      Check(hipMemcpy(d, h, n, hipMemcpyHostToDevice), "copy");
      return d;
    };
    float* dq = static_cast<float*>(up(q.data(), q.size() * 4));
    float* dw = static_cast<float*>(up(we.data(), we.size() * 4));
    float* dks = static_cast<float*>(up(ks.data(), ks.size() * 4));
    std::uint8_t* dc = static_cast<std::uint8_t*>(up(codes.data(), codes.size()));
    std::vector<std::uint16_t> q16(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) {
      const _Float16 h = static_cast<_Float16>(q[i]);
      std::memcpy(&q16[i], &h, 2);
    }
    std::uint16_t* dq16 = static_cast<std::uint16_t*>(up(q16.data(), q16.size() * 2));
    std::uint32_t *hist, *pre, *need, *ab, *ti;
    Check(hipMalloc(&hist, T * 256 * 4), "m");
    Check(hipMalloc(&pre, T * 4), "m");
    Check(hipMalloc(&need, T * 4), "m");
    Check(hipMalloc(&ab, static_cast<std::size_t>(T) * words * 4), "m");
    Check(hipMalloc(&ti, static_cast<std::size_t>(T) * words * 4), "m");
    Check(hipMemset(hist, 0, T * 256 * 4), "z");
    Check(hipMemset(ab, 0, static_cast<std::size_t>(T) * words * 4), "z");
    Check(hipMemset(ti, 0, static_cast<std::size_t>(T) * words * 4), "z");
    std::int32_t* sel;
    Check(hipMalloc(&sel, static_cast<std::size_t>(T) * topk * 4), "m");
    gpu::IdxArgs ia{dq, dq16, dw, dc, dks, T, pos0, topk, hist, pre, need, ab, ti, words, sel};
    if (const char* rows = std::getenv("IDX_CMP_ROWS")) {
      // Blocked stored-score path vs the five recomputing passes: exact selections and time.
      gpu::IdxArgs sb = ia;
      sb.stored_rows = std::atoi(rows);
      Check(hipMalloc(&sb.stored, static_cast<std::size_t>(sb.stored_rows) * (pos0 + T) * 4), "m");
      sb.stored_ld = static_cast<std::size_t>(pos0 + T);
      if (!std::getenv("IDX_NO_LIST")) {
        Check(hipMalloc(&sb.list, static_cast<std::size_t>(sb.stored_rows) * (pos0 + T) * 4), "m");
        Check(hipMalloc(&sb.list_count, static_cast<std::size_t>(sb.stored_rows) * 4), "m");
        Check(hipMemset(sb.list_count, 0, static_cast<std::size_t>(sb.stored_rows) * 4), "z");
        if (!std::getenv("IDX_NO_PAIRS")) {
          Check(hipMalloc(&sb.list2_count, static_cast<std::size_t>(sb.stored_rows) * 4), "m");
          Check(hipMemset(sb.list2_count, 0, static_cast<std::size_t>(sb.stored_rows) * 4), "z");
        }
      }
      std::int32_t* sel2;
      Check(hipMalloc(&sel2, static_cast<std::size_t>(T) * topk * 4), "m");
      sb.sel = sel2;
      auto timed = [&](const gpu::IdxArgs& x) {
        gpu::IndexerTopK(x, st);
        hipEvent_t a0, a1;
        Check(hipEventCreate(&a0), "e");
        Check(hipEventCreate(&a1), "e");
        Check(hipEventRecord(a0, st), "e");
        for (int it = 0; it < 3; ++it) gpu::IndexerTopK(x, st);
        Check(hipEventRecord(a1, st), "e");
        Check(hipEventSynchronize(a1), "e");
        float m = 0;
        Check(hipEventElapsedTime(&m, a0, a1), "e");
        return m / 3;
      };
      const float t5 = timed(ia), tb = timed(sb), t5b = timed(ia), tbb = timed(sb);
      std::vector<std::int32_t> s1(static_cast<std::size_t>(T) * topk), s2(s1.size());
      Check(hipMemcpy(s1.data(), sel, s1.size() * 4, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(s2.data(), sel2, s2.size() * 4, hipMemcpyDeviceToHost), "copy");
      long diff = 0;
      for (std::size_t i = 0; i < s1.size(); ++i) diff += s1[i] != s2[i];
      std::printf("T=%d pos0=%d: five passes %.1f ms, stored blocks of %d rows %.1f ms; selections differing: %ld of "
                  "%zu\n", T, pos0, std::min(t5, t5b), sb.stored_rows, std::min(tb, tbb), diff, s1.size());
      return 0;
    }
    if (std::getenv("IDX_STORED")) {  // stored-score path
      Check(hipMalloc(&ia.stored, static_cast<std::size_t>(T) * (pos0 + T) * 4), "m");
      ia.stored_ld = static_cast<std::size_t>(pos0 + T);
    }
    gpu::IndexerTopK(ia, st);
    Check(hipStreamSynchronize(st), "sync");
    hipEvent_t e0, e1;
    Check(hipEventCreate(&e0), "e");
    Check(hipEventCreate(&e1), "e");
    Check(hipEventRecord(e0, st), "e");
    for (int it = 0; it < 10; ++it) gpu::IndexerTopK(ia, st);
    Check(hipEventRecord(e1, st), "e");
    Check(hipEventSynchronize(e1), "e");
    float ms = 0;
    Check(hipEventElapsedTime(&ms, e0, e1), "e");
    std::vector<std::int32_t> hs(static_cast<std::size_t>(T) * topk);
    Check(hipMemcpy(hs.data(), sel, hs.size() * 4, hipMemcpyDeviceToHost), "copy");
    float* sc;
    Check(hipMalloc(&sc, N * 4), "m");
    float* dbg;
    Check(hipMalloc(&dbg, static_cast<std::size_t>(T) * N * 4), "m");
    {
      gpu::IdxArgs db = ia;
      db.debug_scores = dbg;
      gpu::IndexerTopK(db, st);
      Check(hipStreamSynchronize(st), "sync");
    }
    std::vector<float> hdbg(static_cast<std::size_t>(T) * N);
    Check(hipMemcpy(hdbg.data(), dbg, hdbg.size() * 4, hipMemcpyDeviceToHost), "copy");
    {
      gpu::IndexerTopK(ia, st);
      Check(hipStreamSynchronize(st), "sync");
      std::vector<std::uint32_t> hp(T), hn(T);
      Check(hipMemcpy(hp.data(), pre, T * 4, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(hn.data(), need, T * 4, hipMemcpyDeviceToHost), "copy");
      for (int t = 0; t < T; ++t) {
        const int ctx = pos0 + t + 1;
        std::vector<std::uint32_t> keys(ctx);
        for (int n = 0; n < ctx; ++n) {
          std::uint32_t b;
          std::memcpy(&b, &hdbg[static_cast<std::size_t>(t) * N + n], 4);
          keys[n] = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        }
        std::vector<std::uint32_t> sk = keys;
        std::sort(sk.begin(), sk.end(), std::greater<std::uint32_t>());
        const std::uint32_t thr = sk[topk - 1];
        int gt = 0;
        for (auto k : keys) gt += k > thr;
        const std::uint32_t nd = topk - gt;
        if ((thr != hp[t] || nd != hn[t]) && std::getenv("IDX_VERBOSE"))
          std::printf("  row %d: host thr %08x need %u, device %08x need %u\n", t, thr, nd, hp[t], hn[t]);
      }
    }
    std::int32_t* osel;
    Check(hipMalloc(&osel, topk * 4), "m");
    long mism = 0, unsorted = 0, near = 0;
    for (int t = 0; t < T; ++t) {
      const int ctx = pos0 + t + 1;
      gpu::IndexerScores(dq + t * 512, dw + t * 4, 4, 128, dc, dks, ctx, sc, st);
      std::vector<float> hsc(ctx);
      Check(hipMemcpy(hsc.data(), sc, ctx * 4, hipMemcpyDeviceToHost), "copy");
      std::vector<float> sorted = hsc;
      std::nth_element(sorted.begin(), sorted.begin() + (topk - 1), sorted.end(), std::greater<float>());
      const float thr = sorted[topk - 1];
      std::vector<char> in(ctx, 0);
      for (int i = 0; i < topk; ++i) {
        const int n = hs[static_cast<std::size_t>(t) * topk + i];
        if (i && n <= hs[static_cast<std::size_t>(t) * topk + i - 1]) ++unsorted;
        if (n >= 0 && n < ctx) in[n] = 1;
      }
      {
        double md = 0, mr = 0;
        int worst = -1;
        for (int n = 0; n < ctx; ++n) {
          const double d = std::fabs(hdbg[static_cast<std::size_t>(t) * N + n] - hsc[n]);
          if (d > md) md = d, worst = n;
          mr = std::max(mr, static_cast<double>(std::fabs(hsc[n])));
        }
        if (std::getenv("IDX_VERBOSE") && md > 1e-4 * mr)
          std::printf("  row %d: score maxdiff %.3g (max %.3g) at key %d: wmma %.6g scalar %.6g\n", t, md, mr, worst,
                      hdbg[static_cast<std::size_t>(t) * N + worst], hsc[worst]);
      }
      long rowbad = 0;
      for (int n = 0; n < ctx; ++n) rowbad += in[n] && hsc[n] < thr;
      if (rowbad && std::getenv("IDX_VERBOSE")) std::printf("  row %d: %ld below threshold\n", t, rowbad);
      for (int n = 0; n < ctx; ++n) {
        const bool should = hsc[n] > thr;
        if (in[n] && hsc[n] < thr) {
          ++mism;
          if (std::fabs(hsc[n] - thr) <= 1e-5f * std::fabs(thr) + 1e-6f) ++near;
        }
        (void)should;
      }
    }
    std::printf("T=%d pos0=%d: %.2f ms per call; picks below the scalar top-k threshold: %ld (%ld within 1e-5 rel); "
                "unsorted %ld\n", T, pos0, ms / 10, mism, near, unsorted);
    return 0;
  }
  if (argc > 1 && !std::strcmp(argv[1], "--batch")) {
    // Batched decode: R token rows. Tiled MXFP4 experts, top-10 of 512 uniform: per-slot Gemv vs grouped by expert
    // (exact compare, times). Dense Q8 qkvz: R rows in Gemv calls of 16 vs of 8.
    const int R = argc > 2 ? std::atoi(argv[2]) : 16;
    constexpr int kTop = 10, kE = 512;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> byte(0, 255);
    auto timeit = [&](auto&& f) {
      hipEvent_t ea, eb;
      Check(hipEventCreate(&ea), "event");
      Check(hipEventCreate(&eb), "event");
      f();
      Check(hipEventRecord(ea, st), "record");
      const int it = std::max(5, iters / 5);
      for (int i = 0; i < it; ++i) f();
      Check(hipEventRecord(eb, st), "record");
      Check(hipEventSynchronize(eb), "sync");
      float ms = 0;
      Check(hipEventElapsedTime(&ms, ea, eb), "elapsed");
      return 1000.0 * ms / it;
    };
    const int slots = R * kTop;
    std::vector<std::int32_t> ids(slots);
    for (int t = 0; t < R; ++t) {
      std::vector<int> perm(kE);
      for (int e = 0; e < kE; ++e) perm[e] = e;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int j = 0; j < kTop; ++j) ids[t * kTop + j] = perm[j];
    }
    std::vector<char> used(kE, 0);
    for (auto e : ids) used[e] = 1;
    int distinct = 0;
    for (auto u : used) distinct += u;
    std::int32_t *dids, *dorder, *dnw;
    gpu::ExpertWork* dwork;
    const int mw = gpu::MaxExpertWork(slots, kE, gpu::kGemvExpertTile);
    Check(hipMalloc(&dids, 4ul * slots), "malloc");
    Check(hipMalloc(&dorder, 4ul * slots), "malloc");
    Check(hipMalloc(&dnw, 4), "malloc");
    Check(hipMalloc(&dwork, sizeof(gpu::ExpertWork) * mw), "malloc");
    Check(hipMemcpy(dids, ids.data(), 4ul * slots, hipMemcpyHostToDevice), "copy");
    gpu::ExpertPlan(dids, slots, kE, dorder, dwork, dnw, st, gpu::kGemvExpertTile);
    std::printf("R=%d slots=%d distinct experts=%d\n", R, slots, distinct);
    for (int which = 0; which < 2; ++which) {
      const int n = which ? 768 : 4096, k = which ? 4096 : 768;
      const std::size_t wbytes = static_cast<std::size_t>(n) * k / 2, sbytes = static_cast<std::size_t>(n) * k / 32;
      std::vector<std::uint8_t> hw(wbytes * kE), hs(sbytes * kE);
      for (auto& b : hw) b = static_cast<std::uint8_t>(byte(rng));
      for (auto& b : hs) b = static_cast<std::uint8_t>(118 + byte(rng) % 16);
      void *dw, *ds;
      Check(hipMalloc(&dw, hw.size()), "malloc");
      Check(hipMalloc(&ds, hs.size()), "malloc");
      Check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "copy");
      Check(hipMemcpy(ds, hs.data(), hs.size(), hipMemcpyHostToDevice), "copy");
      const int xrows = which ? slots : R;
      std::vector<std::uint16_t> hx(static_cast<std::size_t>(xrows) * k);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : hx) v = Bf16(nd(rng));
      bf16* dx;
      float *o1, *o2;
      Check(hipMalloc(&dx, hx.size() * 2), "malloc");
      Check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy");
      Check(hipMalloc(&o1, 4ul * slots * n), "malloc");
      Check(hipMalloc(&o2, 4ul * slots * n), "malloc");
      gpu::GemvArgs g;
      g.m.fmt = Fmt::kFp4;
      g.m.n = n;
      g.m.k = k;
      g.m.w = dw;
      g.m.s = ds;
      g.m.experts = kE;
      g.m.tile = 256;
      g.m.w_stride = wbytes;
      g.m.s_stride = sbytes;
      g.x = dx;
      g.ldx = k;
      g.ldo = n;
      g.ids = dids;
      g.slots = slots;
      g.x_div = which ? 1 : kTop;
      g.epi = gpu::Epi::kF32;
      gpu::GemvArgs gg = g;
      gg.order = dorder, gg.work = dwork, gg.work_count = dnw, gg.max_work = mw;
      g.out = o1;
      gg.out = o2;
      gpu::Gemv(g, st);
      gpu::Gemv(gg, st);
      Check(hipStreamSynchronize(st), "sync");
      std::vector<float> a(static_cast<std::size_t>(slots) * n), b(a.size());
      Check(hipMemcpy(a.data(), o1, a.size() * 4, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(b.data(), o2, b.size() * 4, hipMemcpyDeviceToHost), "copy");
      const bool same = !std::memcmp(a.data(), b.data(), a.size() * 4);
      const double t1 = timeit([&] { gpu::Gemv(g, st); }), t2 = timeit([&] { gpu::Gemv(gg, st); });
      const double bytes = static_cast<double>(wbytes + sbytes) * distinct;
      std::printf("expert %s: %s  per-slot %8.1f us  grouped %8.1f us  (%.0f GB/s of distinct experts)\n",
                  which ? "e2" : "e1", same ? "identical" : "DIFFER", t1, t2, bytes / t2 / 1e3);
      for (void* p : {dw, ds, static_cast<void*>(dx), static_cast<void*>(o1), static_cast<void*>(o2)}) hipFree(p);
    }
    for (const int shape : {0, 1})
    for (const Fmt fmt : {Fmt::kQ8, Fmt::kFp8, Fmt::kBf16, Fmt::kFp4}) {
      // Dense matrices in each format (qkvz-shaped 18432 x 3072; wo-shaped 3072 x 4096, split rows): R rows as
      // 1-token calls vs calls of 4/8/16 (exact compare).
      const int n = shape ? 3072 : 18432, k = shape ? 4096 : 3072;
      const std::size_t rb = fmt == Fmt::kBf16 ? 2ul * k : fmt == Fmt::kFp4 ? k / 2 : k;
      const std::size_t sb = fmt == Fmt::kQ8 ? 2ul * (k / 32) : fmt == Fmt::kBf16 ? 0 : k / 32;
      std::vector<std::uint8_t> hw(static_cast<std::size_t>(n) * rb), hs(std::max<std::size_t>(1, n * sb));
      std::normal_distribution<float> wd(0.0f, 0.05f);
      if (fmt == Fmt::kBf16) {
        for (std::size_t i = 0; i < hw.size(); i += 2) {
          const std::uint16_t v = Bf16(wd(rng));
          hw[i] = v & 0xFF, hw[i + 1] = v >> 8;
        }
      } else {
        for (auto& b : hw) b = static_cast<std::uint8_t>(byte(rng));
        if (fmt == Fmt::kFp8) for (auto& b : hw) if ((b & 0x7F) == 0x7F) b &= 0xFE;  // no NaN
      }
      if (fmt == Fmt::kQ8) for (std::size_t i = 0; i < hs.size(); i += 2) hs[i] = 0, hs[i + 1] = 0x20;
      else for (auto& b : hs) b = static_cast<std::uint8_t>(118 + byte(rng) % 8);
      void *dw, *ds;
      Check(hipMalloc(&dw, hw.size()), "malloc");
      Check(hipMalloc(&ds, hs.size()), "malloc");
      Check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "copy");
      Check(hipMemcpy(ds, hs.data(), hs.size(), hipMemcpyHostToDevice), "copy");
      std::vector<std::uint16_t> hx(static_cast<std::size_t>(R) * k);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : hx) v = Bf16(nd(rng));
      bf16* dx;
      float *o1, *o2;
      Check(hipMalloc(&dx, hx.size() * 2), "malloc");
      Check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy");
      Check(hipMalloc(&o1, 4ul * R * n), "malloc");
      Check(hipMalloc(&o2, 4ul * R * n), "malloc");
      gpu::GemvArgs g;
      g.m.fmt = fmt;
      g.m.n = n;
      g.m.k = k;
      g.m.w = dw;
      g.m.s = ds;
      g.ldx = k;
      g.ldo = n;
      g.epi = gpu::Epi::kF32;
      if (const char* tu = std::getenv("BATCH_TUNE")) {
        int r = 0, u = 0, ss = 0;
        std::sscanf(tu, "%d,%d,%d", &r, &u, &ss);
        gpu::GemvTune(r, u, ss);
      }
      auto run = [&](int chunk, float* out) {
        for (int r = 0; r < R; r += chunk) {
          gpu::GemvArgs c = g;
          c.x = dx + static_cast<std::size_t>(r) * k;
          c.out = out + static_cast<std::size_t>(r) * n;
          c.tokens = std::min(chunk, R - r);
          static const bool ldx0 = std::getenv("BATCH_LDX0") != nullptr;  // every token reads row 0 (x cached)
          if (ldx0) c.ldx = 0;
          gpu::Gemv(c, st);
        }
      };
      run(1, o1);
      std::vector<float> a(static_cast<std::size_t>(R) * n), b(a.size());
      Check(hipMemcpy(a.data(), o1, a.size() * 4, hipMemcpyDeviceToHost), "copy");
      static const char* names[] = {"bf16", "q8", "fp8", "fp4"};
      std::printf("dense %5dx%d %-4s:", n, k, names[static_cast<int>(fmt)]);
      for (int chunk : {4, 8, 16}) {
        run(chunk, o2);
        Check(hipStreamSynchronize(st), "sync");
        Check(hipMemcpy(b.data(), o2, b.size() * 4, hipMemcpyDeviceToHost), "copy");
        std::printf(" %d-row %s", chunk, std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "same");
      }
      std::printf(";");
      for (int chunk : {1, 4, 8, 16}) std::printf("  by %d %7.1f us", chunk, timeit([&] { run(chunk, o2); }));
      std::printf("\n");
      for (void* p : {dw, ds, static_cast<void*>(dx), static_cast<void*>(o1), static_cast<void*>(o2)}) hipFree(p);
    }
    return 0;
  }
  if (argc > 1 && !std::strcmp(argv[1], "--gemm")) {
    // Prefill GEMM: Gemm (tile kernel) vs GemmReference. --gemm [T] [skew] ; skew 0 = uniform routing.
    const int T = argc > 2 ? std::atoi(argv[2]) : 1024;
    const double skew = argc > 3 ? std::atof(argv[3]) : 1.0;
    struct GCase {
      const char* name;
      Fmt fmt;
      int n, k, experts;
    };
    const std::vector<GCase> gcases = {
        {"gdp qkvz q8", Fmt::kQ8, 18432, 3072, 0}, {"gdp wo q8", Fmt::kQ8, 3072, 1536, 0},
        {"latent down q8", Fmt::kQ8, 768, 3072, 0}, {"latent up q8", Fmt::kQ8, 3072, 768, 0},
        {"dense w1 fp8", Fmt::kFp8, 12288, 3072, 0}, {"dense w2 fp8", Fmt::kFp8, 3072, 12288, 0},
        {"shared w1 fp8", Fmt::kFp8, 4096, 3072, 0}, {"shared w2 fp8", Fmt::kFp8, 3072, 4096, 0},
        {"dsa qkv fp8", Fmt::kFp8, 4608, 3072, 0},   {"gate bf16", Fmt::kBf16, 512, 3072, 0},
        {"expert e1 fp4", Fmt::kFp4, 4096, 768, 512}, {"expert e2 fp4", Fmt::kFp4, 768, 4096, 512},
    };
    std::mt19937 rng(77);
    constexpr int kTop = 10;
    std::printf("T=%d skew=%.2f\n%-16s %10s %9s %9s %8s %8s\n", T, skew, "case", "rel", "ref ms", "new ms", "ref TF",
                "new TF");
    for (const GCase& c : gcases) {
      if (!only.empty() && std::string(c.name).find(only) == std::string::npos) continue;
      const std::size_t mats = c.experts ? c.experts : 1;
      std::vector<std::uint8_t> hw, hs;
      Fill(hw, hs, c.fmt, mats * c.n, c.k, rng);
      void *dw, *ds = nullptr;
      Check(hipMalloc(&dw, hw.size()), "malloc");
      Check(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "copy");
      if (!hs.empty()) {
        Check(hipMalloc(&ds, hs.size()), "malloc");
        Check(hipMemcpy(ds, hs.data(), hs.size(), hipMemcpyHostToDevice), "copy");
      }
      const int slots = c.experts ? T * kTop : T;
      const int xrows = c.experts && c.k == 768 ? T : slots;  // e1 reads token rows (x_div = top-k)
      std::vector<std::uint16_t> hx(static_cast<std::size_t>(xrows) * c.k);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : hx) v = Bf16(nd(rng));
      bf16* dx;
      Check(hipMalloc(&dx, hx.size() * 2), "malloc");
      Check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy");
      float *o1, *o2;
      Check(hipMalloc(&o1, 4ul * slots * c.n), "malloc");
      Check(hipMalloc(&o2, 4ul * slots * c.n), "malloc");
      gpu::GemmArgs g;
      g.m.fmt = c.fmt;
      g.m.n = c.n;
      g.m.k = c.k;
      g.m.w = dw;
      g.m.s = ds;
      g.m.experts = c.experts;
      g.m.w_stride = static_cast<std::size_t>(c.n) * RowBytes(c.fmt, c.k);
      g.m.s_stride = static_cast<std::size_t>(c.n) * ScaleBytes(c.fmt, c.k);
      g.x = dx;
      g.ldx = c.k;
      g.ldo = c.n;
      g.tokens = T;
      g.epi = gpu::Epi::kF32;
      std::int32_t *dids = nullptr, *dorder = nullptr, *dnw = nullptr;
      gpu::ExpertWork* dwork = nullptr;
      if (c.experts) {
        // Each token picks kTop distinct experts; popularity ~ 1 / (rank + 1)^skew.
        std::vector<double> wgt(c.experts);
        for (int e = 0; e < c.experts; ++e) wgt[e] = 1.0 / std::pow(e + 1.0, skew);
        std::vector<int> perm(c.experts);
        for (int e = 0; e < c.experts; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::discrete_distribution<int> pick(wgt.begin(), wgt.end());
        std::vector<std::int32_t> ids(slots);
        for (int t = 0; t < T; ++t) {
          int got = 0;
          while (got < kTop) {
            const int e = perm[pick(rng)];
            bool dup = false;
            for (int j = 0; j < got; ++j) dup |= ids[t * kTop + j] == e;
            if (!dup) ids[t * kTop + got++] = e;
          }
        }
        const int mw = gpu::MaxExpertWork(slots, c.experts);
        Check(hipMalloc(&dids, 4ul * slots), "malloc");
        Check(hipMalloc(&dorder, 4ul * slots), "malloc");
        Check(hipMalloc(&dnw, 4), "malloc");
        Check(hipMalloc(&dwork, sizeof(gpu::ExpertWork) * mw), "malloc");
        Check(hipMemcpy(dids, ids.data(), 4ul * slots, hipMemcpyHostToDevice), "copy");
        gpu::ExpertPlan(dids, slots, c.experts, dorder, dwork, dnw, st);
        g.order = dorder;
        g.work = dwork;
        g.work_count = dnw;
        g.max_work = mw;
        g.x_div = c.k == 768 ? kTop : 1;
      }
      g.out = o1;
      gpu::GemmReference(g, st);
      void *dwt = nullptr, *dst2 = nullptr;
      if (c.experts && std::getenv("TILED")) {
        // [e][n][k] rows -> [e][n/256][groups][256][gb] ; scales [e][n][groups] -> [e][n/256][groups][256]
        const int BC = 256, groups = c.k / 32;
        const std::size_t gb = RowBytes(c.fmt, 32), rb = RowBytes(c.fmt, c.k);
        std::vector<std::uint8_t> tw(hw.size()), ts(hs.size());
        for (int e = 0; e < c.experts; ++e)
          for (int col = 0; col < c.n; ++col)
            for (int g2 = 0; g2 < groups; ++g2) {
              const std::size_t src = (static_cast<std::size_t>(e) * c.n + col) * rb + g2 * gb;
              const std::size_t dst = static_cast<std::size_t>(e) * c.n * rb +
                                      ((static_cast<std::size_t>(col / BC) * groups + g2) * BC + col % BC) * gb;
              std::memcpy(&tw[dst], &hw[src], gb);
              ts[static_cast<std::size_t>(e) * c.n * groups + (static_cast<std::size_t>(col / BC) * groups + g2) * BC +
                 col % BC] = hs[(static_cast<std::size_t>(e) * c.n + col) * groups + g2];
            }
        Check(hipMalloc(&dwt, tw.size()), "malloc");
        Check(hipMemcpy(dwt, tw.data(), tw.size(), hipMemcpyHostToDevice), "copy");
        Check(hipMalloc(&dst2, ts.size()), "malloc");
        Check(hipMemcpy(dst2, ts.data(), ts.size(), hipMemcpyHostToDevice), "copy");
      }
      auto newcall = [&]() {
        if (!dwt) return gpu::Gemm(g, st);
        gpu::GemmArgs gt = g;
        gt.m.w = dwt, gt.m.s = dst2, gt.m.tile = 256;
        gpu::Gemm(gt, st);
      };
      g.out = o2;
      newcall();
      Check(hipStreamSynchronize(st), "sync");
      std::vector<float> r(static_cast<std::size_t>(slots) * c.n), q(r.size());
      Check(hipMemcpy(r.data(), o1, r.size() * 4, hipMemcpyDeviceToHost), "copy");
      Check(hipMemcpy(q.data(), o2, q.size() * 4, hipMemcpyDeviceToHost), "copy");
      double md = 0, mr = 0;
      for (std::size_t i = 0; i < r.size(); ++i) {
        md = std::max(md, static_cast<double>(std::fabs(r[i] - q[i])));
        mr = std::max(mr, static_cast<double>(std::fabs(r[i])));
      }
      auto time = [&](bool ref) {
        hipEvent_t ea, eb;
        Check(hipEventCreate(&ea), "event");
        Check(hipEventCreate(&eb), "event");
        g.out = ref ? o1 : o2;
        ref ? gpu::GemmReference(g, st) : newcall();
        Check(hipEventRecord(ea, st), "record");
        const int it = std::max(3, iters / 5);
        for (int i = 0; i < it; ++i) ref ? gpu::GemmReference(g, st) : newcall();
        Check(hipEventRecord(eb, st), "record");
        Check(hipEventSynchronize(eb), "sync");
        float ms = 0;
        Check(hipEventElapsedTime(&ms, ea, eb), "elapsed");
        return ms / it;
      };
      const double tr = time(true), tn = time(false);
      const double flop = 2.0 * slots * c.n * c.k;
      std::printf("%-16s %10.3g %9.3f %9.3f %8.2f %8.2f\n", c.name, md / mr, tr, tn, flop / tr / 1e9, flop / tn / 1e9);
      if (dwt) Check(hipFree(dwt), "free"), Check(hipFree(dst2), "free");
      for (void* p : {static_cast<void*>(dw), ds, static_cast<void*>(dx), static_cast<void*>(o1),
                      static_cast<void*>(o2), static_cast<void*>(dids), static_cast<void*>(dorder),
                      static_cast<void*>(dnw), static_cast<void*>(dwork)})
        if (p) Check(hipFree(p), "free");
    }
    return 0;
  }
  if (argc > 1 && !std::strcmp(argv[1], "--attn")) {
    // AttentionRows: WMMA row kernel vs split-chunk kernels on random FP8 K/V. --attn T pos0
    const int T = argc > 2 ? std::atoi(argv[2]) : 256, pos0 = argc > 3 ? std::atoi(argv[3]) : 6000;
    const int H = 16, D = 256, topk = 2048, ctx = pos0 + T, ldq = H * D + 2 * D;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255), ex(-3, 2);
    std::vector<std::uint16_t> hq(static_cast<std::size_t>(T) * ldq);
    for (auto& v : hq) v = Bf16(nd(rng) * 0.5f);
    std::vector<std::uint8_t> kc(static_cast<std::size_t>(ctx) * D), vc(kc.size());
    for (auto& b : kc) { int v = byte(rng); if ((v & 0x7F) == 0x7F) v &= 0xFE; b = static_cast<std::uint8_t>(v); }
    for (auto& b : vc) { int v = byte(rng); if ((v & 0x7F) == 0x7F) v &= 0xFE; b = static_cast<std::uint8_t>(v); }
    std::vector<float> ks(static_cast<std::size_t>(ctx) * (D / 128)), vs(ks.size());
    for (auto& v : ks) v = std::ldexp(1.0f, ex(rng) - 6);
    for (auto& v : vs) v = std::ldexp(1.0f, ex(rng) - 4);
    std::vector<std::int32_t> sel(static_cast<std::size_t>(T) * topk);
    for (int t = 0; t < T; ++t) {
      const int c = pos0 + t + 1;
      if (c <= topk) continue;
      std::vector<int> all(c);
      for (int i = 0; i < c; ++i) all[i] = i;
      std::shuffle(all.begin(), all.end(), rng);
      std::sort(all.begin(), all.begin() + topk);
      std::copy(all.begin(), all.begin() + topk, sel.begin() + static_cast<std::size_t>(t) * topk);
    }
    auto up = [&](const void* h, std::size_t n) {
      void* d;
      Check(hipMalloc(&d, n), "malloc");
      Check(hipMemcpy(d, h, n, hipMemcpyHostToDevice), "copy");
      return d;
    };
    gpu::AttnRowsArgs a;
    a.q = static_cast<const bf16*>(up(hq.data(), hq.size() * 2));
    a.ldq = ldq;
    a.H = H, a.D = D, a.T = T, a.pos0 = pos0, a.topk = topk;
    a.kc = static_cast<const std::uint8_t*>(up(kc.data(), kc.size()));
    a.vc = static_cast<const std::uint8_t*>(up(vc.data(), vc.size()));
    a.ks = static_cast<const float*>(up(ks.data(), ks.size() * 4));
    a.vs = static_cast<const float*>(up(vs.data(), vs.size() * 4));
    a.sel = static_cast<const std::int32_t*>(up(sel.data(), sel.size() * 4));
    a.scale = 1.0f / 16.0f;
    Check(hipMalloc(&a.partial, static_cast<std::size_t>(T) * H * gpu::kMaxAttnChunks * (D + 2) * 4), "malloc");
    bf16 *o1, *o2;
    Check(hipMalloc(&o1, static_cast<std::size_t>(T) * H * D * 2), "malloc");
    Check(hipMalloc(&o2, static_cast<std::size_t>(T) * H * D * 2), "malloc");
    a.ldo = H * D;
    auto run = [&](int path, bf16* out, int reps) {
      a.path = path;
      a.out = out;
      hipEvent_t e0, e1;
      Check(hipEventCreate(&e0), "ev");
      Check(hipEventCreate(&e1), "ev");
      gpu::AttentionRows(a, st);
      Check(hipEventRecord(e0, st), "ev");
      for (int i = 0; i < reps; ++i) gpu::AttentionRows(a, st);
      Check(hipEventRecord(e1, st), "ev");
      Check(hipEventSynchronize(e1), "ev");
      float ms = 0;
      Check(hipEventElapsedTime(&ms, e0, e1), "ev");
      return ms / reps;
    };
    const float t1 = run(1, o1, 5), t2 = run(2, o2, 5);
    std::vector<std::uint16_t> r1(static_cast<std::size_t>(T) * H * D), r2(r1.size());
    Check(hipMemcpy(r1.data(), o1, r1.size() * 2, hipMemcpyDeviceToHost), "copy");
    Check(hipMemcpy(r2.data(), o2, r2.size() * 2, hipMemcpyDeviceToHost), "copy");
    auto f = [](std::uint16_t b) { std::uint32_t u = static_cast<std::uint32_t>(b) << 16; float x; std::memcpy(&x, &u, 4); return x; };
    double md = 0, mr = 0, se = 0, sr = 0;
    std::size_t ulp1 = 0, big = 0;
    for (std::size_t i = 0; i < r1.size(); ++i) {
      const double x = f(r1[i]), y = f(r2[i]);
      md = std::max(md, std::fabs(x - y));
      mr = std::max(mr, std::fabs(x));
      se += (x - y) * (x - y), sr += x * x;
      const int du = std::abs(static_cast<int>(r1[i]) - static_cast<int>(r2[i]));
      ulp1 += du == 1;
      big += du > 1;
    }
    std::printf("attn T=%d pos0=%d: chunks %.3f ms, wmma %.3f ms; maxdiff %.3g (max %.3g), rel rms %.3g, "
                "1-ulp %zu, >1-ulp %zu of %zu\n",
                T, pos0, t1, t2, md, mr, std::sqrt(se / sr), ulp1, big, r1.size());
    return 0;
  }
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
    if (c.experts && std::getenv("TILED")) {
      // Tiled expert layout ([e][n/256][groups][256][16 B], scales [e][n/256][groups][256]) vs row-major Gemv.
      const int BC = 256, groups = c.k / 32;
      const std::size_t gb = RowBytes(c.fmt, 32), rb = RowBytes(c.fmt, c.k);
      std::vector<std::uint8_t> tw(hw.size()), ts(hs.size());
      for (int e = 0; e < c.experts; ++e)
        for (int col = 0; col < c.n; ++col)
          for (int g2 = 0; g2 < groups; ++g2) {
            const std::size_t src = (static_cast<std::size_t>(e) * c.n + col) * rb + g2 * gb;
            const std::size_t dst = static_cast<std::size_t>(e) * c.n * rb +
                                    ((static_cast<std::size_t>(col / BC) * groups + g2) * BC + col % BC) * gb;
            std::memcpy(&tw[dst], &hw[src], gb);
            ts[static_cast<std::size_t>(e) * c.n * groups + (static_cast<std::size_t>(col / BC) * groups + g2) * BC +
               col % BC] = hs[(static_cast<std::size_t>(e) * c.n + col) * groups + g2];
          }
      void *dtw, *dts;
      Check(hipMalloc(&dtw, tw.size()), "malloc");
      Check(hipMalloc(&dts, ts.size()), "malloc");
      Check(hipMemcpy(dtw, tw.data(), tw.size(), hipMemcpyHostToDevice), "copy");
      Check(hipMemcpy(dts, ts.data(), ts.size(), hipMemcpyHostToDevice), "copy");
      auto targs = [&](int it, float* out) {
        auto g = args(0, it, out);
        g.m.w = dtw, g.m.s = dts, g.m.tile = 256;
        return g;
      };
      gpu::Gemv(targs(0, o_ref), st);
      Check(hipStreamSynchronize(st), "sync");
      std::vector<float> tq(r.size());
      Check(hipMemcpy(tq.data(), o_ref, tq.size() * 4, hipMemcpyDeviceToHost), "copy out");
      double md = 0;
      for (std::size_t i = 0; i < tq.size(); ++i) md = std::max(md, static_cast<double>(std::fabs(tq[i] - q[i])));
      auto ttime = [&]() {
        hipEvent_t ea, eb;
        Check(hipEventCreate(&ea), "event");
        Check(hipEventCreate(&eb), "event");
        Check(hipEventRecord(ea, st), "record");
        for (int it = 0; it < iters; ++it) gpu::Gemv(targs(it, o_ref), st);
        Check(hipEventRecord(eb, st), "record");
        Check(hipEventSynchronize(eb), "sync");
        float ms = 0;
        Check(hipEventElapsedTime(&ms, ea, eb), "elapsed");
        return 1000.0 * ms / iters;
      };
      const double tt = std::min(ttime(), ttime());
      std::printf("%-18s tiled: maxdiff vs row-major %.3g (rel %.3g), %9.1f us %9.1f GB/s\n", c.name, md, md / maxref,
                  tt, bytes / tt / 1e3);
      hipFree(dtw), hipFree(dts);
    }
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

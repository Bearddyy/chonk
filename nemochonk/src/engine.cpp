#include "engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <stdexcept>
#include <thread>

#include "checkpoint.hpp"
#include "hip/vision_ops.hpp"

namespace nemochonk {
namespace {

using gpu::bf16;
using gpu::Fmt;
using gpu::Mat;
using D = gufo::safetensors::Dtype;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

template <class F>
void ParallelFor(std::size_t n, F&& f) {
  const unsigned threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  if (n < 64) {
    for (std::size_t i = 0; i < n; ++i) f(i);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (;;) {
        const std::size_t i = next.fetch_add(64);
        if (i >= n) return;
        for (std::size_t j = i; j < std::min(n, i + 64); ++j) f(j);
      }
    });
  for (auto& th : pool) th.join();
}

// Host E4M3 rounding (same as the device code).
float RoundE4m3(float x) {
  const float ax = std::fabs(x);
  float r;
  if (ax < 0.015625f) {
    r = std::nearbyint(ax * 512.0f) / 512.0f;
  } else {
    std::uint32_t b;
    std::memcpy(&b, &ax, 4);
    const int e = static_cast<int>(b >> 23) - 127;
    const float step = std::ldexp(1.0f, e - 3);
    r = std::nearbyint(ax / step) * step;
  }
  return std::copysign(r, x);
}
std::uint8_t EncodeE4m3(float r) {
  std::uint32_t b;
  std::memcpy(&b, &r, 4);
  const std::uint32_t sign = (b >> 31) << 7;
  const float ar = std::fabs(r);
  if (ar == 0.0f) return static_cast<std::uint8_t>(sign);
  if (ar < 0.015625f) return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>(ar * 512.0f));
  std::memcpy(&b, &ar, 4);
  return static_cast<std::uint8_t>(sign | (((b >> 23) - 127 + 7) << 3) | ((b >> 20) & 7u));
}
float DecodeE4m3(std::uint8_t c) {
  const std::uint32_t e = (c >> 3) & 0xFu, m = c & 7u;
  const float v = e ? std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7)
                    : static_cast<float>(m) / 512.0f;
  return (c & 0x80u) ? -v : v;
}

std::uint16_t HalfBits(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
float HalfValue(std::uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return static_cast<float>(h);
}

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

// ------------------------------------------------------------------------------------------------ allocation

DeviceAlloc::~DeviceAlloc() {
  for (void* p : blocks_) (void)hipFree(p);
}

void* DeviceAlloc::Get(std::size_t bytes) {
  bytes = (bytes + 255) / 256 * 256;
  bytes_ += bytes;
  if (bytes >= (64u << 20)) {
    void* p = nullptr;
    Check(hipMalloc(&p, bytes), "hipMalloc");
    Check(hipMemset(p, 0, bytes), "hipMemset");
    // The weight uploader copies on its own streams: the zeroing must land first.
    Check(hipDeviceSynchronize(), "hipMemset");
    blocks_.push_back(p);
    return p;
  }
  if (bytes > left_) {
    const std::size_t block = 256u << 20;
    void* p = nullptr;
    Check(hipMalloc(&p, block), "hipMalloc");
    Check(hipMemset(p, 0, block), "hipMemset");
    Check(hipDeviceSynchronize(), "hipMemset");
    blocks_.push_back(p);
    cur_ = static_cast<char*>(p);
    left_ = block;
  }
  void* p = cur_;
  cur_ += bytes;
  left_ -= bytes;
  return p;
}

// ------------------------------------------------------------------------------------------------ weights

struct GdpW {
  Mat qkvz, db, wo;
  const float *conv, *nexpA, *dtb, *onorm;
};
struct DsaW {
  Mat qkv, wo, wqb, kwp;
  const bf16 *qn_w, *qn_b, *kn_w, *kn_b;
};
struct FfnW {
  Mat w1, w2;
};
struct MoeW {
  Mat gate, down, up, e1, e2;
  FfnW shared;
  const float* bias;
  const bf16* rnorm;
};
struct ConnW {
  const float* rf = nullptr;  // read factors [streams]
  const bf16* norm = nullptr;
  const float* ret = nullptr;
  const float* wr = nullptr;
};
struct BlockW {
  ConnW attn, ffn;
  const float* sc_rf = nullptr;
  const bf16* sc_norm = nullptr;
  GdpW gdp{};
  DsaW dsa{};
  FfnW dense{};
  MoeW moe{};
};

// The MTP head: x = linear([norm_e(embed(token)), norm_h(hidden)]); a DSA layer with a shortcut MoE on x; then
// h = norm(residual); logits from the trunk's head.
struct MtpW {
  Mat linear;
  Mat head;  // drafts' copy of the LM head in MXFP4 (half the bytes of the trunk's Q8_0); empty: the trunk's
  // head_n > 0: head holds only the rows of the token ids head_ids[head_n] (draft_vocab.inc); drafts score those.
  const std::int32_t* head_ids = nullptr;
  int head_n = 0;
  Mat head_full;  // with head_n: the whole head in MXFP4, for the session's extra ids
  const bf16 *norm_e, *norm_h, *attn_norm, *sc_norm, *ffn_norm, *out_norm;
  const float* one;  // [1] = 1: single-stream residual steps
  DsaW dsa;
  MoeW moe;
};

// Pixtral vision encoder, BF16 as in the checkpoint (patch conv as a [dim][640] matrix: (c, y, x) zero-padded).
struct VisionLayerW {
  Mat qkv, wo, w13, w2;
  const bf16 *attn_norm = nullptr, *ffn_norm = nullptr;
};
struct VisionW {
  Mat patch, merge, w_in, w_out;
  const bf16 *ln_pre = nullptr, *pre_norm = nullptr;
  std::vector<VisionLayerW> layers;
};

struct Model {
  DeviceAlloc mem;
  VisionW vision;
  std::vector<BlockW> blocks;
  MtpW mtp{};
  const bf16* emb = nullptr;
  Mat head;
  float* head_radius = nullptr;  // [vocab]: |head row - MXFP4 row| bound (HeadRadius) when screening is possible
  const float* ro_rf = nullptr;
  const bf16* final_norm = nullptr;
  std::size_t fp8_inexact = 0;
};

namespace {

class Loader {
 public:
  Loader(const Checkpoint& ck, Model& m) : ck_(ck), m_(m) {
    std::string error;
    up_ = gufo::hip::WeightUpload::Create(ck.Regions(), &error);
    if (!up_) throw std::runtime_error("weight upload: " + error);
  }
  void Finish() {
    std::string error;
    if (!up_->Finish(&error)) throw std::runtime_error("weight upload: " + error);
  }

  // Raw device copy of one tensor straight from the file.
  void* Raw(const std::string& name) {
    const auto& t = ck_.Get(name);
    void* d = m_.mem.Get(t.bytes);
    Copy(t.data, t.bytes, d);
    return d;
  }
  void Copy(const void* host_in_mapping, std::size_t bytes, void* dev) {
    std::string error;
    if (!up_->CopyMapped(host_in_mapping, bytes, dev, &error)) throw std::runtime_error("weight upload: " + error);
  }
  const std::int32_t* Ints(const std::vector<std::int32_t>& v) {
    void* d = m_.mem.Get(v.size() * 4);
    Check(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice), "hipMemcpy");
    return static_cast<const std::int32_t*>(d);
  }
  const float* Floats(const std::vector<float>& v) {
    void* d = m_.mem.Get(v.size() * 4);
    Check(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice), "hipMemcpy");
    return static_cast<const float*>(d);
  }
  const bf16* Bf16(const std::string& name) {
    const auto& t = ck_.Get(name);
    if (t.dtype != D::kBF16) throw std::runtime_error(name + ": expected BF16");
    return static_cast<const bf16*>(Raw(name));
  }
  const float* F32(const std::string& name) { return Floats(ck_.F32(name)); }
  const void* Device(const void* host, std::size_t bytes) { return Upload(host, bytes); }

  // Rows of the named BF16 matrices, concatenated, in format fmt.
  Mat Matrix(const std::vector<std::string>& names, Fmt fmt) {
    int n = 0, k = -1;
    for (const auto& nm : names) {
      const auto& t = ck_.Get(nm + ".weight");
      if (t.dtype != D::kBF16 || t.shape.size() != 2) throw std::runtime_error(nm + ": expected a BF16 matrix");
      if (k >= 0 && static_cast<int>(t.shape[1]) != k) throw std::runtime_error(nm + ": column mismatch");
      k = static_cast<int>(t.shape[1]);
      n += static_cast<int>(t.shape[0]);
    }
    Mat m;
    m.fmt = fmt;
    m.n = n;
    m.k = k;
    const std::size_t elems = static_cast<std::size_t>(n) * k;
    if (fmt == Fmt::kBf16) {
      char* d = static_cast<char*>(m_.mem.Get(elems * 2));
      m.w = d;
      for (const auto& nm : names) {
        const auto& t = ck_.Get(nm + ".weight");
        Copy(t.data, t.bytes, d);
        d += t.bytes;
      }
      return m;
    }
    // Gather the BF16 rows of every part as one row index space.
    std::vector<const std::uint16_t*> rows(n);
    std::vector<const float*> qscale(n, nullptr);
    std::vector<std::vector<float>> scales;
    int r = 0;
    for (const auto& nm : names) {
      const auto& t = ck_.Get(nm + ".weight");
      const auto* base = reinterpret_cast<const std::uint16_t*>(t.data);
      const float* qs = nullptr;
      if (fmt == Fmt::kFp8) {
        const auto& s = ck_.Get(nm + ".qscale_weight");
        if (s.dtype != D::kF32 || s.shape.size() != 2 || s.shape[0] != t.shape[0] ||
            s.shape[1] != static_cast<std::uint64_t>(k / 32))
          throw std::runtime_error(nm + ": expected a 1x32 F32 qscale_weight");
        qs = reinterpret_cast<const float*>(s.data);
      }
      for (std::uint64_t i = 0; i < t.shape[0]; ++i, ++r) {
        rows[r] = base + i * k;
        if (qs) qscale[r] = qs + i * (k / 32);
      }
    }
    const int groups = k / 32;
    std::vector<std::uint8_t> q(elems);
    if (fmt == Fmt::kQ8) {
      std::vector<std::uint16_t> d(static_cast<std::size_t>(n) * groups);
      ParallelFor(n, [&](std::size_t i) {
        for (int g = 0; g < groups; ++g) {
          float x[32], amax = 0.0f;
          for (int j = 0; j < 32; ++j) {
            x[j] = Bf16ToF32(rows[i][g * 32 + j]);
            amax = std::max(amax, std::fabs(x[j]));
          }
          const std::uint16_t hb = HalfBits(amax / 127.0f);
          const float dv = HalfValue(hb);
          const float id = dv != 0.0f ? 1.0f / dv : 0.0f;
          d[i * groups + g] = hb;
          for (int j = 0; j < 32; ++j) {
            const float v = std::clamp(std::round(x[j] * id), -127.0f, 127.0f);
            q[i * k + g * 32 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
          }
        }
      });
      m.w = Upload(q.data(), q.size());
      m.s = Upload(d.data(), d.size() * 2);
      return m;
    }
    if (fmt == Fmt::kFp8) {
      std::vector<std::uint8_t> e(static_cast<std::size_t>(n) * groups);
      std::atomic<std::size_t> inexact{0};
      ParallelFor(n, [&](std::size_t i) {
        std::size_t bad = 0;
        for (int g = 0; g < groups; ++g) {
          const float s = qscale[i][g];
          std::uint32_t sb;
          std::memcpy(&sb, &s, 4);
          if ((sb & 0x807FFFFFu) != 0 || sb == 0) throw std::runtime_error("qscale_weight is not a power of two");
          e[i * groups + g] = static_cast<std::uint8_t>(sb >> 23);
          for (int j = 0; j < 32; ++j) {
            const float w = Bf16ToF32(rows[i][g * 32 + j]);
            const float r2 = RoundE4m3(std::clamp(w / s, -448.0f, 448.0f));
            const std::uint8_t c = EncodeE4m3(r2);
            if (DecodeE4m3(c) * s != w) ++bad;
            q[i * k + g * 32 + j] = c;
          }
        }
        inexact += bad;
      });
      m_.fp8_inexact += inexact;
      m.w = Upload(q.data(), q.size());
      m.s = Upload(e.data(), e.size());
      return m;
    }
    throw std::logic_error("Matrix: format");
  }

  // A BF16 matrix in MXFP4: per 32 a power-of-two scale and E2M1 elements, the scale of the two candidates
  // (no clipping, or one step finer with the largest values clipped to 6) with the smaller squared error.
  // rows: only these source rows, in this order.
  Mat Fp4Matrix(const std::string& name, const std::vector<std::int32_t>* rows = nullptr) {
    const auto& t = ck_.Get(name + ".weight");
    if (t.dtype != D::kBF16 || t.shape.size() != 2) throw std::runtime_error(name + ": expected a BF16 matrix");
    Mat m;
    m.fmt = Fmt::kFp4;
    m.n = rows ? static_cast<int>(rows->size()) : static_cast<int>(t.shape[0]);
    if (rows)
      for (const auto r : *rows)
        if (r < 0 || r >= static_cast<std::int64_t>(t.shape[0])) throw std::runtime_error(name + ": row out of range");
    m.k = static_cast<int>(t.shape[1]);
    const int groups = m.k / 32;
    const auto* src = reinterpret_cast<const std::uint16_t*>(t.data);
    std::vector<std::uint8_t> q(static_cast<std::size_t>(m.n) * m.k / 2), sc(static_cast<std::size_t>(m.n) * groups);
    static constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const auto code = [](float v) {  // nearest E2M1 magnitude code of v >= 0 (ties to the even code)
      int c = 0;
      for (int j = 1; j < 8; ++j)
        if (std::fabs(v - kGrid[j]) < std::fabs(v - kGrid[c]) ||
            (std::fabs(v - kGrid[j]) == std::fabs(v - kGrid[c]) && (j & 1) == 0))
          c = j;
      return c;
    };
    ParallelFor(m.n, [&](std::size_t i) {
      const std::size_t si = rows ? static_cast<std::size_t>((*rows)[i]) : i;
      for (int g = 0; g < groups; ++g) {
        float x[32], amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
          x[j] = Bf16ToF32(src[si * m.k + g * 32 + j]);
          amax = std::max(amax, std::fabs(x[j]));
        }
        int best_e = -127;
        std::uint8_t best[16] = {};
        if (amax > 0.0f) {
          const int e0 = static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
          double best_err = -1.0;
          for (int e = e0; e >= e0 - 1; --e) {
            const float s = std::ldexp(1.0f, e), inv = 1.0f / s;
            std::uint8_t b[16] = {};
            double err = 0.0;
            for (int j = 0; j < 32; ++j) {
              const int c = code(std::min(std::fabs(x[j]) * inv, 6.0f));
              const float r = kGrid[c] * s;
              err += (std::fabs(x[j]) - r) * (std::fabs(x[j]) - r);
              const int nib = c | (x[j] < 0.0f && c ? 8 : 0);
              b[j / 2] |= static_cast<std::uint8_t>(nib << (4 * (j & 1)));
            }
            if (best_err < 0.0 || err < best_err) {
              best_err = err;
              best_e = e;
              std::memcpy(best, b, 16);
            }
          }
        }
        sc[i * groups + g] = static_cast<std::uint8_t>(std::clamp(best_e + 127, 0, 254));
        std::memcpy(&q[(i * m.k + g * 32) / 2], best, 16);
      }
    });
    m.w = Upload(q.data(), q.size());
    m.s = Upload(sc.data(), sc.size());
    return m;
  }

  // The experts of one MoE layer as MXFP4 stacks [512][n][k/2] and scales [512][n][k/32].
  Mat Experts(const std::string& prefix, const char* which, int count) {
    const auto& t0 = ck_.Get(prefix + ".0." + which + ".weight");
    const auto& s0 = ck_.Get(prefix + ".0." + which + ".weight_scale");
    Mat m;
    m.fmt = Fmt::kFp4;
    m.n = static_cast<int>(t0.shape[0]);
    m.k = static_cast<int>(t0.shape[1] * 2);
    m.experts = count;
    m.w_stride = t0.bytes;
    m.s_stride = s0.bytes;
    char* w = static_cast<char*>(m_.mem.Get(t0.bytes * count));
    char* s = static_cast<char*>(m_.mem.Get(s0.bytes * count));
    m.w = w;
    m.s = s;
    // Tiled layout (TileGemmKernel's Tiled, GemvTiledExpertKernel): per expert [n/256][groups][256][16 B] and
    // scales [n/256][groups][256]. Prefill expert GEMMs ~20% faster, decode the same. NEMOCHONK_EXPERT_TILED=0: rows.
    static const bool tiled = [] {
      const char* v = std::getenv("NEMOCHONK_EXPERT_TILED");
      return !(v && std::string(v) == "0");
    }();
    if (tiled && m.n % 256 == 0) {
      m.tile = 256;
      const int groups = m.k / 32;
      std::vector<std::uint8_t> hw(t0.bytes * count), hs(s0.bytes * count);
      std::vector<const std::uint8_t*> tw(count), ts(count);
      for (int e = 0; e < count; ++e) {
        const auto& t = ck_.Get(prefix + "." + std::to_string(e) + "." + which + ".weight");
        const auto& sc = ck_.Get(prefix + "." + std::to_string(e) + "." + which + ".weight_scale");
        if (t.bytes != t0.bytes || sc.bytes != s0.bytes || t.dtype != D::kU8 || sc.dtype != D::kU8)
          throw std::runtime_error(prefix + ": expert shapes differ");
        tw[e] = static_cast<const std::uint8_t*>(t.data);
        ts[e] = static_cast<const std::uint8_t*>(sc.data);
      }
      ParallelFor(static_cast<std::size_t>(count), [&](std::size_t e) {
        std::uint8_t* dw = hw.data() + e * t0.bytes;
        std::uint8_t* ds = hs.data() + e * s0.bytes;
        for (int col = 0; col < m.n; ++col)
          for (int g = 0; g < groups; ++g) {
            const std::size_t dst = (static_cast<std::size_t>(col / 256) * groups + g) * 256 + col % 256;
            std::memcpy(dw + dst * 16, tw[e] + (static_cast<std::size_t>(col) * groups + g) * 16, 16);
            ds[dst] = ts[e][static_cast<std::size_t>(col) * groups + g];
          }
      });
      Check(hipMemcpy(w, hw.data(), hw.size(), hipMemcpyHostToDevice), "experts");
      Check(hipMemcpy(s, hs.data(), hs.size(), hipMemcpyHostToDevice), "experts");
      return m;
    }
    for (int e = 0; e < count; ++e) {
      const auto& t = ck_.Get(prefix + "." + std::to_string(e) + "." + which + ".weight");
      const auto& sc = ck_.Get(prefix + "." + std::to_string(e) + "." + which + ".weight_scale");
      if (t.bytes != t0.bytes || sc.bytes != s0.bytes || t.dtype != D::kU8 || sc.dtype != D::kU8)
        throw std::runtime_error(prefix + ": expert shapes differ");
      Copy(t.data, t.bytes, w + e * t0.bytes);
      Copy(sc.data, sc.bytes, s + e * s0.bytes);
    }
    return m;
  }

  ConnW Conn(const std::string& p, const std::string& reader, const std::string& norm, int streams,
             float max_forget) {
    ConnW c;
    std::vector<float> rf(streams), ret(streams), wr(streams);
    for (int i = 0; i < streams; ++i) {
      rf[i] = Bf16ToF32(F32ToBf16(Sigmoid(ck_.ScalarF32(p + reader + ".reader.read_logit", i))));
      wr[i] = Sigmoid(ck_.ScalarF32(p + reader + ".writer.write_logit", i)) * 2.0f;
      ret[i] = 1.0f - max_forget * Sigmoid(-ck_.ScalarF32(p + reader + ".writer.discount.retention_logit", i));
    }
    c.rf = Floats(rf);
    c.ret = Floats(ret);
    c.wr = Floats(wr);
    c.norm = Bf16(p + norm);
    return c;
  }

 private:
  void* Upload(const void* host, std::size_t bytes) {
    void* d = m_.mem.Get(bytes);
    Check(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice), "hipMemcpy");
    return d;
  }
  const Checkpoint& ck_;
  Model& m_;
  std::unique_ptr<gufo::hip::WeightUpload> up_;
};

}  // namespace

// ------------------------------------------------------------------------------------------------ engine

Engine::Engine(const std::string& model_dir, const LoadOptions& opt) {
  std::string error;
  auto cfg = LoadConfig(model_dir, &error);
  if (!cfg) throw std::runtime_error(error);
  cfg_ = *cfg;
  Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
  const auto t0 = std::chrono::steady_clock::now();
  Checkpoint ck(model_dir);
  identity_ = "checkpoint=" + ck.Identity() + "\ngdp=" + (opt.gdp_bf16 ? "bf16" : "q8_0") +
              "\nhead=" + (opt.head_bf16 ? "bf16" : "q8_0") + "\n";
  m_ = std::make_unique<Model>();
  Loader L(ck, *m_);
  const Config& c = cfg_;
  const Fmt gdp_fmt = opt.gdp_bf16 ? Fmt::kBf16 : Fmt::kQ8;
  const auto load_dsa = [&](const std::string& a) {
    DsaW d;
    d.qkv = L.Matrix({a + "wq", a + "wk", a + "wv"}, Fmt::kFp8);
    d.wo = L.Matrix({a + "wo"}, Fmt::kFp8);
    d.wqb = L.Matrix({a + "indexer.wq_b"}, Fmt::kFp8);
    d.kwp = L.Matrix({a + "indexer.wk", a + "indexer.weights_proj"}, Fmt::kBf16);
    d.qn_w = L.Bf16(a + "indexer.q_input_norm.weight");
    d.qn_b = L.Bf16(a + "indexer.q_input_norm.bias");
    d.kn_w = L.Bf16(a + "indexer.k_norm.weight");
    d.kn_b = L.Bf16(a + "indexer.k_norm.bias");
    return d;
  };
  const auto load_moe = [&](const std::string& pf) {
    MoeW m;
    m.gate = L.Matrix({pf + "gate"}, Fmt::kBf16);
    m.bias = L.F32(pf + "router_biases");
    m.down = L.Matrix({pf + "routed_expert_down_proj"}, Fmt::kQ8);
    m.up = L.Matrix({pf + "routed_expert_up_proj"}, Fmt::kQ8);
    m.rnorm = L.Bf16(pf + "routed_expert_norm.weight");
    m.e1 = L.Experts(pf + "experts", "w1", c.n_experts);
    m.e2 = L.Experts(pf + "experts", "w2", c.n_experts);
    m.shared.w1 = L.Matrix({pf + "shared_experts.w1"}, Fmt::kFp8);
    m.shared.w2 = L.Matrix({pf + "shared_experts.w2"}, Fmt::kFp8);
    return m;
  };
  for (const Block& b : c.blocks) {
    BlockW w;
    const std::string pm = "layers." + std::to_string(b.mixer_index) + ".";
    w.attn = L.Conn(pm, "attention_connection", "attention_norm.weight", c.streams, c.max_forget);
    const std::string a = pm + "attention.";
    if (b.mixer == Mixer::kGdp) {
      w.gdp.qkvz = L.Matrix({a + "wq", a + "wk", a + "wv", a + "wo_gate"}, gdp_fmt);
      w.gdp.db = L.Matrix({a + "w_decay", a + "w_beta"}, Fmt::kBf16);
      w.gdp.wo = L.Matrix({a + "wo"}, gdp_fmt);
      std::vector<float> conv;
      for (const char* nm : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        auto v = ck.F32(a + nm + ".weight");
        conv.insert(conv.end(), v.begin(), v.end());
      }
      w.gdp.conv = L.Floats(conv);
      auto A = ck.F32(a + "decay.A_log");
      for (auto& x : A) x = -std::exp(x);
      w.gdp.nexpA = L.Floats(A);
      w.gdp.dtb = L.F32(a + "decay.dt_bias");
      w.gdp.onorm = L.F32(a + "o_norm.weight");
    } else {
      w.dsa = load_dsa(a);
    }
    if (b.ffn != Ffn::kNone) {
      const std::string pf = "layers." + std::to_string(b.ffn_index) + ".";
      w.ffn = L.Conn(pf, "ffn_connection", "ffn_norm.weight", c.streams, c.max_forget);
      if (b.ffn == Ffn::kDense) {
        w.dense.w1 = L.Matrix({pf + "ffn.ffn.w1"}, Fmt::kFp8);
        w.dense.w2 = L.Matrix({pf + "ffn.ffn.w2"}, Fmt::kFp8);
      } else {
        std::vector<float> rf(c.streams);
        for (int i = 0; i < c.streams; ++i)
          rf[i] = Bf16ToF32(F32ToBf16(Sigmoid(ck.ScalarF32(pf + "shortcut_moe_reader.read_logit", i))));
        w.sc_rf = L.Floats(rf);
        w.sc_norm = L.Bf16(pf + "shortcut_moe_pre_norm.weight");
        w.moe = load_moe(pf);
      }
    }
    m_->blocks.push_back(w);
    if (opt.verbose) {
      std::fprintf(stderr, "\rnemochonk: loaded block %zu/%zu (%.1f GB)", m_->blocks.size(), c.blocks.size(),
                   static_cast<double>(m_->mem.Bytes()) / 1e9);
      std::fflush(stderr);
    }
  }
  m_->emb = L.Bf16("tok_embeddings.weight");
  m_->head = L.Matrix({"output"}, opt.head_bf16 ? Fmt::kBf16 : Fmt::kQ8);
  {
    std::vector<float> rf(c.streams);
    for (int i = 0; i < c.streams; ++i)
      rf[i] = Bf16ToF32(F32ToBf16(Sigmoid(ck.ScalarF32("wide_residual_readout.read_logit", i))));
    m_->ro_rf = L.Floats(rf);
  }
  m_->final_norm = L.Bf16("norm.weight");
  vision_ = opt.vision && c.vision_layers > 0 && ck.Has("vision_encoder.patch_conv.weight") &&
            !(std::getenv("NEMOCHONK_VISION") && *std::getenv("NEMOCHONK_VISION") == '0');
  if (vision_) {
    VisionW& v = m_->vision;
    const int vd = c.vision_dim, pk = 3 * c.patch * c.patch, pk_pad = (pk + 127) / 128 * 128;
    const auto& pc = ck.Get("vision_encoder.patch_conv.weight");
    if (pc.dtype != gufo::safetensors::Dtype::kBF16 || pc.Elements() != static_cast<std::uint64_t>(vd) * pk)
      throw std::runtime_error("vision_encoder.patch_conv: unexpected shape");
    std::vector<std::uint16_t> padded(static_cast<std::size_t>(vd) * pk_pad, 0);
    const auto* src = reinterpret_cast<const std::uint16_t*>(pc.data);
    for (int r = 0; r < vd; ++r) std::copy_n(src + static_cast<std::size_t>(r) * pk, pk, &padded[static_cast<std::size_t>(r) * pk_pad]);
    v.patch = Mat{Fmt::kBf16, vd, pk_pad, L.Device(padded.data(), padded.size() * 2), nullptr};
    v.ln_pre = L.Bf16("vision_encoder.ln_pre.weight");
    for (int l = 0; l < c.vision_layers; ++l) {
      const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      VisionLayerW lw;
      lw.qkv = L.Matrix({p + "attention.wq", p + "attention.wk", p + "attention.wv"}, Fmt::kBf16);
      lw.wo = L.Matrix({p + "attention.wo"}, Fmt::kBf16);
      lw.w13 = L.Matrix({p + "feed_forward.w1", p + "feed_forward.w3"}, Fmt::kBf16);
      lw.w2 = L.Matrix({p + "feed_forward.w2"}, Fmt::kBf16);
      lw.attn_norm = L.Bf16(p + "attention_norm.weight");
      lw.ffn_norm = L.Bf16(p + "ffn_norm.weight");
      if (lw.qkv.n != 3 * vd || lw.qkv.k != vd || lw.w13.n != 2 * c.vision_hidden || lw.w2.k != c.vision_hidden)
        throw std::runtime_error(p + ": unexpected vision shapes");
      v.layers.push_back(lw);
    }
    v.pre_norm = L.Bf16("pre_mm_projector_norm.weight");
    v.merge = L.Matrix({"patch_merger.merging_layer"}, Fmt::kBf16);
    v.w_in = L.Matrix({"vision_language_adapter.w_in"}, Fmt::kBf16);
    v.w_out = L.Matrix({"vision_language_adapter.w_out"}, Fmt::kBf16);
    if (v.merge.k != 4 * vd || v.w_in.n != c.dim || v.w_out.n != c.dim)
      throw std::runtime_error("vision projector: unexpected shapes");
  }
  mtp_ = opt.mtp && c.mtp_depth > 0 && ck.Has("mtp_linear.weight");
  if (mtp_) {
    MtpW& t = m_->mtp;
    const std::string p = "mtp_layers.0.";
    t.linear = L.Matrix({"mtp_linear"}, Fmt::kFp8);
    if (t.linear.n != c.dim || t.linear.k != 2 * c.dim) throw std::runtime_error("mtp_linear: unexpected shape");
    t.norm_e = L.Bf16("mtp_norm_e.weight");
    t.norm_h = L.Bf16("mtp_norm_h.weight");
    t.out_norm = L.Bf16("mtp_norm.weight");
    t.attn_norm = L.Bf16(p + "attention_norm.weight");
    t.ffn_norm = L.Bf16(p + "ffn_norm.weight");
    t.sc_norm = L.Bf16(p + "shortcut_moe_pre_norm.weight");
    t.one = L.Floats({1.0f});
    t.dsa = load_dsa(p + "attention.");
    t.moe = load_moe(p);
    if (const char* h = std::getenv("NEMOCHONK_MTP_HEAD"); !(h && std::string(h) == "trunk")) {
      // Drafts score a frequency-ranked subset of the vocabulary (8x fewer head bytes); verify scores all of it,
      // so output is unchanged. NEMOCHONK_DRAFT_VOCAB=full drafts over the whole vocabulary.
      static const std::vector<std::int32_t> kDraftIds = {
#include "draft_vocab.inc"
      };
      const char* dv = std::getenv("NEMOCHONK_DRAFT_VOCAB");
      if (dv && std::string(dv) == "full") {
        t.head = L.Fp4Matrix("output");
      } else {
        t.head = L.Fp4Matrix("output", &kDraftIds);
        t.head_full = L.Fp4Matrix("output");
        t.head_ids = L.Ints(kDraftIds);
        t.head_n = static_cast<int>(kDraftIds.size());
      }
    }
    identity_ += "mtp=rows\n";
  }
  L.Finish();
  if (m_->head.fmt == Fmt::kQ8 && m_->mtp.head_full.w && m_->mtp.head_full.n == m_->head.n &&
      !(std::getenv("NEMOCHONK_SCREEN") && *std::getenv("NEMOCHONK_SCREEN") == '0')) {
    m_->head_radius = static_cast<float*>(m_->mem.Get(static_cast<std::size_t>(m_->head.n) * 4));
    gpu::HeadRadius(m_->head, m_->mtp.head_full, m_->head_radius, stream_);
  }
  Check(hipDeviceSynchronize(), "load");
  if (opt.verbose)
    std::fprintf(stderr, "\nnemochonk: %.2f GB of weights in %.1f s; MXFP8 conversion inexact elements: %zu\n",
                 static_cast<double>(m_->mem.Bytes()) / 1e9,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m_->fp8_inexact);
}

Engine::~Engine() {
  if (stream_) (void)hipStreamDestroy(stream_);
}

std::size_t Engine::WeightBytes() const { return m_->mem.Bytes(); }

std::unique_ptr<Session> Engine::NewSession(int capacity) {
  const Config& c = cfg_;
  auto s = std::make_unique<Session>();
  s->capacity = capacity;
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  for (int i = 0; i < c.n_gdp; ++i) {
    s->ssm.push_back(static_cast<float*>(s->mem.Get(sizeof(float) * c.gdp_heads * c.gdp_v * c.gdp_k)));
    s->conv.push_back(static_cast<bf16*>(s->mem.Get(2 * static_cast<std::size_t>(c.gdp_conv - 1) * C)));
  }
  const std::size_t cap = static_cast<std::size_t>(capacity);
  for (int i = 0; i < DsaSlots(); ++i) {
    s->kc.push_back(static_cast<std::uint8_t*>(s->mem.Get(cap * c.head_dim)));
    s->vc.push_back(static_cast<std::uint8_t*>(s->mem.Get(cap * c.head_dim)));
    s->ic.push_back(static_cast<std::uint8_t*>(s->mem.Get(cap * c.idx_dim)));
    s->ks.push_back(static_cast<float*>(s->mem.Get(cap * 4 * (c.head_dim / 128))));
    s->vs.push_back(static_cast<float*>(s->mem.Get(cap * 4 * (c.head_dim / 128))));
    s->is.push_back(static_cast<float*>(s->mem.Get(cap * 4)));
  }
  s->frontier = static_cast<bf16*>(s->mem.Get(2 * static_cast<std::size_t>(c.streams) * c.dim));
  if (mtp_ && m_->mtp.head_n) {
    const MtpW& t = m_->mtp;
    s->draft_map = static_cast<std::int32_t*>(s->mem.Get(4ul * (t.head_n + kMaxDraftExtra)));
    Check(hipMemcpy(s->draft_map, t.head_ids, 4ul * t.head_n, hipMemcpyDeviceToDevice), "draft map");
    s->draft_extra_ids.reserve(kMaxDraftExtra);
    s->draft_seen.assign((c.vocab + 63) / 64, 0);
    std::vector<std::int32_t> ids(t.head_n);
    Check(hipMemcpy(ids.data(), t.head_ids, 4ul * t.head_n, hipMemcpyDeviceToHost), "draft map");
    for (const auto id : ids) s->draft_seen[id >> 6] |= 1ull << (id & 63);
  }
  return s;
}

namespace {
// Tokens per engine pass. Up to kGemvTokens they run on the GEMV kernels (decode), beyond on WMMA GEMMs (prefill).
// Tokens per engine pass (NEMOCHONK_PASS overrides, for measurements).
int PassTokens() {
  static const int n = [] {
    const char* e = std::getenv("NEMOCHONK_PASS");
    return e ? std::max(16, std::atoi(e)) : 4096;
  }();
  return n;
}
constexpr int kGemvTokens = 8;  // rows on the GEMV kernels outside verify (verify: up to gpu::kGemvMaxTokens)

struct Scratch {
  DeviceAlloc mem;
  bf16 *S, *A, *R, *F, *P, *DB, *Y, *O, *G, *M, *U, *H, *QKV, *LNA, *QI, *KW, *KI, *AO, *Z, *EH, *EO, *EY, *RT, *SH,
      *SO, *HF;
  float *LG, *WTS, *Q8, *WEFF, *SC, *PART, *LOGITS;
  bf16* XQ;  // quantised activations for GEMMs
  std::int32_t *IDS, *SEL, *TOK, *ARG, *ORDER, *NWORK;
  gpu::ExpertWork* WORK;
  std::uint32_t* TKS;
  // batched DSA: indexer top-k state and attention partials
  std::uint32_t *IHIST, *IPREFIX, *INEED, *IABOVE, *ITIES;
  int iwords = 0;
  std::int32_t* ISEL;
  std::uint16_t* Q16;
  float* APART;
  void* GPREP;  // GDP per-token prep records
  float* ISCORES;  // [istored_rows][capacity] indexer scores: computed once per block of rows, then the radix passes
  int istored_rows = 0;
  std::uint32_t* ILIST = nullptr;   // [istored_rows][capacity] keys tied on the first digit (list path)
  std::uint32_t* ILCOUNT = nullptr;  // [istored_rows], zero
  // MTP: input rows [T][2D], residual [T][D], the hidden state before the pass's first row and after its last
  // (draft) row, draft tokens; verify history of GDP state and conv inputs per GDP slot.
  bf16 *CAT = nullptr, *MS = nullptr, *HP = nullptr, *HM = nullptr;
  bf16* IMG = nullptr;  // image rows of the pass [T][D] and their positions
  std::int32_t* IMGPOS = nullptr;
  std::int32_t* TOKM = nullptr;
  float* PROBM = nullptr;  // draft probabilities [kMaxVerify]
  std::int32_t* TOKB = nullptr;  // DraftBatch tokens [kMaxVerify][kMaxBatchRows]
  float* PROBB = nullptr;        // DraftBatch probabilities [kMaxVerify][kMaxBatchRows]
  float* COARSE = nullptr;  // head screening: coarse scores [kMaxVerify][vocab], seeds [kMaxVerify][kHeadSeeds + 1]
  float* HPEAKS = nullptr;
  std::uint32_t* HKEPT = nullptr;  // [kMaxVerify]
  float* GHIST = nullptr;
  bf16* CHIST = nullptr;
  // Batched verify (allocated on first use): MTP input states per group [kMaxBatchRows][D], GDP state history
  // per GDP slot [kMaxBatchRows][H][V][K] (groups take consecutive rows), conv history per group.
  bf16* HPB = nullptr;
  float* GHISTB = nullptr;
  bf16* CHISTB = nullptr;
  int capacity = 0;
};

Scratch* GetScratch(const Config& c, int capacity) {
  static thread_local std::unique_ptr<Scratch> s;
  if (s && s->capacity >= capacity) return s.get();
  s = std::make_unique<Scratch>();
  s->capacity = capacity;
  const std::size_t T = PassTokens(), D = c.dim;
  auto b = [&](std::size_t n) { return static_cast<bf16*>(s->mem.Get(n * 2)); };
  auto f = [&](std::size_t n) { return static_cast<float*>(s->mem.Get(n * 4)); };
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  const std::size_t P = C + c.gdp_heads * c.gdp_v;
  const std::size_t slots = T * c.top_k;
  s->S = b(T * c.streams * D);
  s->A = b(T * D), s->R = b(T * D), s->F = b(T * D), s->M = b(T * D), s->U = b(T * D), s->RT = b(T * D);
  s->SO = b(T * D), s->HF = b(T * D);
  s->P = b(T * P), s->DB = b(T * 128), s->Y = b(T * C), s->O = b(T * c.gdp_heads * c.gdp_v);
  s->G = b(T * c.gdp_heads * c.gdp_v);
  s->H = b(T * c.hidden);
  s->QKV = b(T * (c.n_heads * c.head_dim + 2 * c.head_dim)), s->LNA = b(T * D);
  s->QI = b(T * c.idx_heads * c.idx_dim), s->KW = b(T * (c.idx_dim + c.idx_heads)), s->KI = b(T * c.idx_dim);
  s->AO = b(T * c.n_heads * c.head_dim);
  s->Z = b(T * c.latent), s->EH = b(slots * c.expert_hidden), s->EO = b(slots * c.latent), s->EY = b(T * c.latent);
  s->SH = b(T * c.expert_hidden);
  s->LG = f(T * c.n_experts), s->WTS = f(slots);
  s->Q8 = f(T * c.idx_heads * c.idx_dim), s->WEFF = f(T * c.idx_heads);
  s->SC = f(capacity);
  s->PART = f(gpu::AttentionScratchFloats(std::max(capacity, c.idx_topk), c.n_heads, c.head_dim));
  constexpr std::size_t kRows = std::max(Engine::kMaxVerify, Engine::kMaxBatchRows);
  s->LOGITS = f(kRows * c.vocab);
  s->COARSE = f(kRows * c.vocab);
  s->HPEAKS = f(kRows * (gpu::kHeadSeeds + 1));
  s->HKEPT = static_cast<std::uint32_t*>(s->mem.Get(kRows * 4));
  s->IDS = static_cast<std::int32_t*>(s->mem.Get(slots * 4));
  s->SEL = static_cast<std::int32_t*>(s->mem.Get(c.idx_topk * 4));
  s->TOK = static_cast<std::int32_t*>(s->mem.Get(T * 4));
  const std::size_t max_k = std::max<std::size_t>(
      {D, static_cast<std::size_t>(c.hidden), static_cast<std::size_t>(c.expert_hidden),
       static_cast<std::size_t>(c.n_heads) * c.head_dim, static_cast<std::size_t>(c.latent),
       static_cast<std::size_t>(c.gdp_heads) * c.gdp_v});
  s->XQ = b(T * max_k);
  s->ORDER = static_cast<std::int32_t*>(s->mem.Get(slots * 4));
  s->NWORK = static_cast<std::int32_t*>(s->mem.Get(4));
  s->WORK = static_cast<gpu::ExpertWork*>(
      s->mem.Get(sizeof(gpu::ExpertWork) * gpu::MaxExpertWork(static_cast<int>(slots), c.n_experts)));
  s->ARG = static_cast<std::int32_t*>(s->mem.Get(4));
  s->TKS = static_cast<std::uint32_t*>(s->mem.Get(4096));
  s->iwords = (capacity + 31) / 32;
  auto u = [&](std::size_t n) { return static_cast<std::uint32_t*>(s->mem.Get(n * 4)); };
  s->IHIST = u(T * 256), s->IPREFIX = u(T), s->INEED = u(T);
  s->IABOVE = u(T * s->iwords), s->ITIES = u(T * s->iwords);
  Check(hipMemset(s->IHIST, 0, T * 256 * 4), "scratch");  // kernels leave these zero
  Check(hipMemset(s->IABOVE, 0, T * s->iwords * 4), "scratch");
  Check(hipMemset(s->ITIES, 0, T * s->iwords * 4), "scratch");
  Check(hipDeviceSynchronize(), "scratch");
  s->ISEL = static_cast<std::int32_t*>(s->mem.Get(T * c.idx_topk * 4));
  s->Q16 = static_cast<std::uint16_t*>(s->mem.Get(T * c.idx_heads * c.idx_dim * 2));
  s->APART = f(T * c.n_heads * gpu::kMaxAttnChunks * (c.head_dim + 2));
  s->GPREP = s->mem.Get(T * c.gdp_heads * gpu::kGdpPrepBytes);
  {
    // Rows per stored-score block: about NEMOCHONK_IDX_STORED_MB (default 2048) of f32 scores, 64..4096 rows
    // (1M context: 512 rows). Selections do not depend on it.
    const char* mb = std::getenv("NEMOCHONK_IDX_STORED_MB");
    const double budget = (mb ? std::atof(mb) : 2048.0) * 1048576.0;
    // Scores and the tie list: 8 bytes per row and key.
    const int rows = static_cast<int>(budget / (8.0 * capacity)) / 64 * 64;
    s->istored_rows = std::clamp(rows, gpu::kIdxStoredRows, 4096);
  }
  s->ISCORES = f(static_cast<std::size_t>(s->istored_rows) * capacity);
  s->ILIST = u(static_cast<std::size_t>(s->istored_rows) * capacity);
  s->ILCOUNT = u(2 * static_cast<std::size_t>(s->istored_rows));  // list counts, then pair counts
  Check(hipMemset(s->ILCOUNT, 0, 2 * static_cast<std::size_t>(s->istored_rows) * 4), "scratch");
  s->CAT = b(T * 2 * D), s->MS = b(T * D), s->HP = b(D), s->HM = b(Engine::kMaxBatchRows * D);
  s->IMG = b(T * D);
  s->IMGPOS = static_cast<std::int32_t*>(s->mem.Get(T * 4));
  s->TOKM = static_cast<std::int32_t*>(s->mem.Get(64));
  s->PROBM = static_cast<float*>(s->mem.Get(64));
  s->TOKB = static_cast<std::int32_t*>(s->mem.Get(4 * Engine::kMaxVerify * Engine::kMaxBatchRows));
  s->PROBB = static_cast<float*>(s->mem.Get(4 * Engine::kMaxVerify * Engine::kMaxBatchRows));
  const std::size_t hvk = static_cast<std::size_t>(c.gdp_heads) * c.gdp_v * c.gdp_k;
  s->GHIST = f(static_cast<std::size_t>(c.n_gdp) * (Engine::kMaxVerify - 1) * hvk);
  s->CHIST = b(static_cast<std::size_t>(c.n_gdp) * (3 + Engine::kMaxVerify) * C);
  return s.get();
}

void EnsureBatchScratch(const Config& c, Scratch* x) {
  if (x->GHISTB) return;
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  const std::size_t hvk = static_cast<std::size_t>(c.gdp_heads) * c.gdp_v * c.gdp_k;
  const std::size_t gh = static_cast<std::size_t>(c.n_gdp) * Engine::kMaxBatchRows * hvk * 4;
  const std::size_t ch = static_cast<std::size_t>(Engine::kMaxBatchRows) * c.n_gdp * (3 + Engine::kMaxVerify) * C * 2;
  x->HPB = static_cast<bf16*>(x->mem.Get(static_cast<std::size_t>(Engine::kMaxBatchRows) * c.dim * 2));
  x->GHISTB = static_cast<float*>(x->mem.Get(gh));
  x->CHISTB = static_cast<bf16*>(x->mem.Get(ch));
  std::fprintf(stderr, "nemochonk: batched verify scratch %.0f MB\n", (gh + ch) / 1048576.0);
}

int MaxCapacity(std::span<const RowGroup> groups) {
  int cap = 0;
  for (const auto& g : groups) cap = std::max(cap, g.s->capacity);
  return cap;
}
}  // namespace

void Engine::Forward(Session& s, const std::vector<std::int32_t>& tokens, std::vector<float>* logits,
                     const std::function<void(const BlockDump&)>& dump) {
  if (logits) logits->resize(cfg_.vocab);
  Forward(s, std::span<const std::int32_t>(tokens), logits ? logits->data() : nullptr, dump);
}

void Engine::Forward(Session& s, std::span<const std::int32_t> tokens, float* logits,
                     const std::function<void(const BlockDump&)>& dump, bool prompt,
                     std::span<const ImageRun> images) {
  images_ = images;
  struct ClearImages {
    std::span<const ImageRun>& v;
    ~ClearImages() { v = {}; }
  } clear_images{images_};
  if (!s.coherent) throw std::logic_error("nemochonk: session is restoring or failed");
  if (tokens.empty()) throw std::invalid_argument("nemochonk: empty forward");
  if (s.pos + tokens.size() > static_cast<std::size_t>(s.capacity))
    throw std::runtime_error("nemochonk: session capacity exceeded");
  for (const auto t : tokens)
    if (t < 0 || t >= cfg_.vocab) throw std::invalid_argument("nemochonk: token id out of range");
  if (s.hooks) s.hooks->BeforeWrite(s.pos, s.pos + static_cast<std::uint32_t>(tokens.size()));
  // A failure part way leaves state that matches no position.
  s.coherent = false;
  if (mtp_) MtpFrontierHidden(s);
  const std::size_t pass = PassTokens();
  for (std::size_t i = 0; i < tokens.size(); i += pass) {
    const int T = static_cast<int>(std::min<std::size_t>(pass, tokens.size() - i));
    const bool last = i + T == tokens.size();
    const RowGroup g{&s, 0, T, s.pos, GetScratch(cfg_, s.capacity)->HP};
    Chunk({&g, 1}, tokens.data() + i, last && logits ? 1 : 0, false, prompt, dump);
    if (last) {
      Scratch* x = GetScratch(cfg_, s.capacity);
      const std::size_t row = static_cast<std::size_t>(cfg_.streams) * cfg_.dim;
      Check(hipMemcpyAsync(s.frontier, x->S + static_cast<std::size_t>(T - 1) * row, row * 2,
                           hipMemcpyDeviceToDevice, stream_),
            "frontier");
    }
  }
  if (logits) {
    Scratch* x = GetScratch(cfg_, s.capacity);
    Check(hipMemcpyAsync(logits, x->LOGITS, cfg_.vocab * 4, hipMemcpyDeviceToHost, stream_), "logits");
  }
  // The cache copies session state on its own streams.
  Check(hipStreamSynchronize(stream_), "sync");
  s.coherent = true;
}

// HP = the trunk's hidden state at the frontier (pos - 1): the MTP input of the next row. Zero at pos 0.
void Engine::MtpFrontierHidden(Session& s) {
  Scratch* x = GetScratch(cfg_, s.capacity);
  gpu::WideRead(s.frontier, 1, cfg_.streams, cfg_.dim, m_->ro_rf, m_->final_norm, cfg_.norm_eps, x->HP, stream_);
}

void Engine::Draft(Session& s, std::int32_t t0, int n, std::int32_t* drafts,
                   const std::function<std::int32_t(const float*, int)>& pick, float* probs, float stop_below) {
  if (!mtp_) throw std::logic_error("nemochonk: no MTP head");
  if (!s.coherent) throw std::logic_error("nemochonk: session is restoring or failed");
  if (n < 1 || n >= kMaxVerify || s.pos + n > s.capacity) throw std::invalid_argument("nemochonk: draft count");
  if (t0 < 0 || t0 >= cfg_.vocab) throw std::invalid_argument("nemochonk: token id out of range");
  const Config& c = cfg_;
  const int Dm = c.dim;
  Scratch* x = GetScratch(c, s.capacity);
  hipStream_t st = stream_;
  if (s.hooks) s.hooks->BeforeWrite(s.pos, s.pos + static_cast<std::uint32_t>(n));
  MtpFrontierHidden(s);
  Check(hipMemcpyAsync(x->TOKM, &t0, 4, hipMemcpyHostToDevice, st), "draft");
  std::vector<float> host;
  if (pick) host.resize(c.vocab);
  const bool stop = stop_below > 0.0f && !pick;
  float cum = 1.0f;
  int made = n;
  for (int k = 0; k < n; ++k) {
    if (stop && k) {  // the previous draft's probability decides whether this one is worth making
      float p = 0.0f;
      Check(hipMemcpyAsync(&p, x->PROBM + k - 1, 4, hipMemcpyDeviceToHost, st), "draft");
      Check(hipStreamSynchronize(st), "draft");
      if ((cum *= p) < stop_below) {
        made = k;
        break;
      }
    }
    const MtpW& t = m_->mtp;
    gpu::RmsNormRows(m_->emb, Dm, x->TOKM + k, 1, Dm, t.norm_e, c.norm_eps, x->CAT, 2 * Dm, st);
    gpu::RmsNormRows(k ? x->HM : x->HP, Dm, nullptr, 1, Dm, t.norm_h, c.norm_eps, x->CAT + Dm, 2 * Dm, st);
    const RowGroup g{&s, 0, 1, s.pos + k, x->HP};
    MtpPass({&g, 1}, 1, true, false);
    const int dn = t.head_n + static_cast<int>(s.draft_extra_ids.size());
    if (t.head_n && pick) gpu::ExpandLogits(x->LOGITS + c.vocab, dn, s.draft_map, x->LOGITS, c.vocab, st);
    if (pick) {
      Check(hipMemcpyAsync(host.data(), x->LOGITS, c.vocab * 4, hipMemcpyDeviceToHost, st), "draft");
      Check(hipStreamSynchronize(st), "draft");
      const std::int32_t d = pick(host.data(), k);
      if (d < 0 || d >= c.vocab) throw std::invalid_argument("nemochonk: draft token out of range");
      Check(hipMemcpyAsync(x->TOKM + k + 1, &d, 4, hipMemcpyHostToDevice, st), "draft");
    } else if (t.head_n) {
      gpu::Argmax(x->LOGITS + c.vocab, dn, x->TOKM + k + 1, st, s.draft_map, x->PROBM + k);
    } else {
      gpu::Argmax(x->LOGITS, c.vocab, x->TOKM + k + 1, st, nullptr, x->PROBM + k);
    }
  }
  Check(hipMemcpyAsync(drafts, x->TOKM + 1, 4 * made, hipMemcpyDeviceToHost, st), "draft");
  if (probs && !pick) Check(hipMemcpyAsync(probs, x->PROBM, 4 * made, hipMemcpyDeviceToHost, st), "draft");
  Check(hipStreamSynchronize(st), "draft");
  for (int k = made; k < n; ++k) {
    drafts[k] = 0;
    if (probs) probs[k] = 0.0f;
  }
}

void Engine::DraftBatch(std::span<const DraftItem> items, float stop_below, int budget) {
  if (!mtp_) throw std::logic_error("nemochonk: no MTP head");
  const int G = static_cast<int>(items.size());
  if (G < 1 || G > kMaxBatchRows) throw std::invalid_argument("nemochonk: draft batch size");
  int cap = 0;
  for (int i = 0; i < G; ++i) {
    const DraftItem& it = items[i];
    Session& s = *it.s;
    if (!s.coherent) throw std::logic_error("nemochonk: session is restoring or failed");
    if (it.n < 1 || it.n >= kMaxVerify || s.pos + it.n > s.capacity)
      throw std::invalid_argument("nemochonk: draft count");
    if (it.t0 < 0 || it.t0 >= cfg_.vocab) throw std::invalid_argument("nemochonk: token id out of range");
    for (int j = 0; j < i; ++j)
      if (items[j].s == it.s) throw std::invalid_argument("nemochonk: session twice in a draft batch");
    cap = std::max(cap, s.capacity);
  }
  const Config& c = cfg_;
  const int Dm = c.dim;
  const MtpW& t = m_->mtp;
  Scratch* x = GetScratch(c, cap);
  EnsureBatchScratch(c, x);
  hipStream_t st = stream_;
  // Rows by draft count, longest first (a session's rank r: its frontier at HPB row r, its first token at TOKB row r).
  std::vector<int> order(G);
  for (int i = 0; i < G; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return items[a].n > items[b].n; });
  constexpr int L = kMaxBatchRows;
  std::array<std::int32_t, L> t0{};
  for (int r = 0; r < G; ++r) {
    const DraftItem& it = items[order[r]];
    Session& s = *it.s;
    if (s.hooks) s.hooks->BeforeWrite(s.pos, s.pos + static_cast<std::uint32_t>(it.n));
    gpu::WideRead(s.frontier, 1, c.streams, Dm, m_->ro_rf, m_->final_norm, c.norm_eps,
                  x->HPB + static_cast<std::size_t>(r) * Dm, st);
    t0[r] = it.t0;
  }
  Check(hipMemcpyAsync(x->TOKB, t0.data(), 4 * G, hipMemcpyHostToDevice, st), "draft");
  const std::size_t ld = t.head_n ? static_cast<std::size_t>(t.head_n) + kMaxDraftExtra : c.vocab;
  const int steps = items[order[0]].n;
  const bool adaptive = stop_below > 0.0f || budget > 0;
  // act: the ranks drafting at this step, in row order; row[r]: rank r's row at the previous step.
  std::vector<int> act;
  std::array<int, L> row{};
  for (int r = 0; r < G; ++r) act.push_back(r), row[r] = r;
  std::array<float, L> cum;
  cum.fill(1.0f);
  int made_total = 0;
  std::array<std::int32_t, kMaxVerify * L> tok{};  // [k][rank]
  std::array<float, kMaxVerify * L> prob{};
  std::array<std::int32_t, L> tk{};
  std::array<float, L> pk{};
  std::vector<RowGroup> groups;
  for (int k = 0; k < steps && !act.empty(); ++k) {
    const int A = static_cast<int>(act.size());
    for (int j = 0; j < A; ++j) {  // compact: rows only move down, in order, so no source is overwritten first
      const int src = row[act[j]];
      if (src != j) {
        if (k)
          Check(hipMemcpyAsync(x->HM + static_cast<std::size_t>(j) * Dm, x->HM + static_cast<std::size_t>(src) * Dm,
                               2 * static_cast<std::size_t>(Dm), hipMemcpyDeviceToDevice, st), "draft");
        Check(hipMemcpyAsync(x->TOKB + k * L + j, x->TOKB + k * L + src, 4, hipMemcpyDeviceToDevice, st), "draft");
      }
      row[act[j]] = j;
    }
    gpu::RmsNormRows(m_->emb, Dm, x->TOKB + k * L, A, Dm, t.norm_e, c.norm_eps, x->CAT, 2 * Dm, st);
    gpu::RmsNormRows(k ? x->HM : x->HPB, Dm, nullptr, A, Dm, t.norm_h, c.norm_eps, x->CAT + Dm, 2 * Dm, st);
    groups.clear();
    for (int j = 0; j < A; ++j) {
      Session& s = *items[order[act[j]]].s;
      groups.push_back({&s, j, 1, s.pos + k, x->HPB + static_cast<std::size_t>(act[j]) * Dm});
    }
    MtpPass(groups, A, true, false, x->LOGITS, ld);
    for (int j = 0; j < A; ++j) {
      Session& s = *groups[j].s;
      float* lrow = x->LOGITS + j * ld;
      std::int32_t* out = x->TOKB + (k + 1) * L + j;
      if (t.head_n)
        gpu::Argmax(lrow, t.head_n + static_cast<int>(s.draft_extra_ids.size()), out, st, s.draft_map,
                    x->PROBB + k * L + j);
      else
        gpu::Argmax(lrow, c.vocab, out, st, nullptr, x->PROBB + k * L + j);
    }
    if (!adaptive) {  // rows stay a prefix (ranks by draft count): results are read once at the end
      std::vector<int> next;
      for (const int r : act)
        if (items[order[r]].n > k + 1) next.push_back(r);
      act = std::move(next);
      continue;
    }
    Check(hipMemcpyAsync(tk.data(), x->TOKB + (k + 1) * L, 4 * A, hipMemcpyDeviceToHost, st), "draft");
    Check(hipMemcpyAsync(pk.data(), x->PROBB + k * L, 4 * A, hipMemcpyDeviceToHost, st), "draft");
    Check(hipStreamSynchronize(st), "draft");
    std::vector<int> next;
    for (int j = 0; j < A; ++j) {
      const int r = act[j];
      tok[k * L + r] = tk[j];
      prob[k * L + r] = pk[j];
      cum[r] *= pk[j];
      ++made_total;
      if (items[order[r]].n > k + 1 && !(cum[r] < stop_below)) next.push_back(r);
    }
    if (budget > 0 && made_total + static_cast<int>(next.size()) > budget) {
      const int keep = std::max(0, budget - made_total);
      std::stable_sort(next.begin(), next.end(), [&](int a, int b) { return cum[a] > cum[b]; });
      next.resize(keep);
      std::sort(next.begin(), next.end(), [&](int a, int b) { return row[a] < row[b]; });
    }
    act = std::move(next);
  }
  if (!adaptive) {
    std::array<std::int32_t, (kMaxVerify + 1) * L> tb{};
    Check(hipMemcpyAsync(tb.data(), x->TOKB, 4 * (steps + 1) * L, hipMemcpyDeviceToHost, st), "draft");
    Check(hipMemcpyAsync(prob.data(), x->PROBB, 4 * steps * L, hipMemcpyDeviceToHost, st), "draft");
    Check(hipStreamSynchronize(st), "draft");
    std::copy(tb.begin() + L, tb.begin() + (steps + 1) * L, tok.begin());
  }
  for (int r = 0; r < G; ++r) {
    const DraftItem& it = items[order[r]];
    for (int k = 0; k < it.n; ++k) {
      it.drafts[k] = tok[k * L + r];
      if (it.probs) it.probs[k] = prob[k * L + r];
    }
  }
}

bool Engine::CanScreenHead() const { return m_->head_radius != nullptr; }

std::uint32_t Engine::LastScreenKept() const {
  Scratch* x = GetScratch(cfg_, 1);
  std::uint32_t k[kMaxBatchRows] = {};
  Check(hipMemcpy(k, x->HKEPT, sizeof(k), hipMemcpyDeviceToHost), "kept");
  std::uint32_t sum = 0;
  for (const auto v : k) sum += v;
  return sum;
}

void Engine::Verify(Session& s, std::span<const std::int32_t> tokens, float* logits, double head_margin) {
  const VerifyItem item{&s, tokens, logits};
  VerifyBatch({&item, 1}, head_margin);
}

void Engine::VerifyBatch(std::span<const VerifyItem> items, double head_margin) {
  if (!mtp_) throw std::logic_error("nemochonk: no MTP head");
  const int G = static_cast<int>(items.size());
  if (G < 1) throw std::invalid_argument("nemochonk: empty verify batch");
  int R = 0, cap = 0;
  for (int i = 0; i < G; ++i) {
    const VerifyItem& it = items[i];
    Session& s = *it.s;
    if (!s.coherent) throw std::logic_error("nemochonk: session is restoring or failed");
    const int T = static_cast<int>(it.tokens.size());
    if (T < 1 || T > kMaxVerify || s.pos + T > s.capacity) throw std::invalid_argument("nemochonk: verify rows");
    for (const auto t : it.tokens)
      if (t < 0 || t >= cfg_.vocab) throw std::invalid_argument("nemochonk: token id out of range");
    for (int j = 0; j < i; ++j)
      if (items[j].s == it.s) throw std::invalid_argument("nemochonk: session twice in a verify batch");
    R += T;
    cap = std::max(cap, s.capacity);
  }
  if (G > 1 && R > kMaxBatchRows) throw std::invalid_argument("nemochonk: verify batch rows");
  const Config& c = cfg_;
  Scratch* x = GetScratch(c, cap);
  if (G > 1) EnsureBatchScratch(c, x);
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  const std::size_t hvk = static_cast<std::size_t>(c.gdp_heads) * c.gdp_v * c.gdp_k;
  pending_.clear();
  std::vector<std::int32_t> tokens;
  tokens.reserve(R);
  int r0 = 0, h0 = 0;
  for (int i = 0; i < G; ++i) {
    const VerifyItem& it = items[i];
    Session& s = *it.s;
    const int T = static_cast<int>(it.tokens.size());
    if (s.hooks) s.hooks->BeforeWrite(s.pos, s.pos + static_cast<std::uint32_t>(T));
    s.coherent = false;
    RowGroup g{&s, r0, T, s.pos};
    if (G == 1) {
      g.hp = x->HP, g.ghist = x->GHIST, g.ghist_ld = kMaxVerify - 1, g.chist = x->CHIST;
    } else {
      g.hp = x->HPB + static_cast<std::size_t>(i) * c.dim;
      g.ghist = x->GHISTB + static_cast<std::size_t>(h0) * hvk;
      g.ghist_ld = kMaxBatchRows;
      g.chist = x->CHISTB + static_cast<std::size_t>(i) * c.n_gdp * (3 + kMaxVerify) * C;
    }
    gpu::WideRead(s.frontier, 1, c.streams, c.dim, m_->ro_rf, m_->final_norm, c.norm_eps, g.hp, stream_);
    pending_.push_back(g);
    tokens.insert(tokens.end(), it.tokens.begin(), it.tokens.end());
    r0 += T;
    h0 += T - 1;
  }
  head_margin_ = m_->head_radius ? head_margin : std::numeric_limits<double>::quiet_NaN();
  Chunk(pending_, tokens.data(), R, true, false, {});
  head_margin_ = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < G; ++i) {
    const RowGroup& g = pending_[i];
    g.s->pos = g.pos0;
    Check(hipMemcpyAsync(items[i].logits, x->LOGITS + static_cast<std::size_t>(g.r0) * c.vocab,
                         static_cast<std::size_t>(g.T) * c.vocab * 4, hipMemcpyDeviceToHost, stream_),
          "logits");
  }
  Check(hipStreamSynchronize(stream_), "sync");
}

void Engine::Commit(Session& s, int accepted) {
  auto it = std::find_if(pending_.begin(), pending_.end(), [&](const RowGroup& g) { return g.s == &s; });
  if (it == pending_.end() || it->pos0 != s.pos || accepted < 1 || accepted > it->T)
    throw std::logic_error("nemochonk: commit without a matching verify");
  const RowGroup g = *it;
  pending_.erase(it);
  const Config& c = cfg_;
  Scratch* x = GetScratch(c, s.capacity);
  hipStream_t st = stream_;
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  const std::size_t hvk = static_cast<std::size_t>(c.gdp_heads) * c.gdp_v * c.gdp_k;
  if (accepted < g.T) {
    for (int i = 0; i < c.n_gdp; ++i) {
      const float* hs = g.ghist + (static_cast<std::size_t>(i) * g.ghist_ld + (accepted - 1)) * hvk;
      Check(hipMemcpyAsync(s.ssm[i], hs, hvk * 4, hipMemcpyDeviceToDevice, st), "commit");
      const bf16* cs = g.chist + (static_cast<std::size_t>(i) * (3 + kMaxVerify) + accepted) * C;
      Check(hipMemcpyAsync(s.conv[i], cs, static_cast<std::size_t>(3) * C * 2, hipMemcpyDeviceToDevice, st),
            "commit");
    }
  }
  const std::size_t row = static_cast<std::size_t>(c.streams) * c.dim;
  Check(hipMemcpyAsync(s.frontier, x->S + static_cast<std::size_t>(g.r0 + accepted - 1) * row, row * 2,
                       hipMemcpyDeviceToDevice, st),
        "frontier");
  Check(hipStreamSynchronize(st), "sync");
  s.pos += accepted;
  s.coherent = true;
}

void Engine::ReadLogits(Session& s, float* logits) {
  if (!s.coherent || s.pos == 0) throw std::logic_error("nemochonk: no frontier to read logits from");
  const Config& c = cfg_;
  Scratch* x = GetScratch(c, s.capacity);
  gpu::WideRead(s.frontier, 1, c.streams, c.dim, m_->ro_rf, m_->final_norm, c.norm_eps, x->HF, stream_);
  gpu::GemvArgs g;
  g.m = m_->head;
  g.x = x->HF;
  g.ldx = c.dim;
  g.out = x->LOGITS;
  g.ldo = c.vocab;
  g.tokens = 1;
  g.epi = gpu::Epi::kF32;
  gpu::Gemv(g, stream_);
  Check(hipMemcpyAsync(logits, x->LOGITS, c.vocab * 4, hipMemcpyDeviceToHost, stream_), "logits");
  Check(hipStreamSynchronize(stream_), "sync");
}

void Engine::Reset(Session& s) {
  if (s.hooks) s.hooks->BeforeReset();
  const Config& c = cfg_;
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  for (int i = 0; i < c.n_gdp; ++i) {
    Check(hipMemsetAsync(s.ssm[i], 0, sizeof(float) * c.gdp_heads * c.gdp_v * c.gdp_k, stream_), "reset");
    Check(hipMemsetAsync(s.conv[i], 0, 2 * static_cast<std::size_t>(c.gdp_conv - 1) * C, stream_), "reset");
  }
  Check(hipMemsetAsync(s.frontier, 0, 2 * static_cast<std::size_t>(c.streams) * c.dim, stream_), "reset");
  Check(hipStreamSynchronize(stream_), "sync");
  s.pos = 0;
  s.coherent = true;
}

void Engine::BeginRestore(Session& s) {
  // Device work on this session has finished: every Forward synchronises.
  s.coherent = false;
}

void Engine::FinishRestore(Session& s, std::uint32_t pos) {
  if (pos > static_cast<std::uint32_t>(s.capacity)) throw std::invalid_argument("nemochonk: restore past capacity");
  s.pos = static_cast<int>(pos);
  s.coherent = true;
}

std::int32_t Engine::Greedy(const std::vector<float>& logits) const {
  return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

namespace {
// One pass's kernels over T rows: projections and the DSA and MoE sublayers shared by the trunk and the MTP head.
struct PassOps {
  const Config& c;
  Scratch* x;
  hipStream_t st;
  int T;
  bool prompt;  // prefill kernels at any T (see Engine::Forward)
  std::span<const RowGroup> groups;  // the sessions' rows (attention, keys)
  int gemv_max = kGemvTokens;        // rows on the GEMV kernels (verify: gpu::kGemvMaxTokens)

  // rows: a row count other than T, always on the decode kernels (the head's logit rows).
  void gemv(const Mat& m, const bf16* in, int ldx, void* out, int ldo, gpu::Epi epi, bool aq, int rows = 0) const {
    const int n = rows ? rows : T;
    gpu::GemvArgs g;
    g.m = m;
    g.x = in;
    g.ldx = ldx;
    g.out = out;
    g.ldo = ldo;
    g.tokens = n;
    g.epi = epi;
    g.act_quant = aq;
    g.xq = x->XQ;
    if (n <= gemv_max && (rows || !prompt)) {
      gpu::Gemv(g, st);
      return;
    }
    gpu::GemmArgs q;
    q.m = m;
    q.x = in;
    q.ldx = ldx;
    if (aq) {
      gpu::ActQuant(in, ldx, n, m.k, x->XQ, m.k, st);
      q.x = x->XQ;
      q.ldx = m.k;
    }
    q.out = out;
    q.ldo = ldo;
    q.tokens = n;
    q.epi = epi;
    gpu::Gemm(q, st);
  }
  void gemv_pair(const Mat& m1, void* out1, int ldo1, gpu::Epi e1, const Mat& m2, void* out2, int ldo2, gpu::Epi e2,
                 const bf16* in, int ldx) const {
    if (T != 1 || prompt) {
      gemv(m1, in, ldx, out1, ldo1, e1, false);
      gemv(m2, in, ldx, out2, ldo2, e2, false);
      return;
    }
    gpu::GemvArgs g1, g2;
    g1.m = m1;
    g1.x = in;
    g1.ldx = ldx;
    g1.out = out1;
    g1.ldo = ldo1;
    g1.epi = e1;
    g2 = g1;
    g2.m = m2;
    g2.out = out2;
    g2.ldo = ldo2;
    g2.epi = e2;
    gpu::GemvPair(g1, g2, st);
  }

  // DSA on x->A (normed input) for each group's rows at its positions, DSA slot `slot`: stores the rows' keys and,
  // unless keys_only, attends and writes x->M.
  void Dsa(const DsaW& w, int slot, bool keys_only) const {
    const int Dm = c.dim, qd = c.n_heads * c.head_dim, QKVW = qd + 2 * c.head_dim;
    gemv(w.qkv, x->A, Dm, x->QKV, QKVW, gpu::Epi::kBf16, true);
    for (const RowGroup& g : groups) {
      Session& s = *g.s;
      const bf16* q = x->QKV + static_cast<std::size_t>(g.r0) * QKVW;
      gpu::KvStore(q + qd, QKVW, g.T, c.head_dim, s.kc[slot], s.ks[slot], g.pos0, st);
      gpu::KvStore(q + qd + c.head_dim, QKVW, g.T, c.head_dim, s.vc[slot], s.vs[slot], g.pos0, st);
    }
    const int kw = c.idx_dim + c.idx_heads;
    if (!keys_only) {
      gpu::LayerNorm(x->A, Dm, T, Dm, w.qn_w, w.qn_b, c.idx_eps, x->LNA, Dm, st);
      gemv(w.wqb, x->LNA, Dm, x->QI, c.idx_heads * c.idx_dim, gpu::Epi::kBf16, true);
    }
    gemv(w.kwp, x->A, Dm, x->KW, kw, gpu::Epi::kBf16, false);
    gpu::LayerNorm(x->KW, kw, T, c.idx_dim, w.kn_w, w.kn_b, c.idx_eps, x->KI, c.idx_dim, st);
    for (const RowGroup& g : groups)
      gpu::IndexerKeyStore(x->KI + static_cast<std::size_t>(g.r0) * c.idx_dim, c.idx_dim, g.T, c.idx_dim,
                           g.s->ic[slot], g.s->is[slot], g.pos0, st);
    if (keys_only) return;
    const float wscale = 1.0f / std::sqrt(static_cast<float>(c.idx_dim)) / std::sqrt(static_cast<float>(c.idx_heads));
    gpu::IndexerQuery(x->QI, c.idx_heads * c.idx_dim, x->KW + c.idx_dim, kw, T, c.idx_heads, c.idx_dim, wscale, x->Q8,
                      x->WEFF, x->Q16, st);
    static const bool pairs = [] {  // NEMOCHONK_IDX_PAIRS=0: digits 3 and the emit read the whole list
      const char* e = std::getenv("NEMOCHONK_IDX_PAIRS");
      return !(e && *e == '0');
    }();
    const std::size_t qrow = static_cast<std::size_t>(c.idx_heads) * c.idx_dim;
    // Top-k per session (scratch reused in stream order; selections at the rows' offsets), then one attention
    // launch over every session's rows (each row's result as from a launch for its session alone).
    const bool one_attn = groups.size() > 1 && !prompt && groups.size() <= gpu::kMaxAttnGroups;
    gpu::AttnRowsArgs all{};
    for (const RowGroup& g : groups) {
      Session& s = *g.s;
      gpu::IdxArgs ia{};
      ia.q8 = x->Q8 + g.r0 * qrow;
      ia.q16 = x->Q16 + g.r0 * qrow;
      ia.w_eff = x->WEFF + static_cast<std::size_t>(g.r0) * c.idx_heads;
      ia.codes = s.ic[slot];
      ia.scales = s.is[slot];
      ia.T = g.T;
      ia.pos0 = g.pos0;
      ia.topk = c.idx_topk;
      ia.hist = x->IHIST;
      ia.prefix = x->IPREFIX;
      ia.need = x->INEED;
      ia.above = x->IABOVE;
      ia.ties = x->ITIES;
      ia.words = x->iwords;
      ia.sel = x->ISEL;
      ia.stored = x->ISCORES;
      ia.stored_ld = static_cast<std::size_t>(s.capacity);
      ia.stored_rows = x->istored_rows;
      ia.list = x->ILIST;
      ia.list_count = x->ILCOUNT;
      if (pairs) ia.list2_count = x->ILCOUNT + x->istored_rows;
      if (one_attn) ia.sel = x->ISEL + static_cast<std::size_t>(g.r0) * c.idx_topk;
      gpu::IndexerTopK(ia, st);
      if (one_attn) {
        const int i = all.groups++;
        all.g_r0[i] = g.r0;
        all.g_r0[i + 1] = g.r0 + g.T;
        all.g_pos0[i] = g.pos0;
        all.g_kc[i] = s.kc[slot];
        all.g_ks[i] = s.ks[slot];
        all.g_vc[i] = s.vc[slot];
        all.g_vs[i] = s.vs[slot];
        continue;
      }
      gpu::AttnRowsArgs ar{};
      ar.q = x->QKV + static_cast<std::size_t>(g.r0) * QKVW;
      ar.ldq = QKVW;
      ar.H = c.n_heads;
      ar.D = c.head_dim;
      ar.T = g.T;
      ar.pos0 = g.pos0;
      ar.topk = c.idx_topk;
      ar.kc = s.kc[slot];
      ar.ks = s.ks[slot];
      ar.vc = s.vc[slot];
      ar.vs = s.vs[slot];
      ar.sel = x->ISEL;
      ar.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
      ar.partial = x->APART;
      ar.out = x->AO + static_cast<std::size_t>(g.r0) * qd;
      ar.ldo = qd;
      if (prompt) ar.path = 2;
      gpu::AttentionRows(ar, st);
    }
    if (one_attn) {
      all.q = x->QKV;
      all.ldq = QKVW;
      all.H = c.n_heads;
      all.D = c.head_dim;
      all.T = T;
      all.topk = c.idx_topk;
      all.sel = x->ISEL;
      all.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
      all.partial = x->APART;
      all.out = x->AO;
      all.ldo = qd;
      all.path = 1;
      gpu::AttentionRows(all, st);
    }
    gemv(w.wo, x->AO, qd, x->M, Dm, gpu::Epi::kBf16, true);
  }

  // Shortcut MoE: routed experts on x->R into x->RT, the shared expert on x->F (already quantised) into x->SO.
  void Moe(const MoeW& w) const {
    const int Dm = c.dim;
    gemv_pair(w.gate, x->LG, c.n_experts, gpu::Epi::kF32, w.down, x->Z, c.latent, gpu::Epi::kBf16, x->R, Dm);
    gpu::Router(x->LG, T, c.n_experts, w.bias, c.top_k, c.routed_scale, x->IDS, x->WTS, st);
    if (T <= gemv_max && !prompt) {
      gpu::GemvArgs g;
      g.m = w.e1;
      g.x = x->Z;
      g.ldx = c.latent;
      g.out = x->EH;
      g.ldo = c.expert_hidden;
      g.ids = x->IDS;
      g.slots = T * c.top_k;
      g.x_div = c.top_k;
      g.act_quant = true;
      g.xq = x->XQ;
      g.epi = gpu::Epi::kRelu2Expert;
      if (groups.size() > 1 && w.e1.tile && w.e2.tile) {  // several sessions: each expert read once for its slots
        gpu::ExpertPlan(x->IDS, g.slots, c.n_experts, x->ORDER, x->WORK, x->NWORK, st, gpu::kGemvExpertTile);
        g.order = x->ORDER;
        g.work = x->WORK;
        g.work_count = x->NWORK;
        g.max_work = gpu::MaxExpertWork(g.slots, c.n_experts, gpu::kGemvExpertTile);
      }
      gpu::Gemv(g, st);
      g.m = w.e2;
      g.x = x->EH;
      g.ldx = c.expert_hidden;
      g.out = x->EO;
      g.ldo = c.latent;
      g.x_div = 1;
      g.epi = gpu::Epi::kBf16;
      gpu::Gemv(g, st);
    } else {
      const int slots = T * c.top_k;
      gpu::ExpertPlan(x->IDS, slots, c.n_experts, x->ORDER, x->WORK, x->NWORK, st);
      gpu::ActQuant(x->Z, c.latent, T, c.latent, x->XQ, c.latent, st);
      gpu::GemmArgs q;
      q.m = w.e1;
      q.x = x->XQ;
      q.ldx = c.latent;
      q.out = x->EH;
      q.ldo = c.expert_hidden;
      q.order = x->ORDER;
      q.work = x->WORK;
      q.work_count = x->NWORK;
      q.max_work = gpu::MaxExpertWork(slots, c.n_experts);
      q.x_div = c.top_k;
      // NEMOCHONK_FUSE_AQ=0: the e2 input's activation quant as a separate pass (A/B; same values).
      static const bool fuse_aq = [] {
        const char* e = std::getenv("NEMOCHONK_FUSE_AQ");
        return !e || std::atoi(e) != 0;
      }();
      const bool fused = fuse_aq && c.expert_hidden % 32 == 0 && c.latent % 64 == 0;
      q.epi = fused ? gpu::Epi::kRelu2ExpertQ : gpu::Epi::kRelu2Expert;
      gpu::Gemm(q, st);
      if (!fused) gpu::ActQuant(x->EH, c.expert_hidden, slots, c.expert_hidden, x->EH, c.expert_hidden, st);
      q.m = w.e2;
      q.x = x->EH;
      q.ldx = c.expert_hidden;
      q.out = x->EO;
      q.ldo = c.latent;
      q.x_div = 1;
      q.epi = gpu::Epi::kBf16;
      gpu::Gemm(q, st);
    }
    gpu::ExpertCombine(x->EO, x->IDS, x->WTS, T, c.top_k, c.latent, w.rnorm, c.norm_eps, x->EY, st);
    gemv(w.up, x->EY, c.latent, x->RT, Dm, gpu::Epi::kBf16, false);
    gemv(w.shared.w1, x->F, Dm, x->SH, c.expert_hidden, gpu::Epi::kRelu2Dense, false);
    gemv(w.shared.w2, x->SH, c.expert_hidden, x->SO, Dm, gpu::Epi::kBf16, true);
  }
};
}  // namespace

void Engine::MtpPass(std::span<const RowGroup> groups, int T, bool full, bool prompt, float* head_out,
                     std::size_t head_ld) {
  const Config& c = cfg_;
  Scratch* x = GetScratch(c, MaxCapacity(groups));
  const PassOps ops{c, x, stream_, T, prompt, groups, T <= gpu::kGemvMaxTokens && groups.size() > 1
                                                          ? gpu::kGemvMaxTokens : kGemvTokens};
  const MtpW& t = m_->mtp;
  const int Dm = c.dim;
  ops.gemv(t.linear, x->CAT, 2 * Dm, x->MS, Dm, gpu::Epi::kBf16, true);
  gpu::WideStepArgs a;
  a.S = x->MS;
  a.streams = 1;
  a.D = Dm;
  a.eps = c.norm_eps;
  a.reads = full ? 2 : 1;
  a.out[0] = {t.one, t.attn_norm, x->A, false};
  a.out[1] = {t.one, t.sc_norm, x->R, false};
  gpu::WideStep(a, T, stream_);
  ops.Dsa(t.dsa, c.n_dsa, !full);
  if (!full) return;
  if (static_cast<int>(groups.size()) != T) throw std::logic_error("MtpPass: full passes are one row per group");
  a.u = x->M;
  a.ret = a.wr = t.one;
  a.reads = 1;
  a.out[0] = {t.one, t.ffn_norm, x->F, true};
  gpu::WideStep(a, T, stream_);
  ops.Moe(t.moe);
  a.u = x->RT;
  a.u2 = x->SO;
  a.out[0] = {t.one, t.out_norm, x->HM, false};
  gpu::WideStep(a, T, stream_);
  if (t.head_n) {  // draft-vocabulary logits (single row: row 1 of LOGITS; row 0 gets the expanded vocabulary)
    float* out = head_out ? head_out : x->LOGITS + c.vocab;
    const int ldo = T == 1 ? t.head_n : static_cast<int>(head_ld);
    ops.gemv(t.head, x->HM, Dm, out, ldo, gpu::Epi::kF32, false, T);
    for (int r = 0; r < T; ++r) {
      const Session& s = *groups[r].s;
      if (const int extra = static_cast<int>(s.draft_extra_ids.size())) {
        gpu::GemvArgs g;
        g.m = t.head_full;
        g.m.n = extra;
        g.row_ids = s.draft_map + t.head_n;
        g.x = x->HM + static_cast<std::size_t>(r) * Dm;
        g.ldx = Dm;
        g.out = out + static_cast<std::size_t>(r) * ldo + t.head_n;
        g.ldo = 0;
        g.epi = gpu::Epi::kF32;
        gpu::Gemv(g, stream_);
      }
    }
  } else {
    ops.gemv(t.head.w ? t.head : m_->head, x->HM, Dm, head_out ? head_out : x->LOGITS,
             T == 1 ? c.vocab : static_cast<int>(head_ld), gpu::Epi::kF32, false, T);
  }
}

void Engine::NoteDraftTokens(Session& s, const std::int32_t* tokens, int T) {
  if (s.draft_seen.empty()) return;
  const std::size_t first = s.draft_extra_ids.size();
  for (int i = 0; i < T && s.draft_extra_ids.size() < kMaxDraftExtra; ++i) {
    const std::int32_t id = tokens[i];
    std::uint64_t& w = s.draft_seen[id >> 6];
    if (w >> (id & 63) & 1) continue;
    w |= 1ull << (id & 63);
    s.draft_extra_ids.push_back(id);  // reserved: the address is stable for the async copy below
  }
  const std::size_t n = s.draft_extra_ids.size() - first;
  if (n)
    Check(hipMemcpyAsync(s.draft_map + m_->mtp.head_n + first, s.draft_extra_ids.data() + first, 4 * n,
                         hipMemcpyHostToDevice, stream_),
          "draft map");
}

void Engine::Chunk(std::span<const RowGroup> groups, const std::int32_t* tokens, int logit_rows, bool verify,
                   bool prompt, const std::function<void(const BlockDump&)>& dump) {
  int T = 0;
  for (const RowGroup& g : groups) {
    if (g.r0 != T || g.T < 1) throw std::logic_error("Chunk: groups");
    NoteDraftTokens(*g.s, tokens + g.r0, g.T);
    T += g.T;
  }
  const bool batch = groups.size() > 1;
  if (batch && (!verify || !images_.empty() || dump)) throw std::logic_error("Chunk: batches are verify passes");
  const Config& c = cfg_;
  Scratch* x = GetScratch(c, MaxCapacity(groups));
  hipStream_t st = stream_;
  const PassOps ops{c, x, st, T, prompt, groups, batch ? gpu::kGemvMaxTokens : kGemvTokens};
  const int Dm = c.dim, NS = c.streams;
  const int C = c.gdp_heads * (c.gdp_k + c.gdp_updates * (c.gdp_k + c.gdp_v));
  const int P = C + c.gdp_heads * c.gdp_v;
  const int pos0 = groups[0].pos0;  // single group (images)
  if (verify && (batch ? T > std::min(kMaxBatchRows, gpu::kGemvMaxTokens) : T > std::min(kMaxVerify, kGemvTokens)))
    throw std::logic_error("Chunk: verify rows");
  Check(hipMemcpyAsync(x->TOK, tokens, T * 4, hipMemcpyHostToDevice, st), "tokens");
  gpu::Embed(m_->emb, x->TOK, T, NS, Dm, x->S, st);
  if (!images_.empty()) ApplyImages(*groups[0].s, pos0, T);
  const bool want_hidden = logit_rows > 0 || mtp_;

  // Residual-stream steps: each write is fused with the reads that follow it (WideStep).
  auto step = [&](const bf16* u, const bf16* u2, const float* ret, const float* wr, std::size_t next) {
    gpu::WideStepArgs a;
    a.S = x->S;
    a.streams = NS;
    a.D = Dm;
    a.eps = c.norm_eps;
    a.u = u;
    a.u2 = u2;
    a.ret = ret;
    a.wr = wr;
    if (next < c.blocks.size()) {
      const BlockW& nw = m_->blocks[next];
      a.out[a.reads++] = {nw.attn.rf, nw.attn.norm, x->A, false};
      if (c.blocks[next].ffn == Ffn::kMoe) a.out[a.reads++] = {nw.sc_rf, nw.sc_norm, x->R, false};
    } else if (want_hidden) {
      a.out[a.reads++] = {m_->ro_rf, m_->final_norm, x->HF, false};
    }
    gpu::WideStep(a, T, st);
  };

  // Decode rows of distinct sessions: GDP conv and recurrence in one launch each (bit-identical).
  static const bool gdp_group_env = [] {
    const char* e = std::getenv("NEMOCHONK_GDP_GROUPS");
    return !e || std::atoi(e) != 0;
  }();
  bool gdp_grouped = gdp_group_env && !prompt && groups.size() > 1 && groups.size() <= gpu::kMaxGdpGroups;
  for (std::size_t i = 0; gdp_grouped && i < groups.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (groups[i].s == groups[j].s) gdp_grouped = false;
  step(nullptr, nullptr, nullptr, nullptr, 0);
  for (std::size_t bi = 0; bi < c.blocks.size(); ++bi) {
    const Block& b = c.blocks[bi];
    const BlockW& w = m_->blocks[bi];
    if (b.mixer == Mixer::kGdp) {
      const int slot = b.gdp_slot;
      ops.gemv_pair(w.gdp.qkvz, x->P, P, gpu::Epi::kBf16, w.gdp.db, x->DB, w.gdp.db.n, gpu::Epi::kBf16, x->A, Dm);
      if (gdp_grouped) {  // one launch each for all sessions' rows
        gpu::GdpGroups gg;
        gg.n = static_cast<int>(groups.size());
        for (int i = 0; i < gg.n; ++i) {
          const RowGroup& g = groups[i];
          gg.r0[i] = g.r0;
          gg.T[i] = g.T;
          gg.state[i] = g.s->ssm[slot];
          gg.conv[i] = g.s->conv[slot];
          gg.hist[i] = verify ? g.ghist + static_cast<std::size_t>(slot) * g.ghist_ld * c.gdp_heads * c.gdp_v * c.gdp_k
                              : nullptr;
          gg.chist[i] = verify ? g.chist + static_cast<std::size_t>(slot) * (3 + kMaxVerify) * C : nullptr;
        }
        gpu::GdpConvGroups(x->P, P, C, w.gdp.conv, x->Y, gg, st);
        gpu::GdpArgs ga{x->Y,          x->DB,        w.gdp.db.n, w.gdp.nexpA, w.gdp.dtb,
                        nullptr,       x->O,         0,          c.gdp_heads, c.gdp_k,
                        c.gdp_v,       c.gdp_updates, 1.0f / std::sqrt(static_cast<float>(c.gdp_k))};
        ga.prep = x->GPREP;
        gpu::GdpRecurrenceGroups(ga, gg, st);
      } else
      for (const RowGroup& g : groups) {  // per session: its conv and recurrent state
        const std::size_t r0 = static_cast<std::size_t>(g.r0);
        gpu::GdpConv(x->P + r0 * P, P, g.T, C, w.gdp.conv, g.s->conv[slot], x->Y + r0 * C, st,
                     verify ? g.chist + static_cast<std::size_t>(slot) * (3 + kMaxVerify) * C : nullptr);
        gpu::GdpArgs ga{x->Y + r0 * C, x->DB + r0 * w.gdp.db.n, w.gdp.db.n,  w.gdp.nexpA,
                        w.gdp.dtb,     g.s->ssm[slot],          x->O + r0 * c.gdp_heads * c.gdp_v,
                        g.T,           c.gdp_heads,             c.gdp_k,     c.gdp_v,
                        c.gdp_updates, 1.0f / std::sqrt(static_cast<float>(c.gdp_k))};
        ga.prep = x->GPREP;
        ga.rows_path = prompt;
        if (verify)
          ga.hist = g.ghist + static_cast<std::size_t>(slot) * g.ghist_ld * c.gdp_heads * c.gdp_v * c.gdp_k;
        gpu::GdpRecurrence(ga, st);
      }
      gpu::GdpGateNorm(x->O, x->P + C, P, T, c.gdp_heads, c.gdp_v, w.gdp.onorm, c.norm_eps, x->G, st);
      ops.gemv(w.gdp.wo, x->G, c.gdp_heads * c.gdp_v, x->M, Dm, gpu::Epi::kBf16, false);
    } else {
      ops.Dsa(w.dsa, b.dsa_slot, false);
    }
    if (b.ffn == Ffn::kNone) {
      step(x->M, nullptr, w.attn.ret, w.attn.wr, bi + 1);
    } else {
      // F feeds only activation-quantised projections (dense / shared w1): quantised here.
      gpu::WideStepArgs a;
      a.S = x->S;
      a.streams = NS;
      a.D = Dm;
      a.eps = c.norm_eps;
      a.u = x->M;
      a.ret = w.attn.ret;
      a.wr = w.attn.wr;
      a.reads = 1;
      a.out[0] = {w.ffn.rf, w.ffn.norm, x->F, true};
      gpu::WideStep(a, T, st);
    }

    if (b.ffn == Ffn::kDense) {
      ops.gemv(w.dense.w1, x->F, Dm, x->H, c.hidden, gpu::Epi::kRelu2Dense, false);
      ops.gemv(w.dense.w2, x->H, c.hidden, x->U, Dm, gpu::Epi::kBf16, true);
      step(x->U, nullptr, w.ffn.ret, w.ffn.wr, bi + 1);
    } else if (b.ffn == Ffn::kMoe) {
      ops.Moe(w.moe);
      step(x->RT, x->SO, w.ffn.ret, w.ffn.wr, bi + 1);
    }
    if (dump) {
      BlockDump d;
      d.block = static_cast<int>(bi);
      d.mixer_out.resize(static_cast<std::size_t>(T) * Dm);
      d.streams.resize(static_cast<std::size_t>(T) * NS * Dm);
      Check(hipMemcpyAsync(d.mixer_out.data(), x->M, d.mixer_out.size() * 2, hipMemcpyDeviceToHost, st), "dump");
      Check(hipMemcpyAsync(d.streams.data(), x->S, d.streams.size() * 2, hipMemcpyDeviceToHost, st), "dump");
      if (b.ffn == Ffn::kMoe) {
        d.moe_ids.resize(static_cast<std::size_t>(T) * c.top_k);
        Check(hipMemcpyAsync(d.moe_ids.data(), x->IDS, d.moe_ids.size() * 4, hipMemcpyDeviceToHost, st), "dump");
      }
      Check(hipStreamSynchronize(st), "dump");
      dump(d);
    }
  }
  if (logit_rows && verify && !std::isnan(head_margin_)) {
    gpu::HeadScreenArgs h;
    h.exact = m_->head;
    h.coarse = m_->mtp.head_full;
    h.radius = m_->head_radius;
    h.x = x->HF;
    h.ldx = Dm;
    h.rows = T;
    h.scratch = x->COARSE;
    h.peaks = x->HPEAKS;
    h.out = x->LOGITS;
    h.ldo = c.vocab;
    h.margin = head_margin_;
    h.kept = x->HKEPT;
    Check(hipMemsetAsync(x->HKEPT, 0, static_cast<std::size_t>(T) * 4, st), "kept");
    gpu::HeadScreen(h, st);
    static const bool check = std::getenv("NEMOCHONK_SCREEN_CHECK") != nullptr;
    if (check) {  // every kept row equals the full head's, and every row within margin of the max was kept
      const std::size_t n = static_cast<std::size_t>(T) * c.vocab;
      std::vector<float> got(n), want(n);
      Check(hipMemcpyAsync(got.data(), x->LOGITS, n * 4, hipMemcpyDeviceToHost, st), "check");
      ops.gemv(m_->head, x->HF, Dm, x->LOGITS, c.vocab, gpu::Epi::kF32, false, T);
      Check(hipMemcpyAsync(want.data(), x->LOGITS, n * 4, hipMemcpyDeviceToHost, st), "check");
      Check(hipStreamSynchronize(st), "check");
      std::size_t kept = 0, differ = 0, missed = 0;
      for (int r = 0; r < T; ++r) {
        const float* w = want.data() + static_cast<std::size_t>(r) * c.vocab;
        const float* g = got.data() + static_cast<std::size_t>(r) * c.vocab;
        const double mx = *std::max_element(w, w + c.vocab);
        for (int i = 0; i < c.vocab; ++i) {
          if (g[i] != -INFINITY) {
            ++kept;
            if (std::memcmp(&g[i], &w[i], 4)) ++differ;
          } else if (static_cast<double>(w[i]) >= mx + head_margin_) {
            ++missed;
          }
        }
      }
      std::fprintf(stderr, "screen check: T=%d margin=%.3f kept %zu, differ %zu, missed %zu\n", T, head_margin_, kept,
                   differ, missed);
      Check(hipMemcpyAsync(x->LOGITS, got.data(), n * 4, hipMemcpyHostToDevice, st), "check");
      Check(hipStreamSynchronize(st), "check");
    }
  } else if (logit_rows) {  // HF was read by the last block's step
    const int first = T - logit_rows;
    ops.gemv(m_->head, x->HF + static_cast<std::size_t>(first) * Dm, Dm, x->LOGITS, c.vocab, gpu::Epi::kF32, false,
             logit_rows);
  }
  if (mtp_) {
    // MTP row r: token r with the trunk's hidden state at r - 1 (HP for the first row).
    const MtpW& t = m_->mtp;
    gpu::RmsNormRows(m_->emb, Dm, x->TOK, T, Dm, t.norm_e, c.norm_eps, x->CAT, 2 * Dm, st);
    // Image rows: the MTP layer sees the image embeddings too (stream 0 of the rows ApplyImages wrote).
    for (const ImageRun& r : images_) {
      const int a = std::max(r.pos, pos0), e = std::min(r.pos + r.count, pos0 + T);
      if (a < e)
        gpu::RmsNormRows(x->S + static_cast<std::size_t>(a - pos0) * NS * Dm, NS * Dm, nullptr, e - a, Dm, t.norm_e,
                         c.norm_eps, x->CAT + static_cast<std::size_t>(a - pos0) * 2 * Dm, 2 * Dm, st);
    }
    for (const RowGroup& g : groups) {
      const std::size_t r0 = static_cast<std::size_t>(g.r0);
      gpu::RmsNormRows(g.hp, Dm, nullptr, 1, Dm, t.norm_h, c.norm_eps, x->CAT + r0 * 2 * Dm + Dm, 2 * Dm, st);
      if (g.T > 1)
        gpu::RmsNormRows(x->HF + r0 * Dm, Dm, nullptr, g.T - 1, Dm, t.norm_h, c.norm_eps,
                         x->CAT + (r0 + 1) * 2 * Dm + Dm, 2 * Dm, st);
      Check(hipMemcpyAsync(g.hp, x->HF + (r0 + g.T - 1) * Dm, Dm * 2, hipMemcpyDeviceToDevice, st), "mtp");
    }
    MtpPass(groups, T, false, prompt);
  }
  for (const RowGroup& g : groups) g.s->pos += g.T;
}


void Engine::ApplyImages(Session& s, int pos0, int T) {
  (void)s;
  const Config& c = cfg_;
  std::vector<std::uint16_t> rows;
  std::vector<std::int32_t> pos;
  for (const ImageRun& r : images_) {
    const int a = std::max(r.pos, pos0), e = std::min(r.pos + r.count, pos0 + T);
    for (int p = a; p < e; ++p) {
      const std::uint16_t* row = r.rows + static_cast<std::size_t>(p - r.pos) * c.dim;
      rows.insert(rows.end(), row, row + c.dim);
      pos.push_back(p);
    }
  }
  if (pos.empty()) return;
  Scratch* x = GetScratch(c, s.capacity);
  // The staging rows may still be read by an earlier pass of this forward.
  Check(hipStreamSynchronize(stream_), "image rows");
  Check(hipMemcpy(x->IMG, rows.data(), rows.size() * 2, hipMemcpyHostToDevice), "image rows");
  Check(hipMemcpy(x->IMGPOS, pos.data(), pos.size() * 4, hipMemcpyHostToDevice), "image rows");
  gpu::EmbedRows(x->IMG, x->IMGPOS, static_cast<int>(pos.size()), pos0, c.streams, c.dim, x->S, stream_);
}

std::vector<std::uint16_t> Engine::EncodeImage(const float* pixels, int width, int height) {
  if (!vision_) throw std::logic_error("nemochonk: no vision encoder");
  const Config& c = cfg_;
  const VisionW& v = m_->vision;
  const int P = c.patch, cell = P * c.merge;
  if (width <= 0 || height <= 0 || width % cell || height % cell || width > c.max_image || height > c.max_image)
    throw std::invalid_argument("nemochonk: image size must be a multiple of 28 up to the maximum");
  const int gw = width / P, gh = height / P, N = gw * gh, vd = c.vision_dim, F = c.vision_hidden, K = v.patch.k;
  const int NM = N / (c.merge * c.merge), H = c.vision_heads;
  hipStream_t st = stream_;
  // Patches [N][K] in the conv weight's (c, y, x) order, zero-padded; pixels rounded to bf16 (Mistral's BF16 tower).
  std::vector<std::uint16_t> patches(static_cast<std::size_t>(N) * K, 0);
  for (int n = 0; n < N; ++n) {
    const int gy = n / gw, gx = n % gw;
    std::uint16_t* out = &patches[static_cast<std::size_t>(n) * K];
    for (int ch = 0; ch < 3; ++ch)
      for (int y = 0; y < P; ++y)
        for (int xx = 0; xx < P; ++xx)
          out[(ch * P + y) * P + xx] = F32ToBf16(
              pixels[(static_cast<std::size_t>(ch) * height + gy * P + y) * width + gx * P + xx]);
  }
  // 2-D RoPE (cos, sin) per patch and pair: pairs 0..31 rotate with the row, 32..63 with the column; frequency
  // 1 / theta^(2j / 128) for j = 2i (rows) and 2i + 1 (columns), as vLLM's precompute_freqs_cis_2d in f32.
  std::vector<float> cs(static_cast<std::size_t>(N) * 128);
  float freq[64];
  for (int j = 0; j < 64; ++j) freq[j] = 1.0f / std::pow(c.vision_theta, static_cast<float>(2 * j) / 128.0f);
  for (int n = 0; n < N; ++n)
    for (int p = 0; p < 64; ++p) {
      const float a = p < 32 ? static_cast<float>(n / gw) * freq[2 * p] : static_cast<float>(n % gw) * freq[2 * (p - 32) + 1];
      cs[(static_cast<std::size_t>(n) * 64 + p) * 2] = static_cast<float>(std::cos(static_cast<double>(a)));
      cs[(static_cast<std::size_t>(n) * 64 + p) * 2 + 1] = static_cast<float>(std::sin(static_cast<double>(a)));
    }
  DeviceAlloc mem;
  auto b = [&](std::size_t n) { return static_cast<bf16*>(mem.Get(n * 2)); };
  const std::size_t n = static_cast<std::size_t>(N);
  auto* Hs = static_cast<float*>(mem.Get(n * vd * 4));  // residual stream, f32 (Mistral's tower rounds it to bf16)
  bf16 *PT = b(n * K), *HN = b(n * vd), *QKV = b(n * 3 * vd), *AT = b(n * vd), *R = b(n * vd);
  bf16 *GU = b(n * 2 * F), *ACT = b(n * F), *MG = b(n * vd), *M1 = b(NM * vd), *A1 = b(NM * c.dim);
  bf16* OUT = b(NM * c.dim);
  auto* CS = static_cast<float2*>(mem.Get(cs.size() * 4));
  Check(hipMemcpyAsync(PT, patches.data(), patches.size() * 2, hipMemcpyHostToDevice, st), "vision");
  Check(hipMemcpyAsync(CS, cs.data(), cs.size() * 4, hipMemcpyHostToDevice, st), "vision");
  auto gemm = [&](const Mat& m, const bf16* in, int ldx, bf16* out, int ldo, int rows) {
    gpu::GemmArgs g;
    g.m = m;
    g.x = in;
    g.ldx = ldx;
    g.out = out;
    g.ldo = ldo;
    g.tokens = rows;
    g.epi = gpu::Epi::kBf16;
    gpu::Gemm(g, st);
  };
  gemm(v.patch, PT, K, R, vd, N);
  gpu::RmsNormRows(R, vd, nullptr, N, vd, v.ln_pre, 1e-5f, HN, vd, st);
  gpu::VisionAdd(Hs, HN, n * vd, true, st);
  const float scale = 1.0f / std::sqrt(static_cast<float>(vd / H));
  // Debug (NEMOCHONK_VISION_LAYERS=L): return the residual after L layers ([N][vision_dim]) instead.
  static const int debug_layers = std::getenv("NEMOCHONK_VISION_LAYERS") ? std::atoi(std::getenv("NEMOCHONK_VISION_LAYERS")) : -1;
  int done = 0;
  static const bool prof = std::getenv("NEMOCHONK_VISION_PROF") != nullptr;
  double t_attn = 0, t_rest = 0;
  auto tick = [&] {
    if (!prof) return 0.0;
    Check(hipStreamSynchronize(st), "vision");
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  for (const VisionLayerW& l : v.layers) {
    if (done++ == debug_layers) break;
    const double t0 = tick();
    gpu::RmsNormF32(Hs, N, vd, l.attn_norm, 1e-5f, HN, st);
    gemm(l.qkv, HN, vd, QKV, 3 * vd, N);
    gpu::VisionRope(QKV, QKV + vd, 3 * vd, N, H, CS, st);
    const double t1 = tick();
    gpu::VisionAttention(QKV, QKV + vd, QKV + 2 * vd, 3 * vd, N, H, scale, AT, vd, st);
    const double t2 = tick();
    t_attn += t2 - t1;
    t_rest += t1 - t0;
    gemm(l.wo, AT, vd, R, vd, N);
    gpu::VisionAdd(Hs, R, n * vd, false, st);
    gpu::RmsNormF32(Hs, N, vd, l.ffn_norm, 1e-5f, HN, st);
    gemm(l.w13, HN, vd, GU, 2 * F, N);
    gpu::VisionSwiGlu(GU, N, F, ACT, st);
    gemm(l.w2, ACT, F, R, vd, N);
    gpu::VisionAdd(Hs, R, n * vd, false, st);
    t_rest += tick() - t2;
  }
  if (prof) std::fprintf(stderr, "vision N=%d: attention %.1f ms, other %.1f ms\n", N, t_attn, t_rest);
  if (debug_layers >= 0) {
    std::vector<float> hf(n * vd);
    Check(hipMemcpyAsync(hf.data(), Hs, hf.size() * 4, hipMemcpyDeviceToHost, st), "vision");
    Check(hipStreamSynchronize(st), "vision");
    std::vector<std::uint16_t> out(n * vd);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = F32ToBf16(hf[i]);
    return out;
  }
  gpu::RmsNormF32(Hs, N, vd, v.pre_norm, c.norm_eps, HN, st);
  gpu::VisionMerge(HN, gh, gw, vd, MG, st);
  gemm(v.merge, MG, 4 * vd, M1, vd, NM);
  gemm(v.w_in, M1, vd, A1, c.dim, NM);
  gpu::VisionGeluTanh(A1, static_cast<std::size_t>(NM) * c.dim, st);
  gemm(v.w_out, A1, c.dim, OUT, c.dim, NM);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(NM) * c.dim);
  Check(hipMemcpyAsync(out.data(), OUT, out.size() * 2, hipMemcpyDeviceToHost, st), "vision");
  Check(hipStreamSynchronize(st), "vision");
  return out;
}

}  // namespace nemochonk

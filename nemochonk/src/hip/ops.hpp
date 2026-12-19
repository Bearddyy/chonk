// Device operators for NemoChonk. Activations are BF16 (uint16_t storage) unless noted; every function
// enqueues on `stream` and returns immediately.
#ifndef NEMOCHONK_HIP_OPS_HPP_
#define NEMOCHONK_HIP_OPS_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace nemochonk::gpu {

using bf16 = std::uint16_t;

enum class Fmt : std::uint8_t {
  kBf16,   // w: bf16 [n][k]
  kQ8,     // w: int8 [n][k], s: f16 [n][k/32]
  kFp8,    // w: E4M3 [n][k], s: E8M0 u8 [n][k/32]   (MXFP8)
  kFp4,    // w: E2M1 packed u8 [n][k/2] (element 2i low nibble), s: E8M0 u8 [n][k/32]   (MXFP4)
};

// A weight matrix, or with `experts` > 0 a stack of equally shaped expert matrices.
struct Mat {
  Fmt fmt = Fmt::kBf16;
  int n = 0, k = 0;
  const void* w = nullptr;
  const void* s = nullptr;
  int experts = 0;
  std::size_t w_stride = 0, s_stride = 0;  // bytes between experts
  int tile = 0;  // 0: row-major [n][k]; else column tile width of the tiled expert layout (see TileGemmKernel)
};

enum class Epi : std::uint8_t {
  kBf16,        // out = bf16(acc)
  kF32,         // out = acc (f32)
  kRelu2Dense,  // out = bf16(relu(16 tanh(bf16(acc)/16))^2)  (f32 inside)
  kRelu2Expert, // c = bf16(16 tanh(bf16(acc)/16)); out = bf16(relu(c)^2)
  // kRelu2Expert, then ActQuant of each 32-column group (prefill expert GEMM only: Gemm with experts, n % 32 == 0
  // and k % 64 == 0); the same values as kRelu2Expert followed by ActQuant in place.
  kRelu2ExpertQ,
};

struct ExpertWork {
  std::int32_t expert, first, count, pad;
};
// Dense rows per Gemv call, and slots per work item of the grouped expert GEMV.
inline constexpr int kGemvMaxTokens = 16;
inline constexpr int kGemvExpertTile = 4;

struct GemvArgs {
  Mat m;
  const bf16* x = nullptr;   // activations [rows][ldx]
  int ldx = 0;
  void* out = nullptr;       // [rows][ldo] of bf16 or f32
  int ldo = 0;
  int tokens = 1;            // dense: rows of x/out processed together (1..kGemvMaxTokens)
  // Expert mode (m.experts > 0): `slots` independent rows; slot i uses expert ids[i], x row i / x_div,
  // out row i.
  const std::int32_t* ids = nullptr;
  int slots = 0;
  int x_div = 1;
  // Optional, tiled MXFP4 experts: the slots grouped by expert (ExpertPlan with tile kGemvExpertTile), so each
  // expert's weights are read once for all its slots (batched decode). Same result per slot as without.
  const std::int32_t* order = nullptr;
  const ExpertWork* work = nullptr;
  const std::int32_t* work_count = nullptr;  // device
  int max_work = 0;
  const std::int32_t* row_ids = nullptr;  // dense, one token: output row i is weight row row_ids[i] (device)
  bool act_quant = false;    // fake-quantise x to MXFP8 per 32 (Mistral's dynamic activation quant)
  bf16* xq = nullptr;        // act_quant scratch: [rows of x used][k]
  Epi epi = Epi::kBf16;
};
void Gemv(const GemvArgs& a, hipStream_t stream);
// Two projections in one launch (one token, no activation quant); else two Gemv calls. Same results.
void GemvPair(const GemvArgs& a1, const GemvArgs& a2, hipStream_t stream);
void GemvTune(int rows_per_wave, int groups_per_step, int waves_per_row);  // bench override; 0 = heuristic
void GemvReference(const GemvArgs& a, hipStream_t stream);  // first version, for tests

// Prefill projections on WMMA (BF16 operands, f32 accumulation). Weights decode exactly to BF16 (FP8/FP4 with their
// power-of-two scale; Q8_0 as int8, its f16 scale applied per 32-group in f32). x must already be quantised when
// the projection quantises activations (ActQuant).
//
// Experts: slots sorted by expert (ExpertPlan); work item i = {expert, first index into order, count <= tile}.
struct GemmArgs {
  Mat m;
  const bf16* x = nullptr;  // [rows][ldx]
  int ldx = 0;
  void* out = nullptr;      // [rows][ldo]
  int ldo = 0;
  int tokens = 0;           // dense rows
  // Expert mode (m.experts > 0): slot order[i] uses x row order[i] / x_div and out row order[i].
  const std::int32_t* order = nullptr;
  const ExpertWork* work = nullptr;
  const std::int32_t* work_count = nullptr;  // device
  int max_work = 0;
  int x_div = 1;
  Epi epi = Epi::kBf16;
};
void Gemm(const GemmArgs& a, hipStream_t stream);
void GemmReference(const GemmArgs& a, hipStream_t stream);  // first version (per-wave decode), for tests
// Slots per expert work item.
inline constexpr int kExpertTile = 64;
// Upper bound on work items for `slots` slots over `experts` experts.
inline int MaxExpertWork(int slots, int experts, int tile = kExpertTile) {
  return slots / tile + std::min(slots, experts) + 1;
}
// Sorts slots (ids [slots], values < experts <= 1024) by expert into order and builds the work list (items of at
// most `tile` slots).
void ExpertPlan(const std::int32_t* ids, int slots, int experts, std::int32_t* order, ExpertWork* work,
                std::int32_t* work_count, hipStream_t stream, int tile = kExpertTile);
// out[t] = Mistral's dynamic MXFP8 fake-quant of x[t][0..k) per 32 (k % 32 == 0); out may equal x when ldo == ldx.
void ActQuant(const bf16* x, int ldx, int T, int k, bf16* out, int ldo, hipStream_t stream);

// S [T][streams][D]: out[t] = RMSNorm(bf16(sum_i f[i] S[t][i]), w).
void WideRead(const bf16* S, int T, int streams, int D, const float* f /*host-constant, device ptr*/,
              const bf16* w, float eps, bf16* out, hipStream_t stream);
// S[t][i] = bf16(S[t][i] * ret[i] + (u[t] + u2[t]) * wr[i]); u2 may be null.
// Residual-stream step: S = S * ret + (u [+ u2]) * wr (skipped when u is null), then up to two reads
// out = RMSNorm(sum_j S_j f_j) * w, optionally fake-quantised to MXFP8 (the input of an activation-quantised
// projection). Same arithmetic as WideWrite + WideRead (+ ActQuant).
inline constexpr int kMaxStreams = 4;
struct WideOut {
  const float* f = nullptr;
  const bf16* w = nullptr;
  bf16* out = nullptr;
  bool quant = false;
};
struct WideStepArgs {
  bf16* S = nullptr;
  int streams = 0, D = 0;
  float eps = 0.0f;
  const bf16* u = nullptr;
  const bf16* u2 = nullptr;
  const float* ret = nullptr;
  const float* wr = nullptr;
  int reads = 0;
  WideOut out[2];
};
void WideStep(const WideStepArgs& a, int T, hipStream_t stream);
void WideWrite(bf16* S, int T, int streams, int D, const bf16* u, const bf16* u2, const float* ret,
               const float* wr, hipStream_t stream);
// S[t][i] = emb[tokens[t]] for all streams.
void Embed(const bf16* emb, const std::int32_t* tokens, int T, int streams, int D, bf16* S, hipStream_t stream);

// out[t] = bf16(RMSNorm(x[t]) * w), x f32 or bf16 rows of D.
void RmsNormF32(const float* x, int T, int D, const bf16* w, float eps, bf16* out, hipStream_t stream);
// out[t] = bf16(LayerNorm(x[t]) * w + b)
void LayerNorm(const bf16* x, int ldx, int T, int D, const bf16* w, const bf16* b, float eps, bf16* out, int ldo,
               hipStream_t stream);

// out[t] = bf16(RMSNorm(x[r]) * w) with r = ids ? ids[t] : t; rows of x every ldx, of out every ldo.
void RmsNormRows(const bf16* x, int ldx, const std::int32_t* ids, int T, int D, const bf16* w, float eps, bf16* out,
                 int ldo, hipStream_t stream);

// GDP. proj [T][ldp]: q|k|v|z|... ; conv over the first C = q+k+v channels with state [conv-1][C].
// hist, if set, receives [3 + T][C]: the old state rows then the T inputs, so rows [a, a + 3) are the state after
// the first a tokens.
void GdpConv(const bf16* proj, int ldp, int T, int C, const float* cw /*[C][4]*/, bf16* conv_state,
             bf16* y /*[T][C]*/, hipStream_t stream, bf16* hist = nullptr);
struct GdpArgs {
  const bf16* y;      // [T][C] conv output: q [H*K] | k [H*U*K] | v [H*U*V]
  const bf16* db;     // [T][ldd] decay logits [H] then beta logits [H*U]
  int ldd;
  const float* nexpA;  // [H] = -exp(A_log)
  const float* dt_bias;  // [H]
  float* state;        // [H][V][K] f32
  bf16* out;           // [T][H*V]
  int T, H, K, V, U;
  float q_scale;
  void* prep = nullptr;  // optional [T][H] kGdpPrepBytes scratch: enables the parallel prefill path
  float* hist = nullptr;  // optional [T - 1][H][V][K]: the state after each token but the last (verify rollback)
  bool rows_path = false;  // with prep: the two-step path at any T (prompt passes: results independent of T)
};
inline constexpr std::size_t kGdpPrepBytes = 1296;  // per token and head (K = 128, U = 3)
void GdpRecurrence(const GdpArgs& a, hipStream_t stream);
// Several sessions' decode rows in one launch each (blockIdx.y = group). The base pointers (proj, y, a.y, a.db,
// a.out) address row 0 of the batch; group i owns rows [r0[i], r0[i] + T[i]) and its own states. Per block the
// work is exactly that of the per-session launch, so results are bit-identical.
inline constexpr int kMaxGdpGroups = 16;
struct GdpGroups {
  int n = 0;
  int r0[kMaxGdpGroups];
  int T[kMaxGdpGroups];
  float* state[kMaxGdpGroups];  // recurrent state [H][V][K]
  float* hist[kMaxGdpGroups];   // recurrence history, or nullptr
  bf16* conv[kMaxGdpGroups];    // conv state [3][C]
  bf16* chist[kMaxGdpGroups];   // conv history, or nullptr
};
void GdpConvGroups(const bf16* proj, int ldp, int C, const float* cw, bf16* y, const GdpGroups& g,
                   hipStream_t stream);
// Falls back to per-group launches when a group would take the two-step (prep) path.
void GdpRecurrenceGroups(const GdpArgs& a, const GdpGroups& g, hipStream_t stream);
// out[t][h*V+i] = bf16(rmsnorm_h(o * silu(z)) * w)
void GdpGateNorm(const bf16* o, const bf16* z, int ldz, int T, int H, int V, const float* w, float eps,
                 bf16* out, hipStream_t stream);

// Router: logits f32 [T][E]; ids [T][topk], weights f32 [T][topk].
void Router(const float* logits, int T, int E, const float* bias, int topk, float scale, std::int32_t* ids,
            float* weights, hipStream_t stream);
// y[t] = bf16(RMSNorm(bf16(sum over slots in ascending expert id of bf16 eo[t][s] * w[t][s])) * norm)
void ExpertCombine(const bf16* eo /*[T*topk][D]*/, const std::int32_t* ids, const float* weights, int T, int topk,
                   int D, const bf16* norm, float eps, bf16* y, hipStream_t stream);

// DSA. Fake-quant KV rows (pow2-ceil scale per 128) into the cache: codes u8 [pos][D], scales f32 [pos][D/128].
void KvStore(const bf16* x, int ldx, int T, int D, std::uint8_t* codes, float* scales, int pos0,
             hipStream_t stream);
// Indexer query: q [T][H][Di] bf16 -> q8 f32 values and per-head weight w_eff = bf16 w * q_scale * wscale.
void IndexerQuery(const bf16* q, int ldq, const bf16* w, int ldw, int T, int H, int Di, float wscale, float* q8,
                  float* w_eff, std::uint16_t* q16 /*f16 copy, may be null*/, hipStream_t stream);
// Indexer key: bf16 [T][Di] (already LayerNorm'd) -> ue8m0 FP8 codes + scale into the cache at pos0.
void IndexerKeyStore(const bf16* k, int ldk, int T, int Di, std::uint8_t* codes, float* scales, int pos0,
                     hipStream_t stream);
// scores[n] = sum_h relu(q8[h] . kdq[n]) * w_eff[h], n < ctx.
void IndexerScores(const float* q8, const float* w_eff, int H, int Di, const std::uint8_t* codes,
                   const float* scales, int ctx, float* scores, hipStream_t stream);
// Indices of the `k` largest of scores[0..n) (unordered) into sel; scratch >= 1 KB.
void TopK(const float* scores, int n, int k, std::int32_t* sel, std::uint32_t* scratch, hipStream_t stream);
// out [H][D] bf16 = softmax(q . K[sel] * scale) V[sel]; sel null means positions 0..count-1.
struct AttnArgs {
  const bf16* q;  // [H][D]
  int H, D;
  const std::uint8_t* kc;
  const float* ks;
  const std::uint8_t* vc;
  const float* vs;
  const std::int32_t* sel;
  int count;
  float scale;
  float* partial;  // scratch: chunks * H * (D + 2) floats
  bf16* out;
};
void SparseAttention(const AttnArgs& a, hipStream_t stream);
std::size_t AttentionScratchFloats(int count, int H, int D);

// Batched DSA for T rows at positions pos0..pos0+T-1 (prefill and decode). Rows with ctx <= topk attend to all
// keys; the others to the topk keys of largest indexer score (exact top-k of the scores, ascending indices,
// ties to the lowest index).
struct IdxArgs {
  const float* q8;              // [T][4][128] E4M3-valued queries (unused by the batched kernels)
  const std::uint16_t* q16;     // the same as f16 bits
  const float* w_eff;           // [T][4]
  const std::uint8_t* codes;    // [keys][128]
  const float* scales;          // [keys]
  int T, pos0, topk;
  std::uint32_t* hist;          // [T][256], zero; left zero
  std::uint32_t* prefix;        // [T]
  std::uint32_t* need;          // [T]
  std::uint32_t* above;         // [T][words], zero; left zero
  std::uint32_t* ties;          // [T][words], zero; left zero
  int words;                    // >= ceil((pos0 + T) / 32)
  std::int32_t* sel;            // [T][topk]
  float* debug_scores = nullptr;  // tests: write scores [T][pos0 + T] instead of selecting
  // Optional [T][stored_ld] scratch (stored_ld >= pos0 + T): for T <= kIdxStoredRows the scores are computed once
  // and the radix passes read them instead of recomputing them from the keys.
  float* stored = nullptr;
  std::size_t stored_ld = 0;
  // > 0: stored holds this many rows; any T runs in blocks of stored_rows rows on the stored-score path (scores
  // computed once instead of once per radix pass; same selections).
  int stored_rows = 0;
  // Optional with stored: [stored rows][stored_ld] u32 and [stored rows] u32 (zero; left zero). After the first
  // digit, one pass over the scores marks keys above it and lists the keys tied on it; the later digits and the
  // emit read only the list. Same selections.
  std::uint32_t* list = nullptr;
  std::uint32_t* list_count = nullptr;
  // Optional with list: [stored rows] u32 (zero; left zero). The digit-2 pass then copies the keys tied on 16 bits,
  // as (index, key) pairs, into the row's list space after its list (when it fits), and digit 3 and the emit read
  // only those pairs. Same selections.
  std::uint32_t* list2_count = nullptr;
};
inline constexpr int kIdxStoredRows = 64;
void IndexerTopK(const IdxArgs& a, hipStream_t stream);

inline constexpr int kMaxAttnChunks = 16;  // topk <= 16 * 128
inline constexpr int kMaxAttnGroups = 16;  // AttnRowsArgs::groups
inline constexpr int kAttnWmmaRows = 64;  // AttentionRows: rows from which one WMMA block per row is used
struct AttnRowsArgs {
  const bf16* q;  // [T][ldq], heads at h * D
  int ldq;
  int H, D, T, pos0, topk;
  const std::uint8_t* kc;
  const float* ks;
  const std::uint8_t* vc;
  const float* vs;
  const std::int32_t* sel;  // [T][topk] (rows with ctx > topk)
  float scale;
  float* partial;           // [T][H][kMaxAttnChunks][D + 2]
  bf16* out;                // [T][ldo]
  int ldo;
  int path = 0;             // 0 auto, 1 split-chunk kernels, 2 WMMA row kernel
  // groups > 0: the rows belong to several sessions (split-chunk kernels only). Group i has rows
  // [g_r0[i], g_r0[i + 1]) at positions g_pos0[i].. and its own caches; pos0 / kc / ks / vc / vs are unused.
  // Each row's result is the same as from a call for its group alone.
  int groups = 0;
  int g_r0[kMaxAttnGroups + 1] = {};
  int g_pos0[kMaxAttnGroups] = {};
  const std::uint8_t* g_kc[kMaxAttnGroups] = {};
  const float* g_ks[kMaxAttnGroups] = {};
  const std::uint8_t* g_vc[kMaxAttnGroups] = {};
  const float* g_vs[kMaxAttnGroups] = {};
};
void AttentionRows(const AttnRowsArgs& a, hipStream_t stream);

// argmax of f32 logits [n] -> idx (int32, device).
// *idx = index of the largest logit (lowest index on ties), or map[index] when map is given.
// prob: softmax probability of the largest logit.
void Argmax(const float* logits, int n, std::int32_t* idx, hipStream_t stream, const std::int32_t* map = nullptr,
            float* prob = nullptr);
// dst[0..vocab) = -inf except dst[map[i]] = src[i] for i < n.
void ExpandLogits(const float* src, int n, const std::int32_t* map, float* dst, int vocab, hipStream_t stream);

// Exact LM-head screening (after crucible's head_screen): score every vocabulary row with a coarse copy of the
// head (MXFP4), take exact scores of one candidate per shard as a lower bound on the maximum, and compute the exact
// score of every row whose upper bound coarse + |x| * radius reaches that bound plus `margin`; the other rows get
// -inf. An exact score equals the full head GEMV's bit for bit (same per-row reduction). radius[i] bounds
// |exact_i - coarse_i| / |x| (HeadRadius, at load). margin 0 keeps every possible argmax (greedy); with min-p
// sampling, temperature * ln(min_p) keeps every row the filter could keep.
inline constexpr int kHeadSeeds = 256;
void HeadRadius(const Mat& exact /*Q8*/, const Mat& coarse /*MXFP4*/, float* radius, hipStream_t stream);
struct HeadScreenArgs {
  Mat exact, coarse;
  const float* radius = nullptr;
  const bf16* x = nullptr;  // [rows][ldx]
  int ldx = 0, rows = 1;
  float* scratch = nullptr;  // [rows][n] coarse scores
  float* peaks = nullptr;    // [rows][kHeadSeeds + 1]: seed scores, then |x|
  float* out = nullptr;      // [rows][ldo]
  int ldo = 0;
  double margin = 0.0;
  std::uint32_t* kept = nullptr;  // optional [rows]: rows rescored exactly (counted)
};
void HeadScreen(const HeadScreenArgs& a, hipStream_t stream);

}  // namespace nemochonk::gpu
#endif

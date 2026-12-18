// Device operators for the Pixtral vision encoder (BF16 activations, f32 math inside).
#ifndef NEMOCHONK_HIP_VISION_OPS_HPP_
#define NEMOCHONK_HIP_VISION_OPS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace nemochonk::gpu {

using bf16 = std::uint16_t;

// Bidirectional attention over N rows, H heads of 128: out[n][h*128+d] = softmax(q k^T * scale) v, f32 softmax and
// accumulation (P as bf16 hi + lo). q, k, v rows have stride ld (elements), heads at h * 128.
void VisionAttention(const bf16* q, const bf16* k, const bf16* v, int ld, int N, int H, float scale, bf16* out,
                     int ldo, hipStream_t stream);
// 2-D RoPE in place on q and k ([N][ld], H heads of 128, adjacent pairs): cs [N][64] = (cos, sin) per pair.
void VisionRope(bf16* q, bf16* k, int ld, int N, int H, const float2* cs, hipStream_t stream);
// out[n][i] = bf16(silu(g) * u), g = gu[n][i], u = gu[n][F + i] (gu rows of 2F).
void VisionSwiGlu(const bf16* gu, int N, int F, bf16* out, hipStream_t stream);
// h += r (f32 residual), count elements; h = r when init.
void VisionAdd(float* h, const bf16* r, std::size_t count, bool init, hipStream_t stream);
// Patch merger input: out[t][d * 4 + dy * 2 + dx] = x[(2 i + dy) * W + 2 j + dx][d], t = i * (W / 2) + j.
void VisionMerge(const bf16* x, int Hg, int Wg, int D, bf16* out, hipStream_t stream);
// x = bf16(gelu_tanh(x)) in place.
void VisionGeluTanh(bf16* x, std::size_t count, hipStream_t stream);
// Image rows into the residual streams: S[pos[i] - pos0][j][:] = rows[i] for every stream j.
void EmbedRows(const bf16* rows, const std::int32_t* pos, int count, int pos0, int streams, int D, bf16* S,
               hipStream_t stream);

}  // namespace nemochonk::gpu
#endif

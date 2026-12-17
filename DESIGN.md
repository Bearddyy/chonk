# NemoChonk Nano on gufo: design

Status: draft for review (stage 2). Sources read: Mistral reference `Mistral5-NemoChonk-Preview` @ 16916ca
(`vllm/models/mistral/mistral_large5/nvidia/*`, `vllm/transformers_utils/configs/mistral.py`,
`vllm/models/mistral/common/layer_pattern.py`), HF `params.json` @ 9cd610c, safetensors headers of the four shards,
gufo @ 4b866ba. llama.cpp `xsn/nemochonk` is a second opinion only, never the reference.

Everything marked **verify** is a reading of the code that must be confirmed against the CPU reference in stage 3.

## 1. Model as the reference computes it

Notation: `H = 3072`, 3 residual streams `S[0..2]` (each `H`), BF16 (the config has no `residual_in_fp32`).

The 72-character `hybrid_layer_pattern` groups into **40 blocks**: a mixer (`M` = GDP, `*` = DSA) followed by at most one
FFN (`-` dense, `E` MoE). Sublayer indices in tensor names (`layers.N.`) are the 72 pattern positions:
mixers and FFNs of one block have different `N`.

```
M- M- M *E ME ME ME *E ME ME ME ME *E ... M- M-      (32 GDP blocks, 8 DSA blocks; 28 MoE, 4 dense, 8 mixer-only)
```

### Embedding and readout
- `S[s] = embed(tok)` for all three streams (`hidden.repeat(1, 3)`).
- End: `h = RMSNorm_norm( Σ_s sigmoid(readout.read_logit[s]) · S[s] )`, logits `= output.weight · h` in FP32
  (`unemb_logits_in_fp32`). Untied embeddings.

### Wide residual connection (per sublayer, `max_forget = 0.1`)
- Read: `x = Σ_s bf16(sigmoid(read_logit[s])) · S[s]` (fp32 accumulate), then `RMSNorm(x) · w`, output BF16.
- Write: `S[s] = bf16( S[s] · bf16(1 − 0.1·sigmoid(−retention_logit[s])) + u · bf16(2·sigmoid(write_logit[s])) )`.
- Logit tensors: `layers.N.{attention,ffn}_connection.{reader.read_logit, writer.write_logit,
  writer.discount.retention_logit}` and `layers.N.shortcut_moe_reader.read_logit` (read only).

### Block
```
a     = read(attention_connection.reader, attention_norm)            # mixer input
if MoE: r = read(shortcut_moe_reader, shortcut_moe_pre_norm)          # same S, BEFORE the mixer ("shortcut")
m     = GDP(a) or DSA(a)
write(attention_connection.writer, m)
if FFN:
  f   = read(ffn_connection.reader, ffn_norm)
  u   = dense(f)                                  or   routed(r) + shared(f)
  write(ffn_connection.writer, u)
```
`N` of the FFN-side tensors (ffn_connection, ffn_norm, ffn, shared_experts, experts, gate, router_biases,
routed_expert_*, shortcut_moe_*) is the FFN's pattern position; the mixer side uses the mixer's position.

### Clamped squared ReLU (`clamp = 16`)
- Dense/shared: `relu(16·tanh(x/16))²` in fp32, cast to BF16.
- Routed experts: `c = bf16(16·tanh(x/16))`, then `relu(c)²` (BF16 rounding point before the square).

### Dense FFN (4) and shared expert (28): `w2 · act(w1 · x)`, 3072→12288→3072 and 3072→4096→3072, non-gated.

### Latent MoE (28 layers): 512 experts, top 10, latent 768, expert hidden 4096, routed scale 3.16
```
logits = fp32(gate.weight) · r                     # router reads the SHORTCUT input r, fp32 compute
score  = sigmoid(logits)
ids    = top10(score + router_biases)              # bias in score space, selection only
w      = score[ids] / Σ score[ids] · 3.16          # no bias in the weights
z      = routed_expert_down_proj · r               # 3072 → 768
y      = Σ_k w_k · expert_ids[k].w2 · act(expert_ids[k].w1 · z)    # 768 → 4096 → 768, MXFP4 weights
y      = RMSNorm_768(y) · routed_expert_norm       # norm AFTER the experts
routed = routed_expert_up_proj · y                 # 768 → 3072
```
Note the RMSNorm after the weighted sum makes the 3.16 scale cancel up to eps; implement it anyway.

### GDP (Gated DeltaProduct), 32 layers: 24 heads, k 128, v 64, conv 4, 3 Householder updates
Projections from `a` (BF16 in the checkpoint, no scales):
`wq` 3072→3072 (24×128), `wk` 3072→9216 (24×3×128), `wv` 3072→4608 (24×3×64), `wo_gate` 3072→1536,
`w_decay` 3072→24, `w_beta` 3072→72 (24×3), `wo` 1536→3072. Head-major layouts: k is `[head][update][dim]`,
v `[head][update][dim]`, beta `[head][update]`.
```
qkv   = SiLU(causal_conv1d_w4([q|k|v]))  over 16896 channels (q_conv1d, k_conv1d, v_conv1d, no bias)
q, k  = L2-normalise per head (each of the 3 k's separately); q scaled by 128^-0.5     (verify the scale)
g     = −exp(A_log) · softplus(w_decay·a + dt_bias)        # log decay, fp32, per head
β_j   = sigmoid(w_beta·a)[j]                               # fp32, j = 0..2
state (per head, fp32, [v=64][k=128]):
  S ← exp(g) · S                                           # decay ONCE, before the first update
  for j in 0..2:  S ← S + β_j · (v_j − S k_j) k_jᵀ          # delta rule
  o = S q                                                  # read AFTER the last update
out   = RMSNorm_per_head64( o · SiLU(wo_gate·a) ) · o_norm # gate BEFORE the norm (norm_before_gate=False)
m     = wo · out
```
The reference implements it by expanding each token to 3 delta-rule steps: decay on step 0 only, q on step 2 only.
That expansion is also how prefill can reuse a chunked gated-delta-rule kernel (3× the steps).

### DSA sparse attention, 8 layers (pattern positions 5, 12, 21, 30, 39, 48, 57, 64), NoPE
- `dsa.sharing` is `full` at exactly these 8 positions: each DSA layer has its own indexer (nothing shared).
- Main attention: q 16×256 (`wq` 3072→4096), one KV head (`wk`, `wv` 3072→256), no RoPE, no q/k norm,
  scale 256^-0.5, `wo` 4096→3072. The model was trained with an FP8 KV cache (`fp8_kv_cache: true`):
  K and V stored as E4M3 with power-of-two scales per 128 values (the reference `fp8_ds_mla` row: 528 bytes).
- Indexer (reads the same normed `a`): `q = wq_b(LayerNorm(a; q_input_norm w,b, eps 1e-6))` 4×128,
  `k = LayerNorm_128(wk·a; k_norm w,b)`, `w = weights_proj·a` (4). Score of a past token t:
  `Σ_h w_h · relu(q_h · k_t) · 128^-0.5 · 4^-0.5`, with q and k quantised to FP8 E4M3 with UE8M0 scales per 128
  (q scale folded into w). Top 2048 positions (causal, including the current token). **Verify** the relu and
  where the q scale lands against `SparseAttnIndexer`.
- Below 2049 tokens of context every past token is selected, so DSA = full causal attention. Only tests past
  2,048 tokens exercise the indexer.

### MTP head (depth 3, one shared module applied 3 times)
`x = mtp_linear([RMSNorm_e(embed(t+1)) | RMSNorm_h(h_t)])` (6144→3072, `h_t` = final post-norm hidden state),
then one single-stream pre-norm block: DSA attention (own indexer and KV cache, BF16 KV) + shortcut latent MoE
(512 experts; routed input = `shortcut_moe_pre_norm` of the block's residual before attention), `mtp_norm`,
the trunk's `output` head. Each depth feeds its own output hidden state as the next `h`.

## 2. Tensor map (from the shard headers)

60,861 tensors, 63.28 GB on disk; the text model uses 55.98 GB of them (vision tower, patch merger and
adapter are skipped). Regenerate with `python3 -I tools/st_headers.py weights > design_tensors.json`.

| Tensor (per layer N) | Count | Shape | Dtype on disk | Has `qscale_weight` |
|---|---|---|---|---|
| `experts.E.w1.weight` / `.weight_scale` | 28×512 | 4096×384 B / 4096×24 | U8 MXFP4 / U8 E8M0 | packed |
| `experts.E.w2.weight` / `.weight_scale` | 28×512 | 768×2048 B / 768×128 | U8 / U8 | packed |
| `shared_experts.w1`, `.w2` | 28 | 4096×3072, 3072×4096 | BF16 | yes (F32, 1×32) |
| `ffn.ffn.w1`, `.w2` (dense) | 4 | 12288×3072, 3072×12288 | BF16 | yes |
| `routed_expert_down_proj`, `_up_proj` | 28 | 768×3072, 3072×768 | BF16 | no |
| `routed_expert_norm` | 28 | 768 | BF16 | |
| `gate.weight`, `router_biases` | 28 | 512×3072, 512 | BF16, F32 | no |
| GDP `attention.wq/wk/wv/wo_gate/wo` | 32 | 3072², 9216×3072, 4608×3072, 1536×3072, 3072×1536 | BF16 | **no** |
| GDP `w_decay`, `w_beta`, `decay.A_log`, `decay.dt_bias` | 32 | 24×3072, 72×3072, 24, 24 | BF16 | no |
| GDP `{q,k,v}_conv1d`, `o_norm` | 32 | 3072×4, 9216×4, 4608×4, 1536 | BF16 | |
| DSA `attention.wq/wk/wv/wo` | 8 | 4096×3072, 256×3072, 256×3072, 3072×4096 | BF16 | yes |
| DSA `indexer.wq_b` | 8 | 512×3072 | BF16 | yes |
| DSA `indexer.wk`, `weights_proj`, `q_input_norm.{w,b}`, `k_norm.{w,b}` | 8 | 128×3072, 4×3072, 3072, 128 | BF16 | no |
| `attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm` | 40/32/28 | 3072 | BF16 | |
| connection logits | 40/32/28 | 3 | BF16 | |
| `tok_embeddings`, `output` | 1 | 262144×3072 | BF16 | no |
| `norm`, `wide_residual_readout.read_logit` | 1 | 3072, 3 | BF16 | |
| MTP: `mtp_linear` (+qscale), `mtp_norm{,_e,_h}`, `mtp_layers.0.*` (DSA + 512-expert MoE) | | | | wq/wk/wv/wo/shared/wq_b |

The reference converts `BF16 + qscale_weight` to MXFP8 at load (`w / scale` → E4M3, scales are powers of two,
UE8M0) and keeps every weight without `qscale_weight` in BF16.

## 3. Precision plan

| Weights | Mistral's stack | gufo plan | Why |
|---|---|---|---|
| Routed experts | MXFP4 × MXFP8 activations | MXFP4 as stored, FP32/F16 activations | No loss in weights; activations more precise |
| Matrices with `qscale_weight` (shared, dense, DSA qkvo, indexer wq_b, mtp_linear) | MXFP8 (E4M3 + UE8M0/32), MXFP8 activations | MXFP8 with the stored scales: bit-identical weights | Exact |
| GDP projections, latent down/up, indexer wk | BF16 | **8-bit Q8_0** (int8, per-32 F16 scale), computed once and cached on disk | Halves 2.2 GB/token of reads. Deviation: report error vs BF16 |
| Router gate, `w_decay`, `w_beta`, `weights_proj` | BF16, fp32 compute | BF16, fp32 accumulate | Tiny; routing is sensitive |
| LM head | BF16 weights, fp32 logits | **Q8_0**, fp32 logits; BF16 fallback kept for A/B | 0.86 vs 1.6 GB/token. Report top-1 / KL vs BF16 |
| Embedding | BF16 | BF16 (one row per token) | Free |
| Residual streams | BF16 | BF16, same rounding points | Match |
| GDP state | fp32 | fp32 | Match |
| GDP conv state | BF16 | BF16 | Match |
| DSA KV | FP8 E4M3, pow-2 scale per 128 | same | Model trained with it; halves KV |
| Indexer q/k | FP8 + UE8M0 per 128 | same | Selection must match top-k |

Q8_0 rather than E4M3 for the unscaled matrices: int8 with a per-32 absmax scale keeps about 7 bits of uniform
precision versus E4M3's 3-bit mantissa, and gufo already has tuned Q8_0 GEMV/GEMM paths. The quality report will
quantify both deviations (Q8_0 GDP/latent and Q8_0 head) against a BF16 run of the same layers.

## 4. Memory budget (one 128 GB Strix Halo, GTT 110 GiB)

| Item | GB |
|---|---|
| Routed experts MXFP4 (trunk) | 47.92 |
| GDP 8-bit | 2.10 |
| Embedding BF16 | 1.61 |
| LM head Q8_0 | 0.86 |
| Shared + dense + DSA + latent + gate + indexer + small | 1.70 |
| **Trunk total** | **54.2** |
| MTP head (MXFP4 experts 1.71 + rest 0.1) | 1.8 |
| Per session: GDP state 32×24×64×128×4 B + conv state | 0.028 |
| Per token of context: DSA KV 8×528 B + indexer K 8×(128+4) B (+ MTP KV ~1 KB) | ~6.3 KB |
| 128K context | 0.8 |
| 1M context | 6.3 |

About 57 GB for weights and MTP, plus about 6 GB at 1M tokens. One session at 1M plus a few short ones fits easily.
Converted-weight cache on disk: about 56 GB (`~/repos/chonk/cache/`).

## 5. Decode cost and target

Bytes read per decode token at this plan, from the headers: GDP 2.10, routed experts 0.94 (10 per layer),
LM head 0.86, shared 0.75, dense 0.32, DSA 0.23, latent 0.14, router 0.09, small 0.01 → **≈ 5.4 GB**.
Context adds the indexer scan: 8 layers × 132 B × context (135 MB at 128K, 1.1 GB at 1M) plus 8 × 2048 rows of KV.

Bandwidth reference: gufo's Qwen4-35B-A3B page says an AR step reads about 3.14 GB at 60.3 tok/s, i.e. 189 GB/s.
(The brief's "189 GB/s" is this figure; the 189 tok/s on the model page is the 4-user MTP total.)
At 180–190 GB/s, 5.4 GB/token gives a ceiling of about **33–35 tok/s** at depth 0 without drafting.
Launch count matters: 40 blocks × ~12 kernels ≈ 500 launches per token; at ~5 µs each that is 2.5 ms (~8%),
so graph capture or fusion is needed to approach the ceiling.

## 6. Kernels

| Op | Plan | Source to copy or adapt |
|---|---|---|
| Wide read + RMSNorm (1 or 2 reads), write + read fused | new, small | — |
| MXFP8 GEMV (decode) | new: E4M3 → f32 in registers, UE8M0 scale per 32 | pattern of gufo's Q8_0 GEMV |
| Q8_0 GEMV / GEMM | reuse | `src/families/qwen/kernels/gemv_quant.hip`, `prefill_quant_gemm.hip` |
| BF16 GEMV fp32-accum (router, decay/beta, weights_proj) | reuse/adapt | `ds41_v41.hip.cpp` `matmul_bf16_*` |
| Router sigmoid + bias top-10 of 512 + renorm | new | — |
| MXFP4 expert GEMV (decode), per-slot expert ids | adapt (ggml `block_mxfp4`, 17 B per 32) | `deepseek41flash/kernels/rocm/ds41_expert_gemv.hip.cpp` (MIT, ds4.c + ggml) |
| MXFP4 grouped GEMM (prefill) | adapt | `ds41_routed_f16.hip.cpp` / mmq |
| Clamped squared ReLU (+ weighted expert sum) | new, fused into expert down GEMV | — |
| Causal conv1d w4 + SiLU + L2 norm (decode/prefill) | adapt | `src/families/qwen/kernels/ssm*.hip` |
| GDP decode: decay + 3 Householder updates + read, rectangular 64×128 state | new, fused (stage 8 target) | `ssm_decode_recurrence.hip`, `deltanet_decode.hpp` |
| GDP prefill: chunked gated delta rule over 3× expanded steps | adapt | `ssm_recurrence.hip`, `prefill_ssm.hip` |
| Gated per-head RMSNorm | new, small | — |
| DSA KV FP8 write, sparse MQA decode (16 q heads, 1 KV head, 256 dim) | new | `ds41_v41.hip.cpp` attention kernels for structure |
| Indexer: FP8 q/k, scores, top-2048 | adapt (different dims, no compression) | `ds41_v41.hip.cpp` `indexer_score*`, `topk_kernel` |
| Prefill attention ≤ 2048 dense, beyond via top-k | adapt | `src/families/qwen/kernels/attention_*` |
| LM head Q8_0 GEMV fp32 out + sampling | reuse | qwen `gemv_quant`, `sample.hip` |

Extensions may include only `<gufo/ext/...>`: copied kernels go into the extension with their licence notices
(gufo, ds4.c and ggml are all MIT).

## 7. Loader and conversion

- Read `consolidated-*.safetensors` + `params.json` + `tekken.json` from a model directory (`--model <dir>`,
  probed by `params.json` with `hybrid_layer_pattern`, `gdp`, `dsa`, `moe.experts_fake_quant == "mxfp4"`).
- First load converts and writes `cache/<sha of index.json + converter version>/`: MXFP4 experts repacked to
  `block_mxfp4` (verify nibble order and the E8M0 meaning against the reference dequant), MXFP8 from BF16 +
  `qscale_weight`, Q8_0 for unscaled matrices, BF16 copies of the rest. Later loads map the cache.
- Merge per-layer tensors the way the reference does (wqkv_gate = wq|wk|wv|wo_gate, w_decay|w_beta, conv q|k|v)
  so one GEMV reads the input once.

## 8. Tokenizer, template, reasoning, tools

- `tekken.json` v15: 1000 special tokens + 261,144 BPE ranks (tiktoken-style byte BPE), with its own split regex.
  Port to C++; test token-for-token against `mistral-common` on a corpus that includes the special tokens,
  Unicode and long digits.
- Chat framing, `[SYSTEM_PROMPT]`, `[INST]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]name[ARGS]{json}`, `[TOOL_RESULTS]`,
  `[THINK]…[/THINK]`, `[MODEL_SETTINGS]{"reasoning_effort": …}[/MODEL_SETTINGS]` (`model_settings_builder`:
  `reasoning_effort` low/high/max, default high): take the exact rendering from `mistral-common` (pin its
  version) and the reference's reasoning and tool parsers; golden tests against it.
- Register a `ToolDialect` for `[TOOL_CALLS]…[ARGS]…`; reasoning delimiters `[THINK]` / `[/THINK]`.

## 9. State, cache and speculative decoding

- Components: per DSA layer, append-row KV (FP8 K|V + scales) and indexer K rows; per GDP layer, private
  state (fp32 64×128×24) and conv state (3 rows × 16896 BF16); MTP KV rows.
- Rollback for MTP: keep per-draft-position GDP states (or recompute from conv inputs), as the reference does
  with one state slot per token in the window; DSA rows are append-only, so rollback is a length change.
- Cache identity: model files' digest, converter version, context size, KV format.

## 10. Test plan

1. **CPU reference (stage 3)**: PyTorch, one sublayer at a time over a fixed prompt, weights read per layer from
   the safetensors (MXFP4 dequantised per layer), precision mirroring Mistral's stack (BF16 activations, MXFP8
   fake-quant of activations where Mistral quantises them, fp32 GDP state, FP8 KV). Saves every block's
   streams, mixer and FFN outputs, router ids/weights, final logits. Also a "high precision" mode (no activation
   quantisation) to bracket the GPU result. Tokenizer checked against `mistral-common` token for token.
2. **Per-kernel (stage 5)**: each GPU kernel against the reference tensors of the same layer on real weights;
   report max abs, relative L2, cosine; router: identical top-10 ids (allow ties within 1e-6), weights within 1e-5.
3. **End to end (stage 6)**: greedy tokens equal to the reference for 64+ tokens on several prompts; logits KL;
   needle tests at 1K, 4K, 16K, 64K (DSA active past 2K); continuation, rollback, concurrency; OpenAI API,
   reasoning_effort low/high/max, tool calls.
4. **Benchmarks (stage 7)**: `gufo bench` prefill and decode at depths 0, 4K, 16K, 32K, 128K, 3 runs, medians.

## 11. Open questions

- Exact q scale in the GDP read (FLA default `1/sqrt(K)` assumed) and whether `use_qk_l2norm_in_kernel`
  normalises each Householder key: confirm with the reference kernels' code paths.
- MXFP4 nibble order and E8M0 convention of the packed experts.
- Indexer score details (relu placement, scale folding) and the FP8 KV-cache quantiser (scale floor, rounding).
- Whether the brief's 8-bit LM head and GDP projections keep greedy agreement; fall back to BF16 per tensor group if not.

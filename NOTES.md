# NemoChonk Nano → gufo port: working notes

Read this first in a new session. The task brief (stages 0–10, rules) came from the user on 2026-12-17.
Stop points that need the user's OK: after stage 0 and after stage 2.

## Layout
- `~/repos/chonk/ext/` — upstream clones, read only, gitignored:
  - `gufo` @ 4b866ba6 (version.txt 0.43.0)
  - `Mistral5-NemoChonk-Preview` @ 16916ca (the vLLM reference)
  - `lfm3-gufo-extension` @ 53d9249 (example extension)
  - `toolboxes` (gufo container images and host guide), shallow clone
- `~/repos/chonk/hf/` — HF metadata only (README, params.json, index.json, LICENSE), gitignored.
  HF revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 (lastModified 2026-12-17T16:29Z).
- Secondary reference (read only, never build or run): llama.cpp branch `xsn/nemochonk`
  (14e7c7adc, 2026-12-17), fetched as `origin/xsn/nemochonk` in `~/repos/llama.cpp`.
  Model file: `src/models/nemochonk.cpp`. Read it with `git show origin/xsn/nemochonk:<path>`.

## Box state
- llama-swap is a systemd user service (`llama-swap.service`, port 8081). Restart it to unload a
  resident model: `systemctl --user restart llama-swap.service`. Done 2026-12-17; frees ~99 GB GTT.
- Other gufo models on this box run from podman images `ghcr.io/gufo-org/toolboxes/gufo-runtime:{0.36.0,0.40.0}`
  (ROCm 10.1.0 inside). See `~/repos/llama-swap/config.yaml`.

## Stage 0 survey (2026-12-17)
| Item | Found | Needed | Status |
|---|---|---|---|
| Kernel | 7.1.8-1-cachyos | ≥ 6.18.4 | OK |
| linux-firmware | 20260622 (+ linux-firmware-amdgpu 20260622) | ≥ 20260110, not 20251125 | OK |
| BIOS GPU reserve | mem_info_vram_total = 512 MiB | 512 MiB | OK |
| GTT | 110.0 GiB (from `/etc/modprobe.d/ttm.conf: ttm pages_limit=28835840`; no amdgpu.gttsize) | amdgpu.gttsize=123835 ttm.pages_limit=31701760 (MemTotal 131001828 kB = 127931 MiB) | CHANGE |
| Memlock | `ulimit -l` 8192 KiB; systemd user DefaultLimitMEMLOCK=8 MiB; only @realtime unlimited | unlimited | CHANGE |
| ROCm (host) | pacman says 7.2.4, but `/opt/rocm` is gone (`pacman -Qk rocm-llvm`: 8015/8028 files missing). A 7.2.4 copy is at `~/opt/rocm` (used by libosmos) | gufo pins ROCm 10.1.0 (Nix / containers) | build in a container |
| Nix / jj / rust | not installed | Nix is gufo's build path | use the gufo-dev image instead |
| Free disk | 362 GB on /home | ~63 GB checkpoint + ~60 GB converted cache | OK |
| Power | platform_profile=performance; tuned daemon not running (preset accelerator-performance); dpm auto | toolboxes guide suggests tuned throughput-performance | optional |
| IOMMU | enabled (ivhd0) | leave as is | OK |
| NPU | accel0 opens via XRT, fw 1.1.2.65 | not needed | OK |
| Bootloader | limine (`/etc/default/limine`, `KERNEL_CMDLINE[default]+=`) | | |

`gufo diagnose` (runtime 0.40.0 container): all PASS except the GTT WARN with the same recommended values.

### Proposed host changes (each needs the user's OK / sudo)
1. Kernel params, add to `/etc/default/limine` KERNEL_CMDLINE: `amdgpu.gttsize=123835 ttm.pages_limit=31701760`,
   and update or remove `/etc/modprobe.d/ttm.conf` so it doesn't conflict (currently pages_limit=28835840); then
   `sudo limine-update` (CachyOS) and reboot.
2. `/etc/security/limits.d/99-gufo.conf`: `dan soft memlock unlimited` / `dan hard memlock unlimited`
   (and `LimitMEMLOCK=infinity` on the eventual systemd user service). Log out/in or reboot.
3. Optional: `sudo systemctl enable --now tuned && sudo tuned-adm profile throughput-performance`.
4. Build toolchain: pull `ghcr.io/gufo-org/toolboxes/gufo-dev:edge` (6.6 GB compressed; >5 GB so ask), which
   has the pinned ROCm 10.1 / GCC toolchain, and build gufo + the extension inside it with podman. No sudo.
   Alternative: install Nix (needs sudo).
5. Checkpoint download: 63.29 GB (4 shards 20.0+20.0+20.0+3.3 GB, tekken.json 33.5 MB). Ask before.
   Stage 2 design can proceed from safetensors headers via HTTP range requests without downloading.

## Model facts so far (params.json)
- dim 3072, 72 sublayers, pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
  (M=GDP ×32, E=MoE ×28, *=DSA attention ×8, -=dense FFN ×4). Matches the brief.
- Attention: 16 q heads × 256, 1 kv head, NoPE. DSA indexer 4 heads × 128, topk 2048, fp8 indexer, fp8 kv cache.
  `dsa.sharing` string has "full" at some positions: need to read what it means in the reference.
- MoE: 512 experts, top 10 + 1 shared, latent 768 (latent RMSNorm), hidden 4096, routed_scale 3.16,
  NORMALIZED_SIGMOID, bias in score space, `shortcut_moe_pos1: true` (read reference), experts MXFP4 packed.
- Non-expert weights: fp8_e4m3, block 1×32, UE8M0 scales (MXFP8): use as is for the 8-bit path.
- GDP: 24 qk / 24 v heads, qk 128, v 64, conv 4, output_gate mamba2, decay softplus, 3 Householder updates.
- Wide residual: 3 streams, write_init 0.01, retention init 0.999, max_forget 0.1.
- squared_relu with tanh clamp 16; unembedding logits in fp32; vocab 262144; untied embeddings.
- MTP: 1 layer, depth 3, MoE, DSA (not fp8 kv), target_activation_layers -1.

### User decisions on stage 0 (2026-12-17)
- No reboot / no host changes for now.
- GTT: leave at 110 GiB. `amdgpu.gttsize` doesn't exist on this kernel (no file in /sys/module/amdgpu/parameters);
  the limit comes from `/etc/modprobe.d/ttm.conf`. 110 GiB is enough for ~65 GB weights + caches.
- Memlock: leave at 8 MiB. Rootless podman clamps `--ulimit memlock=-1` to the host hard limit (checked:
  containers get 8192 KiB), so existing gufo models already run this way. Revisit only if we see multi-second
  GPU stalls or noisy timings; the fix is limits.d + re-login, no reboot.
- Power: leave as is.

## Stage 1 progress (2026-12-17)
- User approved: gufo-dev:edge pull (done, 6.6 GB; gufo 3803461 inside) and the checkpoint download
  (running: `weights/`, curl -C - resumable, expected SHA-256 in `weights/SHA256SUMS`, HF rev 9cd610c).
- gufo-dev image can't build gufo 4b866ba: no Rust/cargo, no pkg-config, no ICU/OpenSSL/WebP headers. Its gufo has
  no SDK, and gufo-runtime:0.40.0 has no compilers, so the module route doesn't work either.
- Working route (no sudo, host untouched): Nix in rootless podman, `tools/nixc.sh '<cmd>'`
  (image docker.io/nixos/nix, persistent volume `chonk-nix` at /nix, chonk tree at /work, GPU devices passed).
  Dry runs at 4b866ba: `.#default` is fully cached (562 MiB); `.#devShells.x86_64-linux.default` = 630 paths,
  **8.5 GiB download / 23.8 GiB unpacked**, 13 small derivations built. Needs the user's OK (>5 GB).
- Box speed check: gufo's figure is Qwen4-35B-A3B UD-Q4_K_XL AR decode 60.3 tok/s = 189 GB/s
  (docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md). Local Qwen files are not the pinned ones (local Flash-Next
  UD-Q4_K_XL is an older revision with other sizes; local Qwen4 is ukisai Swift Q8_0). Matching needs the pinned
  36.2 GB download, or use tools/bench/gfx1151_peak.hip for a bandwidth ceiling instead.

- User 2026-12-17: skip the Qwen4 speed check; use gufo's bandwidth tool. Rust may be installed with sudo.
- Bandwidth (tools/bench/gfx1151_peak.hip, hipcc ROCm 10.1 from gufo-dev:edge, `-O3 --offload-arch=gfx1151`):
  DRAM read 240.85 GB/s, write 221.23, copy 210.13; WMMA int8 57.19 TOPS, bf16 54.56 TFLOPS, fp32 FMA 22.05 TFLOPS.
  Output in bench/gfx1151_peak.txt. 5.4 GB/token → 44.6 tok/s at peak read; ~35 at gufo's achieved 189 GB/s.
- Host build is not just Rust: host ROCm 7.2.4 with /opt/rocm files gone, repo has ROCm 10.2, rocwmma missing,
  and the system is behind the repos (openssl 3.6.3 installed vs 4.1.1), so ROCm 10.2 means a full -Syu.

- User chose the podman route ("Fine, do it in podman"). devShell fetched into `chonk-nix` (27 GB volume):
  cmake 4.4.4, ninja 1.13.2, GCC 16.2.0, rustc 1.100.1, hipcc (clr 10.1, HIP 7.16).
- Checkpoint: all 4 shards + tekken.json pass `sha256sum -c SHA256SUMS` (63.28 GB).
- gufo 4b866ba built in the container (586 steps, exit 0):
  `tools/nixc.sh 'cd /work/ext/gufo && nix develop .#default -c sh -c "cmake --preset release && cmake --build --preset release --parallel 28"'`
  Binary `ext/gufo/build/release/gufo` (runs inside the container; /nix is the volume). Extension API 0.3.113.
- `gufo diagnose` (in container): PASS platform/system/cpu/memory/gpu (gfx1151)/toolchain (ROCm 10.1.0);
  WARN gtt 110 GiB (user: leave it), WARN npu (XRT can't open it; unused), WARN rdma (no libibverbs; unused).

## Stage 2
- DESIGN.md drafted (commit 89c6931). User: "I'm not checking the design files, I trust you" -> proceed.

## Stage 3 (CPU reference, ref/nemochonk_ref.py)
- Checkpoint naming: `layers.N` is the sublayer index of the pattern, but an `E` FFN's tensors are stored under its
  **mixer's** index (layers.6, 8, ... are absent); `-` dense FFNs keep their own index. Mistral's loader maps every
  sublayer index to its block (`blocks_of_sublayers`), so both work there.
- First run, mistral mode, chat "How many primes are there below 100?" effort low, 24 prompt tokens, 8 threads:
  prefill 32 s, ~3.7 s/token. Greedy: `[THINK]I need to respond with the count of primes below 100. Should be
  accurate: 25 primes. Could list` -> coherent and correct; validates block structure, GDP, MoE, MXFP4, residuals.
  Saved as ref/out/primes_low/result.pt (ref/out is not committed; regenerate with the command in the log).

- hi mode (no activation/KV/indexer quant), same prompt: identical 24-token greedy; last-prompt-position logits
  max |diff| 1.88, rms 0.26, KL 3.5e-7 (position predicts [THINK] with ~certainty, so weak bracket).
- DSA check: `ref/make_needle.py --tokens 3000` -> ref/goldens/needle3k.txt (code JESH96 at depth 0.3), 2993 prompt
  tokens, effort low, 16 threads: prefill 99.5 s; greedy `[THINK]I'll respond with the code only. User explicitly
  includes secret access code JESH96. I'll output. No issue.[/THINK]JESH96</s>` -> correct past the 2048 top-k.

## Stage 4/5 progress (2026-12-17)
- Extension at `nemochonk/` (built with `-DGUFO_EXTENSION_DIRS=/work/nemochonk -DGUFO_EXTENSIONS=nemochonk`, dev
  build dir `build/nc`, RelWithDebInfo, BUILD_TESTING=ON):
  `tools/nixc.sh 'cd /work/ext/gufo && nix develop .#default -c sh -c "cmake -S . -B /work/build/nc -G Ninja
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENGINE_ENABLE_HIP=ON -DBUILD_TESTING=ON -DGUFO_EXTENSION_DIRS=/work/nemochonk
  -DGUFO_EXTENSIONS=nemochonk && cmake --build /work/build/nc --target gufo nemochonk_probe nemochonk_format_test"'`
- Tokenizer (ICU regex; `\s` rewritten to `\p{White_Space}` as tiktoken/fancy-regex) and v15 chat format in C++:
  `nemochonk_format_test` passes 250/250 + 235/235 hard text goldens and 14/14 chat goldens (system, multi-turn,
  thinking, merged users, tools, parallel tool calls reordered, prefix) from mistral-common 2.0.0rc1.
- `gufo diagnose` lists `provider nemochonk: available`; `gufo prompt --model weights` reaches the provider.
- MXFP8: the checkpoint's BF16 weights are **not** on the FP8 grid (94% of elements move, 2.7% rel. error on
  shared w1); Mistral's loader quantises them at load and so do we (same RNE E4M3 of w/qscale). "Exact" in
  DESIGN.md was wrong.
- Engine v0 (`nemochonk/src/engine.cpp`, `src/hip/ops.hip`): simple wave-per-row GEMVs (BF16/Q8_0/MXFP8/MXFP4,
  up to 8 tokens), fused MXFP8 activation fake-quant and squared-ReLU epilogues, GDP conv + sequential
  recurrence, router, expert combine, DSA indexer + radix top-k + split attention. Prefill = the same kernels in
  chunks of 8 tokens.
- Bug found: DeviceAlloc's hipMemset raced the weight uploader's copies (small tensors zeroed). Fixed with a sync.
- Load: 54.0 GB in 20.5 s (warm page cache). MXFP8 conversion on the fly; no disk cache yet (not needed for speed).
- `nemochonk_probe` on the 24-token primes prompt (compare `ref/compare_dumps.py ref/out/primes_dump DIR 24`):
  | weights | prefill | decode | greedy vs reference (24 tokens) | final streams rel / cos |
  |---|---|---|---|---|
  | Q8_0 GDP + head (default) | 41 tok/s | 22.9 tok/s | first 2 equal, then the runner-up at a 0.16-logit near-tie | 7.5e-2 / 0.9972 |
  | BF16 GDP + head (Mistral) | 39 tok/s | 18.6 tok/s | **24/24 equal** | 8.1e-2 / 0.9967 |
  Block errors: 0.4-1% at block 0-2, DSA blocks ~3-8% on mixer output, router ids 93-99% equal. Errors grow
  through the FP8 activation quantisation in both modes, so they are mostly not the Q8_0 deviation.
- GPU 3K needle (`build/needle3k.tok`, 2993 tokens, effort low): **both modes reproduce the reference's 31-token
  greedy output exactly** (`...[/THINK]JESH96</s>`), so DSA top-k past 2048 works on GPU.
  Q8_0: prefill 72.1 s (41.5 tok/s), decode 23.26 tok/s. BF16 GDP/head: prefill 74.9 s, decode 18.88 tok/s.

## Stage 6 start: gufo runner (2026-12-17)
- `nemochonk/src/runner.cpp` (TextModelRunner), `continuation.cpp` (component cache adapter, adapted from LFM3:
  private GDP state + frontier streams, DSA K/V/indexer codes and scales as append rows), `tool_dialect.cpp` +
  `tool_scan.hpp` (vendored loom JSON-call scanner). Engine gained a frontier (last token's streams), lazy
  `ReadLogits`, `Reset`, restore hooks; every Forward synchronises so the cache can copy on its own streams.
- Reasoning: v15 `[THINK]..[/THINK]` opened by the model -> `InitialOutputState::kAuto` (kContent leaves it in content).
  Effort: minimal/low->low, medium/high->high, xhigh/max->max; reasoning off -> low (v15 has no off).
- Tool calls: the host requires a '<' in call markers and a non-empty close literal. [TOOL_CALLS] is spelled
  `<[TOOL_CALLS]>`; while a call is open, `<SPECIAL_999>` (spelled `</s>`) takes EOS's logit and `<SPECIAL_998>`
  (`</s><[TOOL_CALLS]>`) takes [TOOL_CALLS]'s, originals masked; Advance feeds the original ids, so the model sees
  Mistral's sequence and the distribution is unchanged.
- Default context 256K when `-c` is not given (DSA rows ~5.3 KB/token/session). `NEMOCHONK_BF16=1` = BF16 GDP + head
  (temporary switch until the quality comparison sets the default).
- `ref/api_test.py` against `gufo serve llm -m /work/weights -c 16384 -i 127.0.0.1 -p 8080 -j 1` (inside the container),
  BF16 mode, greedy: **5/5** (primes low/high -> "25" with reasoning split; get_weather call {"city":"Paris","unit":"c"};
  tool result -> "It's currently 17°C and rainy in Paris"; streaming). API decode 19.3 tok/s, prefill ~40 tok/s.
- Format goldens still 250/250 + 14/14 after the changes; probe greedy still 24/24 vs reference (BF16).
- Shared prefix: PreparePrompt sets shared_prefix_tokens to the first [MODEL_SETTINGS] (BOS + system + tools); gufo
  only plans such branch checkpoints at >= 512 tokens (retention.cpp).
- `ref/cache_test.py` (serve -j 2, BF16, greedy, ~630-token system prompt): **10/10** cached answers equal cold
  answers: repeat (632/632 cached), other question after another conversation (609 restored from the system
  checkpoint + 28 prefilled), repeat after other, multi-turn (632 restored + 20), 3 concurrent repeats, 3 concurrent
  fresh prompts. No WARN/ERROR in the server log.

## Prefill GEMMs (2026-12-17)
- `ops.hip` Gemm: WMMA bf16 16x16x16 (a = activations, b = weights decoded in registers: FP8/FP4 with the E8M0
  scale folded exactly, Q8_0 as int8 with the f16 scale applied per 32-group in f32), dense tile 64 tokens x 128
  channels (4 waves), experts: ExpertPlan (one block: count, work items of <= 32 slots, scatter) + grouped tile
  32 slots x 256 channels. ActQuant = the MXFP8 fake quant as a separate exact pass. Engine passes up to 1024 tokens;
  <= 8 tokens keep the GEMV kernels. Runner/adapter prefill pass 1024.
- Primes (24 tok, one 24-token pass, BF16): greedy 24/24 = reference; block errors as before (final streams rel
  5.4e-2 / cos 0.99855, router ids 95-99% equal).
- 3K needle (2993 tok, 1024-token passes): **both modes = reference's 31-token greedy** (JESH96). Prefill
  BF16 8.30 s = **361 tok/s**, Q8_0 7.91 s = **378 tok/s** (was ~41). Decode unchanged (18.9 / 23.4 tok/s).
- api_test 5/5 and cache_test 10/10 again on the new path, no WARN/ERROR.
- Known limit: DSA in prefill is still a per-token loop (indexer scores + top-k + attention per query). Past 2048
  tokens each query scans all indexer keys: fine at 4K, far too slow for 64K. Next: batched indexer scores (WMMA)
  + batched top-k + batched sparse attention.

## Needles through gufo serve (2026-12-17, BF16 mode, greedy, effort low, cache off)
`ref/needle_test.py` (make_needle.py's haystack; sizes estimated, prompt_tokens reported by the server):
| prompt tokens | depths | result | prefill tok/s | decode tok/s |
|---|---|---|---|---|
| ~808 | 0.1/0.5/0.9 | 3/3 | 358-364 | 19.1 |
| ~3,337 | 0.1/0.5/0.9 | 3/3 | 341 | 18.8 |
| ~6,690 | 0.1/0.5/0.9 | 3/3 | 319 | 18.6 |
| ~16,870 | 0.1/0.5/0.9 | 3/3 | 279 | 17.9 |
| 69,371 | 0.5 | 1/1 | 125 (557 s) | 15.8 |
Long-context prefill and decode both pay for the per-query indexer scan over all keys (8 layers x ctx x 128 B).

## Quality: Q8_0 vs BF16 GDP/head (2026-12-18)
Teacher-forced logits on the decode path (`nemochonk_probe --text-file build/quality.txt --teacher F`; corpus =
3 KB of the reference README + 2.5 KB of ref/nemochonk_ref.py, 1579 tokens), CPU reference logits for the first
400 (`nemochonk_ref.py --tokens-file --max-tokens 400 --save-logits`, 82 s), `ref/kl_compare.py P Q`:
| P vs Q (positions) | KL mean | KL p99 | top-1 agree |
|---|---|---|---|
| CPU ref vs GPU BF16 (400) | 0.0058 | 0.081 | 98.0% |
| CPU ref vs GPU Q8_0 (400) | 0.0052 | 0.057 | 98.0% |
| CPU ref vs GPU Q8_0 GDP + BF16 head (400) | 0.0053 | 0.056 | 97.75% |
| GPU BF16 vs GPU Q8_0 (400) | 0.0046 | 0.051 | 98.0% |
| GPU BF16 vs GPU Q8_0 (1579) | 0.0070 | 0.065 | 96.8% |
Q8_0 is as close to the reference as our BF16 path; the floor comes from MXFP8 activation rounding amplifying any
difference. **Decision: Q8_0 GDP + head stays the default** (the brief's "other large matrices 8-bit"; decode
23.4 vs 18.9 tok/s). BF16 stays available (`NEMOCHONK_BF16=1`, probe --gdp-bf16 --head-bf16) for reference checks.

## Decode GEMV + fusion (2026-12-18, commits 07b452d, 81f4452, 17c5d2e)
- GEMV rewrite: act-quant once into scratch (`GemvArgs::xq`), raw weight loads in flight, R rows/wave,
  U groups in flight, S waves/row (split-K for few long rows). Old kernel kept: `NEMOCHONK_GEMV_REF=1`.
  Bench `nemochonk_gemv_bench` (bit-exact vs reference except split-K rel 1e-7), GB/s ref -> new:
  dense w2 131->228, shared w2 90->209, expert e1 102->219, e2 124->202, DSA qkv 158->210, head/qkvz 232/228 (cap).
- WideStep = residual write + next block's reads in one launch (FFN input quantised in-step), GemvPair for
  qkvz+db and gate+down. Decode Q8 (24-tok primes, 128 gen): 23.4 -> 31.2 -> 33.4 tok/s.
- **Lesson:** HIP `__fadd_rn/__fmul_rn` are inline and still get FMA-contracted. WideStep vs WideWrite differed
  in contraction order and flipped a near-tie (BF16 primes token 2). Any kernel that must match another
  bit-for-bit uses `#pragma clang fp contract(off)` + plain arithmetic. Same bug later in the indexer emit pass.

## Batched DSA (2026-12-18, commit 8443d41)
- `IndexerTopK`: WMMA f16 scores (128 keys x 16 tokens per block, q16 copy of the E4M3 query), radix top-k:
  4 histogram passes (8 bits each) + select, then emit + compact (sorted ascending, ties to lowest index).
  `nemochonk_gemv_bench --idx T pos0` checks vs scalar IndexerScores: 0 wrong picks. 0.23 ms (T=40, 6K),
  7.24 ms (T=1024, 20K), 0.48 ms (T=1, 65K) per layer call.
- `AttentionRows`: all T rows in one launch, 16 chunks per row, K/V FP8 decode shared by all 16 heads.
- Probe (Q8): 3K prefill 377 -> 495 tok/s; 16.9K 279 -> 508; 70.5K 125 -> 492 (143 s). Decode 16.9K
  17.9 -> 31.3, 70.5K 15.8 -> 28.6 tok/s.
- Server needles (Q8, default): 16.9K depths 0.1/0.5/0.9 3/3 (prefill 487-489, decode 32.6), 69.4K depth 0.5
  1/1 (prefill 464, decode 29.8). BF16 primes 24/24.
- Linked-list chat check (default sampling, no effort): 414 reasoning + 221 content tokens at 34 tok/s;
  terse reasoning, correct clean answer (build/linkedlist.txt).

## Reference port (boomskats/gufochonk, ext/refs/gufochonk, read only; uses ggml so not adoptable)
At 30.6K: prefill 597 tok/s, decode 26.4 (trunk) / 41.4 (MTP-3, 57% accept). Ideas for our MTP: KV-only MTP
prefill, GDP rollback snapshots written by the recurrence kernel at token boundaries, one graph per verify length.

## 16K prefill profile before batched DSA (56 s): expert GEMM FP4 13.2 s (13.9 ms/call, ~4.6 TFLOPS),
attention 11.9, indexer 9.6, Q8 GEMM 6.9, FP8 GEMM 5.8, top-k 3.3, GDP recurrence 2.2.

## Prefill rework (2026-12-18, commits 9ebb84b, 330ee28, d281fd5, 5894836)
Measured with `build/prof.sh hay65k.txt` (probe, 70,490-token prompt, rocprofv3 kernel stats) unless noted.
- **Tile GEMM** (`TileGemmKernel`): block decodes a 32-wide weight slab into LDS once (FP4 via v_perm tables with
  the E8M0 scale on a per-group partial accumulator, Q8 the same; FP8/BF16 folded exactly), next P=4 groups of
  raw loads in flight in a register ring. Lessons: (1) `__syncthreads()` emits `s_waitcnt vmcnt(0)` and kills any
  prefetch: use `LdsBarrier()` (lgkmcnt(0) + s_barrier). (2) arrays of HIP `uint4` are not SROA'd (scratch): use
  `ext_vector_type`. (3) the refill must be branch-free (clamped group index) or the waitcnt merge goes
  conservative; codegen was fragile (2x swings from unrelated edits) until this. Old kernel: `GemmReference`,
  `NEMOCHONK_GEMM_REF=1`. Bench: `nemochonk_gemv_bench --gemm T skew [--only name]` (TILED=1 for experts).
  Dense 20-30 TFLOPS (3-4x old), bit-exact vs old; experts e1/e2 2.6x/3.2x (rel 1e-6, scale order).
- Dense grid in bands of 8 row tiles (A stays cached at T=4096); expert grid column-tile fastest.
- **Pass 4096** tokens (engine `PassTokens()`, `NEMOCHONK_PASS`; adapter `kPrefillPass`). Scratch ~2 GB.
- **AttnWmmaKernel**: one 4-wave block per row, 64-key chunks, online softmax, QK and PV on WMMA (P as bf16
  hi+lo). Rows >= 64 (`NEMOCHONK_ATTN=chunks|wmma` forces). `--attn T pos0`: T=4096 at 66K 146 -> 21 ms.
- **GDP prefill**: GdpPrepKernel (parallel per token/head) + GdpRowsKernel (one wave per 8 state rows), bit-identical
  to the old recurrence. 9.5 s -> 3.9 s at 70K. `NEMOCHONK_GDP_ROWS_FROM` (default 16 tokens).
- **Indexer stored scores** for T <= 64 (decode): scores once into [T][capacity], radix passes over the buffer.
  T=1: 65K 0.49 -> 0.11 ms, 300K 2.46 -> 0.33 ms per layer. `NEMOCHONK_IDX_STORED=0` disables.
- Results (probe, Q8 default):
| prompt | prefill before today | now | decode at depth before | now |
|---|---|---|---|---|
| 3K | 495 tok/s | 1273 tok/s | 32.8 | 32.7 |
| 16.9K | 508 | ~1050 | 31.3 | 31.1 |
| 70.5K | 492 (143 s) | 1263 (55.8 s) | 28.6 | 31.2 |
- Server (`build/serve_run.sh`): api_test 5/5, cache_test 10/10, needles 16K and 64K (depths 0.1/0.5/0.9) pass
  at pass 4096 + WMMA attention (server prefill 964 tok/s at 69K before the GDP change). BF16 primes 24/24 after each
  step (also with WMMA attention forced), 3K needle correct.
- 70K profile now (58 s): expert GEMM 16.8 s, Q8 GEMM 11.3, FP8 GEMM 7.8, indexer 5 passes 7.2 (grows with
  depth^2), GDP 3.9, attention 2.9, WideStep 1.8, ActQuant 1.8, GdpConv 1.4.
- Tiled expert layout (bench only): e2 2x faster; needs loader conversion + a lane-per-column decode GEMV.

## Context default 512K (2026-12-18, commit 5c49485)
- `kDefaultContext = 524288` (runner.cpp). Server needles 128K (139.7K prompt tokens) depth 0.1 and 0.5 pass:
  prefill 1113-1117 tok/s, decode 31.9 tok/s, no WARN/ERROR.

## MTP speculative decoding (2026-12-18, commits 010737b, c2d6795, 5b9b419)
- MTP layer (`mtp_layers.0` + `mtp_linear`, norms e/h/out): x = linear([norm_e(emb(tok)), norm_h(h)]) (FP8),
  DSA attention (own KV/indexer rows; FP8 KV like the trunk, the checkpoint says bf16: drafts only), shortcut MoE
  (routed on shortcut_norm(x), shared on ffn_norm(x + attn)), h' = mtp_norm(sum); logits from the LM head.
  Trunk hidden h = final_norm(readout) (HF). Depth recurrence feeds h' back (as the reference port).
- **MTP rows indexed by token**: row r = (token r, trunk hidden r-1). Every Forward writes rows pos0..pos0+T-1
  (KV-only pass: linear, attn_norm, wqkv, K/V store, indexer key) so rows are final once written, like DSA rows:
  the cache adapter treats them as one more DSA slot (`Engine::DsaSlots()`), state_abi `nemochonk-v2`, engine
  identity `mtp=rows`. Row 0 has a zero hidden (no training analogue; harmless for drafts). Prefill cost +1.2%.
- `Engine::Draft` (n<=3 steps; greedy argmax on device, or a host pick callback for sampling), `Verify` (T<=4 rows,
  GEMV path, logits of every row, GDP state history per token: `GdpArgs::hist`, conv inputs `GdpConv(..., hist)`),
  `Commit(accepted)` (copies the accepted GDP/conv state back, frontier = that row's streams).
- GEMV launch: u/s (summation order) now follow the one-token rule for any T, so verify rows match decode bit for
  bit (before: greedy drift at token 21). Also made T=4 verify faster (s=4 split for few long rows).
- Runner `DecodeStep`: works on a copy of the sampler (host Accepts the returned tokens; publish via
  CopyDrawStateFrom), greedy = exact match, sampled = standard speculative acceptance (q from the unconstrained
  draft sampler, residual via DeferSample). Ends the step after `[TOOL_CALLS]` (in-call framing) or EOS. On by
  default (3 drafts); `--speculative off` or `NEMOCHONK_MTP=0` disables; `--speculative mtp --max-draft N` 1..3.
- Drafts use an MXFP4 copy of the LM head (`Loader::Fp4Matrix`, best of two pow2 scales per 32): draft 14.1 ->
  8.6 ms per round, acceptance unchanged. `NEMOCHONK_MTP_HEAD=trunk` uses the Q8 head.
- **Prompt passes on prefill kernels at any T** (`Engine::Prefill`, runner Prefill): a cached prefix + short tail
  ran the tail on decode kernels (GEMV/chunked attention), which round differently: cache_test fell to 6/10
  (also with MTP off; bisected with `--first-chunk N` in the probe, build/split2.sh). Now any split = one pass.
- Results (probe greedy, `build/mtp_test.sh`, `build/deep_mtp.sh`; tokens identical to plain greedy in all):
| prompt | no MTP | MTP 3 drafts | acceptance | tokens/round | draft / verify ms per round |
|---|---|---|---|---|---|
| 24-token primes, 128 tok | 33.1 tok/s | 55.2 tok/s | 65.9% | 2.98 | 8.6 / 43.2 |
| 70.5K haystack, 128 tok | 31.2 | 42.6 | 48.1% | 2.46 | 9.4 / 45.7 |
- Server with MTP (sampled defaults where not greedy): api_test 5/5, cache_test 10/10, 16K needle ok (decode
  44.1 tok/s), sampled prompts coherent at 37-44 tok/s overall. Drafts 1/2/3 at short context (before the head
  change): 42.4 / 47.1 / 47.1 tok/s.
- Profile (build/prof_mtp.sh): verify T=4 is weight-bandwidth bound (experts read 4x: e1+e2 ~0.49 ms/layer vs
  0.16 at T=1); ~10% of decode wall time is GPU idle between launches (~750 launches/token).

## Stage 7 baselines (2026-12-18, commit 5b9b419 build; `ref/bench_depth.py` via `build/baseline.sh`)
Server, greedy, effort low, cache off, 256-token replies to a coding request after C++ source context (gufo src),
3 runs, medians. Prefill includes the whole prompt; decode is the server's completion tok/s.
| depth (prompt tokens) | prefill tok/s | decode MTP-3 | decode no MTP |
|---|---|---|---|
| 0 (60) | 278 | 45.9 | 34.6 |
| 4K (4,128) | 1,375 | 46.0 | 33.7 |
| 16K (15,933) | 1,381 | 45.0 | 33.5 |
| 32K (31,862) | 1,331 | 44.2 | 33.1 |
| 128K (132,201) | 1,125 | 42.7 | 32.0 |
(no-MTP prefill: 274 / 1,370 / 1,385 / 1,342 / 1,131: the MTP row pass costs <1%.)

## Decision 2026-12-18: keep 8-bit quality (user). Lossy speed-ups deliberately not taken
Decode reads ~5.5 GB of weights per token (GDP qkvz Q8 1.9 GB, experts MXFP4 1.07, shared FP8 0.83, head Q8 0.8,
dense 0.3, DSA 0.23, latent 0.15, GDP wo 0.15, router 0.1): roof ~44 tok/s at 245 GB/s, we run ~33 (75%).
crucible-strix-halo (jaedync; its README, not reproduced here) reports 81.1/72.4 tok/s MTP-3 and 2,516 tok/s 16K
prefill for NemoChonk using: GDP inputs Q4, dense/shared/down Q5, GDP outputs + DSA Q6 (about half our bytes).
Not taken (quality): those formats; Q4/Q5 LM head for verification; FP8 KV kept (checkpoint MTP says bf16 -> ours
is FP8 for drafts only, verification unaffected). Also not taken: kernel params gttsize / ttm.pages_limit /
amd_iommu=off (user declined; not needed to fit).

## Lossless decode speed-ups still open (estimates, unmeasured)
1. Expert grouping in verify (T=4): read each distinct expert once for all rows (crucible: "4x fewer routed expert
   DRAM reads" with batching). Verify experts ~15.6 of ~44 ms per round.
2. Launch overhead: ~750 launches/token; GPU idle ~10-24% plain decode, ~7% with MTP (build/gaps.sh). HIP graphs
   need position-independent kernels (pos from device memory) or per-step graph update.
3. MTP loop: adaptive draft count from running acceptance; skip host round trip Draft->Verify when greedy
   (tokens device to device); multi-block argmax (136 us); one batched commit-copy kernel (64 memcpys now);
   tree/multi-candidate drafts. (Vocab-pruned draft head: DONE 7ea9c00, see below.)
4. GEMV efficiency: head GEMV 218 GB/s, qkvz pair ~213 GB/s, vs ~245 GB/s cold DRAM roof (crucible measures
   MALL 719 GB/s): ~10% possible.
5. Fusions: ActQuant into producers, GdpGateNorm into wo GEMV, router into gate GEMV epilogue.

## 1M context (user aim)
- Memory per session at 1M: DSA rows 8 trunk + 1 MTP slot x ~660 B/row = ~6 GB; scratch: indexer above/ties masks
  2 x T x ceil(ctx/32) x 4 B = 1 GB at T=4096, stored scores 64 x 1M x 4 B = 256 MB, candidates 128 MB.
- Time: indexer cost per row grows with depth (prefill per 4K chunk ~0.4 s indexer at 35K avg depth -> ~11 s at
  1M). Candidate path (5 -> 3 score passes) was exact but ~20% slower, so it was rejected (see below).
  The next lever is a faster score-pass kernel (bigger token tiles, q in LDS).
- Needles tested to 128K only; run 512K and 1M needles (prefill at 1M will be long: estimate first).

## Next step
User priority: long-context agent/coding sessions (tests from ~69K, sessions up to 500K).
1. Decode launch overhead: HIP graphs or fewer launches (~750 launches/token; ~4-5 ms idle per token/round).
2. MTP: adaptive draft count from running acceptance; argmax kernel (136 us, one block); skip the host round
   trip between Draft and Verify in greedy mode.
3. Prefill: indexer score-pass kernel for large T (dominant at 500K; candidate list tried, slower), tiled expert layout, GEMM tiles toward 35+ TFLOPS.
4. Stage 6 rest (effort max, quality report), stage 7 baselines (0/4K/16K/32K/128K, 3 runs), stage 10 service.

### Indexer candidate path (tried 2026-12-18, rejected)
A single pass that collects the keys tied on the 16-bit prefix into a list, then picks among them with two 8-bit digits; it falls back to the full passes on overflow.
It picked exactly the same tokens (0 differences in all 3 cases, including the forced-overflow case) but was slower:
4096@60K 114.7 vs 95.3 ms, 512@300K 99.1 vs 82.5 ms, 256@20K 2.6 vs 2.0 ms.
Reverted. The patch is kept at build/idx_cand_path.patch (gitignored).

### Expert grouping in verify (tried 2026-12-18, rejected)
- One block per distinct expert served all of that expert's verify slots, using `group_k` and wave ballots in GemvBody.
- Tokens were identical to plain greedy, and the outputs bit-identical in the bench (`--verify T share`).
- Real verify rounds (short prompt, 3 drafts) average 28 distinct experts per 40 slots.
- The ungrouped kernel already gets cache hits on repeated experts within a launch: 271 GB/s effective, above the DRAM roof.
- Bench at 25/40 distinct:
  - e1 (4096x768): grouped never faster; best 261 us vs 239 us ungrouped.
  - e2 (768x4096): best 225 us vs 245 us (R=1 U=4), ~0.6 ms per round over 28 layers.
- End to end, grouped verify+commit was 47.6 ms vs 43.0 ms per round.
- Also tried: decoding each weight group once for all T tokens (RawDecode + Dot32). It was slower: 44.6 vs 43.0 ms per round.
- Both reverted; the patch is at build/expert_group.patch.

### Draft head over a subset vocabulary (2026-12-18, commit 7ea9c00)
- Drafts score 32768 ids plus the session's context ids.
  - The 32768 are ranked by frequency over the gufo tree: `tools/draft_vocab.py` writes `nemochonk/src/draft_vocab.inc`.
  - Context ids are any id the session has run that isn't in the static set, up to 65536. Their rows are gathered from a full MXFP4 head copy (GemvArgs::row_ids).
- Verify still scores the full vocabulary, so output is unchanged. `NEMOCHONK_DRAFT_VOCAB=full` restores the full draft head.
- Static-subset coverage on held-out text: first-32K ids cover 85%; frequency-ranked 32K covers 99.6% of code and 97.8% of notes and model output.
- Without the context ids, 70K acceptance fell from 48.1% to 42.3%. With them it is unchanged.

| prompt | draft head | draft ms per round | acceptance | decode |
|---|---|---|---|---|
| short | full | 8.5 | 61.1% | 52.7 tok/s |
| short | subset | 3.6 | 61.1% | 57.8 tok/s |
| 70K | full | 9.2 | 48.1% | 42.7 tok/s |
| 70K | subset | 4.2 | 48.1% | 46.7 tok/s |

Tokens are identical to plain greedy in all four runs.
- Server: api_test 5/5, cache_test 10/10; sampled prompts coherent at 43-54 tok/s overall.
- Draft count at 70K (subset head):
  - 1 draft: 49.1 tok/s
  - 2 drafts: 51.7 tok/s
  - 3 drafts: 46.6 tok/s
  - Each extra verified row costs ~5 ms (verify+commit 35.5 / 40.6 / 45.9 ms for T = 2 / 3 / 4).
  - Next: draft 3, then verify only the prefix whose cumulative draft probability is >= NEMOCHONK_MTP_CONF.
- Thermal: the GPU reached 82 C / 118 W during back-to-back runs. A/B runs now interleave the variants and call
  build/cool.sh (wait until < 60 C, max 120 s) before each timed run.

### Confidence-based verify (2026-12-18, commit 5b8e37d)
- Draft returns each draft's probability under the draft head.
- Verify runs the longest prefix whose cumulative draft probability is >= NEMOCHONK_MTP_CONF (default 0.45).
- Default drafts changed from 3 to 2. Greedy probe results (tokens identical to plain greedy in every run):

| drafts : conf | short | 70K |
|---|---|---|
| 3:0 | 58.2 tok/s | 46.6 tok/s |
| 3:0.3 | 60.4 | 50.8 |
| 3:0.45 | 60.6 | 50.9 |
| 3:0.6 | 60.8 | 51.3 |
| 2:0 | 58.3 | 51.7 |
| 2:0.3 | 58.9 | 52.9 |
| 2:0.45 | 59.0 | 53.3 |

- Server: api_test 5/5, cache_test 10/10, sampled decode_tps 49-52, acceptance 75-83%.
- Where the verify time goes:
  - Each extra verified row costs ~5 ms. 4-token GEMVs run near 1-token bandwidth (qkvz q8 276 vs 266 us; shared w1 T4 183 GB/s).
  - The row cost is mostly the extra distinct experts (~7 per token x 3.3 MB x 28 layers ~ 2.7 ms), plus per-row attention, GDP state and logits.
  - MTP decode GPU idle is 8.0% (gaps.sh --mtp 2), the largest share ~1.5 ms per round around the logits copies and the host round trip.
- Possible next steps:
  - Device-side greedy verify when no logprobs are requested.
  - A conditional third draft (sync after draft 2, continue only if the cumulative probability is high).

### Long context: 549K needle (2026-12-18)
- Server -c 1048576, needle_test.py --sizes 500000 --depths 0.5: PASS, 548,947 prompt tokens.
- Prefill: 604 tok/s average, 15.2 min. Decode at that depth: 44.3 tok/s (MTP 2 drafts, conf 0.45).
- GPU during the prefill: peak 90 C, 119 W, clock 2.64-2.67 GHz (no real throttling). Log: build/thermal_512k.log.
- A 1M prompt is untested. Prefill slows with depth, so expect roughly 40+ min at 1M (estimate).

### Stage 10: deploy files (2026-12-18), not installed or enabled
- deploy/pin.sh: copies build/nc/gufo to dist/gufo (gitignored).
- deploy/nemochonk.sh: podman, nixos/nix with the chonk-nix volume read-only, weights read-only, host port 127.0.0.1:8095. CONTEXT defaults to 1048576.
- deploy/nemochonk.service: systemd user unit wrapping nemochonk.sh.
- deploy/llama-swap-nemochonk.yaml: an entry in the same style as the user's gufo flash entries.
- Tested: pin, then nemochonk.sh with CONTEXT=65536. /health returned 200 after ~28 s, ss shows 127.0.0.1:8095 only, chat completion OK, podman stop OK.
- Model id: NemoChonk-Nano-95B-A7B-Preview.

### llama-swap integration (2026-12-18, user-approved)
- Added `general-nemochonk-nano` to ~/repos/llama-swap/config.yaml: a models entry plus membership in the `llm` swap group. Backup: config.yaml.bak-20261218.
- It runs dist/gufo through podman with the chonk-nix volume read-only, host port 127.0.0.1:${PORT}, -c 1048576, -j 1.
- Restarted the llama-swap user service. First request: load plus answer in 27 s, decode 50 tok/s.
- To deploy a new build: deploy/pin.sh, then unload the model in llama-swap (curl 127.0.0.1:8080/unload).
- Before benchmarking from ~/repos/chonk, unload first (two copies would not fit in memory).

### Prefill at depth (2026-12-18)
- Indexer cost model (4 heads x 128 dims, top 2048).
  - Before: 5 radix passes that each recompute all T x ctx scores (about 9.5 TFLOPS effective).
  - Now: scores are computed once per block of rows into an f32 buffer, then the passes read that buffer.
  - The budget is NEMOCHONK_IDX_STORED_MB (default 2048), for the scores plus the tie list. At 1M context that gives 256 rows per block.
  - Selections are identical: checked with `gemv_bench --idx T pos0` and IDX_CMP_ROWS=rows, which compares exactly against the 5-pass path.
- Commits:
  - 1eddb13: blocked stored scores for all pass sizes (prompt passes included).
  - a257576: tie list after digit 0 (NEMOCHONK_IDX_LIST=0 disables).
  - 1fa4139: grid with row tiles fastest (keys read once per key tile).

| bench | before today | 1eddb13 (stored blocks) | a257576 (+ tie list) | 1fa4139 (+ grid swap) |
|---|---|---|---|---|
| 2048 x 900K | 883 ms | 386 ms | 349 ms | 330 ms |
| 2048 x 300K | ~270 ms | 122 ms | 131 ms | 111 ms |

  - With the grid swap, the 5-pass path itself drops 874 -> 582 ms at 2048 x 900K.
- Per 256-row block at 900K (random data, rocprof):

| step | time |
|---|---|
| scores | 20.2 ms |
| digit-0 histogram | 5 ms |
| list build | 7.7 ms |
| list passes (each) | 2.3 ms |
| compact | 2 ms |

  - The score kernel runs at about 11.7 TFLOPS; WMMA is only ~4.4 ms of its time, and FP8->f16 key conversion 1.3 ms. The rest is the per-element epilogue (relu, weight, 4-head sum, scattered stores of 0.92 GB). A rewrite could maybe reach 10-12 ms.
  - Tried without gain: DPP quad permutes for the head sum (no change); fusing the digit-0 histogram into the score kernel (slower).
- Experts in the tiled layout (17cc91f):
  - Prefill expert GEMM on a 16.9K prompt: 4.11 -> 3.41 s.
  - Decode GEMV for the tiled layout (lane = row) runs at the same speed as row-major.
- Prefill results:
  - Probe, 16.9K prompt: 1328 -> 1388 tok/s.
  - Probe, 262K C++ prompt (build/code250k.txt): 1073 tok/s at 1eddb13 (tie list off), 1097 with the tie list at a257576 (before tiled experts and the grid swap).
  - Server, 128K needle: prefill 1233 tok/s at 1eddb13.
- Where prefill time goes at shallow depth (16.9K prompt, kernel time):

| kernel | share |
|---|---|
| expert GEMM | 29% |
| Q8 GEMM (GDP) | 23%, ~27 TFLOPS |
| FP8 GEMM | 16% |
| GdpRows | 6% |
| attention | 5% |
| WideStep | 3.5% |
| ActQuant | 3.5% (could fuse into the GEMM A-load) |

  - Bigger passes help little: NEMOCHONK_PASS=16384 gives +3%.

### Depth results after the prefill work (2026-12-18)
- Server, 549K needle (548,947 tokens), passed:
  - Prefill 604 -> 868 tok/s (15.2 -> 10.5 min).
  - Decode 44.3 -> 38.3 tok/s, with the same draft stats (28/39 accepted, 27 rounds), so ~7 ms more per round.
- Probe, 524K C++ prompt (build/code520k.txt = code250k twice):
  - Prefill 922 tok/s.
  - Decode 53.7 tok/s (91% acceptance, flattering: the second half repeats the first). Verify+commit is 44.1 ms per round vs 38.5 at 70K; the +5.6 ms is the indexer at depth, as expected.
  - So the server's slower decode at 549K is server-side, ~5 ms per round, not the engine.
  - Suspect: the component cache capturing its 7.7 GB snapshot (cache_captured_capacity_bytes) while decode runs. OPEN.
- No decode regression from tiled experts or the tie list at 70K: verify+commit 38.2-38.5 ms per round in all variants.
- List build with per-wave reservation: 2048x900K 330 -> 317 ms.

### Crucible deep-dive (2026-12-18, v0.46.7 at ff99ea0; read only, nothing run from it)
Their headline 89.6 tok/s C=1 / 2,627 tok/s 16K prefill uses a lossy trunk (Q4 GDP inputs, Q5 dense/shared/down,
Q6 GDP out + DSA, Q6 head tail). Their own Q8_G64 build (v0.45.0) measured 34.4 AR / 50 MTP-3 tok/s and
1,097 tok/s 16K prefill; their exact (MXFP8 + BF16 Huffman) mode 26 AR / 29-31 MTP-3. We are at 52-59 (MTP) and
~1,440 at 16K, so their speed over ours is mostly the bit width. Lossless pieces worth taking:
1. Prompt lookup copy drafts (their --lookup 7: copy/edit 102 -> 177 tok/s). DONE here (below), with gufo's own
   PromptLookup (src/runtime/speculative/prompt_lookup.hpp, used by inkling2/loom).
2. Exact LM-head screening (kernels/head_screen.h): a Q4 copy of the head plus per-row radius
   ||W8 - Q4|| (+ rounding allowance); score all 262K rows in Q4, take exact Q8 scores of a few seeds (one per
   1024-ID shard) as a lower bound on the max, rescore exactly every row whose upper bound
   coarse + ||x||*radius reaches max - margin. Greedy: margin 0 (mean 31.8 survivors). Sampled with min_p:
   margin T*ln(min_p) (mean 586). Not exact for plain temperature without min_p/top_k or with penalties/logprobs.
   Our default sampling is T=1, min_p=0.005, so it applies to defaults. Saves ~0.4 GB of 0.86 GB head reads per
   verify (~2 ms/round, ~5%). NEXT.
3. Deeper MTP for greedy (their MTP-5 default at T=0, lead-based continuation). Our verify now allows 8 rows;
   re-sweep drafts 3-5 with the confidence rule.
4. Fused decode launches (664 -> 277), HIP-graph style. Their per-change gains ~+5-7%.
5. Tree drafts (one sibling leaf); complex with GDP state, small gain for sampled.
6. Lossless 2-bit UE8M0 expert scale packing: saves 1.9 GiB memory, ~0.8% bytes per token. Low priority.
7. MALL prefetch on a second stream (their lab test 1.15-1.21x on small-kernel chains, none at >= 4 MiB);
   non-temporal (slc/dlc) loads for streamed weights. Untested here.
Not applicable: Huffman BF16 (lossless vs BF16, larger than our Q8), their prefill panels (BF16 WMMA on 4-6 bit).

### Prompt lookup copy drafts (2026-12-18, commit 07c3926)
- Runner: history of run tokens (Prefill assigns it from the prompt; a full cache hit restores it from a
  PromptTokens prompt context; Advance / DecodeStep append). gufo PromptLookup: 12 matching tokens (greedy),
  24 and prompt-only source (sampled), 5 to resume an accepted copy. Copies stop at control tokens.
  Rows: 4, widening to 8 after a whole copy is kept; back-off 4..64 steps after a copy keeping < half.
  Sampled: point-mass proposal, accept with p(d), else residual sample (exact in distribution).
  NEMOCHONK_LOOKUP=0 disables. Engine::kMaxVerify 4 -> 8.
- Exactness: probe --mtp 3/5/7 with NEMOCHONK_MTP_CONF=0 (T up to 8) tokens identical to plain greedy;
  probe --lookup 7 identical (build/lookup_test.sh); server greedy reply identical (same sha) with lookup on/off.
- Probe, copy prompt (build/copy_prompt.txt), 400 tokens: MTP 66.5 -> 109.8 tok/s (339/339 copied kept,
  verify+commit 63.8 ms at T=8).
- Server, ref/copy_chat.py (rename a class in a 4.3 KB header, reasoning low):
  greedy 68.6 -> 106.4 tok/s (identical text); default sampled 61.4 -> 91.6-99.7 tok/s; T=0.7 98.1.
  Sampled rewrite checked: identical to the expected rename.
- Non-copy coding prompt (bench_depth, 2 runs x 2 interleaved): depth 0 52.3 -> 53.9, 16K 52.9 -> 54.5 tok/s.
- api_test 5/5, cache_test 10/10, no WARN/ERROR.
- MTP depth re-sweep with kMaxVerify 8 (probe, 70K haystack, 128 tokens, tokens identical in every run):
  2:0.45 56.5, 3:0.6 53.9, 4:0.6 52.9, 4:0.5 51.5, 5:0.6 51.4, 5:0.7 50.8 tok/s. Keep 2 drafts at 0.45
  (each extra MTP draft costs ~1.3 ms; rows past 3 rarely accepted). Short-prompt numbers lost (sed missing
  in the bare container: run scripts inside `nix develop`).

### Exact LM-head screening (2026-12-18, commit 47015af; after crucible's head_screen.h)
- gpu::HeadRadius (load): per vocab row 1.0005 |Q8 - MXFP4| + 0.0005 |Q8| (double), the MXFP4 copy being the
  draft path's full head (head_full), so no new weight memory (radius 1 MB, scratch 8 MB).
- gpu::HeadScreen (verify rows): coarse MXFP4 GEMV -> one exact seed per 1024-id shard (lower bound on the
  max) -> rescore exactly every row with coarse + 1.0005|x| radius >= peak + margin, -inf elsewhere. The exact
  rescore replays GemvBody's S=1 reduction (ExactQ8Row), so kept rows equal the full GEMV bit for bit.
- Runner (HeadMargin): margin 0 greedy; temperature * ln(min_p) - 1e-3 for plain temperature + min-p
  (gufo linear path: weight 0 below max + T ln(min_p), -inf rows are skipped, so the draw is unchanged).
  Full head for logprobs, penalties, top-k/top-p, min_keep, active grammar mask or forced token; a step stops
  early if the sampler stops being served mid-step, and SelectNext re-reads full logits if needed.
- Check (build/screen_test.sh, NEMOCHONK_SCREEN_CHECK=1): 49 verifies, kept rows differ 0, missed 0, for
  margin 0 (72 rows rescored per row) and -5.298 (1000 rows); tokens identical to plain greedy.
- Probe short prompt: verify+commit 37.6 -> 36.1 ms, 65.5 -> 67.8 tok/s.
- Server bench_depth (2 x interleaved): greedy depth 0 53.9 -> 56.2, 16K 54.6 -> 56.6; sampled depth 0
  46.0 -> 49.5 tok/s (host sampler skips -inf rows too). Copy-chat greedy reply identical (same sha).
- api_test 5/5, cache_test 10/10, no WARN/ERROR. NEMOCHONK_SCREEN=0 disables.

### Speculation inside tool calls (2026-12-18, commit 41ad10f)
- Verify rows now get SelectNext's in-call framing (kEndCall 999 <- EOS logit, kNextCall 998 <- [TOOL_CALLS]
  logit, eos/tool_calls masked; saved values restored on the kept row). Drafts truncate at 998/999.
- ref/tool_exact.py (write-file call): greedy 34.4 -> 60.4 tok/s, identical sha 6d03cb81bd8c; sampled
  33.5 -> ~54 tok/s, valid JSON calls. api_test 5/5, cache_test 10/10.

### pi coding-harness benchmark (2026-12-18, pibench/, gitignored)
- ~/.pi/agent/models.json: added general-nemochonk-nano to the llama-swap provider (backup
  models.json.bak.20261218-nemochonk). Run: `cd pibench && ./run.sh MODEL DIR` (warm, wait GPU < 60 C,
  `pi -p --mode json`), `python3 analyze.py DIR`, `python3 calc_check.py <cli>` (21 cases).
- Prompt (pibench/prompt.txt): CLI calculator, + - * / ! ( ) ^, ASCII art, free design, verify before done.
- NemoChonk run 1 (pre-41ad10f): 246.5 s, 7 turns, 9577 out tokens, 39.5 tok/s, 21/21.
- NemoChonk run 2 (41ad10f): 188.7 s, 5 turns (bash 2, write 3), 9249 out (4990 reasoning), 51.6 tok/s,
  max ctx 11.5K, 21/21; ASCII banner misspelled ("SANTE").
- Qwen3.8 Flash Next (llama-swap, gufo-runtime 0.36.0): 624.2 s, 27 turns (bash 14, write 3, edit 10,
  3 tool errors), 32334 out (12538 reasoning), 53.0 tok/s, max ctx 38.7K; 18/21 by the checker, but the 3
  "fails" are its "2.5 = 5/2" format and "" -> no output rc 0, so effectively 20-21/21. Much bigger
  program (exact fractions, 38 tests, 7000-case fuzz, keypad + correct "CHONK" banner).
- max tokens: our gufo serve defaults --max-tokens -1 (unlimited); pi sends 32768; no length cuts seen.

## Multiple sessions (2026-12-18, measured; ref/concurrency_bench.py, build/mem_probe.sh)
- gufo `--sessions N` with our runner (plan kSerial, width 1): seats run one after another. 128K, greedy, 384
  tokens each: aggregate 53.1 / 52.9 / 56.1 tok/s at 1 / 2 / 4 simultaneous requests (no throughput gain).
- Memory (gpu_device_used at load): 1 x 128K 56.2 GB; 4 x 128K 59.3 GB; 8 x 512K 80.3 GB (host available 41 GB).
  Per seat ~6 KB per context token (9 DSA slots x 660 B) + ~30 MB GDP state; weights + scratch ~55 GB; the
  vision encoder adds 3.3 GB. Estimated fits (~50-55 GB for seats): 1M ~7-8, 512K ~15, 256K ~30, 128K ~50.
- Batched decode (one pass for all seats) would need a multi-session Chunk (shared GEMV/experts over rows of
  several sessions, per-session GDP/DSA) and gufo DecodeBatch. Estimate from verify costs (31 ms + ~5 ms per extra
  row): ~55 / 85 / 115 tok/s aggregate at 2 / 4 / 8 seats on short contexts (libosmos reports 53.9 / 86.3 /
  115.6 plain). Not implemented; about a day of work.

## Vision (2026-12-18, commits 18861cd, a8a1f96)
- Reference: vLLM pixtral.py as wrapped by mistral_large5 (tanh GELU adapter, pre-projector RMSNorm with the text
  norm_eps), mistral-common ImageEncoder (cv2 INTER_AREA to 28-px cells, longest side <= 1540, CLIP mean/std).
  ref/pixtral_ref.py (torch CPU, f32 or bf16) writes tokens/pixels/embeds; ref/vision_compare.py compares.
- vision_prep.cpp: decode (gufo DecodeImageRgba), alpha over white (PIL blend), OpenCV INTER_AREA port (fast
  integer, area table, upscale branch), normalize. ref/prep_test.py: 7/7 cases bit-identical to mistral-common.
- Engine::EncodeImage: 30 layers BF16 weights on our WMMA GEMM (patch conv as [2048][640] padded), f32 residual,
  2-D RoPE table in f32, VisionAttention (64-query blocks, K/V staged in LDS, exp2 online softmax, P hi+lo),
  patch merger, adapter. Accuracy vs the f32 reference: layer 20 rel 0.013 (bf16 reference 0.021); final rows
  mean cos 0.993, rel 0.092 (bf16 reference vs f32: 0.090); a few background rows are chaotic in both.
- Timing (probe): 448x336 0.2 s; 1008x700 1.2 s; 1540x1176 4.8 s; 1540x1540 7.5 s (attention 5.6 s of it;
  first version 46 s). Server: a 1540x1540 image prefill 9.7 s (3100 tokens).
- Prompts: chat_format renders image chunks as mistral-common v15 (text merged, image flushes, a single trailing
  image moves first); [IMG]*cols+[IMG_BREAK] per row, last [IMG_END]. ref/vision_render_test.py: 5/5 identical.
- Runner: PromptTokens context carries images (position, prepared pixels) and cache identities per prefix;
  Prefill encodes on first use (scheduler thread), 512 MB LRU of encoder rows by pixel digest; image rows replace
  the [IMG] embeddings in the trunk and the MTP rows. supports_vision = engine has the encoder
  (NEMOCHONK_VISION=0 skips loading it). Images only in user messages (v15 rejects others).
- Tests: vision_cache_test PASS (follow-up turn restores 233 cached tokens and answers from the image; another
  image is not confused), api_test 5/5, cache_test 10/10, no WARN/ERROR; decode unchanged (57.2/57.3 tok/s
  greedy at 0/16K). llama-swap capabilities in: [text, image]; pi model input ["text","image"] (backups
  *.bak.20261218-vision). Pinned a8a1f96.
- Open: vision attention is ~10 TFLOPS (could go 2-3x with larger tiles); image detail "low" is ignored.

## GitHub
- Pushed to git@github.com:Bearddyy/chonk (public; user created it), branch master.

## Single-stream decode headroom (2026-12-18, measured)
User asked to work the open single-stream speed-ups, biggest first. Findings (they change the earlier estimates):
- **Server slowdown at depth: gone.** 549K needle now decodes at 45.3 tok/s (was 38.3); `NEMOCHONK_STEP_PROF=1`
  (new, runner) shows ~0 ms between steps outside the runner, at 128K and 549K. One-time gap of 8-150 ms between
  the last prefill pass and the first decode step (153 ms at 549K); not chased.
- Server step at depth 0 (`STEP_PROF`): draft 2.0 ms, verify 35.4, commit 0.13, other 0.08, outside 0.05.
- Server kernel trace (`build/serve_prof.sh`, rocprofv3 on gufo serve; `build/decode_idle.py`): per round
  span 40.5 ms, GPU busy 38.5, gaps <=10 us 1.76 ms (878 kernels/round), host round trips (>10 us gaps) 0.28 ms.
  So removing host round trips (old item 3 / "device-side greedy") can win <1%; fewer launches ~1-2 ms (3-4%).
- Peak streaming read (`build/bw/bw.hip`, 2 GiB, 2560x512 threads, 8 x uint4 in flight): 239 GB/s
  (non-temporal loads no better). Big decode GEMVs run at ~225-230 GB/s, experts ~210 effective: ~5% headroom.
- Extra verified row (rc_t1 vs rc_t3, `build/rowcost.sh`): experts 4.5 -> 11.3 ms per round (distinct experts),
  dense GEMV +2 ms, rest small. Expert reads are the row cost; grouping was already tried (rejected above).
- Conclusion: lossless single-stream decode is within ~5-8% of this box's limit for these bytes. Remaining:
  kernel fusion (ActQuant 128/round, GemvPair for T>1 saves ~60 launches, router/combine), indexer at depth.

## Indexer speed-ups (2026-12-18, commit e0c8e00, exact)
- Score kernel (IdxPassKernel kScores): scores staged in an LDS tile, written row by row (was 8 of 32 lanes
  scattered over 4 rows per store): 20.4 -> 13.5 ms per 256-row block at 900K.
- Row-group template NJ (4-row groups per tile; 1 for T <= 4, 2 for T <= 8): decode/verify scores 0.58 -> 0.42 ms
  at 3 x 524K.
- Tie pairs (IdxArgs::list2_count, engine ILCOUNT second half; NEMOCHONK_IDX_PAIRS=0 disables): digit 2 marks
  keys above the 16-bit prefix and copies the ties as (index, key) pairs after the row's list (if 3*count+2 <=
  stored_ld, else the old list passes); digit 3 and the emit read only the pairs. List passes 7.1 -> 2.7 ms.
- Bench (`build/idx_bench.sh`, IDX_CMP_ROWS=256, exact vs five passes): 2048x900K 317.6 -> 224.1 ms,
  4096x300K 214.6 -> 156.2, 4096x60K 52.8 -> 38.0. `build/idx_dec.sh 3 524000` 0.71 -> 0.60 ms per call.
  Scalar-reference checks at T = 1, 3, 6, 8, 20, 64: 0 wrong picks.
- Probe A/B (`build/idx_ab.sh`, build/probe_old = b580eb9): 262K C++ prompt prefill 1108.7 -> 1173.7 tok/s,
  identical tokens. 70K: tokens identical to NEMOCHONK_IDX_STORED=0 (five-pass recompute path).
- Tried, slower: 64 keys per wave (KI=4) 260 -> 302 ms; queries staged in LDS 13.5 -> 17.8 ms per block (decode
  0.42 -> 0.385, not kept); digit-0 histogram fused into the score kernel again (no gain, 228.8 vs 230.7).
- Per 256-row block at 900K now: scores 13.5 ms, list build 6.3, digit-0 histogram 5.2, list pass 2 2.6,
  compact 2.1, the rest < 0.1.
- Server api_test 5/5, cache_test 10/10, 0 WARN/ERROR. Pinned to dist/gufo.

## More single-stream attempts (2026-12-19, all measured, none kept)
- Act-quant fused into the GEMV (FakeMxfp8 on the lane's 32-group after load; tiled experts at LDS staging),
  removing ~128 ActQuant launches per round: tokens identical but slower, verify+commit 38.0 -> 39.9 ms,
  64.8 -> 61.9 tok/s (`build/aq_ab.sh`): every wave re-quantises x, more than the launches cost.
- Dense TileGemm shapes (`NEMOCHONK_GEMM_CFG` sweep, bench --gemm 4096): 128x256, 256x128 and 4-wave tiles
  collapse to 5-10 TFLOPS (spills); 128x128 with 2x4 per wave equal; 64x128 better only for gate bf16. The tuned
  128x128 (RW2 CW4 WT4 WN2) stays. GEMMs run at 20-28 TFLOPS (bf16 weights too: the structure, not dequant).
- Prefill profile at 16.9K (probe, 1420 tok/s): expert GEMM 28.9%, Q8 GEMM 23.1%, FP8 GEMM 16.0%, GdpRows 5.7%,
  attention 5.4%, WideStep 3.7%, ActQuant 3.7%. A faster GEMM design (35-40 TFLOPS) would be worth ~15% prefill.
- llama-swap checked with the e0c8e00 pin: answers, 64 tok/s; unloaded after.

## Batched multi-seat decode (2026-12-19, measured)
One verify pass serves every active seat: the seats' verify rows (next token + drafts) run as one pass, so each
weight is read once for all of them (gufo DecodeBatch, plans kBatched 2..8; needs `gufo serve --sessions N`).
- Engine: `RowGroup` (session, rows r0..r0+T, pos0, its MTP hidden state, GDP/conv history slots) and
  `Engine::VerifyBatch` (at most kMaxBatchRows = 16 rows in all; drafts are trimmed, longest first, to fit).
  Chunk/MtpPass/PassOps run over groups: row-wise work (embed, residual steps, all GEMVs, router, experts, norms,
  head) once over all rows; per session: GDP conv + recurrence (its state), KV/indexer key stores, indexer top-k and
  attention. Commit(s, accepted) looks the session up among the pending groups (any order). Verify = VerifyBatch
  of one. Batch scratch (on first batched use): 566 MB (GDP state history 16 rows x 32 slots, conv history, HP).
- Kernels: Gemv dense up to 16 tokens (kGemvMaxTokens; 8 outside verify, as before); grouped expert GEMV
  (GemvTiledExpertGroupKernel: ExpertPlan with tile 4, each expert read once for its slots) when several sessions
  share a pass; HeadScreen up to 16 rows. Both bit-identical per row to the existing kernels (gemv_bench --batch).
- Runner: DecodeStep split into Begin (next token, copies/drafts, rows, margin) and Finish (acceptance, commit);
  DecodeBatch = Begin for all, one VerifyBatch, Finish for all. Head margin: NaN if any seat needs every row, else
  the smallest. NEMOCHONK_BATCH (default 8; 1 off) sets the batched width. Drafts still run per seat.
- Correctness: probe `--batch-texts a:b:...` (build/batch_probe.sh N) decodes N prompts alone and together:
  identical tokens for 2, 4 and 8 prompts (greedy, MTP 3). Single-session probe tokens and speed unchanged vs
  b580eb9 (68.8 tok/s primes). Server api_test 5/5, cache_test 10/10.
- Server (build/batch_serve.sh: --sessions 8, 128K ctx, greedy, 256 tokens, ref/concurrency_bench.py), aggregate:
  | seats | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | before (seats one after another) | 53.1 | 52.9 | 56.1 | - |
  | batched | 52.8 | 67.3 | 83.3 | 91.5 |
  Probe (short prompts, MTP 3): x4 79 tok/s (83.6 ms/step: draft 11.1, verify 68.9), x8 92 tok/s (126 ms/step:
  draft 19.4, verify 100.9, 12.9 rows); x8 with MTP 1: 100 tok/s.
- Kernel profile of an 8-seat step (build/batch_prof.sh, 11.5 rows): dense GEMV ~50 ms (incl. drafts), grouped
  experts ~34 ms (at ~210 GB/s of distinct experts: bandwidth), attention ~8 ms, GDP ~3 ms.
- Dense GEMV at 9-16 tokens costs ~2x one token (qkvz 544 vs 265 us at 16): not bandwidth but x traffic / ALU
  (each wave re-reads 16 x-rows per weight pair). Tried and reverted: hoisting the weight decode (no change), more
  rows per wave (spills, slower), v_dot2_f32_bf16 (509 us; changes single-stream numerics, not kept).
- Next: batched drafts (one MTP pass per draft step for all seats: ~19 -> ~5 ms at 8 seats); dense multi-token
  GEMV with x staged in LDS (or WMMA, not bit-identical to 1 token); then AdvanceBatch for no-MTP serving.
- llama-swap entry still runs one session (1M context): batching only with --sessions N (memory: ~6 KB per context
  token per seat, see "Multiple sessions").

## Weight compression ideas (user questions, 2026-12-19; build/wstats/wstats.py, dct.py; measured, CPU)
- Cross-layer reuse (same value at the same position in earlier layers, lags 1-4, exactly or within 0.5/1/2 quant
  steps; whole 32-groups seen before): all at chance level (e.g. Q8 equal 0.55% vs chance 0.55%; FP4 7.1% vs
  7.1%; within 1 step 18.4% vs shuffled 18.4%); H(L | L-d) within 0.004 bits of H(L). No reuse/mask scheme helps.
- Lossless ceiling (order-0 entropy): Q8 7.68 of 8 bits, MXFP4 3.89 of 4: ~3-4%. Not worth a decoder.
- JPEG-like transform coding: adjacent-weight correlation |r| < 0.003; 8x8 DCT energy compaction equals white
  noise (49.3% vs 49.2% in the top 8 of 64). Video/hardware decoders: also output to DRAM (no bandwidth saved).
- Near-duplicates (build/wstats/near.py): some rows have a similar partner within a layer (wk 3.5% of rows > 0.5
  cosine, shared w1 0.29% > 0.9, best 0.993; random 0%), little across layers; 32-weight groups barely above
  random (best 0.91 vs 0.88). Even 0.993 is ~12% error, vs ~2% for Q6 rounding: no lossless or Q8-quality reuse.
- Transform coding (klt.py, shared_basis.py; high-rate gain at equal MSE, lossy-equivalent): own singular basis
  0.5-1.5 bits/weight on square/tall matrices (bases ~9 MB each, ~GB in all: not cache-resident). One shared
  residual-stream basis (fits the 32 MB cache): 0.0-0.34, mean 0.16 bits/weight (~2%). (Own-basis numbers for
  matrices with fewer rows than 3072 are rank-deficiency artifacts.)
- Bound: bytes over the bus per step >= H(weights | on-chip state); on-chip state <= ~32 MB vs 5.5 GB read per
  step, so lossless schemes save at most the ~3-4% entropy gap + ~0.6%, wherever the decoder runs.
- llama-swap (2026-12-19, user asked): general-nemochonk-nano now runs `--sessions 4` (1M context each; config
  backup ~/repos/llama-swap/config.yaml.bak-pre-sessions; uncensored entry unchanged). Pinned d0a71e6. 4
  concurrent 300-token requests through llama-swap: ~20 tok/s each, 75.6 tok/s aggregate incl. prefill; host
  memory used 94 GB of 124 while loaded (30 GB available).
- GPU reads of CPU-cached data (build/l3test/l3.hip, l3c.hip): a buffer hot in a CPU L3 reads at 55-93 GB/s on the
  GPU (DRAM-cold 170-243, GPU-cache re-read 600-1030 for 8-24 MB). It is extra bandwidth, not a DRAM round trip:
  a 1 GB DRAM stream keeps 232-235 GB/s (alone 230-239) while other blocks re-read a 16 MB host buffer at ~50 GB/s.
  But L3 is 2 x 32 MB vs 5.5 GB per step (~1% of bytes), and the GPU's own cache serves reused data far faster.
- NPU present: /dev/accel/accel0 (crw-rw-rw-), amdxdna loaded (kernel 7.1.8), firmware 17f0_10/11; no userspace
  (XRT/toolchain) installed.


## NPU measurements (2026-12-19, user approved; tools/npu/, working copy in build/npu/)
- Setup, no system packages: podman image `chonk-npu:base` (tools/npu/Containerfile: Ubuntu 26.04 + its
  libxrt-npu2 / libxrt-utils-npu 2.21.75, ~20 MB of packages); venv build/npu/venv with mlir_aie 1.5.0 (279 MB
  wheel) + llvm-aie (Peano) 22.0.0.2026120415 (156 MB); mlir-aie v1.5.0 shallow clone in build/npu/src. Run with
  `build/npu/run.sh '. /w/env.sh; ...'` (`--device /dev/accel/accel0`).
- Host memlock is 8 MB (rootless podman cannot raise it) and XRT maps its 64 MB heap with MAP_LOCKED (EAGAIN).
  Workaround without changing limits: LD_PRELOAD tools/npu/nolock.c strips MAP_LOCKED (pages are not pre-locked;
  the driver pins its buffers itself). All tests below pass with it.
- `xrt-smi validate`: RyzenAI-npu5, firmware 1.1.2.65, Default power mode (performance mode needs admin, not
  tried). On-tile GEMM 51.0 TOPS int8 (222 cycles, data already in tiles); dispatch latency 47-53 us;
  ~72-75K ops/s.
- DRAM bandwidth via the NPU (getting_started/00_memcpy, 8 columns x 2 channels): 76-83 GB/s read+write
  (17-268 MB transfers), i.e. ~40 GB/s each way.
- Not extra bandwidth: GPU read stream alone 242 GB/s; with the NPU memcpy running the GPU drops to ~200 and the
  NPU to ~54 (total ~254). The NPU shares the same DRAM limit: no use for decode.
- Real GEMM (whole_array, 8 columns, 2048-4096 x 3072 x 3072, verified): int8->i8/i16/i32 8.6-9.2 TOPS (best
  tiles m64 k64-128 n64; 64x128x64 with i32 out does not fit tile memory); bf16->f32 2.7 TFLOPS, 3.3 with bfp16
  emulation; bf16->bf16 fails the example's own result check (tolerance API error), not measured.
- Concurrency with a real prefill (tools/npu/pf.sh: 16.9K probe prefill, alternating NPU off/on, GPU cooled to
  50 C before each): GPU 11.83/11.75/11.66 s off vs 11.96/11.96/12.06 s on (+2.1%); NPU int8 GEMM 9.4 TOPS alone,
  7.25 during the prefill.
- Estimate if offloaded: only the dense Q8 GEMMs (23% of prefill, ~27 TFLOPS on the GPU) map onto the NPU's int8
  path (experts are MXFP4: no native path; bf16 is too slow). Best split gives the NPU ~21% of that work: ~5% of
  prefill, minus the 2.1% GPU slowdown, minus ~0.5 ms dispatch per call and HIP<->XRT sync: net ~0-3%. A tuned
  kernel at 15-25 TOPS could make it ~5-8%, but needs per-group scales in the NPU kernel, XRT inside gufo and the
  memlock workaround. Not worth it for this model; no decode gain at all.

## Batched drafts and one attention launch per batch (2026-12-19)
- Engine::DraftBatch (greedy): each draft step is one MTP pass over the seats still drafting (rows sorted by
  draft count, so they are a prefix); full MtpPass takes several one-row groups (head logits per row at
  LOGITS + r * (head_n + kMaxDraftExtra), extras and Argmax per session). Runner: Begin(defer) stops before a
  greedy draft, DecodeBatch drafts all such requests together (Draft for one), then Plan; sampled drafts stay
  per request. Scratch: HM is kMaxBatchRows rows, TOKB/PROBB [kMaxVerify][16].
- AttentionRows groups: one launch over every session's rows (per-group caches/positions in the kernel args,
  top-k selections at each group's row offset in ISEL). A 1-row call was ~140 us at ~1.6K context (16 blocks:
  latency-bound), once per seat per DSA layer and per draft step.
- Checks: probe --batch-texts x8 identical to serial (8/8), BATCH_DRAFT_CHECK: 0 of 1244 batched drafts differ
  from Draft (tokens and probabilities); single-session regress1 identical to probe_old, 68.5 tok/s.
- Probe (8 short prompts, MTP 3, 128 tokens, greedy), before -> after:
  x2 62.2 -> 65.3, x4 78.1 -> 85.0, x8 89.4 -> 101.3 tok/s; x8 step 127 -> 112 ms (draft 18.7 -> 8.4, verify
  102.7 -> 98.0). Batched drafts alone gave x8 96.0 (draft 10.5).
- Server (--sessions 8, 128K, greedy, 256 tokens), 1/2/4/8 seats: 52.9 / 71.7 / 90.8 / 103.7 tok/s aggregate
  (was 52.8 / 67.3 / 83.3 / 91.5). api_test 5/5, cache_test 10/10, no WARN/ERROR.
- Draft step at 8 seats is now ~8 ms GPU-busy: dense GEMV ~3 ms, grouped experts ~2 ms (distinct experts:
  bandwidth), attention was 2 ms. Tools: build/batch_prof_draft.sh + bprof_draft.py (draft-phase kernels).
- Pinned c754ddf for llama-swap (previous binary kept as dist/gufo.d0a71e6). Through llama-swap (--sessions 4):
  4 concurrent 300-token requests 21.5-25.4 tok/s each, 82.9 aggregate incl. prefill (was 75.6).
- Next: dense multi-token GEMV with x in LDS (verify ~98 ms at 8 seats is mostly dense GEMV + experts).

## Multi-token dense GEMV: token split across waves (2026-12-19)
- Dense GEMV is the largest cost of a batched step (8 seats: ~47 ms of 106, rocprof build/batch_prof.sh).
- PMC (build/pmc.sh, rocprofv3 --pmc on gemv_bench --batch 16): the 16-token kernel is not ALU-bound (VALU issue
  ~1/3 of cycles; the compiler already hoists the weight decode out of the token loop) and x hits L0 (5M misses of
  103M requests); waves wait on weight loads (~41% of wave cycles in WAIT_CNT_VMVS): each wave's long run of
  arithmetic between loads leaves too few weight bytes in flight. More loads in flight per wave (U 2/4) or more rows
  per wave cost registers/occupancy and are slower.
- Tried and dropped (all bit-identical, all slower for Q8): x staged in LDS per 32-group chunk (+ decode once,
  + register-prefetch pipeline: 637-800 us vs 513-580); branch-free token loop (T=8 2.8 ms: spills); 4 rows x 4
  tokens register tile (1.7 ms: spills).
- Kept: GemvBody P = 2: two waves take the same rows, each half the tokens (second read of the rows' weights
  hits the cache). Same sums per (row, token), any S. Used for T >= 4 (S > 1 shapes only from 8 tokens).
  NEMOCHONK_GEMV_SPLIT=0 turns it off.
- gemv_bench --batch 16 (16 rows in one call, us; same = equal bit for bit to 1-token calls, all formats):
  18432x3072 q8 572 -> 438-468, fp8 725 -> 463-491, bf16 733 -> 549-556, fp4 616 -> 412-457;
  3072x4096 (S = 4) q8 144 -> 127, fp8 210 -> 181, bf16 155 -> 135, fp4 197 -> 163.
- Probe (8 short prompts, MTP 3, 128 tokens): x2 65.3 -> 66.7, x4 85.0 -> 89.4, x8 101.3 -> 113.2 tok/s
  (x8 verify 98.0 -> 86.6 ms/step); 8/8 identical to serial. Single session (regress1): tokens identical,
  68.6 -> 70.4 tok/s (verify rows use the split too).
- Server (--sessions 8, 128K, greedy, 256 tokens), 1/2/4/8 seats: 53.4 / 72.8 / 96.3 / 118.9 tok/s aggregate
  (was 52.9 / 71.7 / 90.8 / 103.7). api_test 5/5, cache_test 10/10.
- Pinned 14a2475 for llama-swap: answer 51; 4 concurrent 300-token requests 22.6-26.7 tok/s each, 86.6
  aggregate incl. prefill (was 82.9).
- Next candidates: grouped experts at 8 seats (~36 ms/step, near bandwidth: distinct experts); GDP recurrence per
  group (~3 ms/step, 7168 launches per 45 steps: one launch over groups like attention); per-group Argmax/extras
  in DraftBatch.

## Grouped GDP launch, adaptive batched drafts (2026-12-19)
- Verify logits in page-locked host memory (HostFloats): probe x8 step 98.0 -> 96.0 ms; server unchanged
  (noise). NEMOCHONK_BATCH_PROF=1 prints DecodeBatch host timing: at 8 seats outside 0.03 ms, begin 0.2-0.6,
  draft 6-8, verify 93-99, finish 1.5 ms per step: host overhead in the server is small.
- GDP conv + recurrence: one launch each over all sessions' decode rows (GdpGroups table, blockIdx.y = group;
  per-block work unchanged, bit-identical). NEMOCHONK_GDP_GROUPS=0 restores per-session launches.
  Probe x8 A/B: 113.7/113.4 -> 115.0/115.4 tok/s (step 102.2 -> 100.8 ms).
- MTP depth at 8 seats (probe): MTP 1 118.6, 2 117.5, 3 114.6 tok/s: the 2nd/3rd drafts were mostly made and
  then dropped (cumulative probability below NEMOCHONK_MTP_CONF 0.45, or the 16-row verify budget).
  NEMOCHONK_MTP_CONF sweep 0.45-0.9 at x8/x4: flat within noise (111.6-114.9 / 87.3-91.2).
- DraftBatch(items, stop_below, budget): after each draft step the step's tokens/probabilities are read back
  (one small sync); a session stops once its cumulative probability is below the threshold, and at most
  `budget` drafts are made in all (highest cumulative first); continuing rows are compacted (HM row + token
  D2D copies). Runner passes conf and budget = 16 - rows already taken. Probe BATCH_DRAFT_ALL=1: old behaviour.
- Probe (stop+budget vs all): x8 115.0 -> 118.7 (draft 8.4 -> 5.6 ms/step), x4 88.8 -> 89.6, x2 65.8 -> 67.1;
  8/8 identical, BATCH_DRAFT_CHECK 0 of 463 drafts differ from Draft.
- Server (--sessions 8, 128K, greedy, 256 tokens) 1/2/4/8 seats: 53.5 / 73.6 / 97.4 / 122.2 tok/s
  (was 53.4 / 72.8 / 96.3 / 118.9); api_test 5/5, cache_test 10/10.
- Next: verify rows cost ~3.5 ms each at 8 seats (dense GEMV + experts), so more rows per step (32-row budget)
  only pays when drafts are likely; the single-session Draft could use the same early stop.
- Pinned 34c25c9 for llama-swap: answer 51; 4 concurrent 300-token coding prompts 25.6-27.1 tok/s each, 98.1
  aggregate incl. prefill (prompts differ from the 86.6 run: not a strict A/B).
- Single-session Draft(..., stop_below): same early stop (one 4-byte read + sync per draft step after the first);
  runner single and batched-of-one paths pass NEMOCHONK_MTP_CONF. Probe single path (DRAFT_ALL=1 = old), tokens
  identical on all 5 prompts: regress 70.1 -> 70.9, p0 56.8 -> 57.8, p1 46.0 -> 47.6, p2 57.8 -> 58.4, p3 63.6 ->
  64.6 tok/s. Server 1 / 8 seats 53.7 / 120.6 tok/s; api 5/5, cache 10/10. Script: build/single_ab.sh.
- Tried GEMV token split P = 4 (4 waves per row set, a quarter of the tokens each, S <= 2): 16-row 18432x3072
  q8 422-429 -> 488-494 us, fp8 462-471 -> 547-559; bf16/fp4 and 3072x4096 within noise. Dropped (reverted).

## Multi-token GEMV: balanced token split and a 12-token kernel (2026-12-19)
- rocprof at 8 seats (probe, after adaptive drafts): span 4123 ms, busy 3757 (91%): dense GEMV 1652 ms, grouped
  experts 1573 ms (0.71 ms/call; ~99 distinct of 512 experts x 1.67 MB per layer-matrix at 11 rows ~ 0.69 ms at
  240 GB/s: at the floor), attention 131, GDP 92+20 ms.
- The P = 2 split gave wave 0 tokens [0, T) and wave 1 the rest: 11 rows on the 16-token kernel ran 8 + 3 and
  cost about as much as 16 (q8 18432x3072 407 vs 425 us). Now c = ceil(tokens / 2) each, and 9-12 rows use a
  T = 12 kernel. Same sums per (row, token): bit-identical (gemv_bench all formats).
- gemv_bench one call, us (q8 / fp4, 18432x3072): 11 rows 407 -> 343 / 424 -> 332; 13 rows 375 / 382;
  3072x4096 q8 11 rows 103 -> 98.
- Probe: x8 118.7 -> 120.9 / 119.9, x4 89.6 -> 93.6 tok/s; 8/8 identical; regress1 identical.
- Server 1/2/4/8 seats: 53.4 / 74.8 / 102.9 / 122.6 tok/s (was 53.5 / 73.6 / 97.4 / 122.2); api 5/5, cache 10/10.

## Indexer compaction for decode rows (2026-12-19)
- At 524K, 1 row, one DSA layer (build/idx_dec.sh 1 524000): score pass ~422 us, IdxCompactKernel 92 us (one
  256-thread block per row walking 16K mask words in 64 serial chunks: one CU busy), radix passes ~37 us.
- IdxCompactFewKernel (T <= 16): 1024 threads, each a contiguous run of words; two block scans (ties before,
  picks before) give the same indices in the same order. 1 row 92 -> 35 us, 4 rows 94.5 -> 40.8 us; per call
  0.54 -> 0.50 ms (1 row), 0.65 -> 0.60 ms (4 rows); picks 0 below the scalar threshold, 0 unsorted.
- For many rows (prefill) the few-row kernel was slower (2048x900K 224 -> 245 ms: uncoalesced word runs with the
  GPU already full), so T > 16 keeps the old kernel: idx_bench 226.0 / 157.2 / 38.2 ms, 0 selections differ.
- 70K haystack decode (build/deep_ident.sh): tokens identical to probe_old, 56.8 tok/s (probe_old 54.7; not a
  clean A/B). 524K end-to-end not rerun yet (expected ~1 ms per round from ~18 DSA layers).
- Decode score pass (IdxPassKernel kScores, NJ 1) PMC at 524K: waves wait on loads ~72% of wave cycles
  (build/pmc_idx.sh). Tried a persistent grid (blocks loop over key tiles, NEMOCHONK_IDX_PERSIST blocks/CU):
  2/4/8/16 per CU 1442/1067/505/438 us vs 400-414 one block per tile. Dropped (reverted): the many short blocks
  are what keep bytes in flight. Short bench bursts vary (per call 0.50-0.72 ms between runs).

## Prefill: token-parallel GDP conv (2026-12-19)
- rocprof 65K prefill (build/prof_prefill.sh FILE=hay65k CTX=80000, kernel time 51.1 s): FP4 expert GEMM 28.1%,
  Q8 GEMM 22.6%, FP8 GEMM 15.0%, AttnWmma 5.7%, GdpRows 5.6%, WideStep 3.6%, ActQuant 3.5%, GdpConv 2.8%
  (2.5 ms/call: one thread per channel walked all 8192 tokens), IdxPass kScores 2.2%, GdpPrep 2.1%.
  (The uncensored llama-swap model may have reloaded during this run: shares are indicative.)
- GdpConvChunkKernel: prompt passes (no history, T >= 64) run 32-token chunks in parallel, each window seeded
  from the 3 inputs before it (or the old state), same sums; GdpConvStateKernel writes the new state after.
  NEMOCHONK_GDP_CONV_CHUNK=0 = old kernel.
- build/conv_ab.sh (2 x interleaved, tokens identical in all 8 runs): hay65k prefill 1326/1329 -> 1397/1376
  tok/s; hay16k 1441/1444 -> 1441/1428 (no change: not understood yet).
- Tried 128-row expert work items for the prefill GEMM (RW 2 x CW 8, 128 x 256 tile, plan tile 128): bench
  --gemm 4096 e1 14.5-15.3 -> 14.8 ms, e2 16.7-16.8 -> 16.3-16.7 (noise), and e1 not bit-identical to the
  64-row path (rel vs reference 6.99e-7 -> 6.11e-7). Dropped: the second read of an expert's weights is cached.
  Expert GEMMs run at 15-18 TFLOPS vs 23-28 dense (bench --gemm 4096): the gap is not weight traffic.

## Prefill: activation quant fused into the expert e1 epilogue (2026-12-19)
- ActQuant was 3.6% of prefill; most of it the in-place MXFP8 fake-quant of the expert hidden activations (slots x
  4096 bf16 read + written per MoE layer per pass) between e1 and e2.
- Epi::kRelu2ExpertQ (TileGemmKernel experts only): a wave's 32 columns are one quant group per row (lanes 0-15
  row 2l, 16-31 row 2l+1, columns sl / 16+sl), group max over the 16-lane half, then the same Mxfp8Scale /
  Mxfp8Value as FakeMxfp8 (refactored, shared). NEMOCHONK_FUSE_AQ=0 = separate pass.
- build/aq2_ab.sh (2 x interleaved): final-position logits md5 identical (16K and 65K), tokens identical;
  hay16k prefill 1442/1454 -> 1539/1518 tok/s, hay65k 1370/1400 -> 1437/1458.
- Decode unaffected: batch x4 0 mismatches 93.4 tok/s, regress1 identical; server 1/4 seats 53.6/102.2, api 5/5,
  cache 10/10.
- Also tried this session (dropped): 128-row expert tiles (no gain). GEMM PMC (build/pmc_gemm.sh): dense Q8 waits
  to issue 44% of wave cycles; per 4 groups the Q8 loop has 64 WMMA vs ~725 other VALU (partial zeroing + scale
  fmaf + dequant), bf16 only ~106, yet bf16 runs no faster (20-28 TFLOPS): ~1.5 ds_load_b128 per WMMA suggests LDS
  bandwidth; a design with B fragments straight from global/registers is the next GEMM idea (untested).
- Tried GdpRowsKernel prefetch 4 tokens ahead (was 1): logits identical, but 16K 4.26 ms/call (~1.2 us/token,
  unchanged) and prefill within noise. The per-token cost is the dependent 32-fma dot chains (q per update, o)
  with ~2 waves per SIMD, not memory latency. Shorter chains would change the fp32 summation order (decode and
  verify kernels too): not bit-identical to earlier builds, so not done. Reverted.
- GEMM speed-of-light test (temporary GEMM_SOL switch: each wave reused its h = 0 weight fragments for h = 1,
  a third fewer LDS fragment reads, wrong results): bench --gemm 4096 unchanged (qkvz q8 16.6-16.9 ms, dense w1
  fp8 10.7-10.8, dsa qkv 4.0-4.1, expert e1 14.5-15.9). LDS bandwidth is not the limit, so a B-from-registers
  redesign would not pay. Likely the WMMA rate itself: ~256 bf16 FLOP/clk/CU on RDNA 3.5 gives ~30 TFLOPS at
  2.9 GHz, so the dense GEMMs (27-29 TFLOPS) are near peak; the experts (16-18) are the remaining GEMM gap
  (short k = 768 for e1, items of <= 64 rows). Reverted.

### --sessions 1 vs 4 with one active request (2026-12-19)
- serve_run.sh 1M ctx, concurrency_bench --seats 1 --gen 384, alternating, cooled between runs:
  sessions=1 53.7, 53.7 tok/s; sessions=4 53.9, 52.7 tok/s. Same within run-to-run noise: an idle seat costs
  memory (reserved KV/state), not speed.

### Default effort -> low (2026-12-19, user choice "option 3")
- Found: pi's models.json entries lack `"reasoning": true`, so pi sends no reasoning_effort (and /thinking is inert);
  Hermes (~/.hermes/config.yaml agent.reasoning_effort: medium) sends top-level "medium". Old MapEffort gave
  high for both, so every pi/Hermes NemoChonk run so far was v15 "high" (incl. the pi calculator benchmark).
- MapEffort now: none/minimal/low/medium -> low, high -> high, xhigh/max -> max. Covers every llama-swap client.
- build/effort_check.py (greedy, linked-list prompt): none/medium/low identical (378 tokens), high 401 tokens,
  different text; api_test 5/5. Pinned to dist/gufo.
- pi calculator at the new default (low, 2b74b9c): 94.8 s, 6 turns (bash 2, write 2, rewind 1), 4727 out
  (2162 reasoning), 51.7 tok/s, max ctx 6.9K, 21/21, 0 tool errors; 212-line calc.py + 37-line test file. Banner
  is a garbled word ("decle"). vs high (run 2): 188.7 s, 9249 out. vs Qwen Flash Next: 624.2 s.

### 8 seats x 1M: does NOT fit (2026-12-19, dist/gufo 2b74b9c)
- Load (build/mem_probe.sh): 4 x 1M gpu_device_used 82.9 GB, host available 38.3 GB, RAM prompt cache grant
  21.2 GB; 8 x 1M 107.0 GB used of gpu_device_total 112.6 GB (GTT 118.1e9 B), host available 14.1 GB, cache
  grant 8.6 GB. ~6 GB per extra 1M seat, as estimated.
- Under load (8 x 1M, first request of concurrency_bench): `hipMalloc: out of memory`, status 500, then
  HSA_STATUS_ERROR_MEMORY_FAULT and abort. Host MemAvailable fell to 9.0 GB. Lazily allocated per-request
  scratch does not fit in the ~5.6 GB left after load.
- The crash wrote a 110 GB GPU core dump (gpucore.<pid>.gpu) into the working directory (now gitignored).
  Before more OOM-risk tests: free disk / disable GPU core dumps.
- 7 x 1M (HSA_COREDUMP_PATTERN=/dev/null, disk watchdog): load 100.9 GB used, host available 20.1 GB, cache grant
  11.7 GB. Under load 0 errors: 1 seat 53.5 tok/s; 7 seats 118.2 aggregate (18-23 each); 7 x 32K prompts at once
  144.6 s wall incl. prefill, decode 20-27 per seat; api 5/5, cache 10/10. Peak GTT used 107.8 GB of 112.6,
  min host MemAvailable 7.7 GB. Works, thin margin; deep (500K+) prompts on many seats and vision not tested.
- llama-swap general-nemochonk-nano now `--sessions 6` (1M each) plus `-e HSA_COREDUMP_PATTERN=/dev/null`
  (backup config.yaml.bak.20261219-nemochonk6). Through llama-swap: load 94.9 GB used, host available 26.3 GB;
  1 seat 53.5 tok/s, 6 seats 112.5 aggregate (20-25 each), 0 errors.

## Loom comparison (2026-12-23, user request)
- Loom = ROCm hrx-loom 0.3.0 (PyPI wheel, bundled IREE runtime; venv at loom/.venv, gitignored). Package
  loom-fun/NemoChonk-Nano-95B-A7B-Preview-loom fetched with `loom-fetch huggingface:...:chat-1m --output loom/pkg`
  (57 GB: unsloth UD-Q4_K_XL = MXFP4 experts + Q8_0 rest, MTP Q8_0, mmproj BF16; hashes verified).
- llama-swap entry `general-nemochonk-nano-loom` (host process, 127.0.0.1, preset chat-1m: 1M ctx, 4 rows, draft
  depth 7, `--device=amdgpu://?completion_spin_ns=4294967295 --pool_backing=elastic`); backup
  config.yaml.bak.20261223-loom. Loom's default reasoning when none is sent: high. Tool call through llama-swap ok.
- ref/engine_ab.py (client-side streaming timing, unique run id per prompt, greedy, effort low; gufo dist 2b74b9c
  --sessions 4 1M; GPU cooled before each engine). Raw: loom/ab_loom1.jsonl, loom/ab_gufo1.jsonl.

| test | Loom | gufo (ours) | ratio |
|---|---|---|---|
| single, 4 coding asks, 512 tok | 73.7 / 84.3 / 83.0 / 85.8 | 51.8 / 58.0 / 63.9 / 55.9 | 1.42x |
| prefill 16K | 2,660 | 1,554 | 1.71x |
| prefill 65K | 2,561 | 1,490 | 1.72x |
| prefill 128K | 2,429 | 1,400 | 1.74x |
| decode after 16K / 65K / 128K | 72.8 / 77.2 / 76.9 | 53.6 / 57.3 / 51.6 | ~1.4x |
| 4 concurrent greedy | 159.0 (39.7-42.4 each) | 109.0 (27-33) | 1.46x |
| 4 concurrent sampled | 91.4 | 90.3 | 1.0x |
- Same precision class (Loom's Q8_0 is unsloth's re-quantization of the checkpoint's 8-bit tensors; ours uses
  the checkpoint values). Loom's claims reproduce here except 4-stream sampled (claimed 153, measured 91).
- My earlier "dense GEMMs near peak (~30 TFLOPS)" was wrong: measured WMMA bf16 peak 54.6 TFLOPS (bench above);
  Loom quotes 48 sustained. Ours run ~50% (dense) / ~30% (experts) of peak.
- pi: ~/.pi/agent/models.json gains general-nemochonk-nano-loom (backup models.json.bak.20261223-loom) with
  `"reasoning": true` and thinkingLevelMap off->none, minimal/low/medium->low, high->high, max->max (xhigh hidden).
  pi medium vs high: 769 vs 1214 thinking chars, both fine.
- Loom effort handling (greedy linked-list prompt): low 356 tokens; medium = high (457, identical). So Hermes's
  "medium" gets Loom high.
- 6 rows: added preset chat-1m-r6 (rows 6) to loom/pkg/model.json (original kept as model.json.orig; the lock
  covers assets only; a re-fetch would overwrite it). llama-swap entry now uses it (backup
  config.yaml.bak.20261223-loom4). 6 concurrent, 512 tok: greedy 197.0 tok/s aggregate, sampled 98.0; no errors.
- Loom memory is demand-committed (pool_backing=elastic): 1 GB after load, 54.4 GB after the first request,
  +3.6 GB after one 132K prompt, +6.3 GB after three more (2.1 GB per 132K row, ~16 KB per held token incl.
  retained prefix checkpoints). At that rate one full 1M row ~16 GB, so the seats together can hold roughly
  3M tokens before the 112.6 GB GPU limit; 4-6 full 1M rows at once would not fit. Behaviour at the limit untested.

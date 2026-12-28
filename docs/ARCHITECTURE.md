# Vela Architecture & Engineering Notes

This document captures the technical architecture of **Vela**, the core engineering discoveries that delivered an **`8.45×` end-to-end speedup** (`8.20×` DiT, `15.5×` Sol-VAE) on MiniMax-H3 video+audio diffusion on an 8 GiB consumer GPU (AMD RX 6600M / RDNA2), the trade-offs that were tested and rejected, and the invariants required to keep quality indistinguishable from reference FP/INT8 CUDA runs.

---

## 1. Problem Statement & Hardware Reality

MiniMax-H3 (`FL2VA` 20B / 50 blocks, or `HyperFlow H3 Flash` 14B / 47 blocks) is a joint video+audio Diffusion Transformer with:
- `HIDDEN_SIZE = 3584` (`28` heads × `128` head dim), SwiGLU MLP (`9728`–`14336` FFN dim), 3D RoPE (`t, h, w`), AdaLN per-segment modulation (text, video conditions, audio conditions, target audio, target video).
- Long multimodal sequences: e.g., `768×1344 × 124 frames` produces `L ≈ 30,000+` tokens per DiT step, and `149,224` patch tokens inside the 24-layer Sol-H3-VAE video decoder.
- **Consumer GPU bottleneck (RX 6600M, RDNA2, 8 GiB VRAM, PCIe + 24 GiB DDR4):**
  1. **No Tensor Cores / WMMA FP16 matrix engines** on RDNA2 (unlike NVIDIA Ampere/Ada or AMD RDNA3+). Standard FP16 GEMM runs on regular vector ALUs (`~18 TFLOPS` peak), whereas hardware 4-way INT8 dot products (**`v_dot4c_i32_i8`** via `VK_KHR_shader_integer_dot_product`) execute **4 MACs per instruction per lane** (`~36–40 TOPS` effective throughput — roughly 2–4× faster in practice than FP16).
  2. **VRAM capacity (8 GiB vs 14–20 GiB weights):** A 20B INT8 model (`~18.5 GiB`) cannot sit in 8 GiB VRAM. Stock `sd.cpp` Vulkan either OOMs (`ErrorDeviceLost` at 9.4 GiB) or falls back to slow un-overlapped host-to-device transfers + heavy chunking (`1h 27m 36s` for one 5.17s `768×1344` clip).
  3. **Memory bandwidth & PCIe streaming:** Even with INT8 GEMM, streaming 18.5 GiB per denoising step across PCIe + system RAM becomes bandwidth-bound unless weight size is halved *without* breaking the pure `int32` DP4a inner loop.
  4. **Quadratic attention cost at `L > 25,000`:** Standard dense FlashAttention across 28 heads and 47–50 blocks dominates runtime at high resolution and triggers GPU TDR timeouts if submitted naively.

Vela solves all four bottlenecks together in a single self-contained Vulkan 1.3 engine.

---

## 2. System Architecture & `sd.cpp` Integration

Vela is **not** a fork of `stable-diffusion.cpp`. It integrates via a 4-file patch (`sdcpp-vela.patch`) pinned to a verified upstream commit (`400a53052b71177602590abfb33f8a39829d7d0a`):

1. **`CMakeLists.txt`:** Auto-detects `SD_VELA_DIR` (or `../vela`), compiles Vela's 25 GLSL compute shaders into SPIR-V, embeds them into `vela_embedded_spv.hpp` via `embed_shaders.py`, builds `libvela.a`, defines `SD_USE_VELA`, and links it into `stable-diffusion`.
2. **`src/model_loader.cpp`:**
   - Detects standalone `.vela` files (`is_vela_file`) by reading the 16-byte `vela::FileHeader` (magic `"VELA"` or legacy `"H3R2"`, `version == 2`).
   - Registers lightweight tensor metadata with `storage_key = "vela:<path>"` and skips `ggml` tensor allocation (`continue` inside `load_tensors`) → **0 MiB `ggml` DiT RAM/VRAM overhead**.
   - Tags regular `.safetensors`/`.gguf` files with `storage_key = "file:<path>"` so the Sol-VAE runner knows the exact file path passed via `--vae`.
3. **`src/model/diffusion/minimax_h3.hpp`:**
   - In `MiniMaxH3Runner` constructor: if a `"vela:"` storage key is present, skips `model.init(...)` and `get_param_tensors(...)`.
   - In `compute(...)`: after `sd.cpp` builds the multimodal sequence layout (`build_layout`) and computes timestep embeddings, hands off to `vela::forward(req)`. If Vela succeeds, returns the output tensor directly; if unsupported GPU or `VELA=0`, transparently falls back to stock `sd.cpp`.
4. **`src/model/vae/minimax_h3_vae.hpp`:**
   - In `MiniMaxH3VideoVAERunner::compute(...)` (decode path, `config.sol == true`): computes `shifted_rope` first, then calls `vela::decode_sol_vae(vreq)` using the auto-detected `--vae` safetensors path. Falls back cleanly to stock `sd.cpp` if `VELA=0`, `VELA_VAE=0`, or unsupported hardware.

---

## 3. Binary Format (`.vela`) & Quantization Discoveries

### 3.1 Container Layout (`vela_format.hpp`)
- **Header (`16 bytes`):** `magic` (`"VELA"` = `0x414C4556`, backward-compatible read with legacy `"H3R2"`), `version = 2`, `n_tensors`, `reserved`.
- **Directory (`200 bytes × n_tensors`):** `name[128]`, `kind` (`TensorKind`), `ndims`, `dims[4]` (stored in `ggml` order: `dims[0]=K`, `dims[1]=N`), `data_offset`, `data_bytes`, `scale_offset`, `scale_bytes`.
- **Payload:** Every tensor and scale array is **256-byte aligned** and sorted deterministically by tensor name so all weights of block `b` sit contiguously on disk/RAM for sequential `mmap` + DMA reads.

### 3.2 Supported `TensorKind`s
| Kind | ID | Layout | Use Case |
| :--- | :---: | :--- | :--- |
| `KIND_FP32` | `0` | Raw FP32 | Norms, biases, `patch_proj`, `time_embed`, `adaln`, final head |
| `KIND_W8_CONVROT_TILE128` | `2` | `B_tile4[N/128, K/64, 128, 4]` `ivec4` + `B_scale[N]` FP32 | Lossless ConvRot-H256 W8A8 (all blocks of 14B HyperFlow, boundary blocks `0..3` & `48..49` of 20B models) |
| `KIND_W4_CONVROT_G64_TILE128` | `3` | `B_tile4[N/128, K/64, 256]` `uvec4` + `B_gscale[N/128, K/64, 128]` FP16 | Experimental group-64 W4A8 (slower than W4-Row; see §3.3) |
| `KIND_W4_CONVROT_ROW_TILE128` | `4` | `B_tile4[N/128, K/64, 256]` `uvec4` + `B_scale[N]` FP32 | **Fast ConvRot-H256 Clipped Per-Row W4A8** (`4..47` of 20B models, `~11.05 GiB` total) |

### 3.3 Why **ConvRot-H256 + Clipped Per-Row W4 (`W4-Row`)** Beat `W4g64`
This was one of the single biggest breakthroughs in the project:
- **Why ConvRot-H256 matters:** Applying an orthogonal 256-point Walsh-Hadamard transform (`H256`) to both weights (offline in `vela-pack` / `vela-pack-gguf`, or already baked into upstream `int8_convrot` checkpoints) and activations (fused on-the-fly into RMSNorm / SwiGLU / input quant shaders) eliminates channel outliers and turns each weight row into a near-Gaussian distribution.
- **Why `W4g64` (group-64 scales) was *slower* than W8A8 on RDNA2:** With per-group scales every 64 elements along `K`, the GEMM inner loop must convert `int32` accumulators to `float` and multiply by the group scale **every single K-tile (`K=64`)**. That breaks pure integer accumulation and cuts DP4a ALU utilization dramatically.
- **The `W4-Row` breakthrough:** Because ConvRot-H256 already Gaussianized every row, a **single per-row scale** suffices when paired with optimal MSE clipping:
  - In `vela_pack.cpp` (`pack_prequant_i8_to_w4row_tile128`), for every output row we evaluate 7 clip factors `kClips = {0.72, 0.76, 0.80, 0.84, 0.88, 0.94, 1.00}` quantizing to symmetric `[-7, +7]`, compute the closed-form least-squares optimal scale $s^* = \frac{\mathbf{w} \cdot \mathbf{q}}{\|\mathbf{q}\|^2}$, and pick the clip minimizing row MSE. This achieves **`~0.993+` cosine similarity** with **zero group scales**.
  - On the GPU (`dit_w4row_128x128_f16.comp` & `dit_w4row_128x128_res_gate.comp`), nibbles are stored biased by `+8` (`[1..15]`) and unpacked branchlessly on LDS load in 3 bitwise ops:
    ```glsl
    #define UNPACK_S4(nib) int(((nib) & 0x07070707u) | (((~(nib) & 0x08080808u) >> 3u) * 0xF8u))
    ```
  - The entire `K`-loop accumulates in **pure `int32` registers (`acc[8][8]`) using `v_dot4c_i32_i8`**, converting to float and applying `row_scale` **only once at the epilogue** — identical compute speed to W8A8, with **2× lower VRAM & PCIe/RAM bandwidth**!
- **Boundary-block sensitivity (golden recipe):** Quantizing blocks `0..3` or the final blocks `48..49` to 4-bit introduced visible texture/color drift. Keeping blocks `0..3` and `48..49` in pure `W8` and packing `4..47` in `W4-Row` (`vela-pack ... --w4-row`) shrinks a 20B checkpoint from `~18.5 GiB` down to `~11.05 GiB` while staying virtually indistinguishable from W8/Q8.

### 3.4 Fused Kernels & Shader Suite (25 Shaders)
- **Fused Activation Prep:** `dit_rmsnorm_adaln_convrot_quant.comp`, `dit_convrot_quant.comp`, and `dit_swiglu_convrot_quant.comp` fuse normalization, AdaLN modulation, H256 Walsh-Hadamard rotation, and dynamic per-token INT8 quantization into a single pass (zero intermediate FP32 round-trips to VRAM).
- **Fused Gated Residual Epilogue:** `dit_*_128x128_res_gate.comp` fuses `o_proj` / `mlp.down` GEMM directly with the AdaLN gate multiply and residual addition into `d_x`.
- **Dual-Output GEMM:** `128×128` output tiles with `K=64` step, `subgroupSize == 32` (`VK_EXT_subgroup_size_control` + `computeFullSubgroups`).

---

## 4. Attention Engineering: SOL-256 + SageAttention2

### 4.1 Pipeline
1. `qk_norm_rope_f16.comp`: Fused QK-RMSNorm + 3D RoPE (`t, h, w`) producing head-major FP16 `Q, K, V`.
2. `kv_prep_sage2_fast.comp`: Mean-centers `K` (SageAttention2 smoothing) and quantizes `Q`, `K`, and `V` to INT8 with per-block/per-head scales.
3. `sol_route.comp`: **Sparse Output-Locality (SOL-256)** block router. Computes block-level importance scores between query tiles and key tiles, always preserving a local neighborhood (`sol_local_r = 2`) plus any block exceeding threshold `tau` relative to the row max.
4. `sol_sage2_int8_rdna2.comp` (or `sol_sage_attn_rdna2.comp` when `VELA_ATTN_FP16=1`): Computes sparse FlashAttention using hardware INT8 `v_dot4c_i32_i8` for both $QK^T$ and $PV$!

### 4.2 Critical Quality Discoveries on `tau` & Step-0 Routing
Systematic side-by-side testing against NVIDIA A100-40GB (`seed 42`, `--rng cpu`) revealed a crucial rule:
- **Step 0 (`sigma ≈ 1.0`, pure noise) locks global layout, camera framing, and limb/hand structure.** Aggressive sparsity (`tau = 0.85`) on Step 0 caused extra fingers, warped cups/objects, and composition drift relative to the A100 reference.
- **Once Step 0 locks global structure, steps `1..N` tolerate substantial sparsity cleanly:**
  - **50-block full-rank models (20B LightX2V / base MiniMax-H3):**
    - Step 0: **`tau = -1000.0` (100% dense)**
    - Steps `1..N`: **`tau = 0.20`**, `sol_reuse = 1` (fresh SOL route every block; `reuse > 1` degraded early-frame quality on full-rank 50-block models).
    - Short sequences (`L < 3500`): `-100.0` (dense, negligible cost).
  - **47-block HyperFlow H3 Flash (14B):**
    - Step 0: **`tau = 0.20`** (empirically matched A100 composition & hand anatomy identically while saving `~90 s` compared to Step-0 100% dense).
    - Steps `1..N` (`L > 10000`): **`tau = 0.85`**, `sol_reuse = 2` (mask reused every 2 blocks).
    - *Why we settled on `(0.20, 0.85)`:* Tested all 4 combinations against A100-40GB (`dense + 0.85` = 11m 52s, `0.20 all` = 13m 10s, `0.20 + 0.85` = **10m 22s**, `0.85 all` = 9m 45s with visible hand/detail degradation). `(0.20, 0.85)` was the clear Pareto optimum.

### 4.3 GPU TDR / Ring-Timeout Protection
On `768×1344 × 124f` (`L ≈ 30,000+`), submitting all 28 dense attention heads in a single Vulkan command buffer can exceed AMDGPU's 10s ring timeout or Windows' 2s TDR timeout (`VK_ERROR_DEVICE_LOST`).
- `vela.cpp` automatically enables `split_tdr` when `L > 14000` (separating Attention and FFN submissions), and `use_hsplit` when `L > 20000` (chunking heads in slices of `h_step = 8` when dense & `L > 25000`, otherwise `h_step = 14`).

---

## 5. Memory Residency, Async DMA & Page-Cache Control

To run 11–14 GiB models on 8 GiB VRAM + 24 GiB RAM without stuttering or SSD thrashing:
1. **Live VRAM Budget (`vk_ctx.hpp`):** Queries `VK_EXT_memory_budget` (`heapBudget - heapUsage`) at runtime. On an 8 GiB GPU, Vela reserves space for its **Compact Aliased Activation Arena** (reusing buffer offsets across non-overlapping intermediates) plus 2 double-buffered streaming slots (`vram_stream_slot[0..1]`), then pins as many transformer blocks permanently in VRAM as fit. On 16–24 GiB+ GPUs, **100% of blocks pin in VRAM** with zero streaming.
2. **3-Stage Async Pipeline (CPU → Pinned Staging → Async Transfer Queue → Compute Queue):**
   - While `compute_queue` executes block `b` from `vram_stream_slot[b & 1]`, `transfer_queue` asynchronously DMAs block `b + 1` from `host_stg[(b+1) & 1]` into `vram_stream_slot[(b+1) & 1]` synchronized via Vulkan semaphores, while OpenMP threads copy block `b + 2` from `mmap` into the next staging buffer.
3. **Smart RAM-Hot vs. NVMe-Tail Policy (`vela.cpp:900-957`):**
   - Queries OS available RAM (`MemAvailable` on Linux, `GlobalMemoryStatusEx` on Windows), reserves `2.4 GiB` for the OS, and marks streamed blocks as either **RAM-hot** (kept in page cache — prioritizing the final 6 refinement blocks first, then earliest blocks forward) or **ephemeral NVMe-tail** (`madvise(MADV_DONTNEED)` immediately after copy).
   - **Why this matters:** Without `ephemeral_mmap` eviction when model size > free RAM, Linux's LRU evicts *earlier* hot blocks and triggers a catastrophic SSD read storm on every single denoising step.
4. **System RAM Channel Note:** Because streamed blocks are copied from system RAM to PCIe staging buffers at every step, dual-channel (symmetric) DDR4/DDR5 RAM bandwidth directly improves streaming headroom whenever compute time per block approaches PCIe/RAM copy time.
5. **End-of-Diffusion VRAM Release:** On `req.is_last_step == true`, `release_vram()` frees all pinned DiT VRAM buffers before returning so Sol-VAE and Audio-VAE get the full 8 GiB VRAM immediately.

---

## 6. Sol-H3-VAE Accelerator (`vela_vae.cpp`)

The MiniMax-H3 Sol-VAE is a 24-layer Vision Transformer (`hidden_size = 2048`, `patch_size_t = 4`, `16×16` spatial upscale) with alternating normal/shifted SOL windowed attention and `int8_convrot` weights.
- Stock `sd.cpp` Vulkan took **`10m 22s` (`621.7 s`)** at `768×1344 × 124f` (and OOMed without `--temporal-tiling`).
- `vela_vae.cpp` loads the `int8_convrot` `.safetensors` weights directly, packs them into `128×64` tiles in host memory, double-buffers 2 blocks at a time over `transfer_queue` + `compute_queue`, and runs 8 fused Vulkan 1.3 shaders (`vae_rmsnorm_convrot_quant`, `vae_w8a8_128x128_f16`, `vae_w8a8_128x128_res`, `vae_qk_rope`, `vae_sol_attn`, `vae_swiglu_convrot_quant`, `vae_layernorm`, `vae_fp16_gemm`).
- **Result:** Decodes `768×1344 × 124f` (`149,224` tokens) in **`40.1 s` (`38.2 s` GPU)** on 8 GiB VRAM — **`15.5×` faster** than stock `sd.cpp` Vulkan, with zero temporal tiling seams!

---

## 7. Critical Bugs Solved & Lessons Learned

Keep these lessons in mind before re-introducing or tweaking related code:

1. **Stale `d_tok_mod` cache broke audio (`98cc76a`):**
   - *Symptom:* Metallic/scraping brick-like audio artifacts when `--flow-shift` differed between video and audio (e.g., `6.0` or `12.0`).
   - *Root cause:* `d_tok_mod` was only re-uploaded when `L` changed, ignoring changes in `seg.modulation_row` across steps/modalities.
   - *Fix:* Hash `(seg.start, seg.end, seg.modulation_row)` into `cached_seg_hash` and re-upload whenever the hash changes.
2. **LightX2V 4-step `DiscreteScheduler` sigma mismatch:**
   - *Symptom:* Severe double-vision / ghosting / duplicate arms on *both* Vela and A100 CUDA when running LightX2V 4-step without explicit `--sigmas`.
   - *Root cause:* `sd.cpp`'s default `DiscreteScheduler` placed step 4 at `sigma = 0.006` instead of LightX2V's trained uniform-`q` grid `1.0,0.947368,0.857143,0.666667,0.0`.
   - *Takeaway:* Always verify scheduler/sigma parity on a reference run first — visual artifacts are frequently checkpoint scheduler mismatches, not engine bugs.
3. **Cross-platform RNG divergence (`std_default` vs `cpu`):**
   - *Symptom:* Identical prompt + seed produced completely different people and camera framing on Linux vs Colab A100.
   - *Root cause:* `std::normal_distribution` (`--rng std_default`) is implementation-defined across GCC/libstdc++/MSVC/CUDA.
   - *Fix:* Always use `--rng cpu --sampler-rng cpu` for reproducible cross-hardware benchmarks.
4. **Why TaylorSeer & Res-ToMe are OFF by default:**
   - Both **TaylorSeer** (trunk residual forecasting across steps, `VELA_TAYLOR`) and **Res-ToMe** (token merging in middle blocks, `VELA_TOME_*` / `VELA_PROG`) are implemented in `vela.cpp` and delivered large extra speedups in experiments.
   - However, on 4–6 step distilled video models (where each step makes a huge jump along the trajectory), aggressive token merging or residual skipping introduced **temporal flicker, limb teleportation, background fade artifacts, and phantom fingers** when inspected frame-by-frame.
   - They remain available as opt-in env vars for research/experimentation, while Vela's default path stays **100% full-resolution, zero-skip, lossless-trajectory** (`turbo_hires` only tunes `sol_tau` and `sol_reuse`, never enables ToMe).
5. **Why FTLC (Fast Tiny Linker/Compiler) was evaluated and rejected:**
   - Evaluated as an experimental C++ compiler/linker for faster builds, but dropped because it lacks dynamic library linking (`libvulkan.so`), OpenMP support, and `.o`/`.a` archive interop needed by `stable-diffusion.cpp`. Standard GCC/Clang + Ninja + MSVC remain the supported toolchain.
6. **Cross-platform CI traps solved:**
   - Ubuntu 24.04's `glslang-tools` (14.0) fails on `GL_EXT_integer_dot_product` → CI installs Khronos `glslang 16.7.0`.
   - MSVC `/openmp:llvm` rejects `#pragma omp simd` (requires `/openmp:experimental`) and `collapse(2)` inside lambdas (`C3015`) → `#if !defined(_MSC_VER)` on `simd`, flattened single loops inside lambdas.
   - Passing `-DCMAKE_CXX_FLAGS="/bigobj"` alone on MSVC wipes out `/EHsc` → always pass `"/EHsc /bigobj"`.

---

## 8. Environment Variables Reference

All variables also accept legacy `H3_NAVI_*` aliases via `vela_getenv()`. Default operation requires **zero** env vars.

### Core Control & Memory
| Variable | Default | Description |
| :--- | :--- | :--- |
| `VELA` | Auto (`1` for `.vela`) | Set `0` to disable both Vela DiT and Sol-VAE (fall back to stock `sd.cpp`); set `1` to force Vela DiT when using `VELA_MODEL` |
| `VELA_VAE` | `1` | Set `0` to disable Vela's Sol-VAE accelerator only |
| `VELA_MODEL` | From `--diffusion-model` | Explicit `.vela` file path when `--diffusion-model` points to a non-`.vela` file |
| `VELA_VAE_MODEL` | Auto from `--vae` | Explicit Sol-VAE `.safetensors` path override |
| `VELA_SHADERS` | Embedded SPIR-V | Directory path to override embedded shaders with external `.spv` files |
| `VELA_VRAM_MIB` | Auto (`VK_EXT_memory_budget`) | Override VRAM budget in MiB (`5200` baseline on 8 GiB cards; auto-scales on 12–24 GiB+) |
| `VELA_RAM_CACHE_MIB` | Auto (`MemAvail - 2.4 GiB`) | Override host RAM page-cache budget for streamed blocks |

### Attention & Precision
| Variable | Default | Description |
| :--- | :--- | :--- |
| `VELA_SOL_TAU` | Auto (`-1000`/`0.20` 50-blk; `0.20`/`0.85` 47-blk) | Override SOL sparsity threshold across **all** steps (`-1000` = 100% dense) |
| `VELA_SOL_TAU_HI` | Unset (`-9999`) | Override SOL threshold specifically when `L > 10000` |
| `VELA_SOL_LOCAL_R` | `2` | Local SOL tile radius always kept dense |
| `VELA_SOL_REUSE` | Auto (`1` 50-blk, `2` 47-blk) | Reuse SOL block routing mask every `N` blocks |
| `VELA_ATTN_FP16` | `0` | Set `1` to use FP16 $PV$ attention (`sol_sage_attn_rdna2`) instead of full-INT8 Sage2 (`sol_sage2_int8_rdna2`) |
| `VELA_TURBO_HIRES` | `1` | Enables automatic high-res (`L > 10000`) SOL `tau`/`reuse` profile (0% ToMe); set `0` to use base `sol_tau` |

### Diagnostics & Experimental Research Knobs (OFF by default)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `VELA_PROFILE` | `0` | Set `1` to print per-op GPU latency breakdown per block/step |
| `VELA_ANALYZE` | `0` | Set `1` to log per-block residual cosine similarity across steps |
| `VELA_TAYLOR` | Off | Experimental trunk residual forecasting (`"auto"` or `"steps:b_start:b_end:beta"`) |
| `VELA_ALLOW_LAST_TAYLOR` | `0` | Allow TaylorSeer skip on the final denoising step |
| `VELA_CS_TAYLOR` | Off | Cross-scale TaylorSeer (`"b_start:b_end:scale"`) for draft→hires handoff experiments |
| `VELA_TOME_START` / `_END` | `-1` (Off) | Experimental Res-ToMe block range (plus `VELA_TOME_MIN_L`, `_R1`, `_R2`, `_ALPHA`, `_MIN_SIM`, `_SKIP_LAST`, `_SCHED`) |
| `VELA_PROG` | Off | Per-step progressive pyramid schedule (`"s:e:rx:ry:rt:minsim:tau:alpha;..."`) |

---

## 9. Verified 3-Way Reference Benchmark

**Workload:** `768×1344` (9:16), `124 frames` (5.17s @ 24 fps), HyperFlow H3 Flash 14B, 6 steps (`hyperflow-h3-flash-6`, `--flow-shift 12.0`, `--cfg-scale 1.0`, `--seed 42`, `--rng cpu --sampler-rng cpu`), synchronized video + audio.

| Setup | Prompt Encode | DiT (6 steps) | Sol-VAE | Audio-VAE | **Total** | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RX 6600M 8 GiB — Stock `sd.cpp` Vulkan\* | `9.9 s` | `4,617.9 s` (`1h 16m 58s`) | `621.7 s` (`10m 22s`) | `2.7 s` | **`1h 27m 36s`** | `1.00×` |
| **RX 6600M 8 GiB — Vela (`.vela`, default)** | `11.0 s` | **`563.5 s` (`9m 23s`)** | **`40.1 s`** (`38.2 s` GPU) | `2.9 s` | **`10m 22s`** | **`8.45×`** |
| NVIDIA A100-SXM4-40GB — Stock `sd.cpp` CUDA | `6.8 s` | `348.2 s` (`5m 48s`) | `10.1 s` | `2.5 s` | **`6m 13s`** | `14.1×` |

*\*Stock `sd.cpp` Vulkan required `--model-args minimax_h3_attn_chunk_budget=0.25 --max-vram 5.5 --temporal-tiling` to avoid a 9.4 GiB VRAM OOM / `ErrorDeviceLost` on 8 GiB VRAM. All three runs produced matching subject identity, framing, motion, and synchronized audio.*

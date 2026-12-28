# AGENTS.md — AI Agent Guide for Vela

This document gives AI coding agents the essential context, invariants, and workflows required to safely modify, debug, benchmark, and release **Vela**.

For the deep technical breakdown of quantization, shaders, attention routing, solved bugs, and tuning experiments, read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 1. What Vela Is (and Is Not)

- **Vela** is a standalone **Vulkan 1.3** compute inference engine (`libvela.a`) for **MiniMax-H3** joint video+audio diffusion (DiT + Sol-H3-VAE), integrated into upstream [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) via a minimal 4-file patch (`sdcpp-vela.patch`).
- **We do NOT maintain a fork of `stable-diffusion.cpp`.** All integration glue lives inside `sdcpp-vela.patch` (4 files: `CMakeLists.txt`, `src/model/diffusion/minimax_h3.hpp`, `src/model/vae/minimax_h3_vae.hpp`, `src/model_loader.cpp`).
- **All 25 SPIR-V shaders are embedded into `libvela.a`** at build time via `embed_shaders.py` → `vela_embedded_spv.hpp`. End users never need an external `shaders/` folder at runtime.
- **Standalone `.vela` checkpoints** are detected directly in `sd.cpp`'s `ModelLoader` (magic `"VELA"` or legacy `"H3R2"`, format v2) and allocate **0 MiB** of `ggml` DiT weights.

---

## 2. Repository Map

| Path | Role |
| :--- | :--- |
| `vela_api.h` | Public C++ boundary called from `sd.cpp` (`vela::forward`, `vela::decode_sol_vae`, `vela::release_vram`) |
| `vela_format.hpp` | Binary `.vela` container header (`FileHeader`, `TensorEntry`, `TensorKind`) |
| `vk_ctx.hpp` | Vulkan 1.3 device selection, capability gating, `VK_EXT_memory_budget` query, compute + async transfer queues |
| `platform.hpp` | Cross-platform `MmapFile` (`mmap`/`madvise` on POSIX, `MapViewOfFile` on Win32) & available RAM query |
| `vela.cpp` | MiniMax-H3 DiT engine: VRAM residency manager, 3-stage async DMA streamer, aliased arena, SOL+Sage2 dispatch, optional TaylorSeer/ToMe hooks |
| `vela_vae.cpp` | Sol-H3-VAE 24-layer INT8+ConvRot Vulkan decoder |
| `vela_pack.cpp` | `.safetensors` (`int8_convrot` or FP16/BF16/F32) → `.vela` converter (`W8` / `W4-Row` / `W4g64`) |
| `vela_pack_gguf.cpp` | `.gguf` (`Q4_K`/`Q6_K`/`F16`/`BF16`/`F32`) → `.vela` converter (pure C++20 STL, zero POSIX deps) |
| `shaders/*.comp` | 25 GLSL Vulkan 1.3 compute shaders (compiled with `glslangValidator` / `glslc`, embedded by `embed_shaders.py`) |
| `sdcpp-vela.patch` | Minimal 4-file patch against pinned upstream `stable-diffusion.cpp` (`400a53052b71177602590abfb33f8a39829d7d0a`) |
| `scripts/build-sdcpp.{sh,ps1}` | 1-command build scripts for Linux/macOS and Windows |
| `.github/workflows/release.yml` | CI & automated release builds for Linux x64 and Windows x64 |
| `docs/ARCHITECTURE.md` | Deep engineering notes, design trade-offs, solved bugs, and env var reference |
| `docs/HUGGINGFACE_MODEL_CARD.md` | Template model card for pre-packed `.vela` Hugging Face repos |

---

## 3. Build & Verification Commands

### Build everything (Linux/macOS)
```bash
./scripts/build-sdcpp.sh
# Optional overrides:
# SDCPP_DIR=/path/to/existing/sdcpp SDCPP_REF=<commit> ./scripts/build-sdcpp.sh
```

### Build standalone packer tools only
```bash
cmake -S . -B build-tools -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-tools --target vela-pack vela-pack-gguf -j
```

### Rebase / verify `sdcpp-vela.patch`
Whenever updating the pinned upstream `stable-diffusion.cpp` commit:
1. Update the patch against a clean upstream checkout and generate with `git diff --src-prefix=a/ --dst-prefix=b/ > sdcpp-vela.patch`.
2. Verify clean zero-fuzz application: `git -C <sdcpp> apply --check --verbose /path/to/vela/sdcpp-vela.patch`.
3. Update the default `SDCPP_REF` commit SHA in **all three places**:
   - `.github/workflows/release.yml` (both Linux and Windows clone steps)
   - `scripts/build-sdcpp.sh`
   - `scripts/build-sdcpp.ps1`

---

## 4. Non-Negotiable Invariants (Do Not Break)

Read these carefully before touching C++, GLSL, CMake, or `sdcpp-vela.patch`:

1. **Cross-platform CI compatibility (Linux GCC + Windows MSVC):**
   - **GLSL compiler version:** Our shaders require `GL_EXT_integer_dot_product` (`glslang >= 15` / Vulkan SDK `>= 1.3.296`). Ubuntu 24.04's apt `glslang-tools` (14.0) is too old — Linux CI installs Khronos `glslang 16.7.0` directly.
   - **MSVC `/openmp:llvm` quirks:**
     - Always guard `#pragma omp simd` with `#if !defined(_MSC_VER)` (MSVC rejects `simd` without `/openmp:experimental`).
     - Never put `#pragma omp parallel for collapse(2)` inside a C++ lambda (MSVC emits `C3015`); flatten to a single loop (`for (int64_t th = 0; th < A * B; ++th)`) instead.
   - **Include paths in `sdcpp-vela.patch`:** Always `#include "vela_api.h"` or `#include "vela_format.hpp"` — **never** relative paths like `../../../../vela/vela_api.h` (CI clones `sdcpp` *inside* `vela/`).
   - **Windows OpenMP runtime:** `release.yml` bundles `libomp140.x86_64.dll` next to the `.exe` binaries because Vela links `/openmp:llvm`. Keep this intact.
2. **Modulation cache hash (`cached_seg_hash` in `vela.cpp`):**
   - `d_tok_mod` maps every token to its AdaLN modulation row. Video and audio segments can have different `flow_shift` / `modulation_row` across steps or I2V conditions.
   - `cached_seg_hash` MUST hash `seg.start`, `seg.end`, **and** `seg.modulation_row` — never cache on token count `L` alone, or audio degrades into metallic/scraping artifacts.
3. **Step-0 attention conservatism:**
   - Step 0 (`sigma ~= 1.0`, pure noise) establishes global composition, camera framing, and limb/hand anatomy.
   - Default Step-0 `cur_step_tau` is **`-1000.0` (100% dense)** for 50-block full-rank models and **`0.20`** for 47-block HyperFlow. Do **not** make Step 0 aggressively sparse (`>= 0.85`), or anatomy/framing will diverge from reference CUDA output.
4. **GPU TDR / ring-timeout safety on high token counts (`L > 14000`):**
   - `vela.cpp` splits large blocks into separate Attention and FFN command-buffer submissions (`split_tdr`), and when `L > 20000` further splits attention across head chunks (`h_step = 8` when dense & `L > 25000`, else `14`).
   - Do **not** merge dense high-res attention across all 28 heads into a single submit on 8 GiB consumer GPUs, or AMDGPU (10s ring timeout) / Windows TDR (2s) will trigger `VK_ERROR_DEVICE_LOST`.
5. **Sol-VAE `shifted_rope` ordering in `sdcpp-vela.patch`:**
   - `shifted_rope = build_rope(shape[0], shape[1], shape[2], true)` MUST be computed **before** calling `vela::decode_sol_vae(vreq)`.
6. **VRAM handoff on final DiT step:**
   - When `req.is_last_step == true`, Vela releases its pinned DiT VRAM blocks so Sol-VAE and Audio-VAE have full VRAM immediately afterward.
7. **Legacy env var compatibility:**
   - Always read env vars through `vela_getenv("VELA_...", "H3_NAVI_...")` so existing user scripts using legacy `H3_NAVI_*` names keep working.

---

## 5. Benchmarking & Quality Testing Guidelines

When validating any speed or quality change:

1. **Always pass `--rng cpu --sampler-rng cpu` and a fixed `--seed`** (e.g. `--seed 42`). Stock `std_default` RNG differs across GCC/libstdc++, MSVC, and CUDA platforms and will produce completely unrelated videos even with the same seed.
2. **Use checkpoint-exact sigmas & flow shift:**
   - **HyperFlow H3 Flash 14B (6 steps):** `--sampling-method euler --steps 6 --flow-shift 12.0 --sigmas hyperflow-h3-flash-6 --cfg-scale 1.0`
   - **LightX2V 20B Turbo 4-step v1.3:** `--sampling-method euler --steps 4 --flow-shift 6.0 --sigmas 1.0,0.947368,0.857143,0.666667,0.0 --cfg-scale 1.0` (omitting `--sigmas` triggers `sd.cpp`'s `DiscreteScheduler` bug at step 4 and produces double-vision/ghosting).
3. **Iterate fast with short clips, but match prompt complexity to duration:**
   - Use `22`–`25` frames (~1s @ 24 fps) to iterate quickly on shader/kernel changes, then validate on full 5s (`124` frames) clips.
   - **Prompt-compression rule:** Never cram 3 sequential actions (e.g., lift mug + sip + set down + smile) into a 1-second clip — the model compresses all motions simultaneously and produces duplicate limbs. For 1-second tests, use a single simple motion (e.g., subtle gaze shift + smile).
4. **Never judge video quality from a single frame or isolated crop:**
   - Inspect both **1:1 detail crops** (skin texture, fingers, eyes, text) AND a **multi-frame contact sheet** (temporal continuity, limb teleportation, background fade/flicker) AND compare directly against a dense/reference baseline using the same seed.
   - Listen to or inspect the **audio track** too — DiT bugs in modulation rows or segment spans often manifest as metallic/scraping audio before they become obvious visually.
5. **Profiling:** Set `VELA_PROFILE=1` to print per-operator GPU timings (RMSNorm/ConvRot, QKV, QK-RoPE, SOL route, Sage2 attn, O-proj, MLP, DMA wait).

# AGENTS.md

Non-obvious gotchas and invariants learned by trial and error. For full technical rationale and rejected experiments, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Integration & Cross-Platform CI Traps
- **No `sd.cpp` fork:** Keep all `stable-diffusion.cpp` glue in `sdcpp-vela.patch`. Use `#include "vela_api.h"` / `#include "vela_format.hpp"` — never relative paths like `../../../../vela/...` (CI clones `sdcpp` *inside* `vela/`). When bumping the pinned `SDCPP_REF`, update all 3 files: `.github/workflows/release.yml`, `scripts/build-sdcpp.sh`, and `scripts/build-sdcpp.ps1`.
- **GLSL compiler version:** Shaders require `GL_EXT_integer_dot_product` (`glslang >= 15`). Ubuntu 24.04's apt `glslang-tools` (14.0) fails to compile them.
- **MSVC `/openmp:llvm` quirks:** Guard `#pragma omp simd` with `#if !defined(_MSC_VER)` (otherwise MSVC errors with `C7660`), and never use `#pragma omp parallel for collapse(2)` inside a lambda (MSVC emits `C3015` — flatten to one loop). Keep `libomp140.x86_64.dll` bundled in Windows release archives.

## Runtime & Kernel Invariants
- **`d_tok_mod` cache (`cached_seg_hash`):** Must hash `seg.modulation_row` alongside `start`/`end`. Caching on token count `L` alone corrupts audio (metallic/scraping artifacts) whenever video and audio use different `flow_shift` values.
- **Step-0 attention & TDR safety:** Step 0 (`sigma ~= 1.0`) locks global composition and anatomy — do not make it aggressively sparse. Keep `split_tdr` (`L > 14000`) and head-chunking (`L > 20000`, `h_step = 8` when dense & `L > 25000`) intact, or consumer GPUs hit AMDGPU 10s / Windows 2s TDR (`VK_ERROR_DEVICE_LOST`).
- **Legacy env aliases:** Keep reading env vars via `vela_getenv("VELA_...", "H3_NAVI_...")`.

## Benchmarking & Testing Gotchas
- **Cross-backend reproducibility:** Always pass `--rng cpu --sampler-rng cpu` with a fixed `--seed`. `std_default` diverges across libstdc++/MSVC/CUDA and produces unrelated videos even on the same seed.
- **LightX2V 4-step sigmas:** Always pass `--sigmas 1.0,0.947368,0.857143,0.666667,0.0`. Omitting it triggers `sd.cpp`'s `DiscreteScheduler` bug (step 4 at `0.006`) and causes severe ghosting/double-vision on every backend.
- **Short-clip iteration prompts:** When iterating on ~1s (`22`–`25` frames) clips, use a single simple motion. Multi-action prompts get compressed into the same second and create false duplicate-limb artifacts unrelated to engine quality.

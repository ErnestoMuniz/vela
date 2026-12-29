# AGENTS.md

Non-obvious gotchas and invariants for the standalone Blood/Vulkan Vela engine. For historical rationale from the C++ / `stable-diffusion.cpp` era (tag `v0.1.0`), see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Platform & Toolchain
- **Linux-only for now:** `package.blood` links only `vulkan` on Linux, and `ffi.blood` uses POSIX syscalls (`open`, `close`, `lseek`, `mmap`, `munmap`, `madvise`).
- **Blood version:** Built with `blood 0.0.25` (plus `clang` via `PATH` or `BLOOD_CC`). On this machine it lives at `~/.blood/bin/blood` (toolchain `v0.0.25`).
- **GLSL compiler version:** Shaders require `GL_EXT_integer_dot_product` (`glslang >= 15`). Ubuntu 24.04's apt `glslang-tools` (14.0) fails to compile them.

## Runtime & Packaging Invariants
- **External shaders and tokenizer:** `main.blood` resolves shaders from `<exe_dir>/spv` and the tokenizer from `<exe_dir>/assets/qwen2_merges.txt`. `build.sh` copies `assets/qwen2_merges.txt` into `build/assets/` so `build/` and release archives stay self-contained.
- **`ffmpeg` runtime dependency:** Required on `PATH` for both decoding keyframes (`image.blood`) and muxing output MP4 (`output.blood`).
- **Shared-memory barrier in RMSNorm shaders:** `shaders/dit_rmsnorm_adaln_convrot_quant.comp` and `shaders/vae_rmsnorm_convrot_quant.comp` require a `barrier()` right after reading `s_red[0]` before reusing `s_red`, or output becomes nondeterministic across identical runs.
- **Step-0 attention:** Step 0 (`sigma ~= 1.0`) locks global composition and anatomy — do not make it aggressively sparse.
- **GGUF embedding reader:** Currently supports `BF16` and `Q3_K` only (`Qwen3-VL-8B-Instruct` must be `Q3_K_M`).

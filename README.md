# Vela

**Vela** is a standalone, high-throughput **Vulkan 1.3** inference engine for **MiniMax-H3** video+audio diffusion models (both **20B 50-block full-rank** checkpoints like LightX2V Turbo / base FL2VA and **14B 47-block HyperFlow H3 Flash** checkpoints), built as a lightweight drop-in accelerator for [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Designed to make 14B–20B joint video+audio generation genuinely usable on consumer **8 GiB VRAM** GPUs (tested on AMD RX 6600M / RDNA2) and automatically scale to pin the full model in VRAM on 16 GiB+ cards — with **zero** CUDA dependency, **zero** external shader folders, and **zero** manual environment variables.

## Benchmark (`768×1344` 9:16, 124 frames = 5.17s @ 24 fps, Video + Synchronized Audio)

### HyperFlow H3 Flash 14B — 6 steps (`hyperflow-h3-flash-6`, `seed 42`, `--rng cpu`)

| Setup | Prompt Encode | DiT (6 steps) | Sol-VAE Decode | Audio-VAE | **Total Time** | **Speedup vs. stock `sd.cpp`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD RX 6600M 8 GiB** — stock `sd.cpp` Vulkan\* | `9.9 s` | `1h 16m 58s` (`4,617.9 s`) | `10m 22s` (`621.7 s`) | `2.7 s` | **`1h 27m 36s`** | `1.00×` |
| **AMD RX 6600M 8 GiB — Vela** (`.vela`, default) | `11.0 s` | `9m 23s` (`563.5 s`) | `40.1 s` (`38.2 s` GPU) | `2.9 s` | **`10m 22s`** | **`8.45×` faster** (`8.2×` DiT / `15.5×` VAE) |
| **NVIDIA A100-SXM4-40GB** — stock `sd.cpp` CUDA | `6.8 s` | `5m 48s` (`348.2 s`) | `10.1 s` | `2.5 s` | **`6m 13s`** | *(Vela on 8 GiB RX 6600M is within **`1.67×`** of an A100!)* |

*\*Without Vela, stock `sd.cpp` hits a 9.4 GiB VRAM OOM / `ErrorDeviceLost` on an 8 GiB GPU at `768×1344×124f` unless `--model-args minimax_h3_attn_chunk_budget=0.25 --max-vram 5.5 --temporal-tiling` are passed. With Vela, it runs out-of-the-box with zero tiling artifacts.*

### MiniMax-H3 FL2VA 20B Full-Rank + LightX2V Turbo 4-step v1.3 (`768×1344 × 124f`, 4 steps)

| Setup | DiT (4 steps) | Sol-VAE Decode | **Total Time** |
| :--- | :---: | :---: | :---: |
| **AMD RX 6600M 8 GiB — Vela** (`w4row.vela`, `11.05 GiB`) | `9m 47s` (`587.5 s`) | `39.7 s` | **`10m 45s`** |
| **NVIDIA A100-SXM4-80GB** — stock `sd.cpp` CUDA (`int8_convrot`) | `3m 18s` (`197.8 s`) | `18.6 s` | **`3m 48s`** (`2.83×` vs. RX 6600M + Vela) |

### Short-Clip Snapshot (AMD RX 6600M 8 GiB)

| Model | Resolution × Frames | Steps | Total Time |
| :--- | :--- | :---: | :---: |
| MiniMax-H3 20B (`.vela`, W4-Row) | `512×512 × 22f` (1s) | 4 | **~33 s** (`29s` DiT + `3s` Sol-VAE) |
| MiniMax-H3 20B (`.vela`, W4-Row) | `768×1344 × 22f` (1s) | 4 | **~1m 35s** (`75s` DiT + `8s` Sol-VAE) |

## Architecture Highlights

- **ConvRot-W4-Row + W8A8 (`v_dot4c_i32_i8`)**: Packs 20B `int8_convrot` weights into an `~11 GiB` standalone `.vela` file (W4-row for main trunk projections, W8 for boundary/refiner blocks), unpacking nibbles on-the-fly in registers directly into hardware `INT8` 4-way dot products (`VK_KHR_shader_integer_dot_product`).
- **SOL + Sage2 FULL-INT8 Attention**: Sparse Output-Locality block routing fused with INT8 quantized $Q K^T$ and $P V$ FlashAttention kernels (`sol_sage2_int8`), with dense / conservative Step-0 routing to lock global layout and anatomy before sparse refinement on subsequent steps.
- **3-Stage Async DMA Streaming**: Automatically queries live free VRAM via `VK_EXT_memory_budget`, pins as many transformer blocks in VRAM as safely fit, and streams the remaining blocks from system RAM over asynchronous PCIe transfer queues overlapped with GPU compute.
- **Accelerated Sol-VAE Decoder**: Dedicated Vulkan W8A8+ConvRot Sol-H3-VAE decoder (`vela_vae.cpp`) that auto-detects your `--vae` file and decodes `768×1344 × 124f` (`149,224` tokens) in `~38 s` on 8 GiB VRAM (`15.5×` faster than stock `sd.cpp` Vulkan!).
- **100% Portable Binaries**: All 25 compiled SPIR-V compute shaders are embedded directly inside `libvela.a` at build time.
- **Standalone `.vela` Checkpoints**: Pass a `.vela` file directly to `sd-cli --diffusion-model` with **0 MiB** `ggml` DiT weight allocation — no duplicate `.safetensors` or `.gguf` file required.
- **Graceful Fallback**: Verifies Vulkan 1.3 + `VK_KHR_shader_integer_dot_product` + `subgroupSize == 32` at runtime and falls back cleanly to standard `stable-diffusion.cpp` on unsupported GPUs.

For a deeper technical dive into the quantization format, shaders, SOL+Sage2 routing, memory streaming, and solved edge cases, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (and [`AGENTS.md`](AGENTS.md) for AI contributor guidelines).

## Requirements

- **GPU**: Vulkan 1.3 capable GPU with:
  - `VK_KHR_shader_integer_dot_product` (`shaderIntegerDotProduct`)
  - `shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`
  - `subgroupSizeControl` supporting `subgroupSize == 32`
  - Supported on AMD RDNA2 / RDNA3 / RDNA4 (Linux RADV or Windows), NVIDIA Turing / Ampere / Ada / Blackwell, and Intel Arc (with subgroup 32 support).
- **Build tools** (only if building from source): CMake ≥ 3.20, C++20 compiler (GCC, Clang, or MSVC), Python 3, and `glslangValidator` / `glslang` **≥ 15** (or Vulkan SDK ≥ 1.3.296, required for `GL_EXT_integer_dot_product`; note Ubuntu 24.04's apt `glslang-tools` 14.0 is too old — use the LunarG Vulkan SDK or a recent [Khronos glslang release](https://github.com/KhronosGroup/glslang/releases)).

## Quick Start

### Option A: Download Prebuilt Binaries (Recommended)

Grab the latest prebuilt archive for **Linux x64** or **Windows x64** from [GitHub Releases](https://github.com/ErnestoMuniz/vela/releases). Each archive includes `sd-cli`, `sd-server` (with Vela and all 25 SPIR-V shaders embedded), `vela-pack`, and `vela-pack-gguf` — extract and run directly with zero compilation.

### Option B: Build from Source with `stable-diffusion.cpp`

Vela integrates with upstream `stable-diffusion.cpp` through a minimal 4-file patch (`sdcpp-vela.patch`), so there is no full fork to maintain.

#### Linux / macOS

```bash
git clone https://github.com/ErnestoMuniz/vela.git
cd vela
./scripts/build-sdcpp.sh
```

This clones `stable-diffusion.cpp` into `./stable-diffusion.cpp` (or uses an existing checkout via `SDCPP_DIR=/path/to/stable-diffusion.cpp`), applies `sdcpp-vela.patch`, compiles Vela's 25 shaders + `libvela.a` + `vela-pack` + `vela-pack-gguf`, and builds `sd-cli` and `sd-server`.

#### Windows (PowerShell + LunarG Vulkan SDK)

```powershell
git clone https://github.com/ErnestoMuniz/vela.git
cd vela
.\scripts\build-sdcpp.ps1
```

#### Manual CMake Integration

```bash
git clone https://github.com/leejet/stable-diffusion.cpp.git
git -C stable-diffusion.cpp apply /path/to/vela/sdcpp-vela.patch

cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_VULKAN=ON \
  -DSD_SERVER_BUILD_FRONTEND=OFF \
  -DSD_VELA_DIR=/path/to/vela

cmake --build stable-diffusion.cpp/build --target sd-cli sd-server -j
```

## Usage Examples

### 1. HyperFlow H3 Flash 14B (6 steps — Recommended)

```bash
./sd-cli -M vid_gen \
  --diffusion-model /path/to/minimax_h3_fl2va_hyperflow_flash_14b.vela \
  --llm /path/to/qwen3vl_32b_minimax_h3-Q2_K_M.gguf \
  --vae /path/to/minimax_h3_sol_vae_int8_convrot.safetensors \
  --audio-vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  -p "integrated_multimodal_description: [Shot 1] Medium close-up portrait of a young woman sitting by a sunlit cafe window in soft natural morning daylight. Holding a white ceramic coffee mug in her right hand, she gently raises it to take a warm sip, lowers the mug onto the wooden table, then looks warmly toward the camera with a natural relaxed smile. Cinematic 35mm film photography, natural realistic colors, realistic skin texture, shallow depth of field, smooth natural motion.

overall_soundscape: Quiet morning cafe room tone, a soft sip of coffee, and a gentle ceramic clink as the mug touches the saucer.

non_diegetic_music: N/A" \
  -W 768 -H 1344 --fps 24 --video-frames 124 \
  --sampling-method euler --steps 6 \
  --flow-shift 12.0 --sigmas hyperflow-h3-flash-6 \
  --cfg-scale 1.0 --seed 42 --rng cpu --sampler-rng cpu \
  --offload-to-cpu -o output.mp4
```

### 2. MiniMax-H3 FL2VA 20B + LightX2V Turbo 4-Step v1.3

> **Important:** LightX2V 4-step (`shift 6/3`) requires its exact 4-step uniform-`q` sigma grid (`1.0,0.947368,0.857143,0.666667,0.0`). Do **not** omit `--sigmas`, or `sd.cpp`'s default `DiscreteScheduler` will evaluate step 4 at `sigma = 0.006` and degrade output quality.

```bash
./sd-cli -M vid_gen \
  --diffusion-model /path/to/minimax_h3_fl2va_pruned_turbo_4step_v1.3_w4row.vela \
  --llm /path/to/qwen3vl_32b_minimax_h3-Q2_K_M.gguf \
  --vae /path/to/minimax_h3_sol_vae_int8_convrot.safetensors \
  --audio-vae /path/to/minimax_h3_audio_vae_fp32.safetensors \
  -p "integrated_multimodal_description: [Shot 1] ..." \
  -W 768 -H 1344 --fps 24 --video-frames 124 \
  --sampling-method euler --steps 4 \
  --flow-shift 6.0 --sigmas 1.0,0.947368,0.857143,0.666667,0.0 \
  --cfg-scale 1.0 --seed 42 --rng cpu --sampler-rng cpu \
  --offload-to-cpu -o output.mp4
```

## Converting Checkpoints to `.vela`

Convert an `int8_convrot` 20B MiniMax-H3 `.safetensors` checkpoint to standalone `.vela` (`W4-Row` on blocks `4..47`, pure `W8` on boundary blocks `0..3` & `48..49`, `~11.05 GiB`):

```bash
./vela-pack input_int8_convrot.safetensors output_w4row.vela --w4-row
```

Convert a GGUF checkpoint (such as HyperFlow H3 Flash 14B `Q4_K_M.gguf`):

```bash
./vela-pack-gguf minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf minimax_h3_fl2va_hyperflow_flash_14b.vela
```

Once converted, you can pass the `.vela` file directly to `--diffusion-model` and delete the source `.safetensors` / `.gguf` to save disk space.

## Optional Environment Variables

Vela works out of the box with zero environment variables. Advanced overrides:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VELA` | Enabled for `.vela` | Set to `0` to disable Vela DiT & Sol-VAE and fall back to stock `stable-diffusion.cpp` |
| `VELA_VAE` | Enabled (`1`) | Set to `0` to disable Vela's Sol-H3-VAE accelerator only |
| `VELA_VRAM_MIB` | Auto (`VK_EXT_memory_budget`) | Override VRAM budget in MiB (`5200` baseline on 8 GiB cards; auto-scales on 12–24 GiB+ cards) |
| `VELA_RAM_CACHE_MIB` | Auto (`MemAvailable - 2.4 GiB`) | Override system RAM cache budget for streamed blocks |
| `VELA_SOL_TAU` | Auto (`-1000` / `0.20` on 50-blk; `0.20` / `0.85` on 47-blk) | Override SOL attention sparsity threshold across all steps (`-1000` forces 100% dense) |
| `VELA_SOL_REUSE` | Auto (`1` on 50-blk, `2` on 47-blk) | SOL routing mask reuse cadence across blocks |
| `VELA_SHADERS` | Embedded in binary | Override directory to load custom `.spv` shaders from disk |

## Repository Layout

```text
vela/
├── AGENTS.md                  # AI coding agent guide & key invariants
├── CMakeLists.txt             # Cross-platform CMake build (Linux / Windows / macOS)
├── Makefile                   # Fast Linux Makefile build
├── vela_api.h                 # Public C API hooked by stable-diffusion.cpp
├── vela_format.hpp            # Binary .vela container format (magic "VELA", v2)
├── platform.hpp               # Cross-platform mmap + RAM query (POSIX / Win32)
├── vk_ctx.hpp                 # Vulkan 1.3 context, capability check, VRAM budget
├── vela.cpp                   # DiT engine (W4-Row / W8A8 / SOL+Sage2 / async DMA)
├── vela_vae.cpp               # Sol-H3-VAE Vulkan W8A8+ConvRot decoder
├── vela_pack.cpp              # .safetensors -> .vela packer (W4-Row / W8)
├── vela_pack_gguf.cpp         # .gguf -> .vela packer
├── embed_shaders.py           # Generates vela_embedded_spv.hpp from compiled .spv files
├── sdcpp-vela.patch           # Minimal 4-file patch for upstream stable-diffusion.cpp
├── shaders/                   # 25 GLSL Vulkan 1.3 compute shaders
├── .github/workflows/
│   └── release.yml            # CI & automated Linux/Windows prebuilt Releases
├── scripts/
│   ├── build-sdcpp.sh         # 1-command Linux/macOS build with stable-diffusion.cpp
│   └── build-sdcpp.ps1        # 1-command Windows PowerShell build
└── docs/
    ├── ARCHITECTURE.md            # Deep engineering notes, discoveries & tuning reference
    └── HUGGINGFACE_MODEL_CARD.md  # Model card template for publishing .vela weights on HF
```

## License

MIT License — see [LICENSE](LICENSE).

# Vela

A standalone **MiniMax-H3** text-to-video-with-audio inference engine on **Vulkan 1.3**, written in [Blood](https://github.com/anomalyco/blood): includes the Qwen3-VL text and vision encoder, the MiniMax-H3 transformer, the video and audio VAEs, the sampler, and the CLI. No `stable-diffusion.cpp` or `ggml`.

> **Platform note:** Currently **Linux x64 only**. Windows support is not yet ported.

## Requirements

- **Runtime:**
  - Vulkan 1.3 capable GPU driver with `VK_KHR_shader_integer_dot_product` (`shaderIntegerDotProduct`), `shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`, and `subgroupSizeControl` supporting `subgroupSize == 32`.
  - `ffmpeg` on `PATH` (used to decode keyframe images and mux video/audio into MP4).
- **Build from source:**
  - `blood` (`0.0.25`)
  - `clang` (on `PATH`, or specified via `BLOOD_CC`)
  - `glslangValidator` (`>= 15` — Ubuntu 24.04's apt `glslang-tools` 14.0 lacks `GL_EXT_integer_dot_product`)
  - Vulkan loader development package (`libvulkan-dev` on Debian/Ubuntu)

## Build

```bash
./build.sh            # compiles shaders into build/spv, copies assets, builds build/vela
```

The `build/` directory is self-contained (`vela`, `spv/*.spv`, and `assets/qwen2_merges.txt`).

## Run

```bash
./build/vela --models /path/to/models -p "a prompt" -W 512 -H 512 --frames 22 -o out.mp4
```

`--models` expects `diffusion_models/`, `text_encoders/` and `vae/`; each file can also be passed directly with `--dit`, `--te`, `--vae` and `--audio-vae`. Run `./build/vela --help` for the full list of flags.

## Keyframes (FL2VA) and HyperFlow

```bash
./build/vela ... --first start.png --last end.png        # either one alone also works
./build/vela ... --dit minimax_h3_fl2va_hyperflow_flash_14b.vela [--steps 3|4|6|8]
```

Keyframe images are cover-scaled and centre-cropped to the video size. They go through the Qwen3-VL vision tower (`vision`) for the prompt and through the video VAE encoder (`vencoder`) for the latents the transformer is conditioned on. A HyperFlow checkpoint is recognised by its weights; it brings its own sigmas and a video flow shift of 12.

## TriPRISM and the 8B encoder

```bash
./build/vela ... --dit <TriPRISM>.vela --flow-shift 3 --sigmas 1.0,0.923,0.75,0.429,0.0
./build/vela ... --te Qwen3-VL-8B-Instruct-Q3_K_M.gguf --clipproj mmh3-8b-ClipProj-v3.1.safetensors \
                 [--mmproj mmproj-Qwen3VL-8B-Instruct-F16.gguf]   # needed with --first/--last
```

The 8B runs 24 layers and ClipProj maps them to the width the transformer expects. Its GGUF must be `Q3_K_M` (the embedding table reader only knows `BF16` and `Q3_K`). Against `stable-diffusion.cpp` the conditioning has cosine `0.999998` for text and `0.9998` with two keyframes.

## Scope

Text-to-video and first/last-frame-to-video with audio, on the LightX2V 4-step turbo and HyperFlow checkpoints, plus TriPRISM.

Not yet ported:
- Reference video or audio conditioning
- Runtime LoRA
- Latent upscale
- ToMe
- Progressive resolution
- Tiled VAE *decoding* (the encoder is tiled, the decoder is not)
- Windows support (`ffi.blood` currently uses POSIX `open`/`mmap`/`madvise`)

Tested on Linux with an AMD RX 6600M (8 GiB): mostly `512×512` and 22 frames; with the turbo checkpoint also `768×768` and 124 frames (6 min) and `1024×1024` and 124 frames (13 min, 5.9 GB peak).

The prompt encoders and VAE encoder run entirely on the GPU, multiplying in FP16. With two keyframes on an RX 6600M they take about 2 s (vision tower), 7 to 12 s (text encoder: lower with weights in page cache, higher reading from NVMe) and 2.5 s (VAE encoder).

## Layout

- `vk.blood` / `ffi.blood` — Vulkan 1.3 and POSIX FFI bindings
- `gguf.blood` / `weights.blood` / `st.blood` — model file readers (`.gguf`, `.vela`, `.safetensors`)
- `bpe.blood` / `te.blood` / `vision.blood` — Qwen3-VL tokenizer, text encoder, and vision tower
- `nn.blood` — GPU kernels shared by the encoders
- `dit.blood` / `dit_blocks.blood` — MiniMax-H3 transformer
- `vencoder.blood` / `vvae.blood` / `avae.blood` — video and audio VAEs
- `image.blood` / `latents.blood` / `sampler.blood` / `output.blood` / `main.blood` — CLI and pipeline
- `shaders/` — all 38 GLSL compute shaders (compiled to `build/spv/*.spv`)
- `assets/qwen2_merges.txt` — Qwen2 BPE merge table

The previous C++ / `stable-diffusion.cpp` implementation is preserved in git history (tag `v0.1.0`). Historical technical notes remain in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

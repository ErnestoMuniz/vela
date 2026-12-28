---
license: other
license_name: minimax-h3-community-license-agreement
license_link: LICENSE
tags:
  - video-generation
  - image-to-video
  - text-to-video
  - minimax-h3
  - vela
  - vulkan
  - stable-diffusion-cpp
  - quantized
library_name: vela
pipeline_tag: text-to-video
---

# MiniMax-H3 — Pre-Packed `.vela` Weights

Pre-packed standalone **`.vela`** checkpoints for the [**Vela**](https://github.com/ErnestoMuniz/vela) Vulkan 1.3 inference engine (`stable-diffusion.cpp` + Vela).

Downloading a `.vela` file lets you run **MiniMax-H3** directly with **0 MiB** `ggml` DiT weight allocation and **no conversion step** — saving disk space and avoiding keeping a duplicate `.safetensors` / `.gguf` copy.

## Files

| File | Base Checkpoint | Quantization | Size | Recommended Preset |
| :--- | :--- | :--- | :---: | :--- |
| `minimax_h3_fl2va_hyperflow_flash_14b.vela` | [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) (`Q4_K_M`) | W8 + ConvRot H256 | ~13.9 GiB | 6 steps, `hyperflow-h3-flash-6`, `flow-shift 12.0` |
| `minimax_h3_fl2va_pruned_turbo_4step_v1.3_w4row.vela` | [Spectrallic/MiniMax-H3-LightX2V-int8-convrot](https://huggingface.co/Spectrallic/MiniMax-H3-LightX2V-int8-convrot) | ConvRot-W4-Row (`4..47`) + W8 (`0..3`, `48..49`) | ~11.05 GiB | 4 steps, `flow-shift 6.0`, `--sigmas 1.0,0.947368,0.857143,0.666667,0.0` |

## Companion Files Needed

To run MiniMax-H3 end-to-end with `sd-cli` (grab prebuilt Linux/Windows binaries from [Vela Releases](https://github.com/ErnestoMuniz/vela/releases)):
- **Text Encoder (`--llm`)**: `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` (or higher quant from [leejet/MiniMax-H3-GGUF](https://huggingface.co/leejet/MiniMax-H3-GGUF))
- **Video VAE (`--vae`)**: `minimax_h3_sol_vae_int8_convrot.safetensors` from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (automatically accelerated `15.5×` by Vela Sol-VAE)
- **Audio VAE (`--audio-vae`)**: `minimax_h3_audio_vae_fp32.safetensors` from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)

## Usage

### HyperFlow H3 Flash 14B (6 steps — Recommended)

```bash
./sd-cli -M vid_gen \
  --diffusion-model minimax_h3_fl2va_hyperflow_flash_14b.vela \
  --llm qwen3vl_32b_minimax_h3-Q2_K_M.gguf \
  --vae minimax_h3_sol_vae_int8_convrot.safetensors \
  --audio-vae minimax_h3_audio_vae_fp32.safetensors \
  -p "integrated_multimodal_description: [Shot 1] Medium close-up portrait of a young woman sitting by a sunlit cafe window in soft natural morning daylight. Holding a white ceramic coffee mug in her right hand, she gently raises it to take a warm sip, lowers the mug onto the wooden table, then looks warmly toward the camera with a natural relaxed smile. Cinematic 35mm film photography, natural realistic colors, realistic skin texture, shallow depth of field, smooth natural motion.

overall_soundscape: Quiet morning cafe room tone, a soft sip of coffee, and a gentle ceramic clink as the mug touches the saucer.

non_diegetic_music: N/A" \
  -W 768 -H 1344 --fps 24 --video-frames 124 \
  --sampling-method euler --steps 6 \
  --flow-shift 12.0 --sigmas hyperflow-h3-flash-6 \
  --cfg-scale 1.0 --seed 42 --rng cpu --sampler-rng cpu \
  --offload-to-cpu -o output.mp4
```

### MiniMax-H3 FL2VA 20B + LightX2V Turbo 4-Step v1.3

```bash
./sd-cli -M vid_gen \
  --diffusion-model minimax_h3_fl2va_pruned_turbo_4step_v1.3_w4row.vela \
  --llm qwen3vl_32b_minimax_h3-Q2_K_M.gguf \
  --vae minimax_h3_sol_vae_int8_convrot.safetensors \
  --audio-vae minimax_h3_audio_vae_fp32.safetensors \
  -p "integrated_multimodal_description: [Shot 1] ..." \
  -W 768 -H 1344 --fps 24 --video-frames 124 \
  --sampling-method euler --steps 4 \
  --flow-shift 6.0 --sigmas 1.0,0.947368,0.857143,0.666667,0.0 \
  --cfg-scale 1.0 --seed 42 --rng cpu --sampler-rng cpu \
  --offload-to-cpu -o output.mp4
```

## Benchmarks (`768×1344` 9:16, 124 frames = 5.17s @ 24 fps)

| Setup | Model | Total Time |
| :--- | :--- | :---: |
| **AMD RX 6600M 8 GiB** — stock `sd.cpp` Vulkan | HyperFlow 14B (6 steps) | `1h 27m 36s` |
| **AMD RX 6600M 8 GiB — Vela** | HyperFlow 14B (6 steps) | **`10m 22s`** (**`8.45×` faster**) |
| **NVIDIA A100-SXM4-40GB** — stock `sd.cpp` CUDA | HyperFlow 14B (6 steps) | `6m 13s` |

## Credits & License

- Base model: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), repackaged by [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
- HyperFlow distillation: [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)
- LightX2V distillation & INT8 ConvRot merge: [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) & [Spectrallic/MiniMax-H3-LightX2V-int8-convrot](https://huggingface.co/Spectrallic/MiniMax-H3-LightX2V-int8-convrot)
- Engine & `.vela` packer: [ErnestoMuniz/vela](https://github.com/ErnestoMuniz/vela)

This derivative is released under the **MiniMax H3 Community License Agreement** (see `LICENSE` and `NOTICE`).

Powered by MiniMax H3.

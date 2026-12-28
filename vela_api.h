#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vela {

struct Span {
    int64_t start          = 0;
    int64_t end            = 0;
    int64_t modulation_row = 0;
};

enum class SeqKind : int32_t {
    TEXT            = 0,
    CONDITION_VIDEO = 1,
    CONDITION_AUDIO = 2,
    TARGET_AUDIO    = 3,
    TARGET_VIDEO    = 4,
};

struct SeqSeg {
    int64_t start        = 0;
    int64_t end          = 0;
    SeqKind kind         = SeqKind::TEXT;
    int32_t source_index = -1;
};

struct TensorView {
    const float* data = nullptr;
    int64_t ne[4]     = {1, 1, 1, 1}; // ggml order: ne[0]=W, ne[1]=H, ne[2]=T, ne[3]=C
};

struct ForwardRequest {
    std::string vela_path;
    std::string shader_dir;

    TensorView video; // [W, H, T, 24]
    TensorView audio; // [audio_len, 2, 32, 1] (already scaled by sigma_a / sigma_v)
    TensorView context; // [5120, text_len, 1, 1]
    std::vector<TensorView> condition_videos;
    std::vector<TensorView> condition_audios;

    // Layout computed by MiniMaxH3::build_layout
    const float* positions         = nullptr; // [3 * L] (t, h, w per token)
    int64_t num_tokens             = 0;
    const float* timestep_features = nullptr; // [256 * n_t]
    const float* endpoint_features = nullptr; // [256 * n_t] (nullable if !two_time)
    int64_t num_timesteps          = 0;

    std::vector<Span> segments;
    std::vector<SeqSeg> sequence_segments;
    Span video_segment;
    Span audio_segment;

    float sigma_a     = 1.0f;
    float audio_scale = 1.0f;
    bool  is_last_step = false; // if true, release VRAM weight cache after forward so VAE has full VRAM

    // Outputs (caller allocates: video_out = W*H*T*24, audio_out = audio_len*2*32)
    float* video_out = nullptr;
    float* audio_out = nullptr;
};

// Runs one full MiniMax-H3 DiT forward pass on the Vela Vulkan inference engine.
// Returns true on success, false on unsupported model/error.
bool forward(const ForwardRequest& req);

// Explicitly release cached VRAM weights (keeps Vulkan device & mmap alive).
void release_vram();

struct SolVaeDecodeRequest {
    std::string safetensors_path;
    std::string shader_dir;

    const float* z_data           = nullptr; // [W, H, T, 24] ggml order (already diffusion_to_vae_latents!)
    int64_t      W                = 0;
    int64_t      H                = 0;
    int64_t      T                = 0;
    const float* rope_pe          = nullptr; // [2, 2, 24, L]
    const float* shifted_rope_pe  = nullptr; // [2, 2, 24, L]
    int64_t      L                = 0;       // W*H*T + num_blocks*5
    float        pixel_mean[3]    = {0.485f, 0.456f, 0.406f};
    float        pixel_std[3]     = {0.229f, 0.224f, 0.225f};

    // Output allocated by caller: [W*16, H*16, output_frames, 3]
    float*       pixels_out       = nullptr;
    int64_t      output_frames    = 0;
};

// Runs Sol-H3-VAE 24-layer INT8+ConvRot decoder natively on Vela Vulkan engine.
bool decode_sol_vae(const SolVaeDecodeRequest& req);

} // namespace vela

#pragma once

#include <cstdint>

namespace vela {

constexpr uint32_t MAGIC             = 0x414C4556u; // "VELA"
constexpr uint32_t LEGACY_MAGIC_H3R2 = 0x32523348u; // "H3R2" (backward-compatible read)
constexpr uint32_t VERSION           = 2u;

inline bool is_valid_magic(uint32_t m) {
    return m == MAGIC || m == LEGACY_MAGIC_H3R2;
}

enum TensorKind : uint32_t {
    KIND_FP32                   = 0u, // Raw FP32 tensor (norms, biases, patch_proj, time_embed, adaln, final)
    KIND_W4_TILE64_G128         = 1u, // Legacy v1 W4A8 g128
    KIND_W8_CONVROT_TILE128     = 2u, // Lossless W8A8 + ConvRot H256: B_tile4[N/128, K/64, 128, 4] ivec4 + B_scale[N] float
    KIND_W4_CONVROT_G64_TILE128 = 3u, // Hybrid ConvRot H256 + W4 g64: B_tile4[N/128, K/64, 256] uvec4 + B_gscale[N/128, K/64, 128] fp16
    KIND_W4_CONVROT_ROW_TILE128 = 4u, // Fast ConvRot H256 + Clipped W4 per-row: B_tile4[N/128, K/64, 256] uvec4 + B_scale[N] float
};

struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t reserved;
};

struct TensorEntry {
    char     name[128];
    uint32_t kind;
    uint32_t ndims;
    uint64_t dims[4];      // dims[0] = ne0 (in_features / K), dims[1] = ne1 (out_features / N)
    uint64_t data_offset;  // 256-byte aligned byte offset in file
    uint64_t data_bytes;
    uint64_t scale_offset; // 256-byte aligned byte offset in file (0 if KIND_FP32)
    uint64_t scale_bytes;
};

static_assert(sizeof(FileHeader) == 16);
static_assert(sizeof(TensorEntry) == 128 + 8 + 32 + 32);

inline uint64_t align_up(uint64_t v, uint64_t a = 256) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace vela

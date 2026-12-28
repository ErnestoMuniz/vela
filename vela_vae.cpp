#include "vela_api.h"
#include "platform.hpp"
#include "vk_ctx.hpp"
#include "vela_embedded_spv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>

namespace vela {

namespace {

constexpr uint32_t VAE_DIM        = 2048;
constexpr uint32_t VAE_HEADS      = 32;
constexpr uint32_t VAE_HEAD_DIM   = 64;
constexpr uint32_t VAE_FFN        = 8192;
constexpr uint32_t VAE_LAYERS     = 24;
constexpr float    VAE_EPS        = 1e-5f;
constexpr uint32_t SOL_WIN_SIZE   = 16;
constexpr uint32_t SOL_BLK_SIZE   = 5;
constexpr uint32_t SOL_GLOB_ROWS  = 5;
constexpr uint32_t SOL_SPAT_SHIFT = 8;
constexpr uint32_t SOL_TIME_SHIFT = 2;
constexpr uint32_t ATTN_BQ        = 64;

static inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

struct STTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_start = 0;
    uint64_t off_end   = 0;
};

struct SafetensorsFile {
    vela::MappedFile mapped;
    const uint8_t*   base      = nullptr;
    size_t           size      = 0;
    uint64_t         data_base = 0;
    std::unordered_map<std::string, STTensor> tensors;

    bool open(const std::string& path) {
        close();
        if (!mapped.open(path)) return false;
        base = mapped.base;
        size = mapped.size;
        if (size < 16) { close(); return false; }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > size) { close(); return false; }
        data_base = 8 + hdr_len;
        const char* s = reinterpret_cast<const char*>(base + 8);
        const char* e = s + hdr_len;
        parse_header(s, e);
        return !tensors.empty();
    }

    void parse_header(const char* s, const char* e) {
        auto skip_ws = [&]() { while (s < e && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) ++s; };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (s >= e || *s != '"') return {};
            ++s;
            std::string out;
            while (s < e && *s != '"') {
                if (*s == '\\' && s + 1 < e) { ++s; out.push_back(*s++); }
                else out.push_back(*s++);
            }
            if (s < e && *s == '"') ++s;
            return out;
        };
        auto skip_val = [&](auto& self) -> void {
            skip_ws();
            if (s >= e) return;
            if (*s == '"') { read_str(); return; }
            if (*s == '{') {
                ++s;
                while (s < e) {
                    skip_ws();
                    if (s < e && *s == '}') { ++s; return; }
                    read_str();
                    skip_ws(); if (s < e && *s == ':') ++s;
                    self(self);
                    skip_ws(); if (s < e && *s == ',') ++s;
                }
                return;
            }
            if (*s == '[') {
                ++s;
                while (s < e) {
                    skip_ws();
                    if (s < e && *s == ']') { ++s; return; }
                    self(self);
                    skip_ws(); if (s < e && *s == ',') ++s;
                }
                return;
            }
            while (s < e && *s != ',' && *s != '}' && *s != ']') ++s;
        };
        auto read_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (s < e && *s >= '0' && *s <= '9') { v = v * 10 + uint64_t(*s - '0'); ++s; }
            return v;
        };

        skip_ws();
        if (s < e && *s == '{') ++s;
        while (s < e) {
            skip_ws();
            if (s >= e || *s == '}') break;
            std::string name = read_str();
            skip_ws(); if (s < e && *s == ':') ++s;
            skip_ws();
            if (name == "__metadata__") {
                skip_val(skip_val);
            } else if (s < e && *s == '{') {
                ++s;
                STTensor t{};
                while (s < e) {
                    skip_ws();
                    if (s < e && *s == '}') { ++s; break; }
                    std::string field = read_str();
                    skip_ws(); if (s < e && *s == ':') ++s;
                    skip_ws();
                    if (field == "dtype") {
                        t.dtype = read_str();
                    } else if (field == "shape") {
                        if (s < e && *s == '[') ++s;
                        while (s < e) {
                            skip_ws();
                            if (s < e && *s == ']') { ++s; break; }
                            t.shape.push_back(int64_t(read_u64()));
                            skip_ws(); if (s < e && *s == ',') ++s;
                        }
                    } else if (field == "data_offsets") {
                        if (s < e && *s == '[') ++s;
                        t.off_start = read_u64();
                        skip_ws(); if (s < e && *s == ',') ++s;
                        t.off_end = read_u64();
                        skip_ws(); if (s < e && *s == ']') ++s;
                    } else {
                        skip_val(skip_val);
                    }
                    skip_ws(); if (s < e && *s == ',') ++s;
                }
                tensors.emplace(std::move(name), std::move(t));
            } else {
                skip_val(skip_val);
            }
            skip_ws(); if (s < e && *s == ',') ++s;
        }
    }

    const STTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    std::vector<float> read_as_f32(const std::string& name) const {
        const STTensor* t = find(name);
        if (!t) { std::fprintf(stderr, "[vela-vae] Missing tensor: %s\n", name.c_str()); std::exit(1); }
        const uint8_t* ptr = base + data_base + t->off_start;
        size_t bytes = size_t(t->off_end - t->off_start);
        if (t->dtype == "F32") {
            std::vector<float> out(bytes / 4);
            std::memcpy(out.data(), ptr, bytes);
            return out;
        } else if (t->dtype == "F16") {
            size_t n = bytes / 2;
            std::vector<float> out(n);
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(hp[i]);
            return out;
        }
        std::fprintf(stderr, "[vela-vae] Unsupported dtype %s for %s\n", t->dtype.c_str(), name.c_str());
        std::exit(1);
    }

    const uint8_t* raw_ptr(const std::string& name, size_t* out_bytes = nullptr) const {
        const STTensor* t = find(name);
        if (!t) { std::fprintf(stderr, "[vela-vae] Missing tensor: %s\n", name.c_str()); std::exit(1); }
        if (out_bytes) *out_bytes = size_t(t->off_end - t->off_start);
        return base + data_base + t->off_start;
    }

    void close() {
        mapped.close();
        base = nullptr; size = 0; data_base = 0; tensors.clear();
    }
    ~SafetensorsFile() { close(); }
};

struct BufSlice {
    VkBuffer     buf    = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range  = 0;
};

struct PipeObj {
    VkDescriptorSetLayout dsl    = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkPipeline            pipe   = VK_NULL_HANDLE;
    VkShaderModule        mod    = VK_NULL_HANDLE;
};

// Pack row-major INT8 [N, K] into tile-packed [N/128, K/64, 128 * 4] of ivec4 (= 16 bytes each)
static void pack_i8_128x64(const int8_t* src, uint8_t* dst, uint32_t N, uint32_t K) {
    const uint32_t n_tiles = N / 128u;
    const uint32_t k_tiles = K / 64u;
    const size_t tile_bytes = 128ull * 64ull; // 8192 bytes per (128, 64) tile
    #pragma omp parallel for collapse(2) schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        for (uint32_t tk = 0; tk < k_tiles; ++tk) {
            uint8_t* tdst = dst + (size_t(tn) * k_tiles + tk) * tile_bytes;
            for (uint32_t ln = 0; ln < 128u; ++ln) {
                const int8_t* srow = src + size_t(tn * 128u + ln) * K + tk * 64u;
                std::memcpy(tdst + ln * 64u, srow, 64u);
            }
        }
    }
}

struct SolAttnTables {
    std::vector<uint32_t> tiles; // flat uvec4 [q_off, q_len, k_off, k_len]
    std::vector<uint32_t> q_idx;
    std::vector<uint32_t> k_idx;
    uint32_t num_tiles = 0;
};

static SolAttnTables build_sol_tables(int64_t W, int64_t H, int64_t T, bool shifted) {
    SolAttnTables out{};
    const int64_t frame_sz   = W * H;
    const int64_t pixels     = T * frame_sz;
    const int64_t num_blocks = (T + SOL_BLK_SIZE - 1) / SOL_BLK_SIZE;
    const int64_t shift      = shifted ? SOL_SPAT_SHIFT : 0;
    const int64_t t_shift    = shifted ? SOL_TIME_SHIFT : 0;

    auto emit_window = [&](const std::vector<uint32_t>& qs, const std::vector<uint32_t>& ks) {
        uint32_t k_off = uint32_t(out.k_idx.size());
        uint32_t k_len = uint32_t(ks.size());
        out.k_idx.insert(out.k_idx.end(), ks.begin(), ks.end());
        for (size_t q0 = 0; q0 < qs.size(); q0 += ATTN_BQ) {
            uint32_t q_off = uint32_t(out.q_idx.size());
            uint32_t q_len = uint32_t(std::min<size_t>(ATTN_BQ, qs.size() - q0));
            for (uint32_t i = 0; i < q_len; ++i) out.q_idx.push_back(qs[q0 + i]);
            out.tiles.push_back(q_off);
            out.tiles.push_back(q_len);
            out.tiles.push_back(k_off);
            out.tiles.push_back(k_len);
            out.num_tiles++;
        }
    };

    // 1) Global register queries (5 per native block) attending to whole native block
    for (int64_t b = 0; b < num_blocks; ++b) {
        int64_t start = b * SOL_BLK_SIZE * frame_sz;
        int64_t end   = std::min(pixels, start + SOL_BLK_SIZE * frame_sz);
        std::vector<uint32_t> ks;
        ks.reserve(size_t(end - start + SOL_GLOB_ROWS));
        for (int64_t r = start; r < end; ++r) ks.push_back(uint32_t(r));
        std::vector<uint32_t> qs;
        for (int64_t g = 0; g < SOL_GLOB_ROWS; ++g) {
            uint32_t gr = uint32_t(pixels + b * SOL_GLOB_ROWS + g);
            qs.push_back(gr);
            ks.push_back(gr);
        }
        emit_window(qs, ks);
    }

    // 2) 3D spatial-temporal windows (+ global keys of all crossed blocks)
    for (int64_t t = -t_shift; t < T; t += SOL_BLK_SIZE) {
        int64_t first = std::max<int64_t>(0, t);
        int64_t end   = std::min(T, t + SOL_BLK_SIZE);
        int64_t fb    = first / SOL_BLK_SIZE;
        int64_t lb    = (end - 1) / SOL_BLK_SIZE;
        for (int64_t y = -shift; y < H; y += SOL_WIN_SIZE) {
            for (int64_t x = -shift; x < W; x += SOL_WIN_SIZE) {
                std::vector<uint32_t> qs;
                for (int64_t i = first; i < end; ++i)
                    for (int64_t j = std::max<int64_t>(0, y); j < std::min(H, y + SOL_WIN_SIZE); ++j)
                        for (int64_t k = std::max<int64_t>(0, x); k < std::min(W, x + SOL_WIN_SIZE); ++k)
                            qs.push_back(uint32_t((i * H + j) * W + k));
                if (qs.empty()) continue;
                std::vector<uint32_t> ks = qs;
                for (int64_t b = fb; b <= lb; ++b)
                    for (int64_t g = 0; g < SOL_GLOB_ROWS; ++g)
                        ks.push_back(uint32_t(pixels + b * SOL_GLOB_ROWS + g));
                emit_window(qs, ks);
            }
        }
    }
    return out;
}

struct VaeBlockOffsets {
    VkDeviceSize qkv_w, qkv_sc, qkv_b;
    VkDeviceSize out_w, out_sc, out_b;
    VkDeviceSize w1_w,  w1_sc,  w1_b;
    VkDeviceSize w2_w,  w2_sc,  w2_b;
    VkDeviceSize norm1, norm2, scale1, scale2;
    VkDeviceSize total_bytes;
};

static VaeBlockOffsets compute_block_offsets() {
    VaeBlockOffsets o{};
    VkDeviceSize c = 0;
    auto add = [&](VkDeviceSize& off, VkDeviceSize sz) { off = c; c = align_up(c + sz, 256); };
    add(o.qkv_w,  VkDeviceSize(6144) * 2048);
    add(o.qkv_sc, VkDeviceSize(6144) * 4);
    add(o.qkv_b,  VkDeviceSize(6144) * 4);
    add(o.out_w,  VkDeviceSize(2048) * 2048);
    add(o.out_sc, VkDeviceSize(2048) * 4);
    add(o.out_b,  VkDeviceSize(2048) * 4);
    add(o.w1_w,   VkDeviceSize(16384) * 2048);
    add(o.w1_sc,  VkDeviceSize(16384) * 4);
    add(o.w1_b,   VkDeviceSize(16384) * 4);
    add(o.w2_w,   VkDeviceSize(2048) * 8192);
    add(o.w2_sc,  VkDeviceSize(2048) * 4);
    add(o.w2_b,   VkDeviceSize(2048) * 4);
    add(o.norm1,  VkDeviceSize(2048) * 4);
    add(o.norm2,  VkDeviceSize(2048) * 4);
    add(o.scale1, VkDeviceSize(2048) * 4);
    add(o.scale2, VkDeviceSize(2048) * 4);
    o.total_bytes = c;
    return o;
}

struct VaeEngine {
    VkCtx vk;
    bool  vk_ready       = false;
    bool  vk_unsupported = false;
    std::string shader_dir;
    std::string loaded_path;
    SafetensorsFile st;

    // CPU-cached small weights + packed host staging of all 24 blocks?
    // Even faster: keep packed host cache in RAM (~1.61 GB) across calls? Or pack on demand (~140ms) so zero idle RAM!
    std::vector<float> pq_w, pq_b, xemb_w, xemb_b, reg_toks, norm_out_w, norm_out_b, proj_out_b;
    const uint8_t* proj_out_w_f16 = nullptr;
    size_t         proj_out_w_bytes = 0;

    VkDescriptorPool dpool = VK_NULL_HANDLE;
    PipeObj p_w8_f16, p_w8_res, p_rmsnorm_q, p_swiglu_q, p_qk_rope, p_sol_attn, p_layernorm, p_fp16_gemm;
    VkBuf host_weights{};
    bool  host_weights_ready = false;

    PipeObj make_pipe(const std::string& spv_name, uint32_t n_bufs, uint32_t pc_bytes, uint32_t sg = 32) {
        PipeObj p{};
        std::string disk_path = shader_dir.empty() ? std::string() : (shader_dir + "/" + spv_name);
        if (!disk_path.empty() && std::ifstream(disk_path, std::ios::binary).good()) {
            p.mod = vk.load_spv(disk_path);
        } else if (const auto* emb = vela::find_embedded_spv(spv_name)) {
            p.mod = vk.load_spv_memory(emb->words, emb->byte_size);
        } else {
            p.mod = vk.load_spv(disk_path);
        }
        std::vector<VkDescriptorSetLayoutBinding> bindings(n_bufs);
        for (uint32_t i = 0; i < n_bufs; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = n_bufs; dslci.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(vk.device, &dslci, nullptr, &p.dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_bytes > 0 ? 1 : 0;
        plci.pPushConstantRanges = pc_bytes > 0 ? &pcr : nullptr;
        VK_CHECK(vkCreatePipelineLayout(vk.device, &plci, nullptr, &p.layout));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        sgci.requiredSubgroupSize = sg;
        VkPipelineShaderStageCreateInfo stci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stci.stage = VK_SHADER_STAGE_COMPUTE_BIT; stci.module = p.mod; stci.pName = "main";
        if (sg > 0) { stci.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT; stci.pNext = &sgci; }
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stci; cpci.layout = p.layout;
        VK_CHECK(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
        return p;
    }

    VkDescriptorSet alloc_bind(const PipeObj& p, const std::vector<BufSlice>& slices) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool; ai.descriptorSetCount = 1; ai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(vk.device, &ai, &ds));
        std::vector<VkDescriptorBufferInfo> infos(slices.size());
        std::vector<VkWriteDescriptorSet> writes(slices.size());
        for (size_t i = 0; i < slices.size(); ++i) {
            infos[i]  = {slices[i].buf, slices[i].offset, slices[i].range};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, uint32_t(i),
                         0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(vk.device, uint32_t(writes.size()), writes.data(), 0, nullptr);
        return ds;
    }

    static void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool init_vk(const std::string& sh_dir) {
        if (vk_ready) return true;
        if (vk_unsupported) return false;
        shader_dir = sh_dir;
        if (!vk.try_init(16)) {
            vk_unsupported = true;
            return false;
        }
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 2048; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(vk.device, &dpci, nullptr, &dpool));

        p_w8_f16    = make_pipe("vae_w8a8_128x128_f16.spv",      6, 12, 32);
        p_w8_res    = make_pipe("vae_w8a8_128x128_res.spv",      7, 12, 32);
        p_rmsnorm_q = make_pipe("vae_rmsnorm_convrot_quant.spv", 4, 12, 32);
        p_swiglu_q  = make_pipe("vae_swiglu_convrot_quant.spv",  3,  4, 32);
        p_qk_rope   = make_pipe("vae_qk_rope.spv",               5,  8, 32);
        p_sol_attn  = make_pipe("vae_sol_attn.spv",              7,  8, 32);
        p_layernorm = make_pipe("vae_layernorm.spv",             4,  8, 32);
        p_fp16_gemm = make_pipe("vae_fp16_gemm.spv",             4, 12, 32);
        vk_ready    = true;
        return true;
    }

    bool load_safetensors(const std::string& path) {
        if (loaded_path == path && st.base != nullptr) return true;
        if (!st.open(path)) return false;
        if (!st.find("decoder.blocks.0.attn.to_qkv.weight") ||
            st.find("decoder.blocks.0.attn.to_qkv.weight")->dtype != "I8") {
            return false;
        }
        pq_w       = st.read_as_f32("post_quant_conv.weight");
        pq_b       = st.read_as_f32("post_quant_conv.bias");
        xemb_w     = st.read_as_f32("decoder.x_embedder.weight");
        xemb_b     = st.read_as_f32("decoder.x_embedder.bias");
        reg_toks   = st.read_as_f32("decoder.register_tokens");
        norm_out_w = st.read_as_f32("decoder.norm_out.weight");
        norm_out_b = st.read_as_f32("decoder.norm_out.bias");
        proj_out_b = st.read_as_f32("decoder.proj_out.bias");
        proj_out_w_f16 = st.raw_ptr("decoder.proj_out.weight", &proj_out_w_bytes);
        loaded_path = path;
        return true;
    }

    bool decode_impl(const SolVaeDecodeRequest& req) {
        auto t0 = std::chrono::steady_clock::now();
        vela::release_vram();
        if (!init_vk(req.shader_dir)) return false;
        if (!load_safetensors(req.safetensors_path)) return false;

        const uint32_t W = uint32_t(req.W), H = uint32_t(req.H), T = uint32_t(req.T);
        const uint32_t N_patch    = W * H * T;
        const uint32_t num_blocks = (T + SOL_BLK_SIZE - 1u) / SOL_BLK_SIZE;
        const uint32_t L          = N_patch + num_blocks * SOL_GLOB_ROWS;
        if (int64_t(L) != req.L) return false;

        VK_CHECK(vkResetDescriptorPool(vk.device, dpool, 0));

        // 1) CPU Prelude: post_quant_conv (24->24) + x_embedder (24->2048) + register tokens (< 20 ms)
        std::vector<float> h_init(size_t(L) * VAE_DIM, 0.0f);
        #pragma omp parallel for schedule(static)
        for (uint32_t tok = 0; tok < N_patch; ++tok) {
            uint32_t t = tok / (H * W);
            uint32_t rem = tok - t * H * W;
            uint32_t y = rem / W;
            uint32_t x = rem - y * W;
            float z_in[24], z_pq[24];
            for (int c = 0; c < 24; ++c) z_in[c] = req.z_data[((size_t(c) * T + t) * H + y) * W + x];
            for (int oc = 0; oc < 24; ++oc) {
                float s = pq_b[oc];
                for (int ic = 0; ic < 24; ++ic) s += z_in[ic] * pq_w[oc * 24 + ic];
                z_pq[oc] = s;
            }
            float* dst = h_init.data() + size_t(tok) * VAE_DIM;
            for (uint32_t d = 0; d < VAE_DIM; ++d) {
                const float* wrow = xemb_w.data() + size_t(d) * 24;
                float s = xemb_b[d];
                for (int ic = 0; ic < 24; ++ic) s += z_pq[ic] * wrow[ic];
                dst[d] = s;
            }
        }
        for (uint32_t b = 0; b < num_blocks; ++b) {
            float* dst = h_init.data() + size_t(N_patch + b * SOL_GLOB_ROWS) * VAE_DIM;
            std::memcpy(dst, reg_toks.data(), 4 * VAE_DIM * sizeof(float));
            // 5th global row is already 0.0f!
        }

        // 2) Build Sol Attention Tables (unshifted & shifted) (< 1 ms)
        SolAttnTables tab0 = build_sol_tables(W, H, T, false);
        SolAttnTables tab1 = build_sol_tables(W, H, T, true);

        // 3) Ensure all 24 packed blocks are resident in persistent pinned host RAM (zero-copy PCIe DMA!)
        //    First run packs & saves <path>.velavae; subsequent runs read straight into pinned RAM (~0.5s cold, 0.00s warm!)
        auto t_up0 = std::chrono::steady_clock::now();
        const VaeBlockOffsets bo = compute_block_offsets();
        const size_t total_cache_bytes = size_t(VAE_LAYERS) * size_t(bo.total_bytes);
        if (!host_weights_ready) {
            host_weights = vk.create_host_buffer(total_cache_bytes, false);
            uint8_t* hbase = static_cast<uint8_t*>(host_weights.mapped);
            std::string cache_path = req.safetensors_path + ".velavae";
            std::string legacy_cache = req.safetensors_path + ".h3vae";

            bool has_cache = vela::read_exact_file_parallel(cache_path, hbase, total_cache_bytes, size_t(bo.total_bytes)) ||
                             vela::read_exact_file_parallel(legacy_cache, hbase, total_cache_bytes, size_t(bo.total_bytes));
            if (!has_cache) {
                for (uint32_t bi = 0; bi < VAE_LAYERS; ++bi) {
                    uint8_t* ptr = hbase + size_t(bi) * size_t(bo.total_bytes);
                    std::string pfx = "decoder.blocks." + std::to_string(bi) + ".";
                    auto put_lin = [&](const std::string& nm, uint32_t N, uint32_t K,
                                       VkDeviceSize ow, VkDeviceSize osc, VkDeviceSize ob) {
                        const int8_t* wraw = reinterpret_cast<const int8_t*>(st.raw_ptr(pfx + nm + ".weight"));
                        pack_i8_128x64(wraw, ptr + ow, N, K);
                        auto sc = st.read_as_f32(pfx + nm + ".weight_scale");
                        auto bi_v = st.read_as_f32(pfx + nm + ".bias");
                        std::memcpy(ptr + osc, sc.data(), N * 4);
                        std::memcpy(ptr + ob,  bi_v.data(), N * 4);
                    };
                    put_lin("attn.to_qkv", 6144,  2048, bo.qkv_w, bo.qkv_sc, bo.qkv_b);
                    put_lin("attn.to_out", 2048,  2048, bo.out_w, bo.out_sc, bo.out_b);
                    put_lin("ff.w1",       16384, 2048, bo.w1_w,  bo.w1_sc,  bo.w1_b);
                    put_lin("ff.w2",       2048,  8192, bo.w2_w,  bo.w2_sc,  bo.w2_b);

                    auto n1 = st.read_as_f32(pfx + "norm1.weight");
                    auto n2 = st.read_as_f32(pfx + "norm2.weight");
                    auto s1 = st.read_as_f32(pfx + "scale1");
                    auto s2 = st.read_as_f32(pfx + "scale2");
                    std::memcpy(ptr + bo.norm1,  n1.data(), 2048 * 4);
                    std::memcpy(ptr + bo.norm2,  n2.data(), 2048 * 4);
                    std::memcpy(ptr + bo.scale1, s1.data(), 2048 * 4);
                    std::memcpy(ptr + bo.scale2, s2.data(), 2048 * 4);
                }
                vela::write_file_atomic(cache_path, hbase, total_cache_bytes);
            }
            host_weights_ready = true;
        }
        // Double-buffered 67 MB VRAM streaming slots for overlapped Async DMA on transfer_queue!
        VkBuf blk_slot[2] = {vk.create_vram_buffer(bo.total_bytes), vk.create_vram_buffer(bo.total_bytes)};
        double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_up0).count();

        // 4) Allocate compact activation buffers in VRAM (chunked FFN keeps d_big & d_Aq tight even at 1024x1024x124f!)
        constexpr uint32_t FFN_CHUNK = 16384u; // exact multiple of 128
        const uint32_t ffn_c = std::min(L, FFN_CHUNK);
        const VkDeviceSize big_bytes = std::max({size_t(L) * 6144u * 2u,
                                                 size_t(ffn_c) * (VAE_FFN * 2u) * 2u,
                                                 size_t(L) * VAE_DIM * 4u,
                                                 size_t(ffn_c) * 3072u * 2u});
        const VkDeviceSize aq_bytes  = std::max({size_t(L) * VAE_DIM,
                                                 size_t(ffn_c) * VAE_FFN,
                                                 size_t(ffn_c) * VAE_DIM * 4u});
        VkBuf d_x    = vk.create_vram_buffer(size_t(L) * VAE_DIM * 4);
        VkBuf d_big  = vk.create_vram_buffer(big_bytes);
        VkBuf d_Aq   = vk.create_vram_buffer(aq_bytes);
        VkBuf d_Asc  = vk.create_vram_buffer(size_t(L) * 4);
        VkBuf d_Q    = vk.create_vram_buffer(size_t(L) * VAE_DIM * 2);          // 71 MB FP16
        VkBuf d_K    = vk.create_vram_buffer(size_t(L) * VAE_DIM * 2);          // 71 MB FP16
        VkBuf d_V    = vk.create_vram_buffer(size_t(L) * VAE_DIM * 2);          // 71 MB FP16
        VkBuf d_pe0  = vk.create_vram_buffer(size_t(L) * 24 * 4 * 4);
        VkBuf d_pe1  = vk.create_vram_buffer(size_t(L) * 24 * 4 * 4);
        VkBuf d_t0   = vk.create_vram_buffer(tab0.tiles.size() * 4);
        VkBuf d_q0   = vk.create_vram_buffer(tab0.q_idx.size() * 4);
        VkBuf d_k0   = vk.create_vram_buffer(tab0.k_idx.size() * 4);
        VkBuf d_t1   = vk.create_vram_buffer(tab1.tiles.size() * 4);
        VkBuf d_q1   = vk.create_vram_buffer(tab1.q_idx.size() * 4);
        VkBuf d_k1   = vk.create_vram_buffer(tab1.k_idx.size() * 4);

        vk.upload(h_init.data(), d_x, h_init.size() * 4);
        vk.upload(req.rope_pe, d_pe0, size_t(L) * 24 * 4 * 4);
        vk.upload(req.shifted_rope_pe, d_pe1, size_t(L) * 24 * 4 * 4);
        vk.upload(tab0.tiles.data(), d_t0, tab0.tiles.size() * 4);
        vk.upload(tab0.q_idx.data(), d_q0, tab0.q_idx.size() * 4);
        vk.upload(tab0.k_idx.data(), d_k0, tab0.k_idx.size() * 4);
        vk.upload(tab1.tiles.data(), d_t1, tab1.tiles.size() * 4);
        vk.upload(tab1.q_idx.data(), d_q1, tab1.q_idx.size() * 4);
        vk.upload(tab1.k_idx.data(), d_k1, tab1.k_idx.size() * 4);

        // 5) Run all 24 Transformer Decoder Blocks with overlapped Async DMA (transfer_queue + compute_queue)!
        auto t_gpu0 = std::chrono::steady_clock::now();
        BufSlice s_x{d_x.buf, 0, d_x.size};
        BufSlice s_aq_2k{d_Aq.buf, 0, size_t(L) * VAE_DIM};
        BufSlice s_asc{d_Asc.buf, 0, d_Asc.size};
        BufSlice s_qkv{d_big.buf, 0, size_t(L) * 6144 * 2};
        BufSlice s_attn_out{d_big.buf, 0, size_t(L) * VAE_DIM * 4}; // aliases d_big after qkv consumed!
        BufSlice s_Q{d_Q.buf, 0, d_Q.size};
        BufSlice s_K{d_K.buf, 0, d_K.size};
        BufSlice s_V{d_V.buf, 0, d_V.size};

        VkSemaphore dma_done[2]{};
        VkFence dma_fence[2]{}, comp_fence[2]{};
        VkCommandBuffer dma_cmd[2]{}, comp_cmd[2]{};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        for (int s = 0; s < 2; ++s) {
            VK_CHECK(vkCreateSemaphore(vk.device, &sci, nullptr, &dma_done[s]));
            VK_CHECK(vkCreateFence(vk.device, &fci, nullptr, &dma_fence[s]));
            VK_CHECK(vkCreateFence(vk.device, &fci, nullptr, &comp_fence[s]));
        }

        auto launch_vae_dma = [&](int s, uint32_t bi) {
            VK_CHECK(vkWaitForFences(vk.device, 1, &comp_fence[s], VK_TRUE, UINT64_MAX));
            VK_CHECK(vkWaitForFences(vk.device, 1, &dma_fence[s], VK_TRUE, UINT64_MAX));
            if (comp_cmd[s]) { vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]); comp_cmd[s] = VK_NULL_HANDLE; }
            if (dma_cmd[s])  { vkFreeCommandBuffers(vk.device, vk.transfer_pool, 1, &dma_cmd[s]); dma_cmd[s]  = VK_NULL_HANDLE; }
            dma_cmd[s] = vk.begin_cmd(vk.transfer_pool);
            VkBufferCopy wcp{VkDeviceSize(bi) * bo.total_bytes, 0, bo.total_bytes};
            vkCmdCopyBuffer(dma_cmd[s], host_weights.buf, blk_slot[s].buf, 1, &wcp);
            VK_CHECK(vkEndCommandBuffer(dma_cmd[s]));
            VK_CHECK(vkResetFences(vk.device, 1, &dma_fence[s]));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount   = 1;
            si.pCommandBuffers      = &dma_cmd[s];
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores    = &dma_done[s];
            VK_CHECK(vkQueueSubmit(vk.transfer_queue, 1, &si, dma_fence[s]));
        };

        launch_vae_dma(0, 0);
        for (uint32_t bi = 0; bi < VAE_LAYERS; ++bi) {
            int s = int(bi & 1u);
            VkCommandBuffer cmd = vk.begin_cmd(vk.compute_pool);
            comp_cmd[s] = cmd;
            barrier(cmd);
            VkBuffer bb = blk_slot[s].buf;
            bool sh = (bi & 1u) != 0;
                // (a) RMSNorm1 + ConvRot + Quant
                {
                    auto ds = alloc_bind(p_rmsnorm_q, {s_x, {bb, bo.norm1, 2048 * 4}, s_aq_2k, s_asc});
                    struct { uint32_t L, mode; float eps; } pc{L, 0u, VAE_EPS};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_rmsnorm_q.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, L, 1, 1);
                    barrier(cmd);
                }
                // (b) to_qkv (2048 -> 6144) FP16
                {
                    auto ds = alloc_bind(p_w8_f16, {s_aq_2k, s_asc, {bb, bo.qkv_w, 6144ull * 2048},
                                                    {bb, bo.qkv_sc, 6144 * 4}, {bb, bo.qkv_b, 6144 * 4}, s_qkv});
                    struct { uint32_t M, N, K; } pc{L, 6144, 2048};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_f16.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_f16.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_w8_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 6144 / 128, (L + 127) / 128, 1);
                    barrier(cmd);
                }
                // (c) QK-RMSNorm + 3D RoPE -> head-major Q, K, V
                {
                    BufSlice s_pe{sh ? d_pe1.buf : d_pe0.buf, 0, d_pe0.size};
                    auto ds = alloc_bind(p_qk_rope, {s_qkv, s_pe, s_Q, s_K, s_V});
                    struct { uint32_t L; float eps; } pc{L, VAE_EPS};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_qk_rope.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, L, VAE_HEADS, 1);
                    barrier(cmd);
                }
                // (d) Sol Windowed FlashAttention -> s_attn_out [L, 2048] FP32
                {
                    const auto& tab = sh ? tab1 : tab0;
                    BufSlice st_b{sh ? d_t1.buf : d_t0.buf, 0, sh ? d_t1.size : d_t0.size};
                    BufSlice sq_b{sh ? d_q1.buf : d_q0.buf, 0, sh ? d_q1.size : d_q0.size};
                    BufSlice sk_b{sh ? d_k1.buf : d_k0.buf, 0, sh ? d_k1.size : d_k0.size};
                    auto ds = alloc_bind(p_sol_attn, {s_Q, s_K, s_V, st_b, sq_b, sk_b, s_attn_out});
                    struct { uint32_t L, num_tiles; } pc{L, tab.num_tiles};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sol_attn.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sol_attn.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_sol_attn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, tab.num_tiles, VAE_HEADS, 1);
                    barrier(cmd);
                }
                // (e) Post-Attn ConvRot + Quant (mode=1)
                {
                    auto ds = alloc_bind(p_rmsnorm_q, {s_attn_out, {bb, bo.norm1, 2048 * 4}, s_aq_2k, s_asc});
                    struct { uint32_t L, mode; float eps; } pc{L, 1u, VAE_EPS};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_rmsnorm_q.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, L, 1, 1);
                    barrier(cmd);
                }
                // (f) to_out (2048 -> 2048) + fused X += out * scale1
                {
                    auto ds = alloc_bind(p_w8_res, {s_aq_2k, s_asc, {bb, bo.out_w, 2048ull * 2048},
                                                    {bb, bo.out_sc, 2048 * 4}, {bb, bo.out_b, 2048 * 4},
                                                    {bb, bo.scale1, 2048 * 4}, s_x});
                    struct { uint32_t M, N, K; } pc{L, 2048, 2048};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_res.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_res.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, p_w8_res.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, 2048 / 128, (L + 127) / 128, 1);
                    barrier(cmd);
                }
                // (g..j) Chunked RMSNorm2 + ff.w1 + SwiGLU + ff.w2 (saves ~750 MiB VRAM at 768x768, bit-exact!)
                for (uint32_t m0 = 0u; m0 < L; m0 += FFN_CHUNK) {
                    const uint32_t mc = std::min(FFN_CHUNK, L - m0);
                    BufSlice sx_c{d_x.buf, VkDeviceSize(m0) * VAE_DIM * 4u, VkDeviceSize(mc) * VAE_DIM * 4u};
                    BufSlice saq2_c{d_Aq.buf, 0, VkDeviceSize(mc) * VAE_DIM};
                    BufSlice saq8_c{d_Aq.buf, 0, VkDeviceSize(mc) * VAE_FFN};
                    BufSlice sasc_c{d_Asc.buf, 0, VkDeviceSize(mc) * 4u};
                    BufSlice sw1_c{d_big.buf, 0, VkDeviceSize(mc) * 16384u * 2u};
                    // (g) RMSNorm2 + ConvRot + Quant
                    {
                        auto ds = alloc_bind(p_rmsnorm_q, {sx_c, {bb, bo.norm2, 2048 * 4}, saq2_c, sasc_c});
                        struct { uint32_t L, mode; float eps; } pc{mc, 0u, VAE_EPS};
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.pipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_q.layout, 0, 1, &ds, 0, nullptr);
                        vkCmdPushConstants(cmd, p_rmsnorm_q.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vkCmdDispatch(cmd, mc, 1, 1);
                        barrier(cmd);
                    }
                    // (h) ff.w1 (2048 -> 16384) FP16
                    {
                        auto ds = alloc_bind(p_w8_f16, {saq2_c, sasc_c, {bb, bo.w1_w, 16384ull * 2048},
                                                        {bb, bo.w1_sc, 16384 * 4}, {bb, bo.w1_b, 16384 * 4}, sw1_c});
                        struct { uint32_t M, N, K; } pc{mc, 16384, 2048};
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_f16.pipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_f16.layout, 0, 1, &ds, 0, nullptr);
                        vkCmdPushConstants(cmd, p_w8_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vkCmdDispatch(cmd, 16384 / 128, (mc + 127) / 128, 1);
                        barrier(cmd);
                    }
                    // (i) SwiGLU + ConvRot + Quant -> [mc, 8192] INT8
                    {
                        auto ds = alloc_bind(p_swiglu_q, {sw1_c, saq8_c, sasc_c});
                        struct { uint32_t L; } pc{mc};
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_q.pipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_q.layout, 0, 1, &ds, 0, nullptr);
                        vkCmdPushConstants(cmd, p_swiglu_q.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vkCmdDispatch(cmd, mc, 1, 1);
                        barrier(cmd);
                    }
                    // (j) ff.w2 (8192 -> 2048) + fused X += out * scale2
                    {
                        auto ds = alloc_bind(p_w8_res, {saq8_c, sasc_c, {bb, bo.w2_w, 2048ull * 8192},
                                                        {bb, bo.w2_sc, 2048 * 4}, {bb, bo.w2_b, 2048 * 4},
                                                        {bb, bo.scale2, 2048 * 4}, sx_c});
                        struct { uint32_t M, N, K; } pc{mc, 2048, 8192};
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_res.pipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_w8_res.layout, 0, 1, &ds, 0, nullptr);
                        vkCmdPushConstants(cmd, p_w8_res.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vkCmdDispatch(cmd, 2048 / 128, (mc + 127) / 128, 1);
                        barrier(cmd);
                    }
                }
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkResetFences(vk.device, 1, &comp_fence[s]));
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores    = &dma_done[s];
            si.pWaitDstStageMask  = &wait_stage;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &cmd;
            VK_CHECK(vkQueueSubmit(vk.compute_queue, 1, &si, comp_fence[s]));
            if (bi + 1 < VAE_LAYERS) {
                launch_vae_dma(s ^ 1, bi + 1);
            }
        }
        VK_CHECK(vkWaitForFences(vk.device, 2, comp_fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkWaitForFences(vk.device, 2, dma_fence, VK_TRUE, UINT64_MAX));
        for (int s = 0; s < 2; ++s) {
            if (comp_cmd[s]) vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]);
            if (dma_cmd[s])  vkFreeCommandBuffers(vk.device, vk.transfer_pool, 1, &dma_cmd[s]);
            vkDestroyFence(vk.device, comp_fence[s], nullptr);
            vkDestroyFence(vk.device, dma_fence[s], nullptr);
            vkDestroySemaphore(vk.device, dma_done[s], nullptr);
        }
        double gpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gpu0).count();

        // 6) Final LayerNorm + proj_out (2048 -> 3072) chunked on GPU -> download FP16 patches (low peak VRAM!)
        auto t_post0 = std::chrono::steady_clock::now();
        vkDeviceWaitIdle(vk.device);
        vk.destroy_buffer(d_Q); vk.destroy_buffer(d_K); vk.destroy_buffer(d_V);
        vk.destroy_buffer(d_pe0); vk.destroy_buffer(d_pe1);
        vk.destroy_buffer(d_t0); vk.destroy_buffer(d_q0); vk.destroy_buffer(d_k0);
        vk.destroy_buffer(d_t1); vk.destroy_buffer(d_q1); vk.destroy_buffer(d_k1);

        VkBuf d_now = vk.create_vram_buffer(2048 * 4);
        VkBuf d_nob = vk.create_vram_buffer(2048 * 4);
        VkBuf d_pw  = vk.create_vram_buffer(proj_out_w_bytes);
        VkBuf d_pb  = vk.create_vram_buffer(3072 * 4);
        vk.upload(norm_out_w.data(), d_now, 2048 * 4);
        vk.upload(norm_out_b.data(), d_nob, 2048 * 4);
        vk.upload(proj_out_w_f16,    d_pw,  proj_out_w_bytes);
        vk.upload(proj_out_b.data(), d_pb,  3072 * 4);

        std::vector<uint16_t> h_patches(size_t(N_patch) * 3072);
        VkBuf h_chunk_stg = vk.create_host_buffer(size_t(ffn_c) * 3072u * 2u, true);
        for (uint32_t m0 = 0u; m0 < N_patch; m0 += FFN_CHUNK) {
            const uint32_t mc = std::min(FFN_CHUNK, N_patch - m0);
            VK_CHECK(vkResetDescriptorPool(vk.device, dpool, 0));
            VkCommandBuffer cmd = vk.begin_cmd();
            BufSlice s_ln_in{d_x.buf, VkDeviceSize(m0) * VAE_DIM * 4u, VkDeviceSize(mc) * VAE_DIM * 4u};
            BufSlice s_ln_out{d_Aq.buf, 0, VkDeviceSize(mc) * VAE_DIM * 4u};
            auto ds0 = alloc_bind(p_layernorm, {s_ln_in, {d_now.buf, 0, d_now.size}, {d_nob.buf, 0, d_nob.size}, s_ln_out});
            struct { uint32_t L; float eps; } pc0{mc, VAE_EPS};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_layernorm.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_layernorm.layout, 0, 1, &ds0, 0, nullptr);
            vkCmdPushConstants(cmd, p_layernorm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), &pc0);
            vkCmdDispatch(cmd, mc, 1, 1);
            barrier(cmd);

            BufSlice s_pout{d_big.buf, 0, VkDeviceSize(mc) * 3072u * 2u};
            auto ds1 = alloc_bind(p_fp16_gemm, {s_ln_out, {d_pw.buf, 0, d_pw.size}, {d_pb.buf, 0, d_pb.size}, s_pout});
            struct { uint32_t M, N, K; } pc1{mc, 3072, 2048};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_fp16_gemm.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_fp16_gemm.layout, 0, 1, &ds1, 0, nullptr);
            vkCmdPushConstants(cmd, p_fp16_gemm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
            vkCmdDispatch(cmd, 3072 / 64, (mc + 63) / 64, 1);
            barrier(cmd);

            VkBufferCopy reg{0, 0, VkDeviceSize(mc) * 3072u * 2u};
            vkCmdCopyBuffer(cmd, d_big.buf, h_chunk_stg.buf, 1, &reg);
            vk.end_and_wait(cmd);

            std::memcpy(h_patches.data() + size_t(m0) * 3072u, h_chunk_stg.mapped, size_t(mc) * 3072u * 2u);
        }
        vk.destroy_buffer(h_chunk_stg);

        // 7) OpenMP Unpatchify (4x16x16) + drop first 3 frames per 5-frame Sol block + denormalize & clamp
        const uint32_t out_W = W * 16u, out_H = H * 16u;
        const uint32_t out_F = uint32_t(req.output_frames);
        const size_t plane_stride = size_t(out_F) * out_H * out_W;

        #pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t blk      = t / SOL_BLK_SIZE;
            uint32_t t_in_blk = t - blk * SOL_BLK_SIZE;
            uint32_t f_base   = blk * (SOL_BLK_SIZE * 4u - 3u); // 17 frames per full 5-latent block
            uint32_t dt_start = (t_in_blk == 0u) ? 3u : 0u;

            for (uint32_t dt = dt_start; dt < 4u; ++dt) {
                uint32_t f_out = f_base + t_in_blk * 4u + dt - 3u;
                if (f_out >= out_F) continue;
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < W; ++x) {
                        const uint16_t* row = h_patches.data() + size_t((t * H + y) * W + x) * 3072u;
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const float mean = req.pixel_mean[c];
                            const float stdv = req.pixel_std[c];
                            const uint16_t* psrc = row + ((c * 4u + dt) * 16u) * 16u;
                            float* fdst = req.pixels_out + size_t(c) * plane_stride + size_t(f_out) * out_H * out_W;
                            for (uint32_t dy = 0; dy < 16u; ++dy) {
                                float* rdst = fdst + size_t(y * 16u + dy) * out_W + x * 16u;
                                const uint16_t* rsrc = psrc + dy * 16u;
                                for (uint32_t dx = 0; dx < 16u; ++dx) {
                                    float v = f16_to_f32(rsrc[dx]) * stdv + mean;
                                    rdst[dx] = std::clamp(v, 0.0f, 1.0f);
                                }
                            }
                        }
                    }
                }
            }
        }
        double post_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_post0).count();

        // Free remaining VRAM buffers immediately so DiT gets full VRAM on next request!
        vkDeviceWaitIdle(vk.device);
        vk.destroy_buffer(blk_slot[0]);
        vk.destroy_buffer(blk_slot[1]);
        vk.destroy_buffer(d_x); vk.destroy_buffer(d_big); vk.destroy_buffer(d_Aq); vk.destroy_buffer(d_Asc);
        vk.destroy_buffer(d_now); vk.destroy_buffer(d_nob); vk.destroy_buffer(d_pw); vk.destroy_buffer(d_pb);

        double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[vela-vae] Sol-H3-VAE decoded %ux%ux%uf (L=%u, 24 W8A8+ConvRot layers): upload=%.2fs | 24blks=%.2fs | post=%.2fs | total=%.2fs\n",
                    out_W, out_H, out_F, L, up_s, gpu_s, post_s, tot_s);
        std::fflush(stdout);
        return true;
    }
};

VaeEngine& global_vae_engine() {
    static VaeEngine eng;
    return eng;
}

} // namespace

bool decode_sol_vae(const SolVaeDecodeRequest& req) { return global_vae_engine().decode_impl(req); }

} // namespace vela

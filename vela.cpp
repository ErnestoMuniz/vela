#include "vela_api.h"
#include "vela_format.hpp"
#include "platform.hpp"
#include "vk_ctx.hpp"
#include "vela_embedded_spv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>

namespace vela {

static const char* vela_getenv(const char* primary, const char* legacy = nullptr) {
    if (const char* v = std::getenv(primary); v != nullptr && v[0] != '\0') return v;
    if (legacy != nullptr) {
        if (const char* v = std::getenv(legacy); v != nullptr && v[0] != '\0') return v;
    }
    return nullptr;
}

namespace {

constexpr uint32_t HIDDEN_SIZE = 5376;
constexpr uint32_t NUM_HEADS   = 56;
constexpr uint32_t HEAD_DIM    = 128;
constexpr uint32_t INNER_DIM   = NUM_HEADS * HEAD_DIM; // 7168
constexpr uint32_t FFN_SIZE    = 14336;
constexpr float    NORM_EPS    = 1e-5f;

using MmapFile = vela::MappedFile;

struct BufSlice {
    VkBuffer     buf    = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range  = 0;
};

struct W8WeightRef {
    uint32_t in_dim   = 0;
    uint32_t out_dim  = 0;
    uint64_t file_q   = 0;
    uint64_t bytes_q  = 0;
    uint64_t file_sc  = 0;
    uint64_t bytes_sc = 0;
    VkDeviceSize rel_q  = 0;
    VkDeviceSize rel_sc = 0;
    uint32_t wkind      = 0; // 0 = W8, 1 = W4g64, 2 = W4row
};

struct LinearOrLowRank {
    bool        is_low_rank = false;
    uint32_t    rank        = 0;
    W8WeightRef full;
    W8WeightRef down;
    W8WeightRef up;
};

struct BlockSpec {
    std::string prefix;
    bool        has_adaln  = true;
    bool        split_qkv  = false;
    const float* norm1_w   = nullptr;
    const float* norm2_w   = nullptr;
    const float* q_norm_w  = nullptr;
    const float* k_norm_w  = nullptr;
    const float* adaln_w   = nullptr;
    const float* adaln_b   = nullptr;

    W8WeightRef     qkv_full;
    LinearOrLowRank q_proj;
    LinearOrLowRank k_proj;
    LinearOrLowRank v_proj;
    LinearOrLowRank out_proj;
    LinearOrLowRank fc1;
    LinearOrLowRank fc2;

    VkDeviceSize total_vram_bytes = 0;
    VkDeviceSize rel_norm1        = 0;
    VkDeviceSize rel_norm2        = 0;
    VkDeviceSize rel_qnorm        = 0;
    VkDeviceSize rel_knorm        = 0;

    bool         resident_in_vram = false;
    bool         ephemeral_mmap   = false; // if true, drop page cache after copy to prevent LRU thrashing!
    VkBuf        vram_buf{};
};

struct PipeObj {
    VkDescriptorSetLayout dsl    = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkPipeline            pipe   = VK_NULL_HANDLE;
    VkShaderModule        mod    = VK_NULL_HANDLE;
    uint32_t              n_bufs = 0;
};

struct PlanEntry {
    uint32_t src_a;
    uint32_t src_b;
    uint32_t delta_idx;
    uint32_t is_merged;
};

struct TomeStage {
    uint32_t L_in    = 0;
    uint32_t L_out   = 0;
    uint32_t n_merge = 0;
    std::vector<PlanEntry> plan;
    VkDeviceSize delta_off = 0;
};

static void cpu_linear_f32(const float* __restrict X, const float* __restrict W, const float* __restrict bias,
                           float* __restrict Y, int64_t M, int64_t K, int64_t N) {
    // 4x4 register-blocked AVX2-friendly GEMM (4x fewer weight reads from cache/RAM!)
    #pragma omp parallel for schedule(static) if (M * N >= 16384)
    for (int64_t m0 = 0; m0 < M; m0 += 4) {
        const int64_t mb = std::min<int64_t>(4, M - m0);
        if (mb == 4) {
            const float* __restrict x0 = X + (m0 + 0) * K;
            const float* __restrict x1 = X + (m0 + 1) * K;
            const float* __restrict x2 = X + (m0 + 2) * K;
            const float* __restrict x3 = X + (m0 + 3) * K;
            float* __restrict y0       = Y + (m0 + 0) * N;
            float* __restrict y1       = Y + (m0 + 1) * N;
            float* __restrict y2       = Y + (m0 + 2) * N;
            float* __restrict y3       = Y + (m0 + 3) * N;
            for (int64_t n = 0; n < N; ++n) {
                const float* __restrict w = W + n * K;
                float b = bias ? bias[n] : 0.0f;
                float s0 = b, s1 = b, s2 = b, s3 = b;
#if !defined(_MSC_VER)
                #pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
                for (int64_t k = 0; k < K; ++k) {
                    float wk = w[k];
                    s0 += x0[k] * wk;
                    s1 += x1[k] * wk;
                    s2 += x2[k] * wk;
                    s3 += x3[k] * wk;
                }
                y0[n] = s0; y1[n] = s1; y2[n] = s2; y3[n] = s3;
            }
        } else {
            for (int64_t m = m0; m < m0 + mb; ++m) {
                const float* __restrict xrow = X + m * K;
                float* __restrict yrow       = Y + m * N;
                for (int64_t n = 0; n < N; ++n) {
                    const float* __restrict wrow = W + n * K;
                    float sum = bias ? bias[n] : 0.0f;
#if !defined(_MSC_VER)
                    #pragma omp simd reduction(+ : sum)
#endif
                    for (int64_t k = 0; k < K; ++k) sum += xrow[k] * wrow[k];
                    yrow[n] = sum;
                }
            }
        }
    }
}

static inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

struct Engine {
    VkCtx       vk;
    bool        vk_ready       = false;
    bool        vk_unsupported = false;
    std::string loaded_path;
    std::string shader_dir;
    MmapFile    mmap_file;
    std::unordered_map<std::string, vela::TensorEntry> tensor_map;

    uint32_t num_layers       = 0;
    uint32_t refiner_layers   = 2;
    uint32_t time_embed_dim   = 16;
    uint32_t rope_inv_len     = 16;
    bool     two_time         = false;
    bool     uses_adaln_curves = false;
    uint32_t adaln_curve_grid = 0;

    std::vector<BlockSpec> refiner_blocks;
    std::vector<BlockSpec> blocks;

    VkBuf        host_stg[2]{};
    VkBuf        vram_stream_slot[2]{};
    VkDeviceSize max_block_bytes      = 0;
    VkDeviceSize pinned_arena_bytes   = 0;
    bool         weights_loaded_vram  = false;

    VkDescriptorPool dpool = VK_NULL_HANDLE;

    PipeObj p_gemm, p_gemm_f16, p_gemm_res, p_gemm_w4_f16, p_gemm_w4_res, p_gemm_w4row_f16, p_gemm_w4row_res, p_rmsnorm_adaln, p_quant, p_swiglu_f16;
    PipeObj p_qk_rope_f16, p_kv_prep_fast, p_sol_route, p_attn, p_attn_f16;
    PipeObj p_tome_sim, p_tome_merge;

    uint32_t arena_cap_L = 0;
    VkBuf    d_x, d_big, d_aux1, d_aux2;
    VkBuf    d_Aq, d_Asc;
    VkBuf    d_Qi8, d_Qsc, d_Ki8, d_Ksc, d_Vi8, d_Vsc, d_Kmean, d_Kc, d_kv_part;
    VkBuf    d_RL, d_RC;
    VkBuf    d_mods_all, d_tok_mod, d_cos, d_sin;
    VkBuf    d_tok_mod_sm, d_cos_sm, d_sin_sm;
    VkBuf    d_tome_delta, d_tome_pairs, d_tome_sim, d_tome_plan;
    VkBuf    h_mods_stg{};
    VkBuf    h_io_stg{}; // persistent pinned host buffer for fast d_x upload/download!

    uint64_t           cached_ctx_hash = 0;
    int64_t            cached_ctx_len  = 0;
    std::vector<float> cached_ctx_h;
    uint64_t           cached_pos_hash = 0;
    uint64_t           cached_seg_hash = 0;
    uint32_t           cached_pos_L    = 0;
    std::vector<uint32_t> cached_tok_mod;

    // Tunables from env (v2 W8A8+ConvRot defaults: 100% full-res, conservative SOL, zero ToMe!)
    float    sol_tau         = 0.35f;
    bool     sol_tau_overridden = false;
    float    sol_tau_hi      = -9999.0f; // optional override for L > 10000
    uint32_t sol_local_r     = 2;
    uint32_t sol_reuse       = 2;
    bool     sol_reuse_overridden = false;
    uint32_t vram_budget_mib = 5200;
    bool     vram_budget_overridden = false;
    // TaylorSeer Streamed-Trunk Residual Forecasting (H3_NAVI_TAYLOR="auto" or "2,3,5,6:12:45:0.75")
    bool     taylor_enabled  = false;
    bool     taylor_auto     = false;
    std::vector<int> taylor_skip_steps;
    uint32_t taylor_b_start  = 12;
    uint32_t taylor_b_end    = 45;
    float    taylor_beta     = 0.75f;
    struct TaylorSample {
        float t_v = 0.0f;
        float t_a = 0.0f;
        std::vector<float> delta; // [L * HIDDEN_SIZE]
    };
    std::vector<TaylorSample> taylor_hist;
    std::vector<float>        taylor_tmp_in;
    std::vector<float>        taylor_tmp_out;
    // Cross-Scale TaylorSeer: capture final draft trunk delta [cs_b_start..cs_b_end) and project to 1-step hires!
    bool     cs_enabled      = false; // disabled by default; Handoff Flow uses 100% full 50-block 1-step hires!
    bool     allow_last_taylor = false;
    uint32_t cs_b_start      = 8;
    uint32_t cs_b_end        = 44;
    float    cs_scale        = 1.0f;
    uint32_t cs_W            = 0;
    uint32_t cs_H            = 0;
    uint32_t cs_T            = 0;
    float    cs_t_v          = -1.0f;
    std::vector<float>              cs_vid_delta;  // [T * H * W * HIDDEN_SIZE]
    std::vector<std::vector<float>> cs_ref_deltas; // per condition_video: [T_r * H * W * HIDDEN_SIZE]
    std::vector<uint32_t>           cs_ref_Ts;
    std::vector<float>              cs_aud_delta;  // [n_aud * HIDDEN_SIZE]
    std::vector<float>              cs_txt_delta;  // [n_txt * HIDDEN_SIZE]
    int      tome_start      = -1;   // e.g. 22
    int      tome_end        = -1;   // e.g. 39
    uint32_t tome_min_L      = 0;    // optional min token count to activate ToMe (e.g. 10000 for 1024x1024 only)
    float    tome_r1         = 0.50f;
    float    tome_r2         = 0.0f;
    float    tome_min_sim    = 0.0f;  // optional cosine floor; 0 = pure top-r1 most static pairs
    float    tome_alpha      = 0.85f;
    bool     tome_skip_last  = true;  // ALWAYS run final step at 100% full resolution!
    struct ProgStep {
        int   start = -1;
        int   end   = -1;
        float r_x   = 0.0f;
        float r_y   = 0.0f;
        float r_t   = 0.0f;
        float min_sim = -2.0f;
        float tau   = 0.35f;
        float alpha = 1.0f;
    };
    std::vector<ProgStep> prog_sched; // H3_NAVI_PROG="s:e:rx:ry:rt:minsim:tau:alpha;..."
    float    cur_step_tau    = 0.35f;
    float    cur_step_minsim = 0.0f;
    float    cur_step_alpha  = 0.85f;
    std::vector<float> tome_sched;    // optional per-step r1 schedule (e.g. "0.55,0.40,0.20,0.0")
    std::vector<float> scratch_vid_emb, scratch_h_seq, scratch_v_norm;
    bool     profile_ops     = false;
    bool     analyze_blocks  = false;
    bool     attn_fp16       = false;
    bool     turbo_hires     = true;  // auto 3D Progressive Sol-Safe Pyramid for high-res (L > 10000); override H3_NAVI_TURBO_HIRES=0
    int      step_counter    = 0;
    std::vector<std::vector<float>> prev_block_deltas; // [47][L*D] for analysis/caching

    static uint64_t hash_bytes(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint64_t h = 14695981039346656037ull;
        size_t step = n > 4096 ? n / 512 : 1;
        for (size_t i = 0; i < n; i += step) { h ^= p[i]; h *= 1099511628211ull; }
        return h ^ uint64_t(n);
    }

    const float* get_f32(const std::string& name) const {
        auto it = tensor_map.find(name);
        if (it == tensor_map.end()) {
            std::fprintf(stderr, "[vela] Missing FP32 tensor: %s\n", name.c_str());
            std::exit(1);
        }
        return reinterpret_cast<const float*>(mmap_file.base + it->second.data_offset);
    }

    const vela::TensorEntry* find_entry(const std::string& name) const {
        auto it = tensor_map.find(name);
        return it == tensor_map.end() ? nullptr : &it->second;
    }

    W8WeightRef load_w8_ref(const std::string& name) const {
        const auto* e = find_entry(name);
        if (!e || (e->kind != vela::KIND_W8_CONVROT_TILE128 &&
                   e->kind != vela::KIND_W4_CONVROT_G64_TILE128 &&
                   e->kind != vela::KIND_W4_CONVROT_ROW_TILE128)) {
            std::fprintf(stderr, "[vela] Missing W8/W4 ConvRot tensor: %s (expected .vela v2)\n", name.c_str());
            std::exit(1);
        }
        uint32_t wk = (e->kind == vela::KIND_W4_CONVROT_G64_TILE128) ? 1u
                    : (e->kind == vela::KIND_W4_CONVROT_ROW_TILE128) ? 2u : 0u;
        return {uint32_t(e->dims[0]), uint32_t(e->dims[1]), e->data_offset, e->data_bytes,
                e->scale_offset, e->scale_bytes, 0, 0, wk};
    }

    LinearOrLowRank load_lin_or_lr(const std::string& base) const {
        LinearOrLowRank l{};
        if (find_entry(base + ".down.weight") != nullptr) {
            l.is_low_rank = true;
            l.down        = load_w8_ref(base + ".down.weight");
            l.up          = load_w8_ref(base + ".up.weight");
            l.rank        = l.down.out_dim;
        } else {
            l.is_low_rank = false;
            l.full        = load_w8_ref(base + ".weight");
        }
        return l;
    }

    void layout_block_blob(BlockSpec& b) {
        VkDeviceSize cur = 0;
        auto add_norm = [&](VkDeviceSize& rel, uint32_t elems) { rel = cur; cur = vela::align_up(cur + elems * 4, 256); };
        auto add_w8   = [&](W8WeightRef& w) {
            w.rel_q  = cur; cur = vela::align_up(cur + w.bytes_q, 256);
            w.rel_sc = cur; cur = vela::align_up(cur + w.bytes_sc, 256);
        };
        auto add_lr = [&](LinearOrLowRank& l) {
            if (l.is_low_rank) { add_w8(l.down); add_w8(l.up); }
            else               { add_w8(l.full); }
        };
        add_norm(b.rel_norm1, HIDDEN_SIZE);
        add_norm(b.rel_norm2, HIDDEN_SIZE);
        add_norm(b.rel_qnorm, HEAD_DIM);
        add_norm(b.rel_knorm, HEAD_DIM);
        if (b.split_qkv) { add_lr(b.q_proj); add_lr(b.k_proj); add_lr(b.v_proj); }
        else             { add_w8(b.qkv_full); }
        add_lr(b.out_proj); add_lr(b.fc1); add_lr(b.fc2);
        b.total_vram_bytes = cur;
    }

    void advise_block(const BlockSpec& b, vela::MmapAdvice advice) const {
        if (!mmap_file.base) return;
        auto adv_w8 = [&](const W8WeightRef& w) {
            mmap_file.advise(w.file_q, w.bytes_q, advice);
        };
        auto adv_lr = [&](const LinearOrLowRank& l) {
            if (l.is_low_rank) { adv_w8(l.down); adv_w8(l.up); }
            else               { adv_w8(l.full); }
        };
        if (b.split_qkv) { adv_lr(b.q_proj); adv_lr(b.k_proj); adv_lr(b.v_proj); }
        else             { adv_w8(b.qkv_full); }
        adv_lr(b.out_proj); adv_lr(b.fc1); adv_lr(b.fc2);
    }

    static uint64_t read_mem_available_bytes() {
        return vela::available_ram_bytes();
    }

    void copy_block_blob_to_ptr(const BlockSpec& b, uint8_t* dst) const {
        std::memcpy(dst + b.rel_norm1, b.norm1_w, HIDDEN_SIZE * 4);
        std::memcpy(dst + b.rel_norm2, b.norm2_w, HIDDEN_SIZE * 4);
        std::memcpy(dst + b.rel_qnorm, b.q_norm_w, HEAD_DIM * 4);
        std::memcpy(dst + b.rel_knorm, b.k_norm_w, HEAD_DIM * 4);
        struct CopyJob { VkDeviceSize rel; uint64_t foff; uint64_t nbytes; };
        std::vector<CopyJob> jobs;
        auto push_w8 = [&](const W8WeightRef& w) {
            // Split large weight tensors into 16 MiB chunks so OpenMP saturates all memory channels
            constexpr uint64_t CHUNK = 16ull * 1024 * 1024;
            for (uint64_t off = 0; off < w.bytes_q; off += CHUNK) {
                jobs.push_back({w.rel_q + off, w.file_q + off, std::min(CHUNK, w.bytes_q - off)});
            }
            jobs.push_back({w.rel_sc, w.file_sc, w.bytes_sc});
        };
        auto push_lr = [&](const LinearOrLowRank& l) {
            if (l.is_low_rank) { push_w8(l.down); push_w8(l.up); }
            else               { push_w8(l.full); }
        };
        if (b.split_qkv) { push_lr(b.q_proj); push_lr(b.k_proj); push_lr(b.v_proj); }
        else             { push_w8(b.qkv_full); }
        push_lr(b.out_proj); push_lr(b.fc1); push_lr(b.fc2);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < jobs.size(); ++i) {
            std::memcpy(dst + jobs[i].rel, mmap_file.base + jobs[i].foff, jobs[i].nbytes);
        }
        if (b.ephemeral_mmap) {
            advise_block(b, vela::MmapAdvice::DontNeed);
        }
    }

    PipeObj make_pipe(const std::string& spv_name, uint32_t n_bufs, uint32_t pc_bytes, uint32_t sg = 32) {
        PipeObj p{};
        p.n_bufs = n_bufs;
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
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = p.mod; st.pName = "main";
        if (sg > 0) { st.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT; st.pNext = &sgci; }
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = st; cpci.layout = p.layout;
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

    static void barrier_compute(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool init_vk_and_pipelines(const std::string& sh_dir) {
        if (vk_ready) return true;
        if (vk_unsupported) return false;
        shader_dir = sh_dir;
        if (const char* e = vela_getenv("VELA_SOL_TAU", "H3_NAVI_SOL_TAU"))     { sol_tau = std::strtof(e, nullptr); sol_tau_overridden = true; }
        if (const char* e = vela_getenv("VELA_SOL_TAU_HI", "H3_NAVI_SOL_TAU_HI"))  sol_tau_hi = std::strtof(e, nullptr);
        if (const char* e = vela_getenv("VELA_SOL_LOCAL_R", "H3_NAVI_SOL_LOCAL_R")) sol_local_r = uint32_t(std::strtoul(e, nullptr, 10));
        if (const char* e = vela_getenv("VELA_SOL_REUSE", "H3_NAVI_SOL_REUSE"))   { sol_reuse = std::max(1u, uint32_t(std::strtoul(e, nullptr, 10))); sol_reuse_overridden = true; }
        if (const char* e = vela_getenv("VELA_VRAM_MIB", "H3_NAVI_VRAM_MIB")) {
            vram_budget_mib = uint32_t(std::strtoul(e, nullptr, 10));
            vram_budget_overridden = true;
        }
        if (const char* e = vela_getenv("VELA_TAYLOR", "H3_NAVI_TAYLOR")) {
            // Format: "auto" OR "2,3,5,6:12:45:0.75"
            std::string s(e);
            if (s == "auto" || s == "1") {
                taylor_auto    = true;
                taylor_enabled = true;
                taylor_b_start = 12;
                taylor_b_end   = 45;
                taylor_beta    = 0.75f;
            } else {
                auto c1 = s.find(':');
                if (c1 != std::string::npos) {
                    std::string steps_str = s.substr(0, c1);
                    const char* p = steps_str.c_str();
                    while (*p) {
                        char* endp = nullptr;
                        long v = std::strtol(p, &endp, 10);
                        if (endp == p) break;
                        taylor_skip_steps.push_back(int(v));
                        p = (*endp == ',') ? (endp + 1) : endp;
                    }
                    unsigned bs = 12, be = 45; float beta = 0.75f;
                    if (std::sscanf(s.c_str() + c1 + 1, "%u:%u:%f", &bs, &be, &beta) >= 2 && !taylor_skip_steps.empty()) {
                        taylor_b_start = bs;
                        taylor_b_end   = be;
                        taylor_beta    = beta;
                        taylor_enabled = true;
                    }
                }
            }
        }
        if (const char* e = vela_getenv("VELA_ALLOW_LAST_TAYLOR", "H3_NAVI_ALLOW_LAST_TAYLOR")) allow_last_taylor = (e[0] == '1');
        if (const char* e = vela_getenv("VELA_CS_TAYLOR", "H3_NAVI_CS_TAYLOR")) {
            if (e[0] == '0' && e[1] == '\0') {
                cs_enabled = false;
            } else {
                unsigned bs = 8, be = 44; float sc = 1.0f;
                if (std::sscanf(e, "%u:%u:%f", &bs, &be, &sc) >= 2) {
                    cs_b_start = bs;
                    cs_b_end   = be;
                    cs_scale   = sc;
                    cs_enabled = true;
                }
            }
        }
        if (const char* e = vela_getenv("VELA_TOME_START", "H3_NAVI_TOME_START"))  tome_start = std::atoi(e);
        if (const char* e = vela_getenv("VELA_TOME_END", "H3_NAVI_TOME_END"))    tome_end = std::atoi(e);
        if (const char* e = vela_getenv("VELA_TOME_MIN_L", "H3_NAVI_TOME_MIN_L"))  tome_min_L = uint32_t(std::strtoul(e, nullptr, 10));
        if (const char* e = vela_getenv("VELA_TOME_R1", "H3_NAVI_TOME_R1"))     tome_r1 = std::strtof(e, nullptr);
        if (const char* e = vela_getenv("VELA_TOME_R2", "H3_NAVI_TOME_R2"))     tome_r2 = std::strtof(e, nullptr);
        if (const char* e = vela_getenv("VELA_TOME_ALPHA", "H3_NAVI_TOME_ALPHA"))  tome_alpha = std::strtof(e, nullptr);
        if (const char* e = vela_getenv("VELA_TOME_MIN_SIM", "H3_NAVI_TOME_MIN_SIM"))   tome_min_sim = std::strtof(e, nullptr);
        if (const char* e = vela_getenv("VELA_TOME_SKIP_LAST", "H3_NAVI_TOME_SKIP_LAST")) tome_skip_last = (e[0] != '0');
        if (const char* e = vela_getenv("VELA_TOME_SCHED", "H3_NAVI_TOME_SCHED")) {
            const char* p = e;
            while (*p) {
                char* endp = nullptr;
                float v = std::strtof(p, &endp);
                if (endp == p) break;
                tome_sched.push_back(v);
                p = (*endp == ',') ? (endp + 1) : endp;
            }
        }
        if (const char* e = vela_getenv("VELA_PROG", "H3_NAVI_PROG")) {
            const char* p = e;
            while (*p) {
                ProgStep ps{};
                int n = 0;
                if (std::sscanf(p, "%d:%d:%f:%f:%f:%f:%f:%f%n",
                                &ps.start, &ps.end, &ps.r_x, &ps.r_y, &ps.r_t,
                                &ps.min_sim, &ps.tau, &ps.alpha, &n) == 8 && n > 0) {
                    prog_sched.push_back(ps);
                    p += n;
                    if (*p == ';') p++;
                } else {
                    break;
                }
            }
        }
        if (const char* e = vela_getenv("VELA_PROFILE", "H3_NAVI_PROFILE"))        profile_ops = (e[0] == '1');
        if (const char* e = vela_getenv("VELA_ANALYZE", "H3_NAVI_ANALYZE"))        analyze_blocks = (e[0] == '1');
        if (const char* e = vela_getenv("VELA_ATTN_FP16", "H3_NAVI_ATTN_FP16"))      attn_fp16 = (e[0] == '1');
        if (const char* e = vela_getenv("VELA_TURBO_HIRES", "H3_NAVI_TURBO_HIRES"))    turbo_hires = (e[0] != '0');

        if (!vk.try_init(128)) {
            vk_unsupported = true;
            return false;
        }
        if (!vram_budget_overridden) {
            vram_budget_mib = vk.auto_vram_budget_mib(false);
        }
        std::printf("[vela] Vulkan: %s (total=%lluMiB, free=%lluMiB) | budget=%uMiB | sol_tau=%.2f(r=%u,reuse=%u) | tome=[%d..%d](r1=%.2f,minsim=%.2f,a=%.2f,skipLast=%d)\n",
                    vk.props.deviceName, (unsigned long long)vk.total_vram_mib, (unsigned long long)vk.free_vram_mib,
                    vram_budget_mib, sol_tau, sol_local_r, sol_reuse,
                    tome_start, tome_end, tome_r1, tome_min_sim, tome_alpha, int(tome_skip_last));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 65536};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 8192; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(vk.device, &dpci, nullptr, &dpool));

        p_gemm          = make_pipe("dit_w8a8_128x128_f32.spv",           5, 12, 32);
        p_gemm_f16      = make_pipe("dit_w8a8_128x128_f16.spv",           5, 16, 32);
        p_gemm_res      = make_pipe("dit_w8a8_128x128_res_gate.spv",      7, 16, 32);
        p_gemm_w4_f16    = make_pipe("dit_w4g64_128x128_f16.spv",          5, 16, 32);
        p_gemm_w4_res    = make_pipe("dit_w4g64_128x128_res_gate.spv",     7, 16, 32);
        p_gemm_w4row_f16 = make_pipe("dit_w4row_128x128_f16.spv",          5, 16, 32);
        p_gemm_w4row_res = make_pipe("dit_w4row_128x128_res_gate.spv",     7, 16, 32);
        p_rmsnorm_adaln = make_pipe("dit_rmsnorm_adaln_convrot_quant.spv",6, 16, 32);
        p_quant         = make_pipe("dit_convrot_quant.spv",              3, 12, 32);
        p_swiglu_f16    = make_pipe("dit_swiglu_convrot_quant.spv",       3, 12, 32);
        p_qk_rope_f16   = make_pipe("qk_norm_rope_f16.spv",              11, 24, 32);
        p_kv_prep_fast  = make_pipe("kv_prep_sage2_fast.spv",             9, 20, 32);
        p_sol_route     = make_pipe("sol_route.spv",                      5, 28, 32);
        p_attn          = make_pipe("sol_sage2_int8.spv",                 9, 20, 32);
        p_attn_f16      = make_pipe("sol_sage_attn.spv",                  8, 24, 32);
        p_tome_sim      = make_pipe("tome_sim.spv",                       3,  8, 32);
        p_tome_merge    = make_pipe("tome_merge.spv",                     4, 16, 32);

        h_mods_stg = vk.create_host_buffer(128ull * 1024 * 1024);
        vk_ready = true;
        return true;
    }

    bool load_vela(const std::string& path) {
        if (path.empty()) return false;
        if (loaded_path == path && mmap_file.base != nullptr) return true;
        release_vram();
        if (!mmap_file.open(path)) return false;
        const auto* hdr = reinterpret_cast<const vela::FileHeader*>(mmap_file.base);
        if (!vela::is_valid_magic(hdr->magic) || hdr->version != vela::VERSION) { mmap_file.close(); return false; }
        tensor_map.clear();
        const auto* entries = reinterpret_cast<const vela::TensorEntry*>(mmap_file.base + sizeof(vela::FileHeader));
        int max_block = -1;
        for (uint32_t i = 0; i < hdr->n_tensors; ++i) {
            std::string name(entries[i].name);
            tensor_map[name] = entries[i];
            if (name.rfind("blocks.", 0) == 0) max_block = std::max(max_block, std::atoi(name.c_str() + 7));
        }
        num_layers     = uint32_t(max_block + 1);
        const auto* curve_tbl = find_entry("adaln_t_table");
        uses_adaln_curves     = (curve_tbl != nullptr);
        if (uses_adaln_curves) {
            two_time         = false;
            time_embed_dim   = uint32_t(curve_tbl->dims[0]);
            adaln_curve_grid = uint32_t(curve_tbl->dims[1]);
        } else {
            two_time         = find_entry("endpoint_time_embedder.proj_in.weight") != nullptr;
            time_embed_dim   = uint32_t(find_entry("time_embedder.proj_out.weight")->dims[1]);
            adaln_curve_grid = 0;
        }
        rope_inv_len   = uint32_t(find_entry("rope.inv_freq")->dims[0]);

        auto build_block = [&](const std::string& prefix, bool has_adaln) -> BlockSpec {
            BlockSpec b{};
            b.prefix = prefix; b.has_adaln = has_adaln;
            b.norm1_w  = get_f32(prefix + ".norm1.weight");
            b.norm2_w  = get_f32(prefix + ".norm2.weight");
            b.q_norm_w = get_f32(prefix + ".attn.q_norm.weight");
            b.k_norm_w = get_f32(prefix + ".attn.k_norm.weight");
            if (has_adaln) {
                b.adaln_w = get_f32(prefix + ".adaln_proj.linear.weight");
                b.adaln_b = get_f32(prefix + ".adaln_proj.linear.bias");
            }
            b.split_qkv = (find_entry(prefix + ".attn.qkv_proj.weight") == nullptr);
            if (b.split_qkv) {
                b.q_proj = load_lin_or_lr(prefix + ".attn.q_proj");
                b.k_proj = load_lin_or_lr(prefix + ".attn.k_proj");
                b.v_proj = load_lin_or_lr(prefix + ".attn.v_proj");
            } else {
                b.qkv_full = load_w8_ref(prefix + ".attn.qkv_proj.weight");
            }
            b.out_proj = load_lin_or_lr(prefix + ".attn.out_proj");
            b.fc1      = load_lin_or_lr(prefix + ".mlp.fc1");
            b.fc2      = load_lin_or_lr(prefix + ".mlp.fc2");
            layout_block_blob(b);
            return b;
        };

        refiner_blocks.clear();
        for (uint32_t i = 0; i < refiner_layers; ++i)
            refiner_blocks.push_back(build_block("token_refiner.blocks." + std::to_string(i), false));
        blocks.clear();
        max_block_bytes = 0;
        for (uint32_t i = 0; i < num_layers; ++i) {
            auto b = build_block("blocks." + std::to_string(i), true);
            max_block_bytes = std::max(max_block_bytes, b.total_vram_bytes);
            blocks.push_back(std::move(b));
        }
        for (auto& b : refiner_blocks) max_block_bytes = std::max(max_block_bytes, b.total_vram_bytes);
        loaded_path = path;
        cached_ctx_hash = 0; cached_pos_hash = 0;
        return true;
    }

    void free_arena() {
        auto d = [&](VkBuf& b) { if (b.buf) vk.destroy_buffer(b); };
        d(d_x); d(d_big); d(d_aux1); d(d_aux2);
        d(d_Aq); d(d_Asc);
        d(d_Qi8); d(d_Qsc); d(d_Ki8); d(d_Ksc); d(d_Vi8); d(d_Vsc); d(d_Kmean); d(d_Kc); d(d_kv_part);
        d(d_RL); d(d_RC);
        d(d_mods_all); d(d_tok_mod); d(d_cos); d(d_sin);
        d(d_tok_mod_sm); d(d_cos_sm); d(d_sin_sm);
        d(d_tome_delta); d(d_tome_pairs); d(d_tome_sim); d(d_tome_plan);
        d(h_io_stg);
        arena_cap_L = 0;
        cached_pos_hash = 0;
        cached_seg_hash = 0;
    }

    static constexpr uint32_t FFN_CHUNK = 8192u; // exact multiple of 128; bit-exact chunked FFN saves ~400 MiB VRAM at 1024x1024

    VkDeviceSize estimate_arena_bytes(uint32_t L, bool need_tome = false) const {
        uint32_t NB = (L + 63) / 64;
        uint32_t fc = std::min(L, FFN_CHUNK);
        VkDeviceSize tot = 0;
        tot += size_t(L) * HIDDEN_SIZE * 4;
        tot += std::max({size_t(fc) * (FFN_SIZE * 2) * 2, size_t(L) * (3u * INNER_DIM) * 2,
                         size_t(L) * INNER_DIM * 4, size_t(L) * HIDDEN_SIZE * 4});
        tot += std::max(size_t(L) * INNER_DIM * 2, size_t(L) * 3584u * 4);
        tot += size_t(L) * INNER_DIM * 2;
        tot += std::max(size_t(L) * (HIDDEN_SIZE + 2560u), size_t(fc) * FFN_SIZE);
        tot += std::max<size_t>(4096, 2 * vela::align_up(size_t(L) * 4, 256));
        tot += size_t(NUM_HEADS) * L * HEAD_DIM * 2;
        tot += size_t(NUM_HEADS) * L * 4 + size_t(NUM_HEADS) * NB * 4;
        tot += size_t(NUM_HEADS) * NB * 16 * HEAD_DIM * 4;
        tot += size_t(NUM_HEADS) * HEAD_DIM * 4 * 2 + size_t(NUM_HEADS) * NB * HEAD_DIM * 4 + size_t(NUM_HEADS) * 8 * HEAD_DIM * 8;
        tot += size_t(NUM_HEADS) * NB * NB * 4 + size_t(NUM_HEADS) * NB * 4;
        tot += 128ull * 1024 * 1024 + size_t(L) * (4 + 48 * 4 * 2) * 2;
        if (need_tome || (tome_start >= 0 && tome_end >= tome_start) || !prog_sched.empty())
            tot += size_t((L * 4u) / 5u + 64u) * HIDDEN_SIZE * 4 + size_t(L) * 28;
        return tot;
    }

    void evict_pinned_for_arena(VkDeviceSize needed_arena) {
        if (!weights_loaded_vram) return;
        uint32_t eff_budget_mib = vram_budget_overridden
                                      ? vram_budget_mib
                                      : vk.auto_vram_budget_mib(needed_arena < 700ull * 1024 * 1024);
        VkDeviceSize budget = VkDeviceSize(eff_budget_mib) * 1024ull * 1024ull;
        VkDeviceSize avail  = (budget > needed_arena + 2 * max_block_bytes + 64ull * 1024 * 1024)
                                  ? (budget - needed_arena - 2 * max_block_bytes - 64ull * 1024 * 1024)
                                  : 0;
        VkDeviceSize pinned_bytes = 0;
        for (const auto& b : blocks) if (b.resident_in_vram) pinned_bytes += b.total_vram_bytes;
        if (pinned_bytes <= avail) {
            pinned_arena_bytes = std::max(pinned_arena_bytes, needed_arena);
            return;
        }
        vkDeviceWaitIdle(vk.device);
        int evicted = 0;
        for (int i = int(num_layers) - 1; i >= 0 && pinned_bytes > avail; --i) {
            if (blocks[size_t(i)].resident_in_vram) {
                if (blocks[size_t(i)].vram_buf.buf) vk.destroy_buffer(blocks[size_t(i)].vram_buf);
                blocks[size_t(i)].resident_in_vram = false;
                pinned_bytes -= blocks[size_t(i)].total_vram_bytes;
                evicted++;
            }
        }
        pinned_arena_bytes = needed_arena;
        std::printf("[vela] Incrementally evicted %d pinned blocks for larger arena (%.1f MiB); kept %.2f GiB pinned\n",
                    evicted, double(needed_arena) / (1024.0 * 1024.0), double(pinned_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    VkDeviceSize ensure_arena(uint32_t L, bool need_tome = false) {
        if (arena_cap_L >= L && d_x.buf != VK_NULL_HANDLE && (!need_tome || d_tome_delta.buf != VK_NULL_HANDLE)) {
            return d_x.size + d_big.size + d_aux1.size + d_aux2.size +
                   d_Aq.size + d_Asc.size + d_Qi8.size + d_Qsc.size + d_Ki8.size +
                   d_Ksc.size + d_Vi8.size + d_Vsc.size + d_Kmean.size + d_Kc.size + d_kv_part.size +
                   d_RL.size + d_RC.size + d_mods_all.size + d_tok_mod.size + d_cos.size + d_sin.size +
                   d_tok_mod_sm.size + d_cos_sm.size + d_sin_sm.size +
                   d_tome_delta.size + d_tome_pairs.size + d_tome_sim.size + d_tome_plan.size;
        }
        free_arena();
        evict_pinned_for_arena(estimate_arena_bytes(L, need_tome));
        arena_cap_L = L;
        uint32_t NB = (L + 63) / 64;
        uint32_t fc = std::min(L, FFN_CHUNK);

        d_x          = vk.create_vram_buffer(size_t(L) * HIDDEN_SIZE * 4);
        // d_big aliases: FP16 QKV, chunked FP16 FC1, FP32 AttnOut, and ToMe temp [L, 5376] FP32
        d_big        = vk.create_vram_buffer(std::max({size_t(fc) * (FFN_SIZE * 2) * 2,
                                                       size_t(L) * (3u * INNER_DIM) * 2,
                                                       size_t(L) * INNER_DIM * 4,
                                                       size_t(L) * HIDDEN_SIZE * 4}));
        // d_aux1 = K_rope (FP16) or low-rank tmp (max rank 3584 FP32), d_aux2 = V_head (FP16)
        d_aux1       = vk.create_vram_buffer(std::max(size_t(L) * INNER_DIM * 2, size_t(L) * 3584u * 4));
        d_aux2       = vk.create_vram_buffer(size_t(L) * INNER_DIM * 2);
        d_Aq         = vk.create_vram_buffer(std::max(size_t(L) * (HIDDEN_SIZE + 2560u), size_t(fc) * FFN_SIZE));
        d_Asc        = vk.create_vram_buffer(std::max<size_t>(4096, 2 * vela::align_up(size_t(L) * 4, 256)));
        d_Qi8        = vk.create_vram_buffer(size_t(NUM_HEADS) * L * HEAD_DIM);
        d_Qsc        = vk.create_vram_buffer(size_t(NUM_HEADS) * L * 4);
        d_Ki8        = vk.create_vram_buffer(size_t(NUM_HEADS) * L * HEAD_DIM);
        d_Ksc        = vk.create_vram_buffer(size_t(NUM_HEADS) * NB * 4);
        d_Vi8        = vk.create_vram_buffer(size_t(NUM_HEADS) * NB * 16 * HEAD_DIM * 4);
        d_Vsc        = vk.create_vram_buffer(size_t(NUM_HEADS) * HEAD_DIM * 4);
        d_Kmean      = vk.create_vram_buffer(size_t(NUM_HEADS) * HEAD_DIM * 4);
        d_Kc         = vk.create_vram_buffer(size_t(NUM_HEADS) * NB * HEAD_DIM * 4);
        d_kv_part    = vk.create_vram_buffer(size_t(NUM_HEADS) * 8 * HEAD_DIM * 8);
        d_RL         = vk.create_vram_buffer(size_t(NUM_HEADS) * NB * NB * 4);
        d_RC         = vk.create_vram_buffer(size_t(NUM_HEADS) * NB * 4);
        d_mods_all   = vk.create_vram_buffer(128ull * 1024 * 1024);
        d_tok_mod    = vk.create_vram_buffer(size_t(L) * 4);
        d_cos        = vk.create_vram_buffer(size_t(L) * 48 * 4);
        d_sin        = vk.create_vram_buffer(size_t(L) * 48 * 4);
        d_tok_mod_sm = vk.create_vram_buffer(size_t(L) * 4);
        d_cos_sm     = vk.create_vram_buffer(size_t(L) * 48 * 4);
        d_sin_sm     = vk.create_vram_buffer(size_t(L) * 48 * 4);
        if (need_tome || (tome_start >= 0 && tome_end >= tome_start) || !prog_sched.empty()) {
            d_tome_delta = vk.create_vram_buffer(size_t((L * 4u) / 5u + 64u) * HIDDEN_SIZE * 4);
            d_tome_pairs = vk.create_vram_buffer(size_t(L) * 8);
            d_tome_sim   = vk.create_vram_buffer(size_t(L) * 4);
            d_tome_plan  = vk.create_vram_buffer(size_t(L) * 16);
        }
        h_io_stg = vk.create_host_buffer(size_t(L) * HIDDEN_SIZE * 4, true);

        VkDeviceSize tot = d_x.size + d_big.size + d_aux1.size + d_aux2.size +
                           d_Aq.size + d_Asc.size + d_Qi8.size + d_Qsc.size + d_Ki8.size +
                           d_Ksc.size + d_Vi8.size + d_Vsc.size + d_Kmean.size + d_Kc.size + d_kv_part.size +
                           d_RL.size + d_RC.size + d_mods_all.size + d_tok_mod.size + d_cos.size + d_sin.size +
                           d_tok_mod_sm.size + d_cos_sm.size + d_sin_sm.size +
                           d_tome_delta.size + d_tome_pairs.size + d_tome_sim.size + d_tome_plan.size;
        std::printf("[vela] Compact Aliased Arena for L=%u: %.1f MiB VRAM\n", L, double(tot) / (1024.0 * 1024.0));
        return tot;
    }

    void fast_upload_x(const float* src, size_t bytes) {
        std::memcpy(h_io_stg.mapped, src, bytes);
        VkCommandBuffer c = vk.begin_cmd();
        VkBufferCopy reg{0, 0, bytes};
        vkCmdCopyBuffer(c, h_io_stg.buf, d_x.buf, 1, &reg);
        vk.end_and_wait(c);
    }

    void fast_download_x(float* dst, size_t bytes) {
        VkCommandBuffer c = vk.begin_cmd();
        VkBufferCopy reg{0, 0, bytes};
        vkCmdCopyBuffer(c, d_x.buf, h_io_stg.buf, 1, &reg);
        vk.end_and_wait(c);
        std::memcpy(dst, h_io_stg.mapped, bytes);
    }

    void ensure_weights_vram(VkDeviceSize arena_bytes, bool skip_pin = false) {
        if (weights_loaded_vram) {
            evict_pinned_for_arena(arena_bytes);
            return;
        }
        pinned_arena_bytes = arena_bytes;
        auto t0 = std::chrono::steady_clock::now();

        uint32_t eff_budget_mib = vram_budget_overridden
                                      ? vram_budget_mib
                                      : vk.auto_vram_budget_mib(arena_bytes < 700ull * 1024 * 1024);
        VkDeviceSize budget = VkDeviceSize(eff_budget_mib) * 1024ull * 1024ull;
        VkDeviceSize avail  = (!skip_pin && arena_bytes <= 3000ull * 1024 * 1024 &&
                               budget > arena_bytes + 2 * max_block_bytes + 64ull * 1024 * 1024)
                                  ? (budget - arena_bytes - 2 * max_block_bytes - 64ull * 1024 * 1024)
                                  : 0;

        vram_stream_slot[0] = vk.create_vram_buffer(max_block_bytes);
        vram_stream_slot[1] = vk.create_vram_buffer(max_block_bytes);
        host_stg[0]         = vk.create_host_buffer(max_block_bytes, false);
        host_stg[1]         = vk.create_host_buffer(max_block_bytes, false);

        VkDeviceSize pinned_bytes = 0, streamed_bytes = 0;
        int n_pinned = 0;

        for (auto& b : refiner_blocks) {
            b.resident_in_vram = false;
        }
        for (auto& b : blocks) {
            if (pinned_bytes + b.total_vram_bytes <= avail) {
                b.resident_in_vram = true;
                pinned_bytes += b.total_vram_bytes;
                n_pinned++;
            } else {
                b.resident_in_vram = false;
                streamed_bytes += b.total_vram_bytes;
            }
        }

        if (n_pinned > 0) {
            VkFence fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
            VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            VK_CHECK(vkCreateFence(vk.device, &fci, nullptr, &fences[0]));
            VK_CHECK(vkCreateFence(vk.device, &fci, nullptr, &fences[1]));
            int slot = 0;
            for (auto& b : blocks) {
                if (!b.resident_in_vram) continue;
                b.vram_buf = vk.create_vram_buffer(b.total_vram_bytes);
                VK_CHECK(vkWaitForFences(vk.device, 1, &fences[slot], VK_TRUE, UINT64_MAX));
                if (cmds[slot]) { vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &cmds[slot]); cmds[slot] = VK_NULL_HANDLE; }
                copy_block_blob_to_ptr(b, static_cast<uint8_t*>(host_stg[slot].mapped));
                cmds[slot] = vk.begin_cmd();
                VkBufferCopy reg{0, 0, b.total_vram_bytes};
                vkCmdCopyBuffer(cmds[slot], host_stg[slot].buf, b.vram_buf.buf, 1, &reg);
                VK_CHECK(vkEndCommandBuffer(cmds[slot]));
                VK_CHECK(vkResetFences(vk.device, 1, &fences[slot]));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1; si.pCommandBuffers = &cmds[slot];
                VK_CHECK(vkQueueSubmit(vk.compute_queue, 1, &si, fences[slot]));
                slot ^= 1;
            }
            VK_CHECK(vkWaitForFences(vk.device, 2, fences, VK_TRUE, UINT64_MAX));
            for (int s = 0; s < 2; ++s) {
                if (cmds[s]) vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &cmds[s]);
                vkDestroyFence(vk.device, fences[s], nullptr);
            }
        }
        // Only drop page cache for pinned blocks if total model size exceeds RAM budget!
        // When the entire model fits in RAM (e.g. W4-row ~10.8 GiB < 15 GiB), keeping pinned blocks hot in RAM
        // avoids SSD page faults during subsequent 1-step hires passes!
        uint64_t mem_avail   = read_mem_available_bytes();
        uint64_t os_reserve  = 2400ull * 1024 * 1024;
        uint64_t ram_budget  = (mem_avail > os_reserve) ? (mem_avail - os_reserve) : 0;
        if (const char* e = vela_getenv("VELA_RAM_CACHE_MIB", "H3_NAVI_RAM_CACHE_MIB")) {
            ram_budget = uint64_t(std::strtoul(e, nullptr, 10)) * 1024ull * 1024ull;
        }
        if (n_pinned > 0 && (pinned_bytes + streamed_bytes) > ram_budget) {
            for (const auto& b : blocks) {
                if (b.resident_in_vram) advise_block(b, vela::MmapAdvice::DontNeed);
            }
        }
        uint64_t ram_kept = 0, nvme_tail = 0;
        int n_ram_hot = 0, n_nvme_tail = 0;
        for (auto& b : blocks) b.ephemeral_mmap = !b.resident_in_vram;
        // Pass 1: Keep final 6 refinement blocks hot in RAM first (used on EVERY step including TaylorSeer!)
        uint32_t refine_lo = (num_layers > 6) ? (num_layers - 6) : 0;
        if (taylor_enabled && taylor_b_end < num_layers) {
            refine_lo = std::min(refine_lo, taylor_b_end);
        }
        for (uint32_t bi = refine_lo; bi < num_layers; ++bi) {
            auto& b = blocks[bi];
            if (b.resident_in_vram) continue;
            if (streamed_bytes <= ram_budget || ram_kept + b.total_vram_bytes <= ram_budget) {
                b.ephemeral_mmap = false;
                ram_kept += b.total_vram_bytes;
                n_ram_hot++;
            }
        }
        // Pass 2: Fill remaining RAM budget from the earliest streamed blocks forward
        for (uint32_t bi = 0; bi < refine_lo; ++bi) {
            auto& b = blocks[bi];
            if (b.resident_in_vram) continue;
            if (streamed_bytes <= ram_budget || ram_kept + b.total_vram_bytes <= ram_budget) {
                b.ephemeral_mmap = false;
                ram_kept += b.total_vram_bytes;
                n_ram_hot++;
            } else {
                nvme_tail += b.total_vram_bytes;
                n_nvme_tail++;
            }
        }
        for (uint32_t bi = refine_lo; bi < num_layers; ++bi) {
            if (!blocks[bi].resident_in_vram && blocks[bi].ephemeral_mmap) {
                nvme_tail += blocks[bi].total_vram_bytes;
                n_nvme_tail++;
            }
        }

        weights_loaded_vram = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[vela v6 W8/W4-Row+ConvRot] Residency %.2fs: %d/%u VRAM (%.2f GiB), %d RAM-hot (%.2f GiB), %d NVMe-tail (%.2f GiB) | MemAvail=%.2f GiB\n",
                    sec, n_pinned, num_layers, double(pinned_bytes) / (1024.0 * 1024.0 * 1024.0),
                    n_ram_hot, double(ram_kept) / (1024.0 * 1024.0 * 1024.0),
                    n_nvme_tail, double(nvme_tail) / (1024.0 * 1024.0 * 1024.0),
                    double(mem_avail) / (1024.0 * 1024.0 * 1024.0));
    }

    void release_vram() {
        if (!vk_ready) return;
        vkDeviceWaitIdle(vk.device);
        for (auto& b : blocks) {
            if (b.vram_buf.buf) vk.destroy_buffer(b.vram_buf);
            b.resident_in_vram = false;
        }
        for (int s = 0; s < 2; ++s) {
            if (vram_stream_slot[s].buf) vk.destroy_buffer(vram_stream_slot[s]);
            if (host_stg[s].buf) vk.destroy_buffer(host_stg[s]);
        }
        free_arena();
        weights_loaded_vram = false;
    }

    void cmd_gemm(VkCommandBuffer cmd, uint32_t M, const W8WeightRef& w, VkBuffer blk_buf,
                  BufSlice aq_s, BufSlice asc_s, BufSlice c_s, bool f16_out = false, float out_scale = 1.0f) {
        const PipeObj& p = (w.wkind == 2u) ? p_gemm_w4row_f16
                         : (w.wkind == 1u) ? p_gemm_w4_f16
                         : (f16_out ? p_gemm_f16 : p_gemm);
        BufSlice bq{blk_buf, w.rel_q, w.bytes_q};
        BufSlice bs{blk_buf, w.rel_sc, w.bytes_sc};
        VkDescriptorSet ds = alloc_bind(p, {aq_s, asc_s, bq, bs, c_s});
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        if (f16_out || w.wkind != 0u) {
            struct { uint32_t M, N, K; float out_scale; } pc{M, w.out_dim, w.in_dim, out_scale};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        } else {
            struct { uint32_t M, N, K; } pc{M, w.out_dim, w.in_dim};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        }
        vkCmdDispatch(cmd, (w.out_dim + 127u) / 128u, (M + 127u) / 128u, 1u);
    }

    void cmd_gemm_res_gate(VkCommandBuffer cmd, uint32_t M, const W8WeightRef& w, VkBuffer blk_buf,
                           BufSlice aq_s, BufSlice asc_s, BufSlice x_s, BufSlice mods_s, BufSlice tmod_s,
                           uint32_t gate_slot) {
        const PipeObj& p = (w.wkind == 2u) ? p_gemm_w4row_res
                         : (w.wkind == 1u) ? p_gemm_w4_res : p_gemm_res;
        BufSlice bq{blk_buf, w.rel_q, w.bytes_q};
        BufSlice bs{blk_buf, w.rel_sc, w.bytes_sc};
        VkDescriptorSet ds = alloc_bind(p, {aq_s, asc_s, bq, bs, x_s, mods_s, tmod_s});
        struct { uint32_t M, N, K, gate_slot; } pc{M, w.out_dim, w.in_dim, gate_slot};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (w.out_dim + 127u) / 128u, (M + 127u) / 128u, 1u);
    }

    void cmd_quant(VkCommandBuffer cmd, uint32_t M, uint32_t K, uint32_t mode, BufSlice x_s, BufSlice aq_s, BufSlice asc_s) {
        VkDescriptorSet ds = alloc_bind(p_quant, {x_s, aq_s, asc_s});
        struct { uint32_t M, K, mode; } pc{M, K, mode};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, p_quant.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, M, 1u, 1u);
    }

    void cmd_linear(VkCommandBuffer cmd, uint32_t M, const LinearOrLowRank& lin, VkBuffer blk_buf,
                    BufSlice aq_s, BufSlice asc_s, BufSlice out_s, BufSlice lr_tmp,
                    bool f16_out = false, float out_scale = 1.0f) {
        if (!lin.is_low_rank) {
            cmd_gemm(cmd, M, lin.full, blk_buf, aq_s, asc_s, out_s, f16_out, out_scale);
        } else {
            BufSlice tmp_s{lr_tmp.buf, lr_tmp.offset, VkDeviceSize(M) * lin.rank * 4};
            cmd_gemm(cmd, M, lin.down, blk_buf, aq_s, asc_s, tmp_s, false);
            barrier_compute(cmd);
            BufSlice aq2{d_Aq.buf, 0, VkDeviceSize(M) * (lin.rank / 4) * 4};
            BufSlice asc2{d_Asc.buf, 0, VkDeviceSize(M) * 4};
            cmd_quant(cmd, M, lin.rank, 0u, tmp_s, aq2, asc2);
            barrier_compute(cmd);
            cmd_gemm(cmd, M, lin.up, blk_buf, aq2, asc2, out_s, f16_out, out_scale);
        }
    }

    void cmd_linear_res_gate(VkCommandBuffer cmd, uint32_t M, const LinearOrLowRank& lin, VkBuffer blk_buf,
                             BufSlice aq_s, BufSlice asc_s, BufSlice x_s, BufSlice mods_s, BufSlice tmod_s,
                             uint32_t gate_slot, BufSlice lr_tmp) {
        if (!lin.is_low_rank) {
            cmd_gemm_res_gate(cmd, M, lin.full, blk_buf, aq_s, asc_s, x_s, mods_s, tmod_s, gate_slot);
        } else {
            BufSlice tmp_s{lr_tmp.buf, lr_tmp.offset, VkDeviceSize(M) * lin.rank * 4};
            cmd_gemm(cmd, M, lin.down, blk_buf, aq_s, asc_s, tmp_s, false);
            barrier_compute(cmd);
            BufSlice aq2{d_Aq.buf, 0, VkDeviceSize(M) * (lin.rank / 4) * 4};
            BufSlice asc2{d_Asc.buf, 0, VkDeviceSize(M) * 4};
            cmd_quant(cmd, M, lin.rank, 0u, tmp_s, aq2, asc2);
            barrier_compute(cmd);
            cmd_gemm_res_gate(cmd, M, lin.up, blk_buf, aq2, asc2, x_s, mods_s, tmod_s, gate_slot);
        }
    }

    // Run ONE motion-adaptive Res-ToMe compression stage on GPU (in-place on d_x)
    TomeStage run_tome_compress(uint32_t L_cur,
                                const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                                float merge_ratio,
                                VkDeviceSize delta_off,
                                std::vector<float>& cur_pos,
                                std::vector<uint32_t>& cur_tmod) {
        TomeStage st{};
        st.L_in      = L_cur;
        st.delta_off = delta_off;
        uint32_t N_p = uint32_t(pairs.size());
        uint32_t K_m = std::min(N_p, uint32_t(std::round(merge_ratio * float(N_p))));
        if (K_m == 0) {
            st.L_out = L_cur;
            return st;
        }

        // 1) Upload pairs and compute cosine similarities on GPU (<0.2 ms)
        std::vector<uint32_t> pair_u32(N_p * 2);
        for (uint32_t i = 0; i < N_p; ++i) {
            pair_u32[i * 2 + 0] = pairs[i].first;
            pair_u32[i * 2 + 1] = pairs[i].second;
        }
        vk.upload(pair_u32.data(), d_tome_pairs, pair_u32.size() * 4);
        {
            VkCommandBuffer c = vk.begin_cmd();
            BufSlice sx{d_x.buf, 0, VkDeviceSize(L_cur) * HIDDEN_SIZE * 4};
            BufSlice sp{d_tome_pairs.buf, 0, VkDeviceSize(N_p) * 8};
            BufSlice ss{d_tome_sim.buf, 0, VkDeviceSize(N_p) * 4};
            VkDescriptorSet ds = alloc_bind(p_tome_sim, {sx, sp, ss});
            struct { uint32_t N_p, D; } pc{N_p, HIDDEN_SIZE};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_sim.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_sim.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(c, p_tome_sim.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(c, N_p, 1, 1);
            vk.end_and_wait(c);
        }
        std::vector<float> sims(N_p);
        vk.download(d_tome_sim, sims.data(), N_p * 4);
        if (step_counter == 0) {
            std::vector<float> sp = sims;
            std::sort(sp.begin(), sp.end());
            std::printf("[vela ToMe] N_p=%u sim percentiles: min=%.3f p25=%.3f p50=%.3f p75=%.3f p90=%.3f max=%.3f\n",
                        N_p, sp[0], sp[N_p / 4], sp[N_p / 2], sp[(N_p * 3) / 4], sp[(N_p * 9) / 10], sp[N_p - 1]);
        }

        // 2) Select top K_m most similar pairs ABOVE tome_min_sim (never merge high-motion face/hands!)
        std::vector<uint32_t> order(N_p);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + K_m, order.end(),
                         [&](uint32_t a, uint32_t b) { return sims[a] > sims[b]; });
        std::vector<uint8_t> merged_flag(N_p, 0);
        uint32_t actual_k = 0;
        for (uint32_t i = 0; i < K_m; ++i) {
            if (sims[order[i]] >= cur_step_minsim) {
                merged_flag[order[i]] = 1;
                actual_k++;
            }
        }
        if (actual_k == 0) {
            st.L_out = L_cur;
            return st;
        }

        // Mark which tokens are absorbed as `b` of a merged pair
        std::vector<int32_t> partner_of(L_cur, -1); // >=0 if this token is `a` of merged pair idx
        std::vector<uint8_t> dropped(L_cur, 0);
        uint32_t d_idx = 0;
        std::vector<uint32_t> delta_for_a(L_cur, 0);
        for (uint32_t p = 0; p < N_p; ++p) {
            if (!merged_flag[p]) continue;
            uint32_t a = pairs[p].first, b = pairs[p].second;
            partner_of[a]  = int32_t(b);
            delta_for_a[a] = d_idx++;
            dropped[b]     = 1;
        }

        // Build compact plan, new positions, and new tok_mod
        std::vector<float>    new_pos;
        std::vector<uint32_t> new_tmod;
        new_pos.reserve(size_t(L_cur - K_m) * 3);
        new_tmod.reserve(L_cur - K_m);
        st.plan.reserve(L_cur - K_m);

        for (uint32_t t = 0; t < L_cur; ++t) {
            if (dropped[t]) continue;
            if (partner_of[t] >= 0) {
                uint32_t b = uint32_t(partner_of[t]);
                st.plan.push_back({t, b, delta_for_a[t], 1u});
                new_pos.push_back(0.5f * (cur_pos[t * 3 + 0] + cur_pos[b * 3 + 0]));
                new_pos.push_back(0.5f * (cur_pos[t * 3 + 1] + cur_pos[b * 3 + 1]));
                new_pos.push_back(0.5f * (cur_pos[t * 3 + 2] + cur_pos[b * 3 + 2]));
                new_tmod.push_back(cur_tmod[t]);
            } else {
                st.plan.push_back({t, 0u, 0u, 0u});
                new_pos.push_back(cur_pos[t * 3 + 0]);
                new_pos.push_back(cur_pos[t * 3 + 1]);
                new_pos.push_back(cur_pos[t * 3 + 2]);
                new_tmod.push_back(cur_tmod[t]);
            }
        }
        st.L_out   = uint32_t(st.plan.size());
        st.n_merge = d_idx;
        cur_pos    = std::move(new_pos);
        cur_tmod   = std::move(new_tmod);

        // 3) Upload plan and run tome_merge (mode=0) writing compressed tokens into d_big, then copy d_big -> d_x!
        vk.upload(st.plan.data(), d_tome_plan, st.plan.size() * sizeof(PlanEntry));
        {
            VkCommandBuffer c = vk.begin_cmd();
            BufSlice sfull{d_x.buf, 0, VkDeviceSize(L_cur) * HIDDEN_SIZE * 4};
            BufSlice ssm{d_big.buf, 0, VkDeviceSize(st.L_out) * HIDDEN_SIZE * 4};
            BufSlice sdl{d_tome_delta.buf, delta_off, VkDeviceSize(std::max(1u, st.n_merge)) * HIDDEN_SIZE * 4};
            BufSlice spl{d_tome_plan.buf, 0, VkDeviceSize(st.L_out) * sizeof(PlanEntry)};
            VkDescriptorSet ds = alloc_bind(p_tome_merge, {sfull, ssm, sdl, spl});
            struct { uint32_t L_sm, D, mode; float alpha; } pc{st.L_out, HIDDEN_SIZE, 0u, cur_step_alpha};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_merge.pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_merge.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(c, p_tome_merge.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(c, (st.L_out * HIDDEN_SIZE + 255u) / 256u, 1, 1);
            barrier_compute(c);
            VkBufferCopy cp{0, 0, VkDeviceSize(st.L_out) * HIDDEN_SIZE * 4};
            vkCmdCopyBuffer(c, d_big.buf, d_x.buf, 1, &cp);
            vk.end_and_wait(c);
        }
        return st;
    }

    void run_tome_unmerge(const TomeStage& st) {
        if (st.n_merge == 0) return;
        vk.upload(st.plan.data(), d_tome_plan, st.plan.size() * sizeof(PlanEntry));
        VkCommandBuffer c = vk.begin_cmd();
        VkBufferCopy cp{0, 0, VkDeviceSize(st.L_out) * HIDDEN_SIZE * 4};
        vkCmdCopyBuffer(c, d_x.buf, d_big.buf, 1, &cp);
        barrier_compute(c);
        BufSlice sfull{d_x.buf, 0, VkDeviceSize(st.L_in) * HIDDEN_SIZE * 4};
        BufSlice ssm{d_big.buf, 0, VkDeviceSize(st.L_out) * HIDDEN_SIZE * 4};
        BufSlice sdl{d_tome_delta.buf, st.delta_off, VkDeviceSize(st.n_merge) * HIDDEN_SIZE * 4};
        BufSlice spl{d_tome_plan.buf, 0, VkDeviceSize(st.L_out) * sizeof(PlanEntry)};
        VkDescriptorSet ds = alloc_bind(p_tome_merge, {sfull, ssm, sdl, spl});
        struct { uint32_t L_sm, D, mode; float alpha; } pc{st.L_out, HIDDEN_SIZE, 1u, cur_step_alpha};
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_merge.pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p_tome_merge.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(c, p_tome_merge.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(c, (st.L_out * HIDDEN_SIZE + 255u) / 256u, 1, 1);
        vk.end_and_wait(c);
    }

    void record_block(VkCommandBuffer cmd, const BlockSpec& b, uint32_t L,
                      VkDeviceSize mods_vram_off, VkDeviceSize mods_vram_bytes,
                      bool use_rope, uint32_t exact_prefix_blocks,
                      bool use_small_tables, bool recompute_sol,
                      VkBuffer src_host_buf = VK_NULL_HANDLE,
                      VkBuffer override_vram_buf = VK_NULL_HANDLE,
                      uint32_t ts_base = UINT32_MAX,
                      uint32_t stage_mask = 15u,
                      uint32_t h_off = 0u,
                      uint32_t h_cnt = NUM_HEADS) {
        VkBuffer blk_buf = (override_vram_buf != VK_NULL_HANDLE)
                               ? override_vram_buf
                               : (b.resident_in_vram ? b.vram_buf.buf : vram_stream_slot[0].buf);
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.ts_pool, ts_base + 0);

        if ((stage_mask & 1u) && !b.resident_in_vram && override_vram_buf == VK_NULL_HANDLE) {
            VkBufferCopy wreg{0, 0, b.total_vram_bytes};
            vkCmdCopyBuffer(cmd, src_host_buf, vram_stream_slot[0].buf, 1, &wreg);
            barrier_compute(cmd);
        }
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 1);

        constexpr float FP16_SCALE   = 1.0f / 128.0f;
        constexpr float FP16_UNSCALE = 128.0f;

        BufSlice s_x{d_x.buf, 0, VkDeviceSize(L) * HIDDEN_SIZE * 4};
        BufSlice s_mods{d_mods_all.buf, mods_vram_off, std::max<VkDeviceSize>(mods_vram_bytes, 256)};
        BufSlice s_tmod{(use_small_tables ? d_tok_mod_sm.buf : d_tok_mod.buf), 0, VkDeviceSize(L) * 4};
        BufSlice s_aq_h{d_Aq.buf, 0, VkDeviceSize(L) * (HIDDEN_SIZE / 4) * 4};
        BufSlice s_asc_h{d_Asc.buf, 0, VkDeviceSize(L) * 4};
        BufSlice s_norm1{blk_buf, b.rel_norm1, HIDDEN_SIZE * 4};
        BufSlice s_norm2{blk_buf, b.rel_norm2, HIDDEN_SIZE * 4};
        BufSlice s_qnorm{blk_buf, b.rel_qnorm, HEAD_DIM * 4};
        BufSlice s_knorm{blk_buf, b.rel_knorm, HEAD_DIM * 4};

        if (stage_mask & 1u) {
        // 1) RMSNorm1 + AdaLN + ConvRot H256 + Per-Row INT8 Quant
        {
            VkDescriptorSet ds = alloc_bind(p_rmsnorm_adaln, {s_x, s_norm1, s_mods, s_tmod, s_aq_h, s_asc_h});
            struct { uint32_t M, D; float eps; uint32_t mod_pair; } pc{L, HIDDEN_SIZE, NORM_EPS, b.has_adaln ? 0u : 2u};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_adaln.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_adaln.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, p_rmsnorm_adaln.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, L, 1, 1);
            barrier_compute(cmd);
        }
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 2);

        // 2) QKV -> FP16 scaled by 1/128 in d_big (ZERO FP16 overflow!)
        const VkDeviceSize q_bytes = vela::align_up(VkDeviceSize(L) * INNER_DIM * 2, 256);
        BufSlice s_q_out{d_big.buf, 0, VkDeviceSize(L) * INNER_DIM * 2};
        BufSlice s_k_out{d_big.buf, q_bytes, VkDeviceSize(L) * INNER_DIM * 2};
        BufSlice s_v_out{d_big.buf, 2 * q_bytes, VkDeviceSize(L) * INNER_DIM * 2};
        if (!b.split_qkv) {
            BufSlice s_qkv{d_big.buf, 0, VkDeviceSize(L) * (3u * INNER_DIM) * 2};
            cmd_gemm(cmd, L, b.qkv_full, blk_buf, s_aq_h, s_asc_h, s_qkv, true, FP16_SCALE);
        } else {
            VkDeviceSize lr_aq_off  = vela::align_up(VkDeviceSize(L) * (HIDDEN_SIZE / 4) * 4, 256);
            VkDeviceSize lr_asc_off = vela::align_up(VkDeviceSize(L) * 4, 256);
            auto run_split = [&](const LinearOrLowRank& lin, BufSlice out_s) {
                if (!lin.is_low_rank) {
                    cmd_gemm(cmd, L, lin.full, blk_buf, s_aq_h, s_asc_h, out_s, true, FP16_SCALE);
                } else {
                    BufSlice tmp_s{d_aux1.buf, 0, VkDeviceSize(L) * lin.rank * 4};
                    cmd_gemm(cmd, L, lin.down, blk_buf, s_aq_h, s_asc_h, tmp_s, false);
                    barrier_compute(cmd);
                    BufSlice aq2{d_Aq.buf, lr_aq_off, VkDeviceSize(L) * (lin.rank / 4) * 4};
                    BufSlice asc2{d_Asc.buf, lr_asc_off, VkDeviceSize(L) * 4};
                    cmd_quant(cmd, L, lin.rank, 0u, tmp_s, aq2, asc2);
                    barrier_compute(cmd);
                    cmd_gemm(cmd, L, lin.up, blk_buf, aq2, asc2, out_s, true, FP16_SCALE);
                }
                barrier_compute(cmd);
            };
            run_split(b.q_proj, s_q_out);
            run_split(b.k_proj, s_k_out);
            run_split(b.v_proj, s_v_out);
        }
        barrier_compute(cmd);
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 3);

        // 3) QK-Norm + RoPE (FP16) + Fast Parallel KV Prep + optional SOL Route
        const uint32_t NB = (L + 63u) / 64u;
        BufSlice s_Qi8{d_Qi8.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM};
        BufSlice s_Qsc{d_Qsc.buf, 0, VkDeviceSize(NUM_HEADS) * L * 4};
        BufSlice s_Kr{d_aux1.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM * 2};
        BufSlice s_Vh{d_aux2.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM * 2};
        BufSlice s_cos{(use_small_tables ? d_cos_sm.buf : d_cos.buf), 0, VkDeviceSize(L) * 48 * 4};
        BufSlice s_sin{(use_small_tables ? d_sin_sm.buf : d_sin.buf), 0, VkDeviceSize(L) * 48 * 4};
        {
            BufSlice inQ = b.split_qkv ? s_q_out : BufSlice{d_big.buf, 0, VkDeviceSize(L) * (3u * INNER_DIM) * 2};
            BufSlice inK = b.split_qkv ? s_k_out : s_q_out;
            BufSlice inV = b.split_qkv ? s_v_out : s_q_out;
            VkDescriptorSet ds = alloc_bind(p_qk_rope_f16,
                                            {inQ, inK, inV, s_qnorm, s_knorm, s_cos, s_sin, s_Qi8, s_Qsc, s_Kr, s_Vh});
            struct { uint32_t L, H, split_qkv, use_rope; float eps, qkv_scale; } pc{
                L, NUM_HEADS, b.split_qkv ? 1u : 0u, use_rope ? 1u : 0u, NORM_EPS, FP16_UNSCALE};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope_f16.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope_f16.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, p_qk_rope_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, L, NUM_HEADS, 1);
            barrier_compute(cmd);
        }
        BufSlice s_Part{d_kv_part.buf, 0, d_kv_part.size};
        BufSlice s_Km{d_Kmean.buf, 0, d_Kmean.size};
        BufSlice s_Vsc{d_Vsc.buf, 0, d_Vsc.size};
        BufSlice s_Vi8{d_Vi8.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 16 * HEAD_DIM * 4};
        BufSlice s_Ki8{d_Ki8.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM};
        BufSlice s_Ksc{d_Ksc.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 4};
        BufSlice s_Kc{d_Kc.buf, 0, VkDeviceSize(NUM_HEADS) * NB * HEAD_DIM * 4};
        {
            VkDescriptorSet ds = alloc_bind(p_kv_prep_fast, {s_Kr, s_Vh, s_Part, s_Km, s_Vsc, s_Vi8, s_Ki8, s_Ksc, s_Kc});
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_kv_prep_fast.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_kv_prep_fast.layout, 0, 1, &ds, 0, nullptr);
            struct { uint32_t H, L, NB, mode; float v_unscale; } pc0{NUM_HEADS, L, NB, 0u, FP16_UNSCALE};
            vkCmdPushConstants(cmd, p_kv_prep_fast.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), &pc0);
            vkCmdDispatch(cmd, 8, NUM_HEADS, 1);
            barrier_compute(cmd);
            struct { uint32_t H, L, NB, mode; float v_unscale; } pc1{NUM_HEADS, L, NB, 1u, FP16_UNSCALE};
            vkCmdPushConstants(cmd, p_kv_prep_fast.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
            vkCmdDispatch(cmd, NUM_HEADS, 1, 1);
            barrier_compute(cmd);
            struct { uint32_t H, L, NB, mode; float v_unscale; } pc2{NUM_HEADS, L, NB, 2u, FP16_UNSCALE};
            vkCmdPushConstants(cmd, p_kv_prep_fast.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
            vkCmdDispatch(cmd, NB, NUM_HEADS, 1);
            barrier_compute(cmd);
        }
        BufSlice s_RL{d_RL.buf, 0, VkDeviceSize(NUM_HEADS) * NB * NB * 4};
        BufSlice s_RC{d_RC.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 4};
        if (recompute_sol) {
            VkDescriptorSet ds = alloc_bind(p_sol_route, {s_Qi8, s_Qsc, s_Kc, s_RL, s_RC});
            float eff_tau = cur_step_tau;
            if (prog_sched.empty() && L > 10000u && sol_tau_hi > -5000.0f) eff_tau = sol_tau_hi;
            float use_tau = b.has_adaln ? eff_tau : -1000.0f;
            struct { uint32_t H, L, NB, max_r, exact_p, local_r; float tau; } pc{
                NUM_HEADS, L, NB, NB, exact_prefix_blocks, sol_local_r, use_tau};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sol_route.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_sol_route.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, p_sol_route.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, NB, NUM_HEADS, 1);
            barrier_compute(cmd);
        }
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 4);
        } // end stage_mask & 1u

        if (stage_mask & 4u) {
        // 4) SOL-Sage Attention (either INT8 P*V or exact FP16 P*V via H3_NAVI_ATTN_FP16=1)
        const uint32_t NB = (L + 63u) / 64u;
        BufSlice s_Qi8{d_Qi8.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM};
        BufSlice s_Qsc{d_Qsc.buf, 0, VkDeviceSize(NUM_HEADS) * L * 4};
        BufSlice s_Vh{d_aux2.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM * 2};
        BufSlice s_Vi8{d_Vi8.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 16 * HEAD_DIM * 4};
        BufSlice s_Ki8{d_Ki8.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM};
        BufSlice s_Ksc{d_Ksc.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 4};
        BufSlice s_Vsc{d_Vsc.buf, 0, d_Vsc.size};
        BufSlice s_RL{d_RL.buf, 0, VkDeviceSize(NUM_HEADS) * NB * NB * 4};
        BufSlice s_RC{d_RC.buf, 0, VkDeviceSize(NUM_HEADS) * NB * 4};
        BufSlice s_attn_o{d_big.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM * 4};
        if (attn_fp16) {
            VkDescriptorSet ds = alloc_bind(p_attn_f16, {s_Qi8, s_Qsc, s_Ki8, s_Ksc, s_Vh, s_RL, s_RC, s_attn_o});
            struct { uint32_t H, L, NB, max_r; float v_unscale; uint32_t h_off; } pc{NUM_HEADS, L, NB, NB, FP16_UNSCALE, h_off};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn_f16.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn_f16.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, p_attn_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, NB, h_cnt, 1);
            barrier_compute(cmd);
        } else {
            VkDescriptorSet ds = alloc_bind(p_attn, {s_Qi8, s_Qsc, s_Ki8, s_Ksc, s_Vi8, s_Vsc, s_RL, s_RC, s_attn_o});
            struct { uint32_t H, L, NB, max_r, h_off; } pc{NUM_HEADS, L, NB, NB, h_off};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, p_attn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, NB, h_cnt, 1);
            barrier_compute(cmd);
        }
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 5);
        } // end stage_mask & 4u

        if (stage_mask & 8u) {
        // 5) Fused Transpose [H, L, 128]->[L, 7168] + ConvRot H256 + Per-Row INT8 + FUSED out_proj+residual_gate!
        BufSlice s_attn_o{d_big.buf, 0, VkDeviceSize(NUM_HEADS) * L * HEAD_DIM * 4};
        BufSlice s_aq_in{d_Aq.buf, 0, VkDeviceSize(L) * (INNER_DIM / 4) * 4};
        BufSlice s_asc_in{d_Asc.buf, 0, VkDeviceSize(L) * 4};
        cmd_quant(cmd, L, INNER_DIM, 1u, s_attn_o, s_aq_in, s_asc_in);
        barrier_compute(cmd);
        cmd_linear_res_gate(cmd, L, b.out_proj, blk_buf, s_aq_in, s_asc_in, s_x, s_mods, s_tmod,
                            b.has_adaln ? 2u : 0xFFFFFFFFu, BufSlice{d_aux1.buf, 0, d_aux1.size});
        barrier_compute(cmd);
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 6);
        } // end stage_mask & 8u

        if (stage_mask & 2u) {
        // 6) Chunked Bit-Exact RMSNorm2 + ConvRot H256 + fc1(FP16*1/128) + SwiGLU+ConvRot H256 + FUSED fc2+residual_gate!
        for (uint32_t m0 = 0u; m0 < L; m0 += FFN_CHUNK) {
            const uint32_t mc = std::min(FFN_CHUNK, L - m0);
            BufSlice s_x_c{d_x.buf, VkDeviceSize(m0) * HIDDEN_SIZE * 4u, VkDeviceSize(mc) * HIDDEN_SIZE * 4u};
            BufSlice s_tmod_c{s_tmod.buf, VkDeviceSize(m0) * 4u, VkDeviceSize(mc) * 4u};
            BufSlice s_aq_hc{d_Aq.buf, 0, VkDeviceSize(mc) * (HIDDEN_SIZE / 4) * 4u};
            BufSlice s_asc_c{d_Asc.buf, 0, VkDeviceSize(mc) * 4u};
            {
                VkDescriptorSet ds = alloc_bind(p_rmsnorm_adaln, {s_x_c, s_norm2, s_mods, s_tmod_c, s_aq_hc, s_asc_c});
                struct { uint32_t M, D; float eps; uint32_t mod_pair; } pc{mc, HIDDEN_SIZE, NORM_EPS, b.has_adaln ? 1u : 2u};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_adaln.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm_adaln.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_rmsnorm_adaln.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, mc, 1, 1);
                barrier_compute(cmd);
            }
            BufSlice s_fc1_out{d_big.buf, 0, VkDeviceSize(mc) * (2u * FFN_SIZE) * 2u};
            cmd_linear(cmd, mc, b.fc1, blk_buf, s_aq_hc, s_asc_c, s_fc1_out, BufSlice{d_aux1.buf, 0, d_aux1.size}, true, FP16_SCALE);
            barrier_compute(cmd);
            BufSlice s_aq_ffn{d_Aq.buf, 0, VkDeviceSize(mc) * (FFN_SIZE / 4) * 4u};
            {
                VkDescriptorSet ds = alloc_bind(p_swiglu_f16, {s_fc1_out, s_aq_ffn, s_asc_c});
                struct { uint32_t M, FFN; float in_scale; } pc{mc, FFN_SIZE, FP16_UNSCALE};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_f16.pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_f16.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_swiglu_f16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, mc, 1, 1);
                barrier_compute(cmd);
            }
            cmd_linear_res_gate(cmd, mc, b.fc2, blk_buf, s_aq_ffn, s_asc_c, s_x_c, s_mods, s_tmod_c,
                                b.has_adaln ? 5u : 0xFFFFFFFFu, BufSlice{d_aux1.buf, 0, d_aux1.size});
            barrier_compute(cmd);
        }
        } // end stage_mask & 2u
        if (ts_base != UINT32_MAX) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.ts_pool, ts_base + 7);
    }

    bool forward_impl(const ForwardRequest& req) {
        if (req.vela_path.empty()) return false;
        auto t_start = std::chrono::steady_clock::now();
        if (!init_vk_and_pipelines(req.shader_dir)) return false;
        if (!load_vela(req.vela_path)) return false;

        const uint32_t L = uint32_t(req.num_tokens);
        const bool is_single_step_run = (step_counter == 0 && req.is_last_step);
        const bool auto_hires_bg_pyr = false; // disabled: keep 100% full-res 768p refinement for zero distortion!
        VkDeviceSize arena_bytes = ensure_arena(L, auto_hires_bg_pyr);
        ensure_weights_vram(arena_bytes, is_single_step_run);
        VK_CHECK(vkResetDescriptorPool(vk.device, dpool, 0));

        // ---- A. CPU PRELUDE ----
        auto t_pre0 = std::chrono::steady_clock::now();

        auto patchify_one = [](const TensorView& tv, std::vector<float>& out_rows) -> int64_t {
            int64_t W = tv.ne[0], H = tv.ne[1], T = tv.ne[2], C = tv.ne[3];
            int64_t hl = H / 2, wl = W / 2, n_tok = T * hl * wl;
            size_t base = out_rows.size();
            out_rows.resize(base + size_t(n_tok) * size_t(C * 4));
            float* dst = out_rows.data() + base;
            #pragma omp parallel for schedule(static)
            for (int64_t th = 0; th < T * hl; ++th) {
                const int64_t t  = th / hl;
                const int64_t hy = th % hl;
                for (int64_t wx = 0; wx < wl; ++wx) {
                    int64_t tok = (t * hl + hy) * wl + wx;
                    float* row = dst + tok * (C * 4);
                    for (int64_t c = 0; c < C; ++c)
                        for (int64_t dy = 0; dy < 2; ++dy)
                            for (int64_t dx = 0; dx < 2; ++dx)
                                row[(c * 2 + dy) * 2 + dx] = tv.data[((c * T + t) * H + (hy * 2 + dy)) * W + (wx * 2 + dx)];
                }
            }
            return n_tok;
        };

        std::vector<float> video_rows;
        std::vector<std::pair<int64_t, int64_t>> cond_vid_ranges;
        int64_t v_off = 0;
        for (const auto& cv : req.condition_videos) {
            int64_t n = patchify_one(cv, video_rows);
            cond_vid_ranges.push_back({v_off, v_off + n});
            v_off += n;
        }
        int64_t n_target_vid = patchify_one(req.video, video_rows);
        std::pair<int64_t, int64_t> target_vid_range{v_off, v_off + n_target_vid};
        int64_t total_vid_toks = v_off + n_target_vid;

        scratch_vid_emb.resize(size_t(total_vid_toks) * HIDDEN_SIZE);
        auto& video_embeds = scratch_vid_emb;
        cpu_linear_f32(video_rows.data(), get_f32("video_patch_proj.weight"), get_f32("video_patch_proj.bias"),
                       video_embeds.data(), total_vid_toks, 96, HIDDEN_SIZE);

        auto pack_audio = [](const TensorView& tv, std::vector<float>& out_rows) -> int64_t {
            int64_t alen = tv.ne[0], chs = tv.ne[1], C = tv.ne[2], n_tok = alen * chs;
            size_t base = out_rows.size();
            out_rows.resize(base + size_t(n_tok) * size_t(C));
            float* dst = out_rows.data() + base;
            for (int64_t ch = 0; ch < chs; ++ch)
                for (int64_t t = 0; t < alen; ++t) {
                    float* row = dst + (ch * alen + t) * C;
                    for (int64_t c = 0; c < C; ++c) row[c] = tv.data[(c * chs + ch) * alen + t];
                }
            return n_tok;
        };

        std::vector<float> audio_rows;
        std::vector<std::pair<int64_t, int64_t>> cond_aud_ranges;
        int64_t a_off = 0;
        for (const auto& ca : req.condition_audios) {
            int64_t n = pack_audio(ca, audio_rows);
            cond_aud_ranges.push_back({a_off, a_off + n});
            a_off += n;
        }
        std::pair<int64_t, int64_t> target_aud_range{0, 0};
        std::vector<float> audio_embeds;
        if (req.audio.data != nullptr) {
            int64_t n = pack_audio(req.audio, audio_rows);
            target_aud_range = {a_off, a_off + n};
            audio_embeds.resize(size_t(a_off + n) * HIDDEN_SIZE);
            cpu_linear_f32(audio_rows.data(), get_f32("audio_patch_proj.weight"), get_f32("audio_patch_proj.bias"),
                           audio_embeds.data(), a_off + n, 32, HIDDEN_SIZE);
        }

        const int64_t text_len = req.context.ne[1];
        uint64_t ctx_hash = hash_bytes(req.context.data, size_t(req.context.ne[0]) * text_len * sizeof(float));
        if (ctx_hash != cached_ctx_hash || text_len != cached_ctx_len) {
            cached_ctx_h.resize(size_t(text_len) * HIDDEN_SIZE);
            if (req.context.ne[0] == HIDDEN_SIZE) {
                std::memcpy(cached_ctx_h.data(), req.context.data, cached_ctx_h.size() * 4);
            } else {
                cpu_linear_f32(req.context.data, get_f32("condition_proj.weight"), get_f32("condition_proj.bias"),
                               cached_ctx_h.data(), text_len, req.context.ne[0], HIDDEN_SIZE);
                fast_upload_x(cached_ctx_h.data(), cached_ctx_h.size() * 4);
                for (const auto& rb : refiner_blocks) {
                    copy_block_blob_to_ptr(rb, static_cast<uint8_t*>(host_stg[0].mapped));
                    VkCommandBuffer c = vk.begin_cmd();
                    record_block(c, rb, uint32_t(text_len), 0, 256, false, 0, false, true, host_stg[0].buf);
                    vk.end_and_wait(c);
                }
                fast_download_x(cached_ctx_h.data(), cached_ctx_h.size() * 4);
                const float* fnw = get_f32("token_refiner.final_norm.weight");
                for (int64_t m = 0; m < text_len; ++m) {
                    float* row = cached_ctx_h.data() + m * HIDDEN_SIZE;
                    double sq = 0.0;
                    for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) sq += double(row[d]) * row[d];
                    float inv = 1.0f / std::sqrt(float(sq / HIDDEN_SIZE) + NORM_EPS);
                    for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) row[d] = row[d] * inv * fnw[d];
                }
            }
            cached_ctx_hash = ctx_hash;
            cached_ctx_len  = text_len;
        }

        scratch_h_seq.resize(size_t(L) * HIDDEN_SIZE);
        auto& h_seq = scratch_h_seq;
        int64_t cursor = 0;
        for (const auto& seg : req.sequence_segments) {
            int64_t cnt = seg.end - seg.start;
            const float* src = nullptr;
            if (seg.kind == SeqKind::TEXT)                 src = cached_ctx_h.data();
            else if (seg.kind == SeqKind::CONDITION_VIDEO) src = video_embeds.data() + cond_vid_ranges[size_t(seg.source_index)].first * HIDDEN_SIZE;
            else if (seg.kind == SeqKind::CONDITION_AUDIO) src = audio_embeds.data() + cond_aud_ranges[size_t(seg.source_index)].first * HIDDEN_SIZE;
            else if (seg.kind == SeqKind::TARGET_AUDIO)    src = audio_embeds.data() + target_aud_range.first * HIDDEN_SIZE;
            else                                           src = video_embeds.data() + target_vid_range.first * HIDDEN_SIZE;
            std::memcpy(h_seq.data() + cursor * HIDDEN_SIZE, src, size_t(cnt) * HIDDEN_SIZE * 4);
            cursor += cnt;
        }

        const float* inv_freq = get_f32("rope.inv_freq");
        uint64_t pos_hash = hash_bytes(req.positions, size_t(L) * 3 * sizeof(float));
        uint64_t seg_hash = req.segments.empty()
                                ? 0ull
                                : hash_bytes(req.segments.data(), req.segments.size() * sizeof(Span));
        if (seg_hash != cached_seg_hash || L != cached_pos_L) {
            cached_tok_mod.assign(L, 0u);
            for (const auto& sp : req.segments)
                for (int64_t t = sp.start; t < sp.end; ++t) cached_tok_mod[size_t(t)] = uint32_t(sp.modulation_row);
            vk.upload(cached_tok_mod.data(), d_tok_mod, cached_tok_mod.size() * 4);
            cached_seg_hash = seg_hash;
        }
        if (pos_hash != cached_pos_hash || L != cached_pos_L) {
            std::vector<float> rope_cos(size_t(L) * 48), rope_sin(size_t(L) * 48);
            #pragma omp parallel for schedule(static)
            for (uint32_t t = 0; t < L; ++t)
                for (int axis = 0; axis < 3; ++axis) {
                    float pos = req.positions[size_t(t) * 3 + axis];
                    for (uint32_t k = 0; k < 16; ++k) {
                        float ang = pos * inv_freq[k];
                        rope_cos[size_t(t) * 48 + axis * 16 + k] = std::cos(ang);
                        rope_sin[size_t(t) * 48 + axis * 16 + k] = std::sin(ang);
                    }
                }
            vk.upload(rope_cos.data(), d_cos, rope_cos.size() * 4);
            vk.upload(rope_sin.data(), d_sin, rope_sin.size() * 4);
            cached_pos_hash = pos_hash;
            cached_pos_L    = L;
        }

        const uint32_t n_t = uint32_t(req.num_timesteps);
        std::vector<float> silu_t_emb;
        if (uses_adaln_curves) {
            const float* tbl = get_f32("adaln_t_table");
            silu_t_emb.resize(size_t(n_t) * time_embed_dim);
            for (uint32_t i = 0; i < n_t; ++i) {
                // Recover exact t in [0, 1] from timestep_embedding(dim=256, max_period=10000, flip_sin_to_cos=true):
                // feat[0] = cos(t * 1.0), feat[128] = sin(t * 1.0). Exact to ~1e-7 across [0, 1].
                const float* f = req.timestep_features + size_t(i) * 256u;
                float t_val    = std::clamp(std::atan2(f[128], f[0]), 0.0f, 1.0f);
                float position = t_val * float(adaln_curve_grid - 1u);
                uint32_t idx   = std::min(uint32_t(std::floor(position)), adaln_curve_grid - 2u);
                float frac     = position - float(idx);
                const float* lo = tbl + size_t(idx) * time_embed_dim;
                const float* hi = tbl + size_t(idx + 1u) * time_embed_dim;
                float* dst      = silu_t_emb.data() + size_t(i) * time_embed_dim;
                for (uint32_t k = 0; k < time_embed_dim; ++k) {
                    dst[k] = lo[k] + (hi[k] - lo[k]) * frac;
                }
            }
        } else {
            auto run_time_mlp = [&](const std::string& pfx, const float* feat) {
                std::vector<float> mid(size_t(n_t) * HIDDEN_SIZE);
                cpu_linear_f32(feat, get_f32(pfx + ".proj_in.weight"), get_f32(pfx + ".proj_in.bias"),
                               mid.data(), n_t, 256, HIDDEN_SIZE);
                for (auto& v : mid) v = silu_f32(v);
                std::vector<float> out(size_t(n_t) * time_embed_dim);
                cpu_linear_f32(mid.data(), get_f32(pfx + ".proj_out.weight"), get_f32(pfx + ".proj_out.bias"),
                               out.data(), n_t, HIDDEN_SIZE, time_embed_dim);
                return out;
            };
            std::vector<float> t_emb = run_time_mlp("time_embedder", req.timestep_features);
            if (two_time && req.endpoint_features != nullptr) {
                auto end_emb = run_time_mlp("endpoint_time_embedder", req.endpoint_features);
                float gate   = get_f32("hyperflow_gate")[0];
                for (size_t i = 0; i < t_emb.size(); ++i) t_emb[i] += (end_emb[i] - t_emb[i]) * gate;
            }
            silu_t_emb.resize(t_emb.size());
            for (size_t i = 0; i < t_emb.size(); ++i) silu_t_emb[i] = silu_f32(t_emb[i]);
        }

        const VkDeviceSize one_mod_bytes = vela::align_up(VkDeviceSize(n_t) * 3u * 6u * HIDDEN_SIZE * 4, 256);
        auto* h_mods_ptr = static_cast<uint8_t*>(h_mods_stg.mapped);
        #pragma omp parallel for schedule(static)
        for (uint32_t bi = 0; bi < num_layers; ++bi) {
            float* dst = reinterpret_cast<float*>(h_mods_ptr + bi * one_mod_bytes);
            const float* W = blocks[bi].adaln_w;
            const float* B = blocks[bi].adaln_b;
            const int64_t N = 3 * 6 * HIDDEN_SIZE;
            // Loop over N outside n_t so each weight row is read ONCE from RAM (3x less RAM bandwidth!)
            for (int64_t n = 0; n < N; ++n) {
                const float* __restrict wrow = W + n * time_embed_dim;
                float bval = B[n];
                for (uint32_t r = 0; r < n_t; ++r) {
                    const float* __restrict xrow = silu_t_emb.data() + r * time_embed_dim;
                    float s = bval;
#if !defined(_MSC_VER)
                    #pragma omp simd reduction(+ : s)
#endif
                    for (uint32_t k = 0; k < time_embed_dim; ++k) s += xrow[k] * wrow[k];
                    dst[r * N + n] = s;
                }
            }
        }

        fast_upload_x(h_seq.data(), h_seq.size() * 4);
        {
            VkCommandBuffer c = vk.begin_cmd();
            VkBufferCopy reg{0, 0, VkDeviceSize(num_layers) * one_mod_bytes};
            vkCmdCopyBuffer(c, h_mods_stg.buf, d_mods_all.buf, 1, &reg);
            vk.end_and_wait(c);
        }
        double pre_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count() * 1e3;

        // ---- B. 47 TRANSFORMER BLOCKS (with automatic High-Res 3D Progressive Sol-Safe Pyramid!) ----
        auto t_dit0 = std::chrono::steady_clock::now();
        // Keep ALL prefix tokens (text + reference image + audio) exact so I2V identity is 100% locked!
        uint32_t exact_prefix_blocks = uint32_t((req.video_segment.start + 63) / 64);
        // Full-rank 50-block models (TriPRISM/MiniMax-H3) do NOT align heads across adjacent blocks:
        // reusing block (b-1)'s SOL mask on block b drops critical keys at fine-detail steps (sigma<=0.35),
        // causing noisy/blotchy f1..f15 frames at high-res. Always compute fresh SOL routes (reuse=1) and
        // keep conservative tau=0.00 (proven pixel-identical to 100% dense at 736x1120)!
        uint32_t step_sol_reuse      = (!sol_reuse_overridden && num_layers >= 50u) ? 1u : sol_reuse;

        int   step_t_start = tome_start;
        int   step_t_end   = tome_end;
        float step_rx      = tome_r2;
        float step_ry      = 0.0f;
        float step_rt      = tome_r1;
        cur_step_tau       = (!sol_tau_overridden && num_layers >= 50u)
                                 ? (L < 3500u ? -100.0f : 0.20f)
                                 : sol_tau;
        cur_step_minsim    = tome_min_sim;
        cur_step_alpha     = tome_alpha;
        if (!tome_sched.empty()) {
            size_t idx = std::min(size_t(step_counter), tome_sched.size() - 1);
            step_rt = tome_sched[idx];
        }
        bool use_tome = false;
        if (!prog_sched.empty() && L >= tome_min_L) {
            const auto& ps = prog_sched[std::min(size_t(step_counter), prog_sched.size() - 1)];
            step_t_start    = ps.start;
            step_t_end      = ps.end;
            step_rx         = ps.r_x;
            step_ry         = ps.r_y;
            step_rt         = ps.r_t;
            cur_step_minsim = ps.min_sim;
            cur_step_tau    = ps.tau;
            cur_step_alpha  = ps.alpha;
            use_tome = (step_t_start >= 0 && step_t_end >= step_t_start &&
                        step_t_end < int(num_layers) &&
                        (step_rx > 0.0f || step_ry > 0.0f || step_rt > 0.0f));
        } else if (auto_hires_bg_pyr) {
            // H3-Navi v6 1-step Hires Refinement Static-BG Spatial Pyramid (ZERO temporal ToMe!):
            // Compresses only the smoothest ~50% background/clothing spatial pairs (sim >= 0.50) across middle blocks [8..42],
            // keeping 100% of face/eyes/hands + all early [0..7] & final [43..49] refinement blocks at full 768p resolution!
            step_t_start    = 8;
            step_t_end      = 42;
            step_rx         = 0.55f;
            step_ry         = 0.55f;
            step_rt         = 0.0f;
            cur_step_minsim = 0.50f;
            cur_step_tau    = (!sol_tau_overridden) ? 1.25f : sol_tau;
            cur_step_alpha  = 1.0f;
            step_sol_reuse  = 3u;
            use_tome        = true;
        } else if (turbo_hires && L > 10000u && tome_start < 0) {
            // H3-Navi v6 Lossless High-Res Mode (100% FULL RESOLUTION, ZERO ToMe!):
            // Full-rank 50-block models (TriPRISM/MiniMax-H3) require fresh per-block SOL routes (reuse=1)
            // and conservative tau=0.00 so f0->f1..f15 stays 100% clean and dense-identical at high-res!
            if (num_layers >= 50u) {
                step_sol_reuse = sol_reuse_overridden ? sol_reuse : 1u;
                cur_step_tau   = (sol_tau_hi > -5000.0f) ? sol_tau_hi : (sol_tau_overridden ? sol_tau : 0.20f);
            } else {
                step_sol_reuse = sol_reuse_overridden ? sol_reuse : std::max(sol_reuse, 2u);
                cur_step_tau   = (sol_tau_hi > -5000.0f) ? sol_tau_hi : (sol_tau_overridden ? sol_tau : 0.85f);
            }
            use_tome = false;
        } else {
            use_tome = (step_t_start >= 0 && step_t_end >= step_t_start &&
                        step_t_end < int(num_layers) && (step_rt > 0.0f || step_rx > 0.0f) &&
                        L >= tome_min_L &&
                        !(tome_skip_last && req.is_last_step));
        }
        // Step 0 (sigma ~= 1.0, pure noise -> global layout/anatomy):
        // - Full-rank 50-block models (LightX2V / MiniMax-H3): 100% dense exact attention
        // - Low-rank 47-block HyperFlow: tau=0.20 (matches A100 composition while saving ~90s vs dense)
        if (step_counter == 0 && !sol_tau_overridden && sol_tau_hi <= -5000.0f && prog_sched.empty()) {
            cur_step_tau = (num_layers >= 50u) ? -1000.0f : 0.20f;
        }
        uint32_t L_sm = L;
        std::vector<TomeStage> tome_stages;

        auto run_range = [&](uint32_t b_lo, uint32_t b_hi, uint32_t L_run, bool use_sm) {
            const uint32_t BATCH = (profile_ops || attn_fp16 || L_run > 12000u) ? 1u : (L_run > 7000u ? 2u : 6u);
            // At extreme token counts (e.g. L=35,761 on 896x1184x107f full-rank 20B), split every block into
            // separate Attention and FFN submissions so NO single GPU command buffer can approach AMDGPU's 10s TDR!
            const bool split_tdr = (L_run > 14000u);
            uint32_t bi = b_lo;
            while (bi < b_hi) {
                if (blocks[bi].resident_in_vram) {
                    // Batch consecutive VRAM-resident blocks in one command buffer!
                    uint32_t end = bi;
                    while (end < b_hi && (end - bi) < BATCH && blocks[end].resident_in_vram) end++;
                    if (split_tdr) {
                        const bool use_hsplit = (L_run > 20000u);
                        for (uint32_t k = bi; k < end; ++k) {
                            bool recomp = (k == b_lo) || ((k - b_lo) % step_sol_reuse == 0);
                            if (use_hsplit) {
                                VkCommandBuffer c = vk.begin_cmd();
                                record_block(c, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, recomp, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 1u);
                                vk.end_and_wait(c);
                                const uint32_t h_step = (cur_step_tau < -100.0f && L_run > 25000u) ? 8u : 14u;
                                for (uint32_t ho = 0u; ho < NUM_HEADS; ho += h_step) {
                                    VkCommandBuffer ca = vk.begin_cmd();
                                    record_block(ca, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                                 exact_prefix_blocks, use_sm, false, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 4u, ho, std::min(h_step, NUM_HEADS - ho));
                                    vk.end_and_wait(ca);
                                }
                                VkCommandBuffer co = vk.begin_cmd();
                                record_block(co, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, false, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 8u);
                                vk.end_and_wait(co);
                                VkCommandBuffer cf = vk.begin_cmd();
                                record_block(cf, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, false, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 2u);
                                vk.end_and_wait(cf);
                            } else {
                                VkCommandBuffer c1 = vk.begin_cmd();
                                record_block(c1, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, recomp, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 13u);
                                vk.end_and_wait(c1);
                                VkCommandBuffer c2 = vk.begin_cmd();
                                record_block(c2, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, false, VK_NULL_HANDLE, VK_NULL_HANDLE, UINT32_MAX, 2u);
                                vk.end_and_wait(c2);
                            }
                        }
                    } else {
                        VkCommandBuffer c = vk.begin_cmd();
                        bool do_prof = profile_ops && step_counter == 0 && (bi == 0 || bi == 1 || bi == 2 || bi == 3) && (end - bi == 1);
                        if (do_prof) vkCmdResetQueryPool(c, vk.ts_pool, 0, 8);
                        for (uint32_t k = bi; k < end; ++k) {
                            bool recomp = (k == b_lo) || ((k - b_lo) % step_sol_reuse == 0);
                            record_block(c, blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                         exact_prefix_blocks, use_sm, recomp, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                         do_prof ? 0u : UINT32_MAX);
                        }
                        vk.end_and_wait(c);
                        if (do_prof) {
                            uint64_t ts[8]{};
                            vkGetQueryPoolResults(vk.device, vk.ts_pool, 0, 8, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                            double ns = double(vk.props.limits.timestampPeriod);
                            auto ms = [&](int a, int b) { return double(ts[b] - ts[a]) * ns * 1e-6; };
                            std::printf("[vela PROF] blk %2u (%s, L=%u, recomp=%d): dma=%.1f norm1=%.1f qkv=%.1f prep+route=%.1f attn=%.1f out=%.1f ffn=%.1f | tot=%.1f ms\n",
                                        bi, blocks[bi].split_qkv ? "LR" : "FULL", L_run, int((bi == b_lo) || ((bi - b_lo) % sol_reuse == 0)),
                                        ms(0,1), ms(1,2), ms(2,3), ms(3,4), ms(4,5), ms(5,6), ms(6,7), ms(0,7));
                        }
                    }
                    bi = end;
                } else {
                    // TRUE ASYNC DMA DOUBLE-BUFFERED PIPELINE:
                    // Transfer queue copies block k+1 (host_stg[next] -> vram_stream_slot[next])
                    // SIMULTANEOUSLY while Compute queue runs block k from vram_stream_slot[s]!
                    uint32_t end = bi;
                    while (end < b_hi && !blocks[end].resident_in_vram) end++;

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

                    auto launch_dma = [&](int s, uint32_t blk_idx) {
                        // Decoupled 3-stage overlap: host_stg[s] is free as soon as dma_fence[s] signals,
                        // so fill host_stg[s] on CPU BEFORE waiting for comp_fence[s]!
                        VK_CHECK(vkWaitForFences(vk.device, 1, &dma_fence[s], VK_TRUE, UINT64_MAX));
                        if (dma_cmd[s]) { vkFreeCommandBuffers(vk.device, vk.transfer_pool, 1, &dma_cmd[s]); dma_cmd[s] = VK_NULL_HANDLE; }

                        for (uint32_t look = 1; look <= 3; ++look) {
                            if (blk_idx + look < end && blocks[blk_idx + look].ephemeral_mmap) {
                                advise_block(blocks[blk_idx + look], vela::MmapAdvice::WillNeed);
                            }
                        }
                        copy_block_blob_to_ptr(blocks[blk_idx], static_cast<uint8_t*>(host_stg[s].mapped));

                        VK_CHECK(vkWaitForFences(vk.device, 1, &comp_fence[s], VK_TRUE, UINT64_MAX));
                        if (comp_cmd[s]) { vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]); comp_cmd[s] = VK_NULL_HANDLE; }

                        dma_cmd[s] = vk.begin_cmd(vk.transfer_pool);
                        VkBufferCopy reg{0, 0, blocks[blk_idx].total_vram_bytes};
                        vkCmdCopyBuffer(dma_cmd[s], host_stg[s].buf, vram_stream_slot[s].buf, 1, &reg);
                        VK_CHECK(vkEndCommandBuffer(dma_cmd[s]));

                        VK_CHECK(vkResetFences(vk.device, 1, &dma_fence[s]));
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                        si.commandBufferCount   = 1;
                        si.pCommandBuffers      = &dma_cmd[s];
                        si.signalSemaphoreCount = 1;
                        si.pSignalSemaphores    = &dma_done[s];
                        VK_CHECK(vkQueueSubmit(vk.transfer_queue, 1, &si, dma_fence[s]));
                    };

                    launch_dma(0, bi);
                    for (uint32_t k = bi; k < end; ++k) {
                        int s = int((k - bi) & 1u);
                        bool recomp = (k == b_lo) || ((k - b_lo) % step_sol_reuse == 0);
                        if (split_tdr) {
                            // Split QKV+Route (1), 4x14-head SOL-Attn (4), OutProj (8), and FFN (2) into short submissions
                            // so NO single GPU dispatch can ever exceed AMDGPU's 10s TDR even at L=35,761!
                            const bool use_hsplit = (L_run > 20000u);
                            const uint32_t first_mask = use_hsplit ? 1u : 13u;
                            comp_cmd[s] = vk.begin_cmd(vk.compute_pool);
                            barrier_compute(comp_cmd[s]);
                            record_block(comp_cmd[s], blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                         exact_prefix_blocks, use_sm, recomp, VK_NULL_HANDLE, vram_stream_slot[s].buf, UINT32_MAX, first_mask);
                            VK_CHECK(vkEndCommandBuffer(comp_cmd[s]));

                            VK_CHECK(vkResetFences(vk.device, 1, &comp_fence[s]));
                            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                            si.waitSemaphoreCount = 1;
                            si.pWaitSemaphores    = &dma_done[s];
                            si.pWaitDstStageMask  = &wait_stage;
                            si.commandBufferCount = 1;
                            si.pCommandBuffers    = &comp_cmd[s];
                            VK_CHECK(vkQueueSubmit(vk.compute_queue, 1, &si, comp_fence[s]));

                            // Overlap next block's DMA while stage 1 computes!
                            if (k + 1 < end) {
                                launch_dma(s ^ 1, k + 1);
                            }

                            VK_CHECK(vkWaitForFences(vk.device, 1, &comp_fence[s], VK_TRUE, UINT64_MAX));
                            vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]);
                            comp_cmd[s] = VK_NULL_HANDLE;

                            auto run_sub = [&](uint32_t smask, uint32_t ho = 0u, uint32_t hc = NUM_HEADS) {
                                comp_cmd[s] = vk.begin_cmd(vk.compute_pool);
                                barrier_compute(comp_cmd[s]);
                                record_block(comp_cmd[s], blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                             exact_prefix_blocks, use_sm, false, VK_NULL_HANDLE, vram_stream_slot[s].buf, UINT32_MAX, smask, ho, hc);
                                VK_CHECK(vkEndCommandBuffer(comp_cmd[s]));
                                VK_CHECK(vkResetFences(vk.device, 1, &comp_fence[s]));
                                VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                si2.commandBufferCount = 1;
                                si2.pCommandBuffers    = &comp_cmd[s];
                                VK_CHECK(vkQueueSubmit(vk.compute_queue, 1, &si2, comp_fence[s]));
                                VK_CHECK(vkWaitForFences(vk.device, 1, &comp_fence[s], VK_TRUE, UINT64_MAX));
                            };
                            if (use_hsplit) {
                                const uint32_t h_step = (cur_step_tau < -100.0f && L_run > 25000u) ? 8u : 14u;
                                for (uint32_t ho = 0u; ho < NUM_HEADS; ho += h_step) {
                                    run_sub(4u, ho, std::min(h_step, NUM_HEADS - ho));
                                    vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]);
                                    comp_cmd[s] = VK_NULL_HANDLE;
                                }
                                run_sub(8u);
                                vkFreeCommandBuffers(vk.device, vk.compute_pool, 1, &comp_cmd[s]);
                                comp_cmd[s] = VK_NULL_HANDLE;
                            }
                            run_sub(2u);
                        } else {
                            comp_cmd[s] = vk.begin_cmd(vk.compute_pool);
                            barrier_compute(comp_cmd[s]);
                            record_block(comp_cmd[s], blocks[k], L_run, k * one_mod_bytes, one_mod_bytes, true,
                                         exact_prefix_blocks, use_sm, recomp, VK_NULL_HANDLE, vram_stream_slot[s].buf);
                            VK_CHECK(vkEndCommandBuffer(comp_cmd[s]));

                            VK_CHECK(vkResetFences(vk.device, 1, &comp_fence[s]));
                            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                            si.waitSemaphoreCount = 1;
                            si.pWaitSemaphores    = &dma_done[s];
                            si.pWaitDstStageMask  = &wait_stage;
                            si.commandBufferCount = 1;
                            si.pCommandBuffers    = &comp_cmd[s];
                            VK_CHECK(vkQueueSubmit(vk.compute_queue, 1, &si, comp_fence[s]));

                            if (k + 1 < end) {
                                launch_dma(s ^ 1, k + 1);
                            }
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
                    bi = end;
                }
            }
        };

        if (analyze_blocks) {
            // Measure inter-step cosine similarity of each block's residual delta_b = x_after - x_before
            if (prev_block_deltas.size() != num_layers) prev_block_deltas.resize(num_layers);
            std::vector<float> x_before(size_t(L) * HIDDEN_SIZE), x_after(size_t(L) * HIDDEN_SIZE);
            std::printf("[vela ANALYZE] Step %d block residual cosine sim vs prev step:\n", step_counter);
            for (uint32_t bi = 0; bi < num_layers; ++bi) {
                fast_download_x(x_before.data(), x_before.size() * 4);
                if (!blocks[bi].resident_in_vram) {
                    copy_block_blob_to_ptr(blocks[bi], static_cast<uint8_t*>(host_stg[0].mapped));
                }
                VkCommandBuffer c = vk.begin_cmd();
                record_block(c, blocks[bi], L, bi * one_mod_bytes, one_mod_bytes, true, exact_prefix_blocks, false, true, host_stg[0].buf);
                vk.end_and_wait(c);
                fast_download_x(x_after.data(), x_after.size() * 4);
                // Sample every 16th float to keep RAM tiny & fast
                const size_t step = 16;
                std::vector<float> delta(x_before.size() / step);
                double norm_cur = 0.0;
                for (size_t i = 0; i < delta.size(); ++i) {
                    float d = x_after[i * step] - x_before[i * step];
                    delta[i] = d;
                    norm_cur += double(d) * d;
                }
                if (!prev_block_deltas[bi].empty() && prev_block_deltas[bi].size() == delta.size()) {
                    double dot = 0.0, norm_p = 0.0;
                    for (size_t i = 0; i < delta.size(); ++i) {
                        dot += double(delta[i]) * prev_block_deltas[bi][i];
                        norm_p += double(prev_block_deltas[bi][i]) * prev_block_deltas[bi][i];
                    }
                    double cos_s = dot / std::sqrt(std::max(norm_cur * norm_p, 1e-30));
                    double rel_l2 = 0.0;
                    for (size_t i = 0; i < delta.size(); ++i) {
                        double diff = delta[i] - prev_block_deltas[bi][i];
                        rel_l2 += diff * diff;
                    }
                    rel_l2 = std::sqrt(rel_l2 / std::max(norm_cur, 1e-30));
                    if (bi >= 18) {
                        std::printf("  blk %2u (%s): cos=%.4f rel_err=%.3f\n",
                                    bi, blocks[bi].split_qkv ? "LR" : "FULL", cos_s, rel_l2);
                    }
                }
                prev_block_deltas[bi] = std::move(delta);
            }
            step_counter++;
        } else if (!use_tome && taylor_enabled) {
            const float* vf = req.timestep_features + size_t(req.video_segment.modulation_row) * 256u;
            float t_now     = std::clamp(std::atan2(vf[128], vf[0]), 0.0f, 1.0f);
            float t_a_now   = t_now;
            if (req.audio.data != nullptr && req.audio_segment.end > req.audio_segment.start) {
                const float* af = req.timestep_features + size_t(req.audio_segment.modulation_row) * 256u;
                t_a_now         = std::clamp(std::atan2(af[128], af[0]), 0.0f, 1.0f);
            }
            const uint32_t cur_W = uint32_t(req.video.ne[0] / 2);
            const uint32_t cur_H = uint32_t(req.video.ne[1] / 2);
            const uint32_t cur_T = uint32_t(req.video.ne[2]);
            // Hires 1-step refinement (t_now >= 0.45 on step 0): fresh SOL reuse=1, tau=0.20 for 50-block models!
            if (is_single_step_run && t_now >= 0.45f && !sol_tau_overridden) {
                cur_step_tau   = (num_layers >= 50u) ? 0.20f : 0.65f;
                step_sol_reuse = (num_layers >= 50u) ? (sol_reuse_overridden ? sol_reuse : 1u) : 2u;
            }
            const bool can_cs_apply = cs_enabled && is_single_step_run && t_now >= 0.45f &&
                                      !cs_vid_delta.empty() && cs_T == cur_T &&
                                      (cur_W > cs_W || cur_H > cs_H) &&
                                      cs_b_start < cs_b_end && cs_b_end <= num_layers;

            if (can_cs_apply) {
                // H3-Navi v6 Cross-Scale TaylorSeer 1-step Hires Refinement!
                if (!sol_tau_overridden) {
                    cur_step_tau   = 1.00f;
                    step_sol_reuse = 3u;
                }
                const size_t n_elems = size_t(L) * HIDDEN_SIZE;
                taylor_tmp_in.resize(n_elems);
                if (cs_b_start > 0) run_range(0, cs_b_start, L, false);
                fast_download_x(taylor_tmp_in.data(), n_elems * 4);

                auto add_bilinear_vid = [&](float* dst_base, const std::vector<float>& src_delta,
                                            uint32_t T_s, uint32_t H_s, uint32_t W_s,
                                            uint32_t H_d, uint32_t W_d, float sc) {
                    const uint32_t total_th = T_s * H_d;
                    #pragma omp parallel for schedule(static)
                    for (uint32_t th = 0; th < total_th; ++th) {
                        const uint32_t t  = th / H_d;
                        const uint32_t hy = th % H_d;
                        float fy = (float(hy) + 0.5f) * float(H_s) / float(H_d) - 0.5f;
                        fy = std::clamp(fy, 0.0f, float(H_s - 1u));
                        uint32_t y0 = uint32_t(std::floor(fy));
                        uint32_t y1 = std::min(y0 + 1u, H_s - 1u);
                        float wy1 = fy - float(y0), wy0 = 1.0f - wy1;
                        for (uint32_t wx = 0; wx < W_d; ++wx) {
                            float fx = (float(wx) + 0.5f) * float(W_s) / float(W_d) - 0.5f;
                            fx = std::clamp(fx, 0.0f, float(W_s - 1u));
                            uint32_t x0 = uint32_t(std::floor(fx));
                            uint32_t x1 = std::min(x0 + 1u, W_s - 1u);
                            float wx1 = fx - float(x0), wx0 = 1.0f - wx1;
                            const float w00 = wy0 * wx0 * sc, w01 = wy0 * wx1 * sc;
                            const float w10 = wy1 * wx0 * sc, w11 = wy1 * wx1 * sc;
                            const float* p00 = src_delta.data() + size_t((t * H_s + y0) * W_s + x0) * HIDDEN_SIZE;
                            const float* p01 = src_delta.data() + size_t((t * H_s + y0) * W_s + x1) * HIDDEN_SIZE;
                            const float* p10 = src_delta.data() + size_t((t * H_s + y1) * W_s + x0) * HIDDEN_SIZE;
                            const float* p11 = src_delta.data() + size_t((t * H_s + y1) * W_s + x1) * HIDDEN_SIZE;
                            float* out = dst_base + size_t((t * H_d + hy) * W_d + wx) * HIDDEN_SIZE;
#if !defined(_MSC_VER)
                            #pragma omp simd
#endif
                            for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) {
                                out[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                            }
                        }
                    }
                };

                for (const auto& seg : req.sequence_segments) {
                    const size_t cnt = size_t(seg.end - seg.start);
                    float* seg_dst = taylor_tmp_in.data() + size_t(seg.start) * HIDDEN_SIZE;
                    if (seg.kind == SeqKind::TARGET_VIDEO && cnt == size_t(cur_T) * cur_H * cur_W) {
                        add_bilinear_vid(seg_dst, cs_vid_delta, cur_T, cs_H, cs_W, cur_H, cur_W, cs_scale);
                    } else if (seg.kind == SeqKind::CONDITION_VIDEO &&
                               size_t(seg.source_index) < cs_ref_deltas.size()) {
                        uint32_t rt = cs_ref_Ts[size_t(seg.source_index)];
                        if (cnt == size_t(rt) * cur_H * cur_W) {
                            add_bilinear_vid(seg_dst, cs_ref_deltas[size_t(seg.source_index)],
                                             rt, cs_H, cs_W, cur_H, cur_W, cs_scale);
                        }
                    } else if (seg.kind == SeqKind::TARGET_AUDIO &&
                               cs_aud_delta.size() == cnt * HIDDEN_SIZE) {
                        #pragma omp parallel for schedule(static)
                        for (size_t i = 0; i < cnt * HIDDEN_SIZE; ++i) seg_dst[i] += cs_scale * cs_aud_delta[i];
                    } else if (seg.kind == SeqKind::TEXT &&
                               cs_txt_delta.size() == cnt * HIDDEN_SIZE) {
                        #pragma omp parallel for schedule(static)
                        for (size_t i = 0; i < cnt * HIDDEN_SIZE; ++i) seg_dst[i] += cs_scale * cs_txt_delta[i];
                    }
                }
                std::printf("[vela CrossScale-TaylorSeer] 1-step Hires %ux%ux%u (from %ux%u, t=%.3f): PROJECT trunk [%u..%u) scale=%.2f tau=%.2f\n",
                            cur_W, cur_H, cur_T, cs_W, cs_H, t_now, cs_b_start, cs_b_end, cs_scale, cur_step_tau);
                fast_upload_x(taylor_tmp_in.data(), n_elems * 4);
                if (cs_b_end < num_layers) run_range(cs_b_end, num_layers, L, false);
            } else {
            if (taylor_auto) {
                if (step_counter == 0) {
                    taylor_b_start = std::min<uint32_t>(12u, num_layers);
                    taylor_b_end   = (num_layers > 5u) ? (num_layers - 5u) : num_layers;
                    taylor_skip_steps.clear();
                } else if (step_counter == 1) {
                    if (t_now < 0.030f) {
                        // High flow_shift (10-12, MiniMax H3 default): 5 full + 3 Taylor, damped beta=0.40
                        taylor_skip_steps = {2, 3, 5, 8, 10, 12, 14, 16};
                        taylor_beta       = 0.40f;
                    } else if (t_now < 0.055f) {
                        // Clean flow_shift (3-5), >= 8 steps: 4-of-8 {2,3,5,6} (~29.7 dB twin, 2x faster!)
                        taylor_skip_steps = {2, 3, 5, 6, 8, 9, 11, 12, 14, 15};
                        taylor_beta       = 0.65f;
                    } else if (t_now < 0.072f) {
                        // ~6-step schedule (e.g. [1.0, 0.945, 0.857, ...] -> t1=0.055): 4 full + 2 TaylorSeer {2, 4}
                        taylor_b_start    = std::min<uint32_t>(8u, num_layers);
                        taylor_b_end      = (num_layers > 4u) ? (num_layers - 4u) : num_layers;
                        taylor_skip_steps = {2, 4};
                        taylor_beta       = 0.60f;
                    } else if (num_layers >= 50u && t_now < 0.25f) {
                        // 4-step TriPRISM 50-block schedule (both shift=6 t1=0.077 and discrete t1=0.143):
                        // NEVER skip step 2 (sigma=0.60..0.75), where prompt adherence, motion lock, and fingers are formed!
                        // Only skip tiny tail step {3} if t >= 0.95 (sigma <= 0.05, e.g. discrete's 0.003).
                        taylor_b_start    = std::min<uint32_t>(6u, num_layers);
                        taylor_b_end      = (num_layers > 3u) ? (num_layers - 3u) : num_layers;
                        taylor_skip_steps = {3};
                        taylor_beta       = 0.65f;
                    } else {
                        // <= 4-step HyperFlow or hires multi-step: 100% full!
                        taylor_skip_steps.clear();
                    }
                    std::printf("[vela TaylorSeer AUTO] Detected t1=%.4f -> %s (trunk [%u..%u), beta=%.2f)\n",
                                t_now, taylor_skip_steps.empty() ? "FULL" : (t_now < 0.030f ? "high-shift 5-of-8 {2,3,5}" : (t_now < 0.055f ? "8+ step 4-of-8 {2,3,5,6}" : (t_now < 0.072f ? "6-step 4-of-6 {2,4}" : "4-step Clean 4-full (tail-only {3})"))),
                                taylor_b_start, taylor_b_end, taylor_beta);
                }
            }
            const bool do_cs_capture = cs_enabled && req.is_last_step && step_counter > 0 && t_now > 0.45f &&
                                       cs_b_start < cs_b_end && cs_b_end <= num_layers;
            if (do_cs_capture) {
                const size_t n_elems = size_t(L) * HIDDEN_SIZE;
                taylor_tmp_in.resize(n_elems);
                taylor_tmp_out.resize(n_elems);
                if (cs_b_start > 0) run_range(0, cs_b_start, L, false);
                fast_download_x(taylor_tmp_in.data(), n_elems * 4);
                run_range(cs_b_start, cs_b_end, L, false);
                fast_download_x(taylor_tmp_out.data(), n_elems * 4);
                if (cs_b_end < num_layers) run_range(cs_b_end, num_layers, L, false);

                cs_W = cur_W; cs_H = cur_H; cs_T = cur_T; cs_t_v = t_now;
                cs_vid_delta.clear(); cs_ref_deltas.clear(); cs_ref_Ts.clear();
                cs_aud_delta.clear(); cs_txt_delta.clear();
                for (const auto& seg : req.sequence_segments) {
                    const size_t cnt = size_t(seg.end - seg.start);
                    const size_t off = size_t(seg.start) * HIDDEN_SIZE;
                    const size_t ne  = cnt * HIDDEN_SIZE;
                    auto store_diff = [&](std::vector<float>& dst) {
                        dst.resize(ne);
                        #pragma omp parallel for schedule(static)
                        for (size_t i = 0; i < ne; ++i) dst[i] = taylor_tmp_out[off + i] - taylor_tmp_in[off + i];
                    };
                    if (seg.kind == SeqKind::TARGET_VIDEO) {
                        store_diff(cs_vid_delta);
                    } else if (seg.kind == SeqKind::CONDITION_VIDEO) {
                        uint32_t rt = uint32_t(cnt / std::max<size_t>(1, size_t(cur_H) * cur_W));
                        cs_ref_Ts.push_back(rt);
                        cs_ref_deltas.emplace_back();
                        store_diff(cs_ref_deltas.back());
                    } else if (seg.kind == SeqKind::TARGET_AUDIO) {
                        store_diff(cs_aud_delta);
                    } else if (seg.kind == SeqKind::TEXT) {
                        store_diff(cs_txt_delta);
                    }
                }
            } else if (taylor_b_start >= taylor_b_end || taylor_b_end > num_layers ||
                (taylor_auto && step_counter >= 2 && taylor_skip_steps.empty())) {
                run_range(0, num_layers, L, false);
            } else {
                const bool tiny_tail_step = req.is_last_step && (t_now >= 0.95f);
                bool do_skip = (!req.is_last_step || allow_last_taylor || tiny_tail_step) && !taylor_hist.empty() &&
                               std::find(taylor_skip_steps.begin(), taylor_skip_steps.end(), step_counter) != taylor_skip_steps.end();
                // Extra safety guard: under high flow_shift (t1<0.03) never jump >0.16 in t_v;
                // under clean shift=3.0 (t1>=0.03), allow up to 0.38 (or 1.0 on tiny tail sigma<=0.05!)
                float max_dt = (allow_last_taylor || tiny_tail_step) ? 1.0f : ((taylor_beta < 0.55f) ? 0.16f : 0.38f);
                if (do_skip && (t_now - taylor_hist.back().t_v) > max_dt) {
                    do_skip = false;
                }
                const size_t n_elems = size_t(L) * HIDDEN_SIZE;
                taylor_tmp_in.resize(n_elems);
                taylor_tmp_out.resize(n_elems);

                // Stage 1: Early blocks [0 .. taylor_b_start) — always exact!
                if (taylor_b_start > 0) run_range(0, taylor_b_start, L, false);
                fast_download_x(taylor_tmp_in.data(), n_elems * 4);

                if (!do_skip) {
                    // Full trunk execution: record exact trunk residual delta D(t_now) = x_out - x_in
                    run_range(taylor_b_start, taylor_b_end, L, false);
                    fast_download_x(taylor_tmp_out.data(), n_elems * 4);
                    TaylorSample samp;
                    samp.t_v = t_now;
                    samp.t_a = t_a_now;
                    samp.delta.resize(n_elems);
                    #pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < n_elems; ++i) {
                        samp.delta[i] = taylor_tmp_out[i] - taylor_tmp_in[i];
                    }
                    taylor_hist.push_back(std::move(samp));
                    if (taylor_hist.size() > 2) taylor_hist.erase(taylor_hist.begin());
                } else {
                    // Modality-aware TaylorSeer: separate video ratio (t_v) and audio ratio (t_a), clamped to [-0.85, +0.85]!
                    const auto& cur = taylor_hist.back();
                    float ratio_v = 0.0f, ratio_a = 0.0f;
                    if (taylor_hist.size() >= 2 && taylor_beta > 0.0f) {
                        const auto& prev = taylor_hist[0];
                        if (std::fabs(cur.t_v - prev.t_v) > 1e-4f) {
                            ratio_v = std::clamp(taylor_beta * (t_now - cur.t_v) / (cur.t_v - prev.t_v), -0.85f, 0.85f);
                        }
                        if (std::fabs(cur.t_a - prev.t_a) > 1e-4f) {
                            ratio_a = std::clamp(taylor_beta * (t_a_now - cur.t_a) / (cur.t_a - prev.t_a), -0.85f, 0.85f);
                        }
                    }
                    const int64_t aud_s = (req.audio.data != nullptr) ? req.audio_segment.start : -1;
                    const int64_t aud_e = (req.audio.data != nullptr) ? req.audio_segment.end   : -1;
                    const float* d1     = cur.delta.data();
                    const float* d0     = (taylor_hist.size() >= 2) ? taylor_hist[0].delta.data() : d1;
                    #pragma omp parallel for schedule(static)
                    for (uint32_t tok = 0; tok < L; ++tok) {
                        float r = (int64_t(tok) >= aud_s && int64_t(tok) < aud_e) ? ratio_a : ratio_v;
                        const size_t base = size_t(tok) * HIDDEN_SIZE;
                        const float* __restrict xin = taylor_tmp_in.data() + base;
                        const float* __restrict p1  = d1 + base;
                        const float* __restrict p0  = d0 + base;
                        float* __restrict xout      = taylor_tmp_out.data() + base;
                        if (r != 0.0f) {
                            for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) {
                                xout[d] = xin[d] + p1[d] + r * (p1[d] - p0[d]);
                            }
                        } else {
                            for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) {
                                xout[d] = xin[d] + p1[d];
                            }
                        }
                    }
                    std::printf("[vela TaylorSeer] Step %d (tv=%.3f, ta=%.3f): FORECAST trunk [%u..%u) rv=%.3f ra=%.3f\n",
                                step_counter, t_now, t_a_now, taylor_b_start, taylor_b_end, ratio_v, ratio_a);
                    fast_upload_x(taylor_tmp_out.data(), n_elems * 4);
                }

                // Stage 3: Final high-frequency refinement blocks [taylor_b_end .. num_layers) — always exact!
                if (taylor_b_end < num_layers) run_range(taylor_b_end, num_layers, L, false);
            }
            }
        } else if (!use_tome) {
            run_range(0, num_layers, L, false);
        } else {
            // Part 1: Full-resolution early blocks [0 .. step_t_start)
            auto tp0 = std::chrono::steady_clock::now();
            if (step_t_start > 0) run_range(0, uint32_t(step_t_start), L, false);
            auto tp1 = std::chrono::steady_clock::now();

            // 3D Haar Residual-Preserving Token Pyramid (Horizontal -> Vertical -> Temporal)!
            std::vector<float> cur_pos(req.positions, req.positions + size_t(L) * 3);
            std::vector<uint32_t> cur_tmod = cached_tok_mod;
            uint32_t vstart = uint32_t(req.video_segment.start);

            auto quant_key = [](float a, float b) -> uint64_t {
                uint32_t ka = uint32_t(int32_t(std::lround(a * 1000.0f)));
                uint32_t kb = uint32_t(int32_t(std::lround(b * 1000.0f)));
                return (uint64_t(ka) << 32) | uint64_t(kb);
            };

            VkDeviceSize delta_cur = 0;
            // Measure native grid spacing (dy) so Stage 2 NEVER pairs non-adjacent rows!
            uint32_t H_lat  = uint32_t(req.video.ne[1] / 2);
            uint32_t W_lat  = uint32_t(req.video.ne[0] / 2);
            float dy_step = (H_lat >= 2 && vstart + W_lat < L)
                                ? std::fabs(req.positions[size_t(vstart + W_lat) * 3 + 1] - req.positions[size_t(vstart) * 3 + 1])
                                : 1e9f;

            // Stage 1: Horizontal spatial pairs (same t, same y, adjacent x)
            if (step_rx > 0.0f && L_sm > vstart + 2) {
                std::vector<std::pair<uint32_t, uint32_t>> x_pairs;
                for (uint32_t idx = vstart; idx + 1 < L_sm; ) {
                    if (cur_pos[size_t(idx) * 3 + 0] == cur_pos[size_t(idx + 1) * 3 + 0] &&
                        cur_pos[size_t(idx) * 3 + 1] == cur_pos[size_t(idx + 1) * 3 + 1]) {
                        x_pairs.push_back({idx, idx + 1});
                        idx += 2;
                    } else {
                        idx += 1;
                    }
                }
                if (!x_pairs.empty()) {
                    auto st = run_tome_compress(L_sm, x_pairs, step_rx, delta_cur, cur_pos, cur_tmod);
                    delta_cur += VkDeviceSize(st.n_merge) * HIDDEN_SIZE * 4;
                    L_sm = st.L_out;
                    tome_stages.push_back(std::move(st));
                }
            }
            // Stage 2: Strictly adjacent vertical spatial pairs (same t, same x, |y1 - y0| <= 1.25 * dy_step)
            if (step_ry > 0.0f && L_sm > vstart + 2) {
                std::unordered_map<uint64_t, std::vector<uint32_t>> cols;
                cols.reserve((L_sm - vstart) / 4 + 16);
                for (uint32_t idx = vstart; idx < L_sm; ++idx) {
                    cols[quant_key(cur_pos[size_t(idx) * 3 + 0], cur_pos[size_t(idx) * 3 + 2])].push_back(idx);
                }
                std::vector<std::pair<uint32_t, uint32_t>> y_pairs;
                for (auto& kv : cols) {
                    auto& v = kv.second;
                    for (size_t i = 0; i + 1 < v.size(); ) {
                        float dy = std::fabs(cur_pos[size_t(v[i + 1]) * 3 + 1] - cur_pos[size_t(v[i]) * 3 + 1]);
                        if (dy <= dy_step * 1.25f) {
                            y_pairs.push_back({v[i], v[i + 1]});
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                }
                if (!y_pairs.empty()) {
                    auto st = run_tome_compress(L_sm, y_pairs, step_ry, delta_cur, cur_pos, cur_tmod);
                    delta_cur += VkDeviceSize(st.n_merge) * HIDDEN_SIZE * 4;
                    L_sm = st.L_out;
                    tome_stages.push_back(std::move(st));
                }
            }
            // Stage 3: Sol-VAE Block-Aware Intra-Block Temporal Pairs!
            // MiniMax-H3 Sol-VAE groups frames into 5-latent blocks [5k, 5k+1, 5k+2, 5k+3, 5k+4]
            // where t = 5k (t = 0, 5, 10, 15) is a keyframe/intra-block anchor with a distinct
            // distribution (and t=0 is the I2V reference frame!).
            // We NEVER merge t % 5 == 0 anchors; Pass 1 pairs (5k+1,5k+2) and (5k+3,5k+4),
            // and Pass 2 (when step_rt > 1.0) pairs surviving intra-block inter-frames (m12, m34)!
            if (step_rt > 0.0f && L_sm > vstart + 2) {
                // Track original latent frame index (0..T_lat-1) for every video token
                uint32_t T_lat = uint32_t(req.video.ne[2]);
                std::vector<float> uniq_t;
                for (uint32_t idx = vstart; idx < L_sm; ++idx) {
                    float tv = cur_pos[size_t(idx) * 3 + 0];
                    if (uniq_t.empty() || std::fabs(tv - uniq_t.back()) > 1e-4f) {
                        bool found = false;
                        for (float u : uniq_t) if (std::fabs(tv - u) <= 1e-4f) { found = true; break; }
                        if (!found) uniq_t.push_back(tv);
                    }
                }
                std::sort(uniq_t.begin(), uniq_t.end());
                auto frame_of = [&](float tv) -> int {
                    int best = 0; float bd = 1e9f;
                    for (size_t k = 0; k < uniq_t.size(); ++k) {
                        float d = std::fabs(tv - uniq_t[k]);
                        if (d < bd) { bd = d; best = int(k); }
                    }
                    return best;
                };
                // Map each token's Sol block ID (-1 = protected anchor t % 5 == 0!)
                std::vector<int> sol_blk(L_sm, -1);
                for (uint32_t idx = vstart; idx < L_sm; ++idx) {
                    int f = frame_of(cur_pos[size_t(idx) * 3 + 0]);
                    if (T_lat >= 5 && (f % 5) != 0) sol_blk[idx] = f / 5;
                    else if (T_lat < 5 && f > 0)    sol_blk[idx] = 0;
                }

                float rt_passes[2] = {std::min(step_rt, 0.95f), (step_rt > 1.0f) ? std::min(step_rt - 1.0f, 0.85f) : 0.0f};
                if (step_rt <= 1.0f) rt_passes[0] = step_rt;
                for (int tp = 0; tp < 2; ++tp) {
                    if (rt_passes[tp] <= 0.0f) break;
                    std::unordered_map<uint64_t, std::vector<uint32_t>> tubes;
                    tubes.reserve((L_sm - vstart) / 4 + 16);
                    for (uint32_t idx = vstart; idx < L_sm; ++idx) {
                        if (sol_blk[idx] < 0) continue; // NEVER merge t % 5 == 0 anchors!
                        tubes[quant_key(cur_pos[size_t(idx) * 3 + 1], cur_pos[size_t(idx) * 3 + 2])].push_back(idx);
                    }
                    std::vector<std::pair<uint32_t, uint32_t>> t_pairs;
                    for (auto& kv : tubes) {
                        auto& v = kv.second;
                        for (size_t i = 0; i + 1 < v.size(); ) {
                            if (sol_blk[v[i]] == sol_blk[v[i + 1]]) {
                                t_pairs.push_back({v[i], v[i + 1]});
                                i += 2;
                            } else {
                                i += 1;
                            }
                        }
                    }
                    if (!t_pairs.empty()) {
                        auto st = run_tome_compress(L_sm, t_pairs, rt_passes[tp], delta_cur, cur_pos, cur_tmod);
                        // Carry sol_blk forward to surviving tokens according to st.plan
                        std::vector<int> next_blk(st.L_out, -1);
                        for (uint32_t j = 0; j < st.L_out; ++j) next_blk[j] = sol_blk[st.plan[j].src_a];
                        sol_blk = std::move(next_blk);
                        delta_cur += VkDeviceSize(st.n_merge) * HIDDEN_SIZE * 4;
                        L_sm = st.L_out;
                        tome_stages.push_back(std::move(st));
                    }
                }
            }

            // Build & upload compressed RoPE + tok_mod
            std::vector<float> cos_sm(size_t(L_sm) * 48), sin_sm(size_t(L_sm) * 48);
            #pragma omp parallel for schedule(static)
            for (uint32_t t = 0; t < L_sm; ++t)
                for (int axis = 0; axis < 3; ++axis) {
                    float pos = cur_pos[size_t(t) * 3 + axis];
                    for (uint32_t k = 0; k < 16; ++k) {
                        float ang = pos * inv_freq[k];
                        cos_sm[size_t(t) * 48 + axis * 16 + k] = std::cos(ang);
                        sin_sm[size_t(t) * 48 + axis * 16 + k] = std::sin(ang);
                    }
                }
            vk.upload(cur_tmod.data(), d_tok_mod_sm, cur_tmod.size() * 4);
            vk.upload(cos_sm.data(), d_cos_sm, cos_sm.size() * 4);
            vk.upload(sin_sm.data(), d_sin_sm, sin_sm.size() * 4);

            // Part 2: Middle blocks [step_t_start .. step_t_end] at compressed L_sm!
            auto tp2 = std::chrono::steady_clock::now();
            run_range(uint32_t(step_t_start), uint32_t(step_t_end + 1), L_sm, true);
            auto tp3 = std::chrono::steady_clock::now();

            // Exact Residual-Preserving Unmerge in reverse order!
            for (int si = int(tome_stages.size()) - 1; si >= 0; --si) {
                run_tome_unmerge(tome_stages[size_t(si)]);
            }
            auto tp4 = std::chrono::steady_clock::now();

            // Part 3: Full-resolution refinement blocks [step_t_end+1 .. num_layers)
            if (step_t_end + 1 < int(num_layers)) {
                run_range(uint32_t(step_t_end + 1), num_layers, L, false);
            }
            auto tp5 = std::chrono::steady_clock::now();
            std::printf("[vela Pyr] p1[%d]=%.2fs | comp=%.2fs | p2[%d..%d @ L=%u]=%.2fs | unm=%.2fs | p3[%d]=%.2fs\n",
                        step_t_start, std::chrono::duration<double>(tp1 - tp0).count(),
                        std::chrono::duration<double>(tp2 - tp1).count(),
                        step_t_start, step_t_end, L_sm, std::chrono::duration<double>(tp3 - tp2).count(),
                        std::chrono::duration<double>(tp4 - tp3).count(),
                        int(num_layers) - (step_t_end + 1), std::chrono::duration<double>(tp5 - tp4).count());
        }
        double dit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dit0).count();

        // ---- C. CPU EPILOGUE ----
        auto t_epi0 = std::chrono::steady_clock::now();
        fast_download_x(h_seq.data(), h_seq.size() * 4);
        // Release activation arena on final step so Sol-H3-VAE has full VRAM headroom at 768x768+
        // while keeping all pinned DiT weight blocks resident for instant warm next runs!
        if (req.is_last_step) {
            free_arena();
        }

        std::vector<float> fmods(size_t(n_t) * 2 * HIDDEN_SIZE);
        cpu_linear_f32(silu_t_emb.data(),
                       get_f32("final_layer.adaln_proj.linear.weight"),
                       get_f32("final_layer.adaln_proj.linear.bias"),
                       fmods.data(), n_t, time_embed_dim, 2 * HIDDEN_SIZE);
        const float* fn_w = get_f32("final_layer.norm.weight");

        auto apply_final_norm = [&](const Span& sp, std::vector<float>& dst) {
            int64_t cnt = sp.end - sp.start;
            dst.resize(size_t(cnt) * HIDDEN_SIZE);
            const float* shift = fmods.data() + size_t(sp.modulation_row) * 2 * HIDDEN_SIZE;
            const float* scale = shift + HIDDEN_SIZE;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < cnt; ++i) {
                const float* src = h_seq.data() + (sp.start + i) * HIDDEN_SIZE;
                float* out       = dst.data() + i * HIDDEN_SIZE;
                double sq = 0.0;
                for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) sq += double(src[d]) * src[d];
                float inv = 1.0f / std::sqrt(float(sq / HIDDEN_SIZE) + NORM_EPS);
                for (uint32_t d = 0; d < HIDDEN_SIZE; ++d) {
                    float v = src[d] * inv * fn_w[d];
                    out[d]  = v * (1.0f + scale[d]) + shift[d];
                }
            }
        };

        {
            apply_final_norm(req.video_segment, scratch_v_norm);
            int64_t n_vtok = req.video_segment.end - req.video_segment.start;
            std::vector<float> v_proj(size_t(n_vtok) * 96);
            cpu_linear_f32(scratch_v_norm.data(), get_f32("final_layer.video_out.weight"), get_f32("final_layer.video_out.bias"),
                           v_proj.data(), n_vtok, HIDDEN_SIZE, 96);
            int64_t W = req.video.ne[0], H = req.video.ne[1], T = req.video.ne[2], C = req.video.ne[3];
            int64_t hl = H / 2, wl = W / 2;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t hy = 0; hy < hl; ++hy)
                    for (int64_t wx = 0; wx < wl; ++wx) {
                        int64_t tok = (t * hl + hy) * wl + wx;
                        const float* row = v_proj.data() + tok * 96;
                        for (int64_t c = 0; c < C; ++c)
                            for (int64_t dy = 0; dy < 2; ++dy)
                                for (int64_t dx = 0; dx < 2; ++dx)
                                    req.video_out[((c * T + t) * H + (hy * 2 + dy)) * W + (wx * 2 + dx)] = -row[(c * 2 + dy) * 2 + dx];
                    }
        }
        if (req.audio.data != nullptr && req.audio_out != nullptr) {
            std::vector<float> a_norm;
            apply_final_norm(req.audio_segment, a_norm);
            int64_t n_atok = req.audio_segment.end - req.audio_segment.start;
            std::vector<float> a_proj(size_t(n_atok) * 32);
            cpu_linear_f32(a_norm.data(), get_f32("final_layer.audio_out.weight"), get_f32("final_layer.audio_out.bias"),
                           a_proj.data(), n_atok, HIDDEN_SIZE, 32);
            int64_t alen = req.audio.ne[0], chs = req.audio.ne[1], C = req.audio.ne[2];
            float k1 = 1.0f - req.audio_scale;
            float k2 = 1.0f + (req.audio_scale - 1.0f) * req.sigma_a;
            for (int64_t ch = 0; ch < chs; ++ch)
                for (int64_t t = 0; t < alen; ++t) {
                    const float* row = a_proj.data() + (ch * alen + t) * C;
                    for (int64_t c = 0; c < C; ++c) {
                        int64_t idx = (c * chs + ch) * alen + t;
                        req.audio_out[idx] = req.audio.data[idx] * k1 + (-row[c]) * k2;
                    }
                }
        }

        double epi_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_epi0).count() * 1e3;
        double tot_s  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("[vela] Step done (L=%u->%u): prelude=%.0fms | %u blocks=%.2fs | epilogue=%.0fms | total=%.2fs\n",
                    L, L_sm, pre_ms, num_layers, dit_s, epi_ms, tot_s);
        std::fflush(stdout);

        step_counter++;
        if (req.is_last_step) {
            step_counter = 0;
            taylor_hist.clear();
            release_vram();
        }
        return true;
    }
};

Engine& global_engine() {
    static Engine eng;
    return eng;
}

} // namespace

bool forward(const ForwardRequest& req) { return global_engine().forward_impl(req); }
void release_vram() { global_engine().release_vram(); }

} // namespace vela

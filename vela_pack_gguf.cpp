#include "vela_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <string>
#include <vector>

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(block_q4_K) == 144);
static_assert(sizeof(block_q6_K) == 210);

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void dequant_row_q4_K(const block_q4_K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d    = fp16_to_fp32(x[i].d);
        const float min  = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_row_q6_K(const block_q6_K* x, float* y, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float d     = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc  = x[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = int8_t((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = int8_t((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

enum GgmlType : uint32_t {
    GGML_F32  = 0,
    GGML_F16  = 1,
    GGML_Q4_K = 12,
    GGML_Q6_K = 14,
    GGML_BF16 = 30,
};

struct GgufTensorInfo {
    std::string name;
    uint32_t    ndims;
    uint64_t    dims[4];
    uint32_t    ttype;
    uint64_t    offset;
    uint64_t    numel() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndims; ++i) n *= dims[i];
        return n;
    }
};

static uint64_t ggml_type_bytes(uint32_t t, uint64_t numel) {
    switch (t) {
        case GGML_F32:  return numel * 4;
        case GGML_F16:  return numel * 2;
        case GGML_BF16: return numel * 2;
        case GGML_Q4_K: return (numel / 256) * 144;
        case GGML_Q6_K: return (numel / 256) * 210;
        default:
            std::fprintf(stderr, "Unsupported GGML type %u\n", t);
            std::exit(1);
    }
}

static void dequant_tensor(const uint8_t* raw, uint32_t ttype, uint64_t numel, float* out) {
    if (ttype == GGML_F32) {
        std::memcpy(out, raw, numel * 4);
    } else if (ttype == GGML_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < numel; ++i) out[i] = fp16_to_fp32(p[i]);
    } else if (ttype == GGML_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < numel; ++i) out[i] = bf16_to_fp32(p[i]);
    } else if (ttype == GGML_Q4_K) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(raw);
        const uint64_t nb     = numel / 256;
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < nb; ++i) dequant_row_q4_K(&blk[i], &out[i * 256], 256);
    } else if (ttype == GGML_Q6_K) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(raw);
        const uint64_t nb     = numel / 256;
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < nb; ++i) dequant_row_q6_K(&blk[i], &out[i * 256], 256);
    } else {
        std::fprintf(stderr, "Unsupported dequant type %u\n", ttype);
        std::exit(1);
    }
}

static bool should_pack_w8(const GgufTensorInfo& t) {
    if (t.ndims != 2) return false;
    uint64_t K = t.dims[0], N = t.dims[1];
    if ((K % 256) != 0 || (N % 128) != 0) return false;
    if (t.name.find(".attn.") != std::string::npos || t.name.find(".mlp.") != std::string::npos) {
        return true;
    }
    return false;
}

// Symmetric orthogonal ConvRot H256 (exact match with GPU rotate_h256!)
static inline void rotate_h256_cpu(float* x) {
    for (int stride = 1; stride <= 64; stride *= 4) {
        for (int base = 0; base < 256; base += stride * 4) {
            for (int i = 0; i < stride; ++i) {
                float a = x[base + i];
                float b = x[base + i + stride];
                float c = x[base + i + 2 * stride];
                float d = x[base + i + 3 * stride];
                x[base + i + 0 * stride] = (a + b + c - d);
                x[base + i + 1 * stride] = (a + b - c + d);
                x[base + i + 2 * stride] = (a - b + c + d);
                x[base + i + 3 * stride] = (-a + b + c + d);
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
}

// Rotate each row by ConvRot H256, quantize to per-row INT8, and tile-pack [N/128, K/64, 128, 64] bytes!
static double quantize_pack_w8_convrot_tile128(const float* W, uint32_t N, uint32_t K,
                                               std::vector<uint8_t>& out_tile,
                                               std::vector<float>& out_scale) {
    const uint32_t BN      = 128;
    const uint32_t BK      = 64;
    const uint32_t n_tiles = N / BN;
    const uint32_t k_tiles = K / BK;
    const size_t tile_bytes = size_t(BN) * BK; // 8192 bytes

    out_tile.assign(size_t(N) * K, 0u);
    out_scale.assign(N, 1.0f);

    double sum_dot = 0.0, sum_n1 = 0.0, sum_n2 = 0.0;

    #pragma omp parallel for reduction(+ : sum_dot, sum_n1, sum_n2) schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        std::vector<float> rot(K);
        std::vector<int8_t> row_q(K);
        for (uint32_t ln = 0; ln < BN; ++ln) {
            const uint32_t gn = tn * BN + ln;
            const float* wrow = &W[size_t(gn) * K];
            std::memcpy(rot.data(), wrow, size_t(K) * sizeof(float));
            for (uint32_t k0 = 0; k0 < K; k0 += 256) {
                rotate_h256_cpu(rot.data() + k0);
            }
            float amax = 0.0f;
            for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(rot[k]));
            float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_scale[gn] = sc;

            for (uint32_t k = 0; k < K; ++k) {
                int q = std::clamp(int(std::lrintf(rot[k] * inv)), -127, 127);
                row_q[k] = int8_t(q);
                float r  = float(q) * sc;
                sum_dot += double(rot[k]) * r;
                sum_n1  += double(rot[k]) * rot[k];
                sum_n2  += double(r) * r;
            }
            for (uint32_t tk = 0; tk < k_tiles; ++tk) {
                uint8_t* tdst = out_tile.data() + (size_t(tn) * k_tiles + tk) * tile_bytes;
                std::memcpy(tdst + size_t(ln) * BK, row_q.data() + size_t(tk) * BK, BK);
            }
        }
    }
    return sum_dot / std::sqrt(std::max(sum_n1 * sum_n2, 1e-30));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <input.gguf> <output.vela>\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    auto t0 = std::chrono::steady_clock::now();

    std::ifstream in(in_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Cannot open %s\n", in_path.c_str());
        return 1;
    }

    auto read_u32 = [&]() { uint32_t v; in.read(reinterpret_cast<char*>(&v), 4); return v; };
    auto read_u64 = [&]() { uint64_t v; in.read(reinterpret_cast<char*>(&v), 8); return v; };
    auto read_str = [&]() {
        uint64_t l = read_u64();
        std::string s(l, '\0');
        in.read(s.data(), l);
        return s;
    };

    uint32_t magic = read_u32();
    if (magic != 0x46554747u) { // "GGUF"
        std::fprintf(stderr, "Not a GGUF file (magic=0x%x)\n", magic);
        return 1;
    }
    uint32_t version   = read_u32();
    uint64_t n_tensors = read_u64();
    uint64_t n_kv      = read_u64();
    std::printf("GGUF v%u: %llu tensors, %llu kv\n", version, (unsigned long long)n_tensors, (unsigned long long)n_kv);

    uint64_t alignment = 32;
    auto skip_val = [&](auto& self, uint32_t t) -> void {
        static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (t < 13 && sz[t] > 0) {
            in.seekg(sz[t], std::ios::cur);
        } else if (t == 8) {
            (void)read_str();
        } else if (t == 9) {
            uint32_t et = read_u32();
            uint64_t n  = read_u64();
            for (uint64_t i = 0; i < n; ++i) self(self, et);
        } else {
            std::fprintf(stderr, "Unknown KV type %u\n", t);
            std::exit(1);
        }
    };
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = read_str();
        uint32_t t    = read_u32();
        if (k == "general.alignment" && t == 4) {
            alignment = read_u32();
        } else {
            skip_val(skip_val, t);
        }
    }

    std::vector<GgufTensorInfo> infos(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        infos[i].name  = read_str();
        infos[i].ndims = read_u32();
        for (int d = 0; d < 4; ++d) infos[i].dims[d] = 1;
        for (uint32_t d = 0; d < infos[i].ndims; ++d) infos[i].dims[d] = read_u64();
        infos[i].ttype  = read_u32();
        infos[i].offset = read_u64();
    }
    uint64_t data_base = vela::align_up(uint64_t(in.tellg()), alignment);

    // Pre-plan output file layout
    std::vector<vela::TensorEntry> entries(n_tensors);
    uint64_t header_size = sizeof(vela::FileHeader) + n_tensors * sizeof(vela::TensorEntry);
    uint64_t cursor      = vela::align_up(header_size, 256);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::strncpy(e.name, infos[i].name.c_str(), sizeof(e.name) - 1);
        e.ndims = infos[i].ndims;
        for (int d = 0; d < 4; ++d) e.dims[d] = infos[i].dims[d];

        if (should_pack_w8(infos[i])) {
            uint64_t K    = infos[i].dims[0];
            uint64_t N    = infos[i].dims[1];
            e.kind        = vela::KIND_W8_CONVROT_TILE128;
            e.data_offset = cursor;
            e.data_bytes  = N * K; // 8 bits per weight
            cursor        = vela::align_up(cursor + e.data_bytes, 256);
            e.scale_offset = cursor;
            e.scale_bytes  = N * sizeof(float);
            cursor         = vela::align_up(cursor + e.scale_bytes, 256);
        } else {
            e.kind         = vela::KIND_FP32;
            e.data_offset  = cursor;
            e.data_bytes   = infos[i].numel() * sizeof(float);
            e.scale_offset = 0;
            e.scale_bytes  = 0;
            cursor         = vela::align_up(cursor + e.data_bytes, 256);
        }
    }

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Cannot create %s\n", out_path.c_str());
        return 1;
    }
    vela::FileHeader hdr{vela::MAGIC, vela::VERSION, uint32_t(n_tensors), 0};
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(vela::TensorEntry));

    std::vector<uint8_t> raw_buf;
    std::vector<float> fp32_buf;
    std::vector<uint8_t> tile_buf;
    std::vector<float> scale_buf;

    double min_cos = 1.0, sum_cos = 0.0;
    int w8_count = 0;
    std::vector<uint8_t> zeros(256, 0);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        const auto& ti = infos[i];
        const auto& e  = entries[i];
        uint64_t nbytes = ggml_type_bytes(ti.ttype, ti.numel());
        raw_buf.resize(nbytes);
        in.seekg(data_base + ti.offset);
        in.read(reinterpret_cast<char*>(raw_buf.data()), nbytes);

        fp32_buf.resize(ti.numel());
        dequant_tensor(raw_buf.data(), ti.ttype, ti.numel(), fp32_buf.data());

        // Pad to e.data_offset
        uint64_t pos = uint64_t(out.tellp());
        if (pos < e.data_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.data_offset - pos);

        if (e.kind == vela::KIND_W8_CONVROT_TILE128) {
            double cos_sim = quantize_pack_w8_convrot_tile128(fp32_buf.data(), uint32_t(ti.dims[1]), uint32_t(ti.dims[0]),
                                                              tile_buf, scale_buf);
            min_cos = std::min(min_cos, cos_sim);
            sum_cos += cos_sim;
            w8_count++;
            out.write(reinterpret_cast<const char*>(tile_buf.data()), e.data_bytes);
            pos = uint64_t(out.tellp());
            if (pos < e.scale_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.scale_offset - pos);
            out.write(reinterpret_cast<const char*>(scale_buf.data()), e.scale_bytes);
        } else {
            out.write(reinterpret_cast<const char*>(fp32_buf.data()), e.data_bytes);
        }

        if ((i + 1) % 100 == 0 || i + 1 == n_tensors) {
            std::printf("  [%llu/%llu] written %.2f GiB...\n",
                        (unsigned long long)(i + 1), (unsigned long long)n_tensors,
                        double(out.tellp()) / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }
    uint64_t pos = uint64_t(out.tellp());
    if (pos < cursor) out.write(reinterpret_cast<const char*>(zeros.data()), cursor - pos);
    out.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE in %.2f s -> %s (%.2f GiB)\n", sec, out_path.c_str(), double(cursor) / (1024.0 * 1024.0 * 1024.0));
    std::printf("W8A8+ConvRot H256 packed tensors: %d | avg cos=%.6f | min cos=%.6f\n",
                w8_count, sum_cos / std::max(1, w8_count), min_cos);
    return 0;
}

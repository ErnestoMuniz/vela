#include "vela_format.hpp"
#include "platform.hpp"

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
#include <unordered_map>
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

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        return uint16_t(sign | ((mant + half_bit) >> shift));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

struct STTensor {
    std::string          name;
    std::string          dtype;
    std::vector<uint64_t> shape;
    uint64_t             off_start = 0;
    uint64_t             off_end   = 0;

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

struct SafetensorsReader {
    vela::MappedFile mapped;
    const uint8_t*   base      = nullptr;
    size_t           size      = 0;
    uint64_t         data_base = 0;
    std::vector<STTensor> list;
    std::unordered_map<std::string, size_t> by_name;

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
        parse_header(reinterpret_cast<const char*>(base + 8),
                     reinterpret_cast<const char*>(base + 8 + hdr_len));
        return !list.empty();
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
                t.name = std::move(name);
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
                            t.shape.push_back(read_u64());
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
                by_name[t.name] = list.size();
                list.push_back(std::move(t));
            } else {
                skip_val(skip_val);
            }
            skip_ws(); if (s < e && *s == ',') ++s;
        }
    }

    const STTensor* find(const std::string& name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &list[it->second];
    }

    const uint8_t* ptr(const STTensor& t) const {
        return base + data_base + t.off_start;
    }

    void advise_done(const STTensor& t) const {
        mapped.advise(data_base + t.off_start, t.off_end - t.off_start, vela::MmapAdvice::DontNeed);
    }

    void close() {
        mapped.close();
        base = nullptr; size = 0; data_base = 0;
        list.clear(); by_name.clear();
    }
    ~SafetensorsReader() { close(); }
};

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::string strip_prefix(const std::string& s) {
    static const char* pfxs[] = {"model.diffusion_model.", "diffusion_model."};
    for (const char* p : pfxs) {
        size_t l = std::strlen(p);
        if (s.compare(0, l, p) == 0) return s.substr(l);
    }
    return s;
}

static void convert_to_f32(const uint8_t* raw, const std::string& dtype, uint64_t numel, float* out) {
    if (dtype == "F32") {
        std::memcpy(out, raw, size_t(numel) * 4);
    } else if (dtype == "BF16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < numel; ++i) out[i] = bf16_to_fp32(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        #pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < numel; ++i) out[i] = fp16_to_fp32(p[i]);
    } else {
        std::fprintf(stderr, "Unsupported float dtype: %s\n", dtype.c_str());
        std::exit(1);
    }
}

// Symmetric orthogonal ConvRot H256 (exact match with sd_ggml_rotate_convrot and GPU rotate_h256!)
static inline void rotate_h256_cpu(float* x) {
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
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
}

// Zero-loss direct tile-pack of pre-rotated INT8 [N, K] into [N/128, K/64, 128, 64] bytes!
static void pack_prequant_i8_tile128(const int8_t* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out_tile) {
    const uint32_t BN         = 128;
    const uint32_t BK         = 64;
    const uint32_t n_tiles    = N / BN;
    const uint32_t k_tiles    = K / BK;
    const size_t   tile_bytes = size_t(BN) * BK;

    out_tile.resize(size_t(N) * K);

    #pragma omp parallel for schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        for (uint32_t ln = 0; ln < BN; ++ln) {
            const uint32_t gn   = tn * BN + ln;
            const int8_t*  wrow = src + size_t(gn) * K;
            for (uint32_t tk = 0; tk < k_tiles; ++tk) {
                uint8_t* tdst = out_tile.data() + (size_t(tn) * k_tiles + tk) * tile_bytes;
                std::memcpy(tdst + size_t(ln) * BK, wrow + size_t(tk) * BK, BK);
            }
        }
    }
}

// ConvRot-H256 W4 group-64 packer: [N, K] pre-rotated INT8 + row_scales -> [N/128, K/64, 256] uvec4 + [N/128, K/64, 128] fp16!
static double pack_prequant_i8_to_w4g64_tile128(const int8_t* src, const float* row_scales, uint32_t N, uint32_t K,
                                                std::vector<uint8_t>& out_tile,
                                                std::vector<uint16_t>& out_gscale) {
    const uint32_t BN         = 128;
    const uint32_t BK         = 64;
    const uint32_t n_tiles    = N / BN;
    const uint32_t k_tiles    = K / BK;
    const size_t   tile_bytes = 256ull * 16ull; // 4096 bytes per 128x64 tile

    out_tile.resize(size_t(n_tiles) * k_tiles * tile_bytes);
    out_gscale.resize(size_t(n_tiles) * k_tiles * BN);

    double sum_dot = 0.0, sum_n1 = 0.0, sum_n2 = 0.0;

    #pragma omp parallel for reduction(+ : sum_dot, sum_n1, sum_n2) schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        for (uint32_t tk = 0; tk < k_tiles; ++tk) {
            const size_t tile_id = size_t(tn) * k_tiles + tk;
            uint8_t*  tdst       = out_tile.data() + tile_id * tile_bytes;
            uint16_t* sdst       = out_gscale.data() + tile_id * BN;
            for (uint32_t ln = 0; ln < BN; ++ln) {
                const uint32_t gn   = tn * BN + ln;
                const int8_t*  gptr = src + size_t(gn) * K + size_t(tk) * BK;
                const float    rsc  = row_scales[gn];
                int amax = 0;
                for (uint32_t i = 0; i < BK; ++i) {
                    int a = std::abs(int(gptr[i]));
                    if (a > amax) amax = a;
                }
                float gsc = (amax > 0) ? (float(amax) / 7.0f) : 0.0f;
                float inv = (amax > 0) ? (7.0f / float(amax)) : 0.0f;
                uint16_t h_sc = fp32_to_fp16(gsc * rsc);
                sdst[ln]      = h_sc;
                float eff_sc  = fp16_to_fp32(h_sc);

                uint8_t u[BK];
                for (uint32_t i = 0; i < BK; ++i) {
                    int q  = std::clamp(int(std::lrintf(float(gptr[i]) * inv)), -7, 7);
                    u[i]   = uint8_t(q + 8); // [1..15]
                    float xf = float(gptr[i]) * rsc;
                    float rf = float(q) * eff_sc;
                    sum_dot += double(xf) * rf;
                    sum_n1  += double(xf) * xf;
                    sum_n2  += double(rf) * rf;
                }
                uint8_t* row_dst = tdst + size_t(ln) * 32ull; // 2 uvec4 = 32 bytes
                for (uint32_t j = 0; j < 8; ++j) {
                    uint32_t e0 = (2u * j) * 4u;
                    uint32_t o0 = (2u * j + 1u) * 4u;
                    for (uint32_t b = 0; b < 4; ++b) {
                        row_dst[j * 4u + b] = uint8_t((u[e0 + b] & 0x0Fu) | ((u[o0 + b] & 0x0Fu) << 4u));
                    }
                }
            }
        }
    }
    return sum_dot / std::sqrt(std::max(sum_n1 * sum_n2, 1e-30));
}

// ConvRot-H256 W4 PER-ROW (Optimal Per-Row Gaussian Clipped!) packer:
// [N, K] pre-rotated INT8 + row_scales -> [N/128, K/64, 256] uvec4 + [N] fp32!
// Searches optimal clip factor per row + closed-form s* = dot(w,q)/||q||^2 (~0.993+ cos, ZERO group scales!)
static double pack_prequant_i8_to_w4row_tile128(const int8_t* src, const float* row_scales, uint32_t N, uint32_t K,
                                                std::vector<uint8_t>& out_tile,
                                                std::vector<float>& out_scale) {
    const uint32_t BN         = 128;
    const uint32_t BK         = 64;
    const uint32_t n_tiles    = N / BN;
    const uint32_t k_tiles    = K / BK;
    const size_t   tile_bytes = 256ull * 16ull;

    out_tile.resize(size_t(n_tiles) * k_tiles * tile_bytes);
    out_scale.resize(N);

    double sum_dot = 0.0, sum_n1 = 0.0, sum_n2 = 0.0;
    static constexpr float kClips[7] = {0.72f, 0.76f, 0.80f, 0.84f, 0.88f, 0.94f, 1.00f};

    #pragma omp parallel for reduction(+ : sum_dot, sum_n1, sum_n2) schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        std::vector<uint8_t> u_row(K);
        for (uint32_t ln = 0; ln < BN; ++ln) {
            const uint32_t gn   = tn * BN + ln;
            const int8_t*  wrow = src + size_t(gn) * K;
            const float    rsc  = row_scales[gn];
            int amax = 0;
            double row_n1 = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                int v = int(wrow[k]);
                int a = std::abs(v);
                if (a > amax) amax = a;
                row_n1 += double(v) * double(v);
            }
            float best_sc = (amax > 0) ? (float(amax) / 7.0f) : 1.0f;
            double best_mse = 1e30;
            if (amax > 0) {
                for (float clip : kClips) {
                    float sc  = (clip * float(amax)) / 7.0f;
                    float inv = 1.0f / sc;
                    double dot_iq = 0.0, nq = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        int q = std::clamp(int(std::lrintf(float(wrow[k]) * inv)), -7, 7);
                        dot_iq += double(wrow[k]) * double(q);
                        nq     += double(q) * double(q);
                    }
                    double s_opt = (nq > 0.0) ? (dot_iq / nq) : double(sc);
                    double mse   = row_n1 - s_opt * dot_iq;
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_sc  = sc;
                    }
                }
            }
            float inv = (amax > 0) ? (1.0f / best_sc) : 0.0f;
            double dot_iq = 0.0, nq = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                int q = (amax > 0) ? std::clamp(int(std::lrintf(float(wrow[k]) * inv)), -7, 7) : 0;
                u_row[k] = uint8_t(q + 8);
                dot_iq += double(wrow[k]) * double(q);
                nq     += double(q) * double(q);
            }
            float eff_sc = (nq > 0.0) ? float((dot_iq / nq) * double(rsc)) : 0.0f;
            out_scale[gn] = eff_sc;
            for (uint32_t k = 0; k < K; ++k) {
                float xf = float(wrow[k]) * rsc;
                float rf = float(int(u_row[k]) - 8) * eff_sc;
                sum_dot += double(xf) * rf;
                sum_n1  += double(xf) * xf;
                sum_n2  += double(rf) * rf;
            }
            for (uint32_t tk = 0; tk < k_tiles; ++tk) {
                const size_t tile_id = size_t(tn) * k_tiles + tk;
                uint8_t* row_dst     = out_tile.data() + tile_id * tile_bytes + size_t(ln) * 32ull;
                const uint8_t* u     = u_row.data() + size_t(tk) * BK;
                for (uint32_t j = 0; j < 8; ++j) {
                    uint32_t e0 = (2u * j) * 4u;
                    uint32_t o0 = (2u * j + 1u) * 4u;
                    for (uint32_t b = 0; b < 4; ++b) {
                        row_dst[j * 4u + b] = uint8_t((u[e0 + b] & 0x0Fu) | ((u[o0 + b] & 0x0Fu) << 4u));
                    }
                }
            }
        }
    }
    return sum_dot / std::sqrt(std::max(sum_n1 * sum_n2, 1e-30));
}

static double quantize_pack_w8_convrot_tile128(const float* W, uint32_t N, uint32_t K,
                                               std::vector<uint8_t>& out_tile,
                                               std::vector<float>& out_scale) {
    const uint32_t BN         = 128;
    const uint32_t BK         = 64;
    const uint32_t n_tiles    = N / BN;
    const uint32_t k_tiles    = K / BK;
    const size_t   tile_bytes = size_t(BN) * BK;

    out_tile.assign(size_t(N) * K, 0u);
    out_scale.assign(N, 1.0f);

    double sum_dot = 0.0, sum_n1 = 0.0, sum_n2 = 0.0;

    #pragma omp parallel for reduction(+ : sum_dot, sum_n1, sum_n2) schedule(static)
    for (uint32_t tn = 0; tn < n_tiles; ++tn) {
        std::vector<float>  rot(K);
        std::vector<int8_t> row_q(K);
        for (uint32_t ln = 0; ln < BN; ++ln) {
            const uint32_t gn   = tn * BN + ln;
            const float*   wrow = &W[size_t(gn) * K];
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
                int q    = std::clamp(int(std::lrintf(rot[k] * inv)), -127, 127);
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
        std::fprintf(stderr, "Usage: %s <input.safetensors> <output.vela> [--hybrid-mlp B0:B1] [--w4-all B0:B1] [--w4-row B0:B1]\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    int hybrid_b0 = -1, hybrid_b1 = -1;
    int w4all_b0  = -1, w4all_b1  = -1;
    int w4row_b0  = -1, w4row_b1  = -1;
    for (int a = 3; a < argc; ++a) {
        if (std::strcmp(argv[a], "--hybrid-mlp") == 0 && a + 1 < argc) {
            std::sscanf(argv[++a], "%d:%d", &hybrid_b0, &hybrid_b1);
        } else if (std::strcmp(argv[a], "--w4-all") == 0 && a + 1 < argc) {
            std::sscanf(argv[++a], "%d:%d", &w4all_b0, &w4all_b1);
        } else if (std::strcmp(argv[a], "--w4-row") == 0) {
            if (a + 1 < argc && std::strchr(argv[a + 1], ':') != nullptr) {
                std::sscanf(argv[++a], "%d:%d", &w4row_b0, &w4row_b1);
            } else {
                // Default golden recipe: keep blocks 0..3 and 48..49 in pure W8, pack 4..47 in ConvRot-W4-Row
                w4row_b0 = 4;
                w4row_b1 = 47;
            }
        }
    }
    if (w4row_b0 >= 0 && w4row_b1 >= w4row_b0) {
        std::printf("Fast ConvRot-W4-Row (Clipped Per-Row INT4) enabled for blocks.[%d..%d]!\n", w4row_b0, w4row_b1);
    }
    if (w4all_b0 >= 0 && w4all_b1 >= w4all_b0) {
        std::printf("Full ConvRot-W4g64 (Attn + MLP) mode enabled for blocks.[%d..%d]!\n", w4all_b0, w4all_b1);
    }
    if (hybrid_b0 >= 0 && hybrid_b1 >= hybrid_b0) {
        std::printf("Hybrid Q8-Attn / ConvRot-W4g64-MLP mode enabled for blocks.[%d..%d]!\n", hybrid_b0, hybrid_b1);
    }
    auto t0 = std::chrono::steady_clock::now();

    SafetensorsReader st;
    if (!st.open(in_path)) {
        std::fprintf(stderr, "Cannot open safetensors %s\n", in_path.c_str());
        return 1;
    }
    std::printf("Safetensors: %zu raw tensors (%.2f GiB)\n",
                st.list.size(), double(st.size) / (1024.0 * 1024.0 * 1024.0));

    struct PlanItem {
        const STTensor* weight_st    = nullptr;
        const STTensor* scale_st     = nullptr;
        std::string     clean_name;
        bool            pack_w8      = false;
        bool            pack_w4      = false; // ConvRot-W4g64
        bool            pack_w4row   = false; // ConvRot-W4-Row (Clipped Per-Row INT4!)
        bool            direct_i8    = false; // true = already INT8 + ConvRot H256 (zero re-quantization!)
        vela::TensorEntry entry{};
    };

    std::vector<PlanItem> plan;
    plan.reserve(st.list.size());

    for (const auto& t : st.list) {
        if (ends_with(t.name, ".comfy_quant") || ends_with(t.name, ".weight_scale")) {
            continue;
        }
        PlanItem pi{};
        pi.weight_st  = &t;
        pi.clean_name = strip_prefix(t.name);

        if (t.shape.size() == 2) {
            uint64_t N = t.shape[0];
            uint64_t K = t.shape[1];
            bool shape_ok = ((K % 256) == 0 && (N % 128) == 0);
            bool is_block_lin = (pi.clean_name.find(".attn.") != std::string::npos ||
                                 pi.clean_name.find(".mlp.") != std::string::npos);

            if (t.dtype == "I8" && shape_ok && is_block_lin && ends_with(t.name, ".weight")) {
                std::string stem = t.name.substr(0, t.name.size() - 7);
                const STTensor* sc = st.find(stem + ".weight_scale");
                const STTensor* cq = st.find(stem + ".comfy_quant");
                if (!sc) {
                    std::fprintf(stderr, "ERROR: INT8 weight %s missing .weight_scale\n", t.name.c_str());
                    return 1;
                }
                bool is_convrot_256 = false;
                if (cq) {
                    std::string meta(reinterpret_cast<const char*>(st.ptr(*cq)), size_t(cq->off_end - cq->off_start));
                    if (meta.find("\"convrot\": true") != std::string::npos &&
                        meta.find("\"convrot_groupsize\": 256") != std::string::npos) {
                        is_convrot_256 = true;
                    }
                }
                pi.scale_st  = sc;
                pi.pack_w8   = true;
                pi.direct_i8 = is_convrot_256;
                if (is_convrot_256 && pi.clean_name.rfind("blocks.", 0) == 0) {
                    int bidx = std::atoi(pi.clean_name.c_str() + 7);
                    if (w4row_b0 >= 0 && bidx >= w4row_b0 && bidx <= w4row_b1) {
                        pi.pack_w4row = true;
                    } else if (w4all_b0 >= 0 && bidx >= w4all_b0 && bidx <= w4all_b1) {
                        pi.pack_w4 = true;
                    } else if (hybrid_b0 >= 0 && pi.clean_name.find(".mlp.") != std::string::npos &&
                               bidx >= hybrid_b0 && bidx <= hybrid_b1) {
                        pi.pack_w4 = true;
                    }
                }
            } else if (shape_ok && is_block_lin && (t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32")) {
                pi.pack_w8   = true;
                pi.direct_i8 = false;
            }
        }
        plan.push_back(std::move(pi));
    }

    // Sort deterministically by clean name (keeps blocks contiguous for optimal sequential I/O!)
    std::sort(plan.begin(), plan.end(), [](const PlanItem& a, const PlanItem& b) {
        return a.clean_name < b.clean_name;
    });

    uint64_t header_size = sizeof(vela::FileHeader) + plan.size() * sizeof(vela::TensorEntry);
    uint64_t cursor      = vela::align_up(header_size, 256);

    for (auto& pi : plan) {
        auto& e = pi.entry;
        std::memset(&e, 0, sizeof(e));
        std::strncpy(e.name, pi.clean_name.c_str(), sizeof(e.name) - 1);
        e.ndims = uint32_t(pi.weight_st->shape.size());
        for (int d = 0; d < 4; ++d) e.dims[d] = 1;
        // Reverse safetensors [d0, d1, ...] to ggml/h3r2 [ne0, ne1, ...] (2D [N, K] -> dims[0]=K, dims[1]=N)
        for (uint32_t d = 0; d < e.ndims && d < 4; ++d) {
            e.dims[d] = pi.weight_st->shape[e.ndims - 1 - d];
        }
        if (pi.pack_w4row) {
            uint64_t K     = e.dims[0];
            uint64_t N     = e.dims[1];
            e.kind         = vela::KIND_W4_CONVROT_ROW_TILE128;
            e.data_offset  = cursor;
            e.data_bytes   = (N * K) / 2;
            cursor         = vela::align_up(cursor + e.data_bytes, 256);
            e.scale_offset = cursor;
            e.scale_bytes  = N * sizeof(float);
            cursor         = vela::align_up(cursor + e.scale_bytes, 256);
        } else if (pi.pack_w4) {
            uint64_t K     = e.dims[0];
            uint64_t N     = e.dims[1];
            e.kind         = vela::KIND_W4_CONVROT_G64_TILE128;
            e.data_offset  = cursor;
            e.data_bytes   = (N * K) / 2;
            cursor         = vela::align_up(cursor + e.data_bytes, 256);
            e.scale_offset = cursor;
            e.scale_bytes  = N * (K / 64) * sizeof(uint16_t);
            cursor         = vela::align_up(cursor + e.scale_bytes, 256);
        } else if (pi.pack_w8) {
            uint64_t K     = e.dims[0];
            uint64_t N     = e.dims[1];
            e.kind         = vela::KIND_W8_CONVROT_TILE128;
            e.data_offset  = cursor;
            e.data_bytes   = N * K;
            cursor         = vela::align_up(cursor + e.data_bytes, 256);
            e.scale_offset = cursor;
            e.scale_bytes  = N * sizeof(float);
            cursor         = vela::align_up(cursor + e.scale_bytes, 256);
        } else {
            e.kind         = vela::KIND_FP32;
            e.data_offset  = cursor;
            e.data_bytes   = pi.weight_st->numel() * sizeof(float);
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
    vela::FileHeader hdr{vela::MAGIC, vela::VERSION, uint32_t(plan.size()), 0};
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (const auto& pi : plan) {
        out.write(reinterpret_cast<const char*>(&pi.entry), sizeof(vela::TensorEntry));
    }

    std::vector<float>    fp32_buf;
    std::vector<uint8_t>  tile_buf;
    std::vector<float>    scale_buf;
    std::vector<uint16_t> gscale_buf;
    std::vector<uint8_t>  zeros(256, 0);

    int direct_i8_count = 0;
    int hybrid_w4_count = 0;
    int requant_count   = 0;
    double min_cos = 1.0, sum_cos = 0.0;
    double w4_min_cos = 1.0, w4_sum_cos = 0.0;

    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& pi = plan[i];
        const auto& t  = *pi.weight_st;
        const auto& e  = pi.entry;

        uint64_t pos = uint64_t(out.tellp());
        if (pos < e.data_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.data_offset - pos);

        if (pi.pack_w4row) {
            uint32_t K = uint32_t(e.dims[0]);
            uint32_t N = uint32_t(e.dims[1]);
            uint64_t sc_n = pi.scale_st->numel();
            std::vector<float> raw_sc(sc_n);
            convert_to_f32(st.ptr(*pi.scale_st), pi.scale_st->dtype, sc_n, raw_sc.data());
            scale_buf.resize(N);
            if (sc_n == 1) std::fill(scale_buf.begin(), scale_buf.end(), raw_sc[0]);
            else           std::memcpy(scale_buf.data(), raw_sc.data(), size_t(N) * sizeof(float));

            std::vector<float> eff_scale;
            double c = pack_prequant_i8_to_w4row_tile128(reinterpret_cast<const int8_t*>(st.ptr(t)),
                                                         scale_buf.data(), N, K, tile_buf, eff_scale);
            w4_min_cos = std::min(w4_min_cos, c);
            w4_sum_cos += c;
            hybrid_w4_count++;

            out.write(reinterpret_cast<const char*>(tile_buf.data()), e.data_bytes);
            pos = uint64_t(out.tellp());
            if (pos < e.scale_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.scale_offset - pos);
            out.write(reinterpret_cast<const char*>(eff_scale.data()), e.scale_bytes);
        } else if (pi.pack_w4) {
            uint32_t K = uint32_t(e.dims[0]);
            uint32_t N = uint32_t(e.dims[1]);
            uint64_t sc_n = pi.scale_st->numel();
            std::vector<float> raw_sc(sc_n);
            convert_to_f32(st.ptr(*pi.scale_st), pi.scale_st->dtype, sc_n, raw_sc.data());
            scale_buf.resize(N);
            if (sc_n == 1) std::fill(scale_buf.begin(), scale_buf.end(), raw_sc[0]);
            else           std::memcpy(scale_buf.data(), raw_sc.data(), size_t(N) * sizeof(float));

            double c = pack_prequant_i8_to_w4g64_tile128(reinterpret_cast<const int8_t*>(st.ptr(t)),
                                                         scale_buf.data(), N, K, tile_buf, gscale_buf);
            w4_min_cos = std::min(w4_min_cos, c);
            w4_sum_cos += c;
            hybrid_w4_count++;

            out.write(reinterpret_cast<const char*>(tile_buf.data()), e.data_bytes);
            pos = uint64_t(out.tellp());
            if (pos < e.scale_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.scale_offset - pos);
            out.write(reinterpret_cast<const char*>(gscale_buf.data()), e.scale_bytes);
        } else if (pi.pack_w8 && pi.direct_i8) {
            uint32_t K = uint32_t(e.dims[0]);
            uint32_t N = uint32_t(e.dims[1]);
            pack_prequant_i8_tile128(reinterpret_cast<const int8_t*>(st.ptr(t)), N, K, tile_buf);

            // Read weight_scale (either [N, 1] / [N] per-row or [1] scalar)
            uint64_t sc_n = pi.scale_st->numel();
            std::vector<float> raw_sc(sc_n);
            convert_to_f32(st.ptr(*pi.scale_st), pi.scale_st->dtype, sc_n, raw_sc.data());
            scale_buf.resize(N);
            if (sc_n == 1) {
                std::fill(scale_buf.begin(), scale_buf.end(), raw_sc[0]);
            } else if (sc_n == N) {
                std::memcpy(scale_buf.data(), raw_sc.data(), size_t(N) * sizeof(float));
            } else {
                std::fprintf(stderr, "Unexpected scale numel %llu for %s (N=%u)\n",
                             (unsigned long long)sc_n, t.name.c_str(), N);
                return 1;
            }

            out.write(reinterpret_cast<const char*>(tile_buf.data()), e.data_bytes);
            pos = uint64_t(out.tellp());
            if (pos < e.scale_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.scale_offset - pos);
            out.write(reinterpret_cast<const char*>(scale_buf.data()), e.scale_bytes);
            direct_i8_count++;
        } else if (pi.pack_w8) {
            uint32_t K = uint32_t(e.dims[0]);
            uint32_t N = uint32_t(e.dims[1]);
            fp32_buf.resize(size_t(N) * K);
            if (t.dtype == "I8" && pi.scale_st != nullptr) {
                // Non-convrot INT8: dequantize first, then apply ConvRot H256 + requantize
                uint64_t sc_n = pi.scale_st->numel();
                std::vector<float> raw_sc(sc_n);
                convert_to_f32(st.ptr(*pi.scale_st), pi.scale_st->dtype, sc_n, raw_sc.data());
                const int8_t* qptr = reinterpret_cast<const int8_t*>(st.ptr(t));
                #pragma omp parallel for schedule(static)
                for (uint32_t n = 0; n < N; ++n) {
                    float sc = (sc_n == 1) ? raw_sc[0] : raw_sc[n];
                    for (uint32_t k = 0; k < K; ++k) fp32_buf[size_t(n) * K + k] = float(qptr[size_t(n) * K + k]) * sc;
                }
            } else {
                convert_to_f32(st.ptr(t), t.dtype, size_t(N) * K, fp32_buf.data());
            }
            double cos_sim = quantize_pack_w8_convrot_tile128(fp32_buf.data(), N, K, tile_buf, scale_buf);
            min_cos = std::min(min_cos, cos_sim);
            sum_cos += cos_sim;
            requant_count++;

            out.write(reinterpret_cast<const char*>(tile_buf.data()), e.data_bytes);
            pos = uint64_t(out.tellp());
            if (pos < e.scale_offset) out.write(reinterpret_cast<const char*>(zeros.data()), e.scale_offset - pos);
            out.write(reinterpret_cast<const char*>(scale_buf.data()), e.scale_bytes);
        } else {
            uint64_t numel = t.numel();
            fp32_buf.resize(numel);
            convert_to_f32(st.ptr(t), t.dtype, numel, fp32_buf.data());
            out.write(reinterpret_cast<const char*>(fp32_buf.data()), e.data_bytes);
        }

        // Release input mmap pages immediately to avoid thrashing system page cache
        st.advise_done(t);

        if ((i + 1) % 50 == 0 || i + 1 == plan.size()) {
            std::printf("  [%zu/%zu] written %.2f GiB...\n",
                        i + 1, plan.size(), double(out.tellp()) / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }

    uint64_t pos = uint64_t(out.tellp());
    if (pos < cursor) out.write(reinterpret_cast<const char*>(zeros.data()), cursor - pos);
    out.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE in %.2f s -> %s (%.2f GiB)\n", sec, out_path.c_str(), double(cursor) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Direct zero-loss INT8+ConvRot H256 tensors: %d\n", direct_i8_count);
    std::printf("  Hybrid ConvRot-W4g64 MLP tensors:           %d (avg cos=%.6f | min cos=%.6f)\n",
                hybrid_w4_count, hybrid_w4_count > 0 ? w4_sum_cos / hybrid_w4_count : 1.0, w4_min_cos);
    std::printf("  Rotated+quantized BF16/FP16/F32 tensors:    %d (avg cos=%.6f | min cos=%.6f)\n",
                requant_count, requant_count > 0 ? sum_cos / requant_count : 1.0, min_cos);
    return 0;
}

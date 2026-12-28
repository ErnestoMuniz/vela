CXX := g++
VK_INC := $(if $(wildcard ../third_party/Vulkan-Headers-1.4.357/include/vulkan/vulkan.h),-I../third_party/Vulkan-Headers-1.4.357/include,)
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wno-missing-field-initializers -Ibuild $(VK_INC)
LDFLAGS := -lvulkan -fopenmp
GLSL := glslangValidator --target-env vulkan1.3 -V

DIT_SPVS := \
	build/dit_w8a8_128x128_f32.spv \
	build/dit_w8a8_128x128_f16.spv \
	build/dit_w8a8_128x128_res_gate.spv \
	build/dit_w4g64_128x128_f16.spv \
	build/dit_w4g64_128x128_res_gate.spv \
	build/dit_w4row_128x128_f16.spv \
	build/dit_w4row_128x128_res_gate.spv \
	build/dit_rmsnorm_adaln_convrot_quant.spv \
	build/dit_convrot_quant.spv \
	build/dit_swiglu_convrot_quant.spv \
	build/qk_norm_rope_f16.spv \
	build/kv_prep_sage2_fast.spv \
	build/sol_route.spv \
	build/sol_sage2_int8.spv \
	build/sol_sage_attn.spv \
	build/tome_sim.spv \
	build/tome_merge.spv

VAE_SPVS := \
	build/vae_w8a8_128x128_f16.spv \
	build/vae_w8a8_128x128_res.spv \
	build/vae_rmsnorm_convrot_quant.spv \
	build/vae_swiglu_convrot_quant.spv \
	build/vae_qk_rope.spv \
	build/vae_sol_attn.spv \
	build/vae_layernorm.spv \
	build/vae_fp16_gemm.spv

all: build/libvela.a build/vela-pack build/vela-pack-gguf $(DIT_SPVS) $(VAE_SPVS)

build:
	@mkdir -p build

build/vela_embedded_spv.hpp: $(DIT_SPVS) $(VAE_SPVS) embed_shaders.py | build
	python3 embed_shaders.py $@ $(DIT_SPVS) $(VAE_SPVS)

build/vela.o: vela.cpp vela_api.h vela_format.hpp platform.hpp vk_ctx.hpp build/vela_embedded_spv.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/vela_vae.o: vela_vae.cpp vela_api.h platform.hpp vk_ctx.hpp build/vela_embedded_spv.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/libvela.a: build/vela.o build/vela_vae.o
	ar rcs $@ $^

build/vela-pack-gguf: vela_pack_gguf.cpp vela_format.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/vela-pack: vela_pack.cpp vela_format.hpp platform.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/v3_128x64_bk64.spv: shaders/w4a8_gemm_rdna2_v3.comp | build
	$(GLSL) -DBM=128 -DBN=64 -DBK=64 $< -o $@

build/sol_sage2_int8.spv: shaders/sol_sage2_int8_rdna2.comp | build
	$(GLSL) $< -o $@

build/sol_sage_attn.spv: shaders/sol_sage_attn_rdna2.comp | build
	$(GLSL) $< -o $@

build/%.spv: shaders/%.comp | build
	$(GLSL) $< -o $@

clean:
	rm -rf build

.PHONY: all clean

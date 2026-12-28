cmake_minimum_required(VERSION 3.20)
project(vela LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VELA_BUILD_TOOLS "Build vela-pack and vela-pack-gguf converter CLIs" ON)
option(VELA_NATIVE_OPT "Enable -march=native on GCC/Clang" OFF)

if(NOT Vulkan_INCLUDE_DIR)
    file(GLOB _vela_bundled_vk_headers "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/Vulkan-Headers-*/include")
    if(_vela_bundled_vk_headers)
        list(GET _vela_bundled_vk_headers 0 Vulkan_INCLUDE_DIR)
    endif()
endif()

find_package(Vulkan REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(OpenMP QUIET)

find_program(VELA_GLSLANG_VALIDATOR
    NAMES glslangValidator glslang
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
)
find_program(VELA_GLSLC
    NAMES glslc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
)

if(NOT VELA_GLSLANG_VALIDATOR AND NOT VELA_GLSLC)
    message(FATAL_ERROR "Vela requires glslangValidator or glslc (install the Vulkan SDK or glslang package)")
endif()

set(VELA_SHADER_SPECS
    "dit_w8a8_128x128_f32:dit_w8a8_128x128_f32.comp"
    "dit_w8a8_128x128_f16:dit_w8a8_128x128_f16.comp"
    "dit_w8a8_128x128_res_gate:dit_w8a8_128x128_res_gate.comp"
    "dit_w4g64_128x128_f16:dit_w4g64_128x128_f16.comp"
    "dit_w4g64_128x128_res_gate:dit_w4g64_128x128_res_gate.comp"
    "dit_w4row_128x128_f16:dit_w4row_128x128_f16.comp"
    "dit_w4row_128x128_res_gate:dit_w4row_128x128_res_gate.comp"
    "dit_rmsnorm_adaln_convrot_quant:dit_rmsnorm_adaln_convrot_quant.comp"
    "dit_convrot_quant:dit_convrot_quant.comp"
    "dit_swiglu_convrot_quant:dit_swiglu_convrot_quant.comp"
    "qk_norm_rope_f16:qk_norm_rope_f16.comp"
    "kv_prep_sage2_fast:kv_prep_sage2_fast.comp"
    "sol_route:sol_route.comp"
    "sol_sage2_int8:sol_sage2_int8_rdna2.comp"
    "sol_sage_attn:sol_sage_attn_rdna2.comp"
    "tome_sim:tome_sim.comp"
    "tome_merge:tome_merge.comp"
    "vae_w8a8_128x128_f16:vae_w8a8_128x128_f16.comp"
    "vae_w8a8_128x128_res:vae_w8a8_128x128_res.comp"
    "vae_rmsnorm_convrot_quant:vae_rmsnorm_convrot_quant.comp"
    "vae_swiglu_convrot_quant:vae_swiglu_convrot_quant.comp"
    "vae_qk_rope:vae_qk_rope.comp"
    "vae_sol_attn:vae_sol_attn.comp"
    "vae_layernorm:vae_layernorm.comp"
    "vae_fp16_gemm:vae_fp16_gemm.comp"
)

set(VELA_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${VELA_SPV_DIR}")

set(VELA_SPV_FILES "")
foreach(spec IN LISTS VELA_SHADER_SPECS)
    string(REPLACE ":" ";" pair "${spec}")
    list(GET pair 0 out_name)
    list(GET pair 1 src_file)
    set(src_path "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src_file}")
    set(spv_path "${VELA_SPV_DIR}/${out_name}.spv")
    if(VELA_GLSLANG_VALIDATOR)
        add_custom_command(
            OUTPUT "${spv_path}"
            COMMAND "${VELA_GLSLANG_VALIDATOR}" --target-env vulkan1.3 -V "${src_path}" -o "${spv_path}"
            DEPENDS "${src_path}"
            COMMENT "Compiling Vela shader ${out_name}.spv"
            VERBATIM
        )
    else()
        add_custom_command(
            OUTPUT "${spv_path}"
            COMMAND "${VELA_GLSLC}" --target-env=vulkan1.3 -fshader-stage=compute "${src_path}" -o "${spv_path}"
            DEPENDS "${src_path}"
            COMMENT "Compiling Vela shader ${out_name}.spv"
            VERBATIM
        )
    endif()
    list(APPEND VELA_SPV_FILES "${spv_path}")
endforeach()

set(VELA_EMBEDDED_HPP "${CMAKE_CURRENT_BINARY_DIR}/vela_embedded_spv.hpp")
add_custom_command(
    OUTPUT "${VELA_EMBEDDED_HPP}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py"
            "${VELA_EMBEDDED_HPP}" ${VELA_SPV_FILES}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py" ${VELA_SPV_FILES}
    COMMENT "Embedding 25 Vela SPIR-V shaders into vela_embedded_spv.hpp"
    VERBATIM
)

include(CheckCXXCompilerFlag)

function(vela_apply_compile_opts target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /O2 /W3 /wd4244 /wd4267 /wd4996)
        check_cxx_compiler_flag("/openmp:llvm" VELA_HAS_MSVC_OPENMP_LLVM)
        if(VELA_HAS_MSVC_OPENMP_LLVM)
            target_compile_options(${target_name} PRIVATE /openmp:llvm)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers)
        if(VELA_NATIVE_OPT)
            target_compile_options(${target_name} PRIVATE -march=native)
        endif()
        if(OpenMP_CXX_FOUND)
            target_link_libraries(${target_name} PUBLIC OpenMP::OpenMP_CXX)
        endif()
    endif()
endfunction()

add_library(vela STATIC
    vela.cpp
    vela_vae.cpp
    "${VELA_EMBEDDED_HPP}"
)
target_include_directories(vela
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(vela PUBLIC Vulkan::Vulkan)
vela_apply_compile_opts(vela)

if(VELA_BUILD_TOOLS)
    add_executable(vela-pack vela_pack.cpp)
    target_include_directories(vela-pack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    vela_apply_compile_opts(vela-pack)

    add_executable(vela-pack-gguf vela_pack_gguf.cpp)
    target_include_directories(vela-pack-gguf PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    vela_apply_compile_opts(vela-pack-gguf)
endif()

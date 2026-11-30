cmake_minimum_required(VERSION 3.24)
project(CelV2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
# 8-wide float loops in fwd_dct; MSVC does not contract to FMA under /fp:precise, so results match SSE2.
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/arch:AVX2>")
add_compile_definitions(NOMINMAX)  # AVM headers pull in windows.h
# Whole-program optimization (T35): /GL + /LTCG, off by default. Every object keeps its own floating-point flags
# (/fp:precise, no FMA contraction) through link-time code generation. CELV2_PGO (gen / use) adds profile-guided
# optimization to celv2enc; scripts/pgo.ps1 runs the two links and the training encodes between them.
option(CELV2_LTO "Build with /GL and /LTCG" OFF)
set(CELV2_PGO "" CACHE STRING "With CELV2_LTO: gen = instrumented celv2enc, use = optimized with build/celv2enc.pgd")
if(CELV2_LTO)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/GL>")
  add_link_options(/LTCG)
  string(APPEND CMAKE_STATIC_LINKER_FLAGS " /LTCG")
endif()

include(cmake/avm.cmake)

# Stage 3's replay of avmenc's decisions (tools/oracle, docs/superpowers/specs/2026-11-04-av1-gap-breakdown-design.md):
# measurement only, never in a release.
option(CELV2_ORACLE "Build celv2enc with the replay, and oracle_dump" OFF)
if(CELV2_ORACLE)
  add_compile_definitions(CELV2_ORACLE)
endif()
# Stage A of the MV-stack price (core/mv_stack.h, docs/superpowers/specs/2026-11-15-mv-stack-price-design.md): a gate
# build only, never in a release.
option(CELV2_MVS_GATE "Build celv2enc with X_MVS_OUT / X_MVS_IN (the MV-stack gate)" OFF)
if(CELV2_MVS_GATE)
  add_compile_definitions(CELV2_MVS_GATE)
endif()

add_library(celv2_core STATIC
  src/io/y4m.cpp
  src/io/ivf.cpp
  src/io/stats.cpp
  src/io/memory.cpp
  src/core/size_control.cpp
  src/core/vmaf_probe.cpp
  src/core/film_grain.cpp
  src/core/perceptual_aq.cpp
  src/core/psy.cpp
  src/core/screen_gate.cpp
  src/core/intrabc_index.cpp
  src/core/profile.cpp
  src/verify/avm_decode.cpp
  src/bitstream/obu.cpp
  src/bitstream/seq_header.cpp
  src/bitstream/frame_header.cpp
  src/bitstream/block_writer.cpp
  src/state/codec_state.cpp
  src/core/encoder.cpp
  src/core/global_motion.cpp
  src/core/rd_pass.cpp
  src/core/full_search.cpp
  src/core/full_search_avx512.cpp
  src/core/mv_stack.cpp
  src/core/rd_int.cpp
  src/core/wiener_sums.cpp
  src/core/cdef_search.cpp
  src/core/real_trellis.cpp
  src/core/quant.cpp
  src/core/ccso_search.cpp
  src/core/ccso_apply.cpp
  src/core/tpl.cpp
  src/core/temporal_filter.cpp
  src/core/threads.cpp
  src/core/scene_cut.cpp
  src/core/transform.cpp
  src/core/transform_avx512.cpp
  src/core/ist.cpp
  src/gpu/decision_map.cpp
  ${AVM_ROOT}/common/md5_utils.c)
target_include_directories(celv2_core PUBLIC src)
target_link_libraries(celv2_core PUBLIC avm)
if(CELV2_ORACLE)
  target_sources(celv2_core PRIVATE tools/oracle/oracle.cpp)
  target_include_directories(celv2_core PUBLIC tools/oracle)
  # The inspection build of the decoder (scripts/build_avm_lib.ps1's sources, CONFIG_INSPECTION and
  # CONFIG_ACCOUNTING on): its own process, its structs differ from avm.lib's.
  set(AVM_INSPECT_BUILD "${AVM_ROOT}/_build_inspect" CACHE PATH "AVM inspection build directory")
  # The inspection buffers leave out TCQ's levels: a copy of decodetxb.c that stores them, in the build directory (the
  # AVM tree stays as it is), linked ahead of avm.lib's.
  file(READ "${AVM_ROOT}/av2/decoder/decodetxb.c" txb)
  string(REPLACE "\r\n" "\n" txb "${txb}")
  string(REPLACE "        tcoeffs[pos] = sign ? -level : level;\n      } else {"
                 "        tcoeffs[pos] = sign ? -level : level;\n        quant_coeffs[pos] = tcoeffs[pos];\n      } else {" txb "${txb}")
  string(REPLACE "        tcoeffs[pos] = clamp(dq_coeff, min_value, max_value);\n      }\n      // state transition"
                 "        tcoeffs[pos] = clamp(dq_coeff, min_value, max_value);\n        tcoeffs_copy[pos] = tcoeffs[pos];\n      }\n      // state transition" txb "${txb}")
  file(WRITE "${CMAKE_BINARY_DIR}/decodetxb_levels.c" "${txb}")
  add_executable(oracle_dump tools/oracle/oracle_dump.c "${CMAKE_BINARY_DIR}/decodetxb_levels.c")
  target_include_directories(oracle_dump PRIVATE "${AVM_ROOT}" "${AVM_INSPECT_BUILD}" "${AVM_INSPECT_BUILD}/config" tools/oracle)
  target_link_libraries(oracle_dump PRIVATE "${AVM_INSPECT_BUILD}/avm.lib")
endif()

# The decision engines' common part and the CPU engine. kernels_ref.cpp is the CPU reference used by tests.
add_library(celv2_gpu STATIC
  src/gpu/kernels_ref.cpp
  src/gpu/cpu_engine.cpp
  src/pipeline.cpp
  src/chunk_coder.cpp)
target_link_libraries(celv2_gpu PUBLIC celv2_core)

# The Vulkan decision engine, the default GPU path.
include(cmake/vulkan.cmake)
if(CELV2_VULKAN)
  add_library(celv2_vk STATIC src/vk/vk_context.cpp src/vk/vk_kernels.cpp src/vk/vk_engine.cpp src/vk/vk_fs.cpp)
  target_include_directories(celv2_vk PUBLIC src "${CELV2_VK_INCLUDE}")
  target_link_libraries(celv2_vk PUBLIC celv2_core)
  celv2_vk_shaders(celv2_vk downsample subpel me me_wide satd cost finalize)
  # C17 step 2d: the RD pass's scoring (src/vk/shaders/rd.slang, one SPIR-V an entry point), with fwd_dct()'s Lee DCT
  # written by tools/c17/gen_lee.py from src/core/lee_table.h's factors.
  set(_rd_gen "${CMAKE_BINARY_DIR}/vk_shaders/rd_lee_gen.slang")
  add_custom_command(OUTPUT "${_rd_gen}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/vk_shaders"
    COMMAND python -I "${CMAKE_SOURCE_DIR}/tools/c17/gen_lee.py" "${_rd_gen}"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/c17/gen_lee.py" "${CMAKE_SOURCE_DIR}/src/core/lee_table.h"
    COMMENT "gen_lee.py rd_lee_gen.slang")
  set(_rd_hdrs)
  foreach(_e rd_list rd_tx rd_tcq rd_sum)
    set(_spv "${CMAKE_BINARY_DIR}/vk_shaders/${_e}.spv")
    set(_hdr "${CMAKE_BINARY_DIR}/vk_shaders/${_e}.h")
    add_custom_command(OUTPUT "${_hdr}"
      COMMAND "${CELV2_SLANGC}" "${CMAKE_SOURCE_DIR}/src/vk/shaders/rd.slang" -target spirv -profile spirv_1_5 -I "${CMAKE_SOURCE_DIR}/src/vk/shaders" -I "${CMAKE_BINARY_DIR}/vk_shaders" -entry ${_e} -stage compute -O3 -o "${_spv}"
      COMMAND "${CMAKE_COMMAND}" -DSPV=${_spv} -DHDR=${_hdr} -DNAME=${_e} -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/vk/shaders/rd.slang" "${CMAKE_SOURCE_DIR}/src/vk/shaders/common.slang" "${_rd_gen}" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      COMMENT "slangc rd.slang ${_e}")
    list(APPEND _rd_hdrs "${_hdr}")
  endforeach()
  target_sources(celv2_vk PRIVATE ${_rd_hdrs})
  # Kind w's full search (src/vk/shaders/fs.slang, one SPIR-V an entry point).
  set(_fs_hdrs)
  foreach(_e fs_whole fs_refine)
    set(_spv "${CMAKE_BINARY_DIR}/vk_shaders/${_e}.spv")
    set(_hdr "${CMAKE_BINARY_DIR}/vk_shaders/${_e}.h")
    add_custom_command(OUTPUT "${_hdr}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/vk_shaders"
      COMMAND "${CELV2_SLANGC}" "${CMAKE_SOURCE_DIR}/src/vk/shaders/fs.slang" -target spirv -profile spirv_1_5 -I "${CMAKE_SOURCE_DIR}/src/vk/shaders" -entry ${_e} -stage compute -O3 -o "${_spv}"
      COMMAND "${CMAKE_COMMAND}" -DSPV=${_spv} -DHDR=${_hdr} -DNAME=${_e} -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/vk/shaders/fs.slang" "${CMAKE_SOURCE_DIR}/src/vk/shaders/common.slang" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      COMMENT "slangc fs.slang ${_e}")
    list(APPEND _fs_hdrs "${_hdr}")
  endforeach()
  target_sources(celv2_vk PRIVATE ${_fs_hdrs})
  set_source_files_properties(src/vk/vk_fs.cpp PROPERTIES OBJECT_DEPENDS "${_fs_hdrs}")
  # Ninja records no header dependency of a generated header here at times (a stale vk_engine.obj): stated outright.
  set_source_files_properties(src/vk/vk_engine.cpp PROPERTIES OBJECT_DEPENDS "${_rd_hdrs}")
  target_link_libraries(celv2_gpu PUBLIC celv2_vk)
  target_compile_definitions(celv2_gpu PRIVATE CELV2_HAVE_VULKAN)
  add_executable(engine_bench tools/engine_bench.cpp)  # the decision engines alone, Vulkan and the CPU
  target_link_libraries(engine_bench PRIVATE celv2_gpu celv2_vk)
  # C17 step 0b's throwaway GPU kernel (tools/c17): transform and TCQ of dumped residuals.
  set(_c17_spv "${CMAKE_BINARY_DIR}/vk_shaders/c17_tx.spv")
  set(_c17_hdr "${CMAKE_BINARY_DIR}/vk_shaders/c17_tx.h")
  add_custom_command(OUTPUT "${_c17_hdr}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/vk_shaders"
    COMMAND "${CELV2_SLANGC}" "${CMAKE_SOURCE_DIR}/tools/c17/c17_tx.slang" -target spirv -profile spirv_1_5 -entry main -stage compute -O3 -o "${_c17_spv}"
    COMMAND "${CMAKE_COMMAND}" -DSPV=${_c17_spv} -DHDR=${_c17_hdr} -DNAME=c17_tx -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/c17/c17_tx.slang" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
    COMMENT "slangc c17_tx.slang")
  add_executable(c17_gpu tools/c17/c17_gpu.cpp "${_c17_hdr}")
  target_include_directories(c17_gpu PRIVATE "${CMAKE_BINARY_DIR}")
  target_link_libraries(c17_gpu PRIVATE celv2_vk)
  # C17 step 2's spike (tools/c17): fwd_dct()'s float Lee DCT on the GPU, bit for bit against the CPU's.
  set(_lee_spv "${CMAKE_BINARY_DIR}/vk_shaders/c17_lee.spv")
  set(_lee_hdr "${CMAKE_BINARY_DIR}/vk_shaders/c17_lee.h")
  set(_lee_gen "${CMAKE_BINARY_DIR}/vk_shaders/c17_lee_gen.slang")
  add_custom_command(OUTPUT "${_lee_hdr}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/vk_shaders"
    COMMAND python -I "${CMAKE_SOURCE_DIR}/tools/c17/gen_lee.py" "${_lee_gen}"
    COMMAND "${CELV2_SLANGC}" "${CMAKE_SOURCE_DIR}/tools/c17/c17_lee.slang" -I "${CMAKE_BINARY_DIR}/vk_shaders" -target spirv -profile spirv_1_5 -entry main -stage compute -O3 -o "${_lee_spv}"
    COMMAND "${CMAKE_COMMAND}" -DSPV=${_lee_spv} -DHDR=${_lee_hdr} -DNAME=c17_lee -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/c17/c17_lee.slang" "${CMAKE_SOURCE_DIR}/tools/c17/gen_lee.py" "${CMAKE_SOURCE_DIR}/src/core/lee_table.h" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
    COMMENT "slangc c17_lee.slang")
  add_executable(c17_lee tools/c17/c17_lee.cpp "${_lee_hdr}")
  target_include_directories(c17_lee PRIVATE "${CMAKE_BINARY_DIR}")
  target_link_libraries(c17_lee PRIVATE celv2_vk celv2_core)
  # C17 step 2a-2b (tools/c17): rdi::quant_cost_carried() against quant_cost() (cpu), then c17_tcq.slang's dropped
  # energy and carried Viterbi on the GPU against the same (gpu). One SPIR-V an entry point.
  set(_tcq_hdrs)
  foreach(_e drop tcq_inv tcq_lane)
    set(_spv "${CMAKE_BINARY_DIR}/vk_shaders/c17_${_e}.spv")
    set(_hdr "${CMAKE_BINARY_DIR}/vk_shaders/c17_${_e}.h")
    add_custom_command(OUTPUT "${_hdr}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/vk_shaders"
      COMMAND "${CELV2_SLANGC}" "${CMAKE_SOURCE_DIR}/tools/c17/c17_tcq.slang" -target spirv -profile spirv_1_5 -entry ${_e} -stage compute -O3 -o "${_spv}"
      COMMAND "${CMAKE_COMMAND}" -DSPV=${_spv} -DHDR=${_hdr} -DNAME=c17_${_e} -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      DEPENDS "${CMAKE_SOURCE_DIR}/tools/c17/c17_tcq.slang" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      COMMENT "slangc c17_tcq.slang ${_e}")
    list(APPEND _tcq_hdrs "${_hdr}")
  endforeach()
  add_executable(c17_tcq tools/c17/c17_tcq.cpp "${_lee_hdr}" ${_tcq_hdrs})
  target_include_directories(c17_tcq PRIVATE "${CMAKE_BINARY_DIR}")
  target_link_libraries(c17_tcq PRIVATE celv2_vk celv2_core)
endif()

# C17 step 0b's throwaway benches (tools/c17): the RD pass's transforms on dumped residuals.
add_executable(c17_bench tools/c17/c17_bench.cpp)
target_link_libraries(c17_bench PRIVATE celv2_core)

add_executable(celv2enc src/main.cpp src/utf8.manifest)
target_link_libraries(celv2enc PRIVATE celv2_core celv2_gpu)
if(CELV2_LTO AND CELV2_PGO STREQUAL "gen")
  target_link_options(celv2enc PRIVATE "/GENPROFILE:PGD=${CMAKE_BINARY_DIR}/celv2enc.pgd")
elseif(CELV2_LTO AND CELV2_PGO STREQUAL "use")
  target_link_options(celv2enc PRIVATE "/USEPROFILE:PGD=${CMAKE_BINARY_DIR}/celv2enc.pgd")
endif()

enable_testing()
# Time limits: about 10x a quiet run, alone at Normal priority (test_cli 4x: over an hour quiet, 3483 s under load fits);
# 60 s for the tests that take seconds or less. A limit only catches a hang, so a loaded machine must not reach it (plan
# 87d1f90: timing is reported, not asserted); a test that still times out under load is rerun alone before it counts.
function(celv2_test name)
  add_executable(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE celv2_core celv2_gpu)
  target_include_directories(${name} PRIVATE tests)
  target_compile_definitions(${name} PRIVATE CELV2_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 60)
endfunction()

celv2_test(test_avm_decode)
celv2_test(test_io)
celv2_test(test_seq_header)
celv2_test(test_keyframe_skip)
celv2_test(test_keyframe_residual)
celv2_test(test_gpu_intra)
celv2_test(test_keyframe_gpu)
celv2_test(test_inter_header)
celv2_test(test_gpu_me)
celv2_test(test_ippp)
celv2_test(test_pipeline_sync)
celv2_test(test_random_decisions)
celv2_test(test_transform)
celv2_test(test_ist)
celv2_test(test_cli)
celv2_test(test_vmaf_search)
add_executable(vmaf_stub tests/vmaf_stub.cpp)  # test_vmaf_search's stand-in for ffmpeg
target_compile_definitions(test_vmaf_search PRIVATE VMAF_STUB_PATH="$<TARGET_FILE:vmaf_stub>")
add_dependencies(test_vmaf_search vmaf_stub)
celv2_test(test_perceptual_aq)
celv2_test(test_psy)
celv2_test(test_warp)
celv2_test(test_screen)
set_tests_properties(test_cli PROPERTIES TIMEOUT 17700)  # many encodes (--workers, --target-size): 4406 s at Normal, quiet, with --rd-chroma 1 (2026-11-18)
celv2_test(test_row_gate)
celv2_test(test_cpu_engine)
celv2_test(test_scene_cut)
celv2_test(test_ccso)
celv2_test(test_ccso_apply)
celv2_test(test_tpl)
celv2_test(test_temporal_filter)
celv2_test(test_rd_pass)
add_test(NAME test_rd_pass_fs_verify COMMAND test_rd_pass)  # SbDecision::w_mv checked against full_search()
set_tests_properties(test_rd_pass_fs_verify PROPERTIES TIMEOUT 60 ENVIRONMENT "CELV2_FS_VERIFY=1;CHECK_ONLY=alt_w_takes_w_mv")
celv2_test(test_full_search)
celv2_test(test_rd_int)
celv2_test(test_wiener_sums)
celv2_test(test_cdef_search)
celv2_test(test_real_trellis)
celv2_test(test_threads)
celv2_test(test_size_control)
celv2_test(test_frame_header)
# checkasm (design 2026-11-26-checkasm-determinism section 4): the SIMD kernels against plain references, seed 0 and
# today's date (printed, so a failure repeats with --seed).
add_executable(checkasm tests/checkasm/checkasm.cpp tests/checkasm/p1.cpp)
target_link_libraries(checkasm PRIVATE celv2_core celv2_gpu)
target_include_directories(checkasm PRIVATE tests)
add_test(NAME checkasm COMMAND checkasm --seeds=0,date)
set_tests_properties(checkasm PROPERTIES TIMEOUT 60)
if(CELV2_VULKAN)
  celv2_test(test_vk_kernels)
  target_link_libraries(test_vk_kernels PRIVATE celv2_vk)
  celv2_vk_shaders(test_vk_kernels probe_plain probe_slm probe_shuffle probe_scratch probe_int64)  # probes_on_queues
  celv2_vk_shaders(test_vk_kernels rd_pred)  # rd_pred_matches_cpu (C17 step 2c)
  add_test(NAME test_vk_alloc_limit COMMAND test_vk_kernels)
  set_tests_properties(test_vk_alloc_limit PROPERTIES TIMEOUT 60 ENVIRONMENT "CELV2_VK_MAX_ALLOCS=8;CHECK_ONLY=allocation_limit")
endif()
target_compile_definitions(test_cli PRIVATE CELV2ENC_PATH="$<TARGET_FILE:celv2enc>" CELV2_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_dependencies(test_cli celv2enc)
if(CELV2_ORACLE)
  target_compile_definitions(test_cli PRIVATE ORACLE_DUMP_PATH="$<TARGET_FILE:oracle_dump>")
  add_dependencies(test_cli oracle_dump)
endif()
add_test(NAME no_encoder_includes
  COMMAND ${CMAKE_COMMAND} -DSRC_DIR=${CMAKE_SOURCE_DIR}/src -P ${CMAKE_SOURCE_DIR}/tests/no_encoder_includes.cmake)
add_test(NAME gui_tests
  COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File ${CMAKE_SOURCE_DIR}/gui/test.ps1)
set_tests_properties(gui_tests PROPERTIES TIMEOUT 1970)  # 197 s quiet, the GUI's build included
# The longer ones, quiet run in seconds (merge step 2): gpu_me 26.3, ippp 77.9, pipeline_sync 28.4, random_decisions 26.5, vk_kernels 36.1.
set_tests_properties(test_gpu_me PROPERTIES TIMEOUT 270)
set_tests_properties(test_rd_int PROPERTIES TIMEOUT 220)  # C2: every TX size at qindex steps of 5, 100 M candidates: 22 s (2026-11-23)
set_tests_properties(test_full_search PROPERTIES TIMEOUT 400)  # 39 s under load (2026-11-21)
set_tests_properties(test_ippp PROPERTIES TIMEOUT 780)
set_tests_properties(test_pipeline_sync PROPERTIES TIMEOUT 290)  # 11.5 s alone, over 120 s under load (2026-11-28)
set_tests_properties(test_random_decisions PROPERTIES TIMEOUT 270)
if(CELV2_VULKAN)
  set_tests_properties(test_vk_kernels PROPERTIES TIMEOUT 1540)  # G1: rd_scoring_matches_cpu with chroma, 154 s alone (2026-11-24)
endif()
set_tests_properties(no_encoder_includes PROPERTIES TIMEOUT 60)

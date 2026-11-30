# Vulkan decision engine: the Vulkan headers and slangc, from the LunarG SDK ($VULKAN_SDK), the PATH,
# or portable copies unpacked under %LOCALAPPDATA%\bin (Vulkan-Headers-<version>, slang-<version>).
# Without them, CELV2_VULKAN is OFF and nothing Vulkan is built. No vulkan-1.lib is needed:
# vk_context.cpp opens the system loader with LoadLibrary.
file(GLOB _vk_headers "$ENV{LOCALAPPDATA}/bin/Vulkan-Headers-*/include")
file(GLOB _vk_slang "$ENV{LOCALAPPDATA}/bin/slang-*/bin")
find_path(CELV2_VK_INCLUDE vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/Include" ${_vk_headers})
# slangc: slang-2026.19 (a portable slang-<version> under %LOCALAPPDATA%/bin before the SDK's). The SDK's own slangc
# (1.4.363's, `slangc -v` 2026.17-25) compiles rd.slang so that the GPU's RD trials miss the CPU's J (test_vk_kernels'
# rd_scoring_matches_cpu fails; CELV2_RD_SHARE 8 gives other bytes than 0 on g_air); slang-2026.19 matches. Any other
# version is refused: C17 promises the same bytes at every share, and only 2026.19 is checked.
find_program(CELV2_SLANGC slangc HINTS ${_vk_slang} "$ENV{VULKAN_SDK}/Bin")
if(CELV2_SLANGC)
  execute_process(COMMAND "${CELV2_SLANGC}" -v OUTPUT_VARIABLE _slang_v ERROR_VARIABLE _slang_v OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_STRIP_TRAILING_WHITESPACE)
  if(NOT _slang_v STREQUAL "2026.19")
    message(FATAL_ERROR "slangc ${CELV2_SLANGC} is version '${_slang_v}', not 2026.19: its RD-scoring shaders are not "
                        "checked against the CPU (the Vulkan SDK's do not match). Set "
                        "-DCELV2_SLANGC=<slang-2026.19>/bin/slangc.exe (e.g. %LOCALAPPDATA%/bin/slang-2026.19).")
  endif()
endif()
if(CELV2_VK_INCLUDE AND CELV2_SLANGC)
  set(CELV2_VULKAN ON)
  message(STATUS "Vulkan: headers ${CELV2_VK_INCLUDE}, slangc ${CELV2_SLANGC}")
else()
  set(CELV2_VULKAN OFF)
  message(STATUS "Vulkan: off (no Vulkan headers or slangc)")
endif()

# celv2_vk_shaders(<target> <name>...): src/vk/shaders/<name>.slang -> SPIR-V -> a header
# vk_shaders/<name>.h holding `kSpv_<name>` (uint32_t words), on <target>'s include path.
function(celv2_vk_shaders target)
  set(out_dir "${CMAKE_BINARY_DIR}/vk_shaders")
  set(headers)
  foreach(name IN LISTS ARGN)
    set(src "${CMAKE_SOURCE_DIR}/src/vk/shaders/${name}.slang")
    set(spv "${out_dir}/${name}.spv")
    set(hdr "${out_dir}/${name}.h")
    add_custom_command(OUTPUT "${hdr}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
      COMMAND "${CELV2_SLANGC}" "${src}" -target spirv -profile spirv_1_5 -I "${CMAKE_SOURCE_DIR}/src/vk/shaders" -entry main -stage compute -O3 -o "${spv}"
      COMMAND "${CMAKE_COMMAND}" -DSPV=${spv} -DHDR=${hdr} -DNAME=${name} -P "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      DEPENDS "${src}" "${CMAKE_SOURCE_DIR}/src/vk/shaders/common.slang" "${CMAKE_SOURCE_DIR}/cmake/spv_header.cmake"
      COMMENT "slangc ${name}.slang")
    list(APPEND headers "${hdr}")
  endforeach()
  target_sources(${target} PRIVATE ${headers})
  target_include_directories(${target} PRIVATE "${CMAKE_BINARY_DIR}")
endfunction()

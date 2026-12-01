# Imports AVM v1.0.0 built by scripts/build_avm_lib.ps1 (clang-cl, no LTO) as target `avm`.
set(AVM_ROOT "$ENV{AVM_ROOT}" CACHE PATH "AVM source tree (tag v1.0.0); defaults to $AVM_ROOT")
if(NOT AVM_ROOT)
  message(FATAL_ERROR "set AVM_ROOT (environment or -DAVM_ROOT=...) to the AVM v1.0.0 source tree")
endif()
set(AVM_LIB_BUILD "${AVM_ROOT}/_build_lib" CACHE PATH "AVM library build directory")

if(NOT EXISTS "${AVM_LIB_BUILD}/avm.lib")
  message(FATAL_ERROR "avm.lib not found; run scripts/build_avm_lib.ps1 first")
endif()

# The release links no TFLite (NOTICE.txt says so): the lib must be configured as build_avm_lib.ps1 does, with the ML
# switches off (ML_PART_SPLIT and DIP_EXT_PRUNING turn TFLite on).
foreach(flag CONFIG_TENSORFLOW_LITE CONFIG_ML_PART_SPLIT CONFIG_DIP_EXT_PRUNING)
  file(STRINGS "${AVM_LIB_BUILD}/CMakeCache.txt" line REGEX "^${flag}:[A-Z]+=")
  if(NOT line MATCHES "=0$")
    message(FATAL_ERROR "${AVM_LIB_BUILD} was not configured with ${flag}=0 (its CMakeCache.txt has '${line}'; empty: not set). CelV2 links AVM "
      "without TFLite: re-run scripts/build_avm_lib.ps1 (it sets CONFIG_TENSORFLOW_LITE, CONFIG_ML_PART_SPLIT and "
      "CONFIG_DIP_EXT_PRUNING to 0), or pass -DAVM_LIB_BUILD=<a library build configured that way>.")
  endif()
endforeach()

add_library(avm STATIC IMPORTED GLOBAL)
set_target_properties(avm PROPERTIES
  IMPORTED_LOCATION "${AVM_LIB_BUILD}/avm.lib"
  INTERFACE_INCLUDE_DIRECTORIES "${AVM_ROOT};${AVM_LIB_BUILD}"
  INTERFACE_LINK_LIBRARIES "${AVM_LIB_BUILD}/avm_version.lib")  # by name: stale ML libs in the folder stay out

cmake_minimum_required(VERSION 3.20)

project(eclipse
    VERSION 1.3.0
    DESCRIPTION "Eclipse chess engine"
    LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo)
endif()

option(ECLIPSE_NATIVE_ARCH "Build with -march=native (faster, host-specific)" ON)
option(ECLIPSE_SANITIZERS "Enable ASan + UBSan in Debug builds" OFF)
option(ECLIPSE_WERROR "Treat warnings as errors" OFF)
option(ECLIPSE_BUILD_TESTS "Build the unit-test suite" ON)
option(ECLIPSE_LTO "Enable link-time optimization for optimized builds" ON)
option(ECLIPSE_WIDE_NET "Build for the wide 2048x2-1024-256 nets (v1.0-v1.2) instead of narrow 1024x2-16-32" OFF)
if(ECLIPSE_WIDE_NET)
    add_compile_definitions(ECLIPSE_WIDE_NET)
endif()

# Link-time (interprocedural) optimization. Lets the compiler inline the hot
# NNUE / movegen / PUCT helpers across translation units. Eval is integer SIMD
# and no -ffast-math is used, so results stay bit-identical — pure speed, no
# behavioural change. Enabled only for optimized configs and only when the
# toolchain actually supports it; Debug stays LTO-free for fast iteration.
if(ECLIPSE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _eclipse_ipo_ok OUTPUT _eclipse_ipo_msg)
    if(_eclipse_ipo_ok)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)
        message(STATUS "LTO enabled for optimized builds")
    else()
        message(STATUS "LTO requested but unsupported: ${_eclipse_ipo_msg}")
    endif()
endif()

add_library(eclipse_warnings INTERFACE)
target_compile_options(eclipse_warnings INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wconversion
    -Wsign-conversion
    -Wnull-dereference
    -Wdouble-promotion
    -Wformat=2)
if(ECLIPSE_WERROR)
    target_compile_options(eclipse_warnings INTERFACE -Werror)
endif()

add_library(eclipse_arch INTERFACE)
if(ECLIPSE_NATIVE_ARCH)
    target_compile_options(eclipse_arch INTERFACE -march=native)
endif()
if(ECLIPSE_SANITIZERS)
    target_compile_options(eclipse_arch INTERFACE
        $<$<CONFIG:Debug>:-fsanitize=address,undefined -fno-omit-frame-pointer>)
    target_link_options(eclipse_arch INTERFACE
        $<$<CONFIG:Debug>:-fsanitize=address,undefined>)
endif()

# Profile-guided optimization (two stages, driven by scripts/pgo_build.sh):
#   ECLIPSE_PGO=generate -> instrument the binary; running it emits .profraw
#   ECLIPSE_PGO=use      -> optimize using the merged profile at ECLIPSE_PGO_DATA
# Like LTO this only changes speed, not results (no -ffast-math; integer-SIMD
# eval). The `use` mode degrades gracefully to a normal build if the profile
# file is absent, so a stray `cmake --build` can never break on a missing
# profile. OFF (default) builds exactly as before.
set(ECLIPSE_PGO "OFF" CACHE STRING "PGO mode: OFF, generate, or use")
set_property(CACHE ECLIPSE_PGO PROPERTY STRINGS OFF generate use)
set(ECLIPSE_PGO_DATA "${CMAKE_BINARY_DIR}/eclipse.profdata"
    CACHE FILEPATH "Merged PGO profile data consumed by ECLIPSE_PGO=use")
if(ECLIPSE_PGO STREQUAL "generate")
    set(_pgo_raw_dir "${CMAKE_BINARY_DIR}/pgo-raw")
    target_compile_options(eclipse_arch INTERFACE -fprofile-generate=${_pgo_raw_dir})
    target_link_options(eclipse_arch INTERFACE -fprofile-generate=${_pgo_raw_dir})
    message(STATUS "PGO: instrumented build (raw profiles -> ${_pgo_raw_dir})")
elseif(ECLIPSE_PGO STREQUAL "use")
    if(EXISTS "${ECLIPSE_PGO_DATA}")
        target_compile_options(eclipse_arch INTERFACE
            -fprofile-use=${ECLIPSE_PGO_DATA}
            -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
        target_link_options(eclipse_arch INTERFACE -fprofile-use=${ECLIPSE_PGO_DATA})
        message(STATUS "PGO: optimized build using ${ECLIPSE_PGO_DATA}")
    else()
        message(WARNING "PGO use requested but ${ECLIPSE_PGO_DATA} is missing -- "
                        "building WITHOUT PGO. Run scripts/pgo_build.sh first.")
    endif()
endif()

# ONNX Runtime is only needed for the optional Lc0 policy net (UCI PolicyFile +
# PolicyMode onnx). The default search uses NNUE-derived priors and never touches
# it, so it is optional:
#   AUTO (default): use it if found (ONNXRUNTIME_ROOT, else Homebrew), else build without
#   ON:  require it        OFF: never use it (portable release binaries)
set(ECLIPSE_ONNX "AUTO" CACHE STRING "Lc0 ONNX policy support: AUTO, ON or OFF")
set_property(CACHE ECLIPSE_ONNX PROPERTY STRINGS AUTO ON OFF)
set(ECLIPSE_HAVE_ONNX OFF)
if(NOT ECLIPSE_ONNX STREQUAL "OFF")
    # Locate via Homebrew so this works on both Intel (/usr/local) and Apple
    # Silicon (/opt/homebrew) Macs. A caller-provided ONNXRUNTIME_ROOT wins.
    if(NOT ONNXRUNTIME_ROOT)
        execute_process(
            COMMAND brew --prefix onnxruntime
            OUTPUT_VARIABLE ONNXRUNTIME_ROOT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _eclipse_onnx_result
            ERROR_QUIET)
        if(NOT _eclipse_onnx_result EQUAL 0)
            set(ONNXRUNTIME_ROOT "")
        endif()
    endif()
    if(ONNXRUNTIME_ROOT AND IS_DIRECTORY "${ONNXRUNTIME_ROOT}/include/onnxruntime")
        set(ECLIPSE_HAVE_ONNX ON)
        include_directories(${ONNXRUNTIME_ROOT}/include/onnxruntime)
        link_directories(${ONNXRUNTIME_ROOT}/lib)
        message(STATUS "ONNX Runtime: ${ONNXRUNTIME_ROOT} (Lc0 policy support on)")
    elseif(ECLIPSE_ONNX STREQUAL "ON")
        message(FATAL_ERROR
            "ECLIPSE_ONNX=ON but onnxruntime was not found. Install it with "
            "`brew install onnxruntime` or pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime.")
    else()
        message(STATUS "ONNX Runtime not found: building without Lc0 policy support "
                       "(not used by default; the engine plays the same)")
    endif()
endif()

# Portable builds for releases: ECLIPSE_NATIVE_ARCH=OFF plus ECLIPSE_ARCH, e.g.
# x86-64-v3 (AVX2), x86-64-v2 (any x86-64 from ~2009), or empty for the
# compiler default. Ignored when ECLIPSE_NATIVE_ARCH is ON.
set(ECLIPSE_ARCH "" CACHE STRING "-march value when ECLIPSE_NATIVE_ARCH=OFF")
if(NOT ECLIPSE_NATIVE_ARCH AND ECLIPSE_ARCH)
    target_compile_options(eclipse_arch INTERFACE -march=${ECLIPSE_ARCH})
endif()

# Self-contained binaries (no C++ runtime DLLs / libstdc++ version issues).
option(ECLIPSE_STATIC_RUNTIME "Link the C++ runtime statically (release binaries)" OFF)
if(ECLIPSE_STATIC_RUNTIME)
    if(WIN32)
        target_link_options(eclipse_arch INTERFACE -static)
    elseif(NOT APPLE)
        target_link_options(eclipse_arch INTERFACE -static-libstdc++ -static-libgcc)
    endif()
endif()

add_subdirectory(src)

if(ECLIPSE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

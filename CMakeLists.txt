cmake_minimum_required(VERSION 3.24)
project(weight_xray LANGUAGES C CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(WXRAY_NATIVE_ARCH "Compile with host-specific -mcpu=native / -march=native" OFF)

find_package(Threads REQUIRED)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module QUIET)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module Development.SABIModule QUIET)
if(NOT Python_FOUND)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
endif()

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(PC_ZSTD QUIET libzstd)
    pkg_check_modules(PC_LZ4 QUIET liblz4)
endif()

# Locate Homebrew / system static or shared zstd & lz4 (static libzstd.a exposes raw HUF_* and FSE_* symbols)
set(HOMEBREW_PREFIX "/opt/homebrew")
find_path(ZSTD_INCLUDE_DIR NAMES zstd.h
    HINTS ${PC_ZSTD_INCLUDE_DIRS} "${HOMEBREW_PREFIX}/include" /usr/local/include REQUIRED)
find_path(ZDICT_INCLUDE_DIR NAMES zdict.h
    HINTS "${ZSTD_INCLUDE_DIR}" ${PC_ZSTD_INCLUDE_DIRS} "${HOMEBREW_PREFIX}/include" /usr/local/include REQUIRED)
find_path(LZ4_INCLUDE_DIR NAMES lz4.h
    HINTS ${PC_LZ4_INCLUDE_DIRS} "${HOMEBREW_PREFIX}/include" /usr/local/include REQUIRED)
find_path(LZ4HC_INCLUDE_DIR NAMES lz4hc.h
    HINTS "${LZ4_INCLUDE_DIR}" ${PC_LZ4_INCLUDE_DIRS} "${HOMEBREW_PREFIX}/include" /usr/local/include REQUIRED)

if(APPLE)
    find_library(ZSTD_STATIC_LIB NAMES libzstd.a
        HINTS ${PC_ZSTD_LIBRARY_DIRS} "${HOMEBREW_PREFIX}/lib" /usr/local/lib REQUIRED)
    find_library(LZ4_LIB NAMES liblz4.a lz4
        HINTS ${PC_LZ4_LIBRARY_DIRS} "${HOMEBREW_PREFIX}/lib" /usr/local/lib REQUIRED)
    set(ZSTD_LINK_LIBS "${ZSTD_STATIC_LIB}")
else()
    # On ELF Linux, system libzstd.a may contain non-fPIC relocations against stderr in zdict.o/cover.o,
    # while libzstd.so exports ZSTD_* and ZDICT_* (-fPIC) and hides raw HUF_*/FSE_*.
    # Linking libzstd.so BEFORE libzstd.a resolves ZSTD_*/ZDICT_* dynamically and pulls ONLY pure
    # PIC-clean HUF_*/FSE_* object files from libzstd.a!
    find_library(ZSTD_SHARED_LIB NAMES zstd
        HINTS ${PC_ZSTD_LIBRARY_DIRS} /usr/local/lib)
    find_library(ZSTD_STATIC_LIB NAMES libzstd.a
        HINTS ${PC_ZSTD_LIBRARY_DIRS} /usr/local/lib REQUIRED)
    find_library(LZ4_LIB NAMES lz4 liblz4.a
        HINTS ${PC_LZ4_LIBRARY_DIRS} /usr/local/lib REQUIRED)
    set(ZSTD_LINK_LIBS)
    if(ZSTD_SHARED_LIB)
        list(APPEND ZSTD_LINK_LIBS "${ZSTD_SHARED_LIB}")
    endif()
    if(ZSTD_STATIC_LIB AND NOT ZSTD_STATIC_LIB STREQUAL ZSTD_SHARED_LIB)
        list(APPEND ZSTD_LINK_LIBS "${ZSTD_STATIC_LIB}")
    endif()
endif()

set(WXRAY_SOURCES
    csrc/bindings.cpp
    csrc/core/mmap_arena.cpp
    csrc/core/thread_pool.cpp
    csrc/core/sha256.cpp
    csrc/probes/p1_p2_p3.cpp
    csrc/probes/p4_spatial.cpp
    csrc/probes/p5_coupling.cpp
    csrc/probes/p6_consensus.cpp
    csrc/probes/p7_codecs.cpp
    csrc/probes/p8_quant_advisor.cpp
    csrc/sim/sim_engine.cpp
    csrc/harness/neon_runner.cpp
)

if(APPLE)
    list(APPEND WXRAY_SOURCES csrc/harness/metal_runner.mm)
endif()

if(TARGET Python::SABIModule)
    nanobind_add_module(_wxray_core STABLE_ABI ${WXRAY_SOURCES})
else()
    nanobind_add_module(_wxray_core ${WXRAY_SOURCES})
endif()

target_include_directories(_wxray_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${ZSTD_INCLUDE_DIR}"
    "${ZDICT_INCLUDE_DIR}"
    "${LZ4_INCLUDE_DIR}"
    "${LZ4HC_INCLUDE_DIR}"
)

if(WXRAY_NATIVE_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_compile_options(_wxray_core PRIVATE -O3 -mcpu=native -fno-math-errno)
    else()
        target_compile_options(_wxray_core PRIVATE -O3 -march=native -fno-math-errno)
    endif()
else()
    target_compile_options(_wxray_core PRIVATE -O3 -fno-math-errno)
endif()

target_link_libraries(_wxray_core PRIVATE
    ${ZSTD_LINK_LIBS}
    "${LZ4_LIB}"
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(UNIX AND NOT APPLE)
    # Hide symbols imported from static archives (libzstd.a) so internal HUF_*/FSE_*
    # relocations resolve locally inside _wxray_core.so and never pollute the host Python process.
    target_link_options(_wxray_core PRIVATE "-Wl,--exclude-libs,ALL")
endif()

if(APPLE)
    target_compile_options(_wxray_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(_wxray_core PRIVATE
        compression
        "-framework Foundation"
        "-framework Metal"
    )
endif()

install(TARGETS _wxray_core LIBRARY DESTINATION weight_xray)

cmake_minimum_required(VERSION 3.18)
project(seqwin LANGUAGES CXX)

option(SEQWIN_BUILD_TESTS "Build Seqwin C++ tests" OFF)
option(SEQWIN_BUILD_PYTHON "Build the Seqwin Python bindings" OFF)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

# Fetch and build zlib from source for internal use only.
# Seqwin links zlib statically into the Python extension, so users do not need
# a separate zlib installation at build or runtime.
include(FetchContent)
set(ZLIB_BUILD_SHARED OFF CACHE BOOL "Build zlib shared library" FORCE)
set(ZLIB_BUILD_STATIC ON CACHE BOOL "Build zlib static library" FORCE)
set(ZLIB_BUILD_TESTING OFF CACHE BOOL "Build zlib tests" FORCE)
set(ZLIB_INSTALL OFF CACHE BOOL "Install zlib upstream artifacts" FORCE)
set(SEQWIN_ZLIB_VERSION 1.4)
set(SEQWIN_ZLIB_SHA256 02dd159783677a749c04adbdd02b55b8a2bcc7e054f51b76b549199a916ad584)
FetchContent_Declare(
    zlib
    URL
        "https://zlib.net/zlib-${SEQWIN_ZLIB_VERSION}.tar.gz"
        "https://zlib.net/fossils/zlib-${SEQWIN_ZLIB_VERSION}.tar.gz"
        "https://github.com/madler/zlib/releases/download/v${SEQWIN_ZLIB_VERSION}/zlib-${SEQWIN_ZLIB_VERSION}.tar.gz"
    URL_HASH SHA256=${SEQWIN_ZLIB_SHA256}
    TIMEOUT 60
)
FetchContent_MakeAvailable(zlib)

include(CheckIPOSupported)
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    check_ipo_supported(RESULT seqwin_ipo_supported LANGUAGES CXX)

    # Disable pybind11's automatic LTO flags and use CMake's IPO settings.
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

    if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ${seqwin_ipo_supported})
    endif()

    if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ${seqwin_ipo_supported})
    endif()
endif()

add_library(seqwin_core STATIC
    src/seqwin/build.cpp
    src/seqwin/build_worker_graph.cpp
    src/seqwin/merge_worker_graphs.cpp
    src/seqwin/validate_graph.cpp
    src/seqwin/extract.cpp
    src/seqwin/query_internals.cpp
    src/seqwin/query.cpp
    src/utils/fasta_reader.cpp
    src/utils/logging.cpp
    vendor/nthash/src/kmer.cpp
)
add_library(seqwin::core ALIAS seqwin_core)

target_include_directories(seqwin_core PUBLIC include PRIVATE src vendor)
target_compile_features(seqwin_core PUBLIC cxx_std_20)
target_link_libraries(seqwin_core PRIVATE ZLIB::ZLIBSTATIC Threads::Threads)
set_target_properties(seqwin_core PROPERTIES CXX_VISIBILITY_PRESET hidden)

if(SEQWIN_BUILD_TESTS)
    enable_testing()

    set(SEQWIN_CATCH2_VERSION 3.8.1)
    set(SEQWIN_CATCH2_SHA256 18b3f70ac80fccc340d8c6ff0f339b2ae64944782f8d2fca2bd705cf47cadb79)
    FetchContent_Declare(
        Catch2
        URL "https://github.com/catchorg/Catch2/archive/refs/tags/v${SEQWIN_CATCH2_VERSION}.tar.gz"
        URL_HASH SHA256=${SEQWIN_CATCH2_SHA256}
        TIMEOUT 60
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(seqwin_tests
        tests/test_graph.cpp
        tests/test_build.cpp
        tests/test_query.cpp
        tests/test_pipeline.cpp
        tests/test_radix_sort.cpp
    )
    set_source_files_properties(tests/test_radix_sort.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(seqwin_tests PRIVATE seqwin::core Catch2::Catch2WithMain ZLIB::ZLIBSTATIC)

    include(Catch)
    catch_discover_tests(seqwin_tests)
endif()

if(SEQWIN_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_native
        python/bindings/python_graph.cpp
        python/bindings/python_classes.cpp
        python/bindings/python_bindings.cpp
    )
    target_include_directories(_native PRIVATE src python)
    target_link_libraries(_native PRIVATE seqwin::core)
    target_compile_definitions(_native PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES)

    install(TARGETS _native
        LIBRARY DESTINATION seqwin/core
        RUNTIME DESTINATION seqwin/core
        ARCHIVE DESTINATION seqwin/core
    )
endif()

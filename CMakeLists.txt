cmake_minimum_required(VERSION 3.16)
project(PacketAnalyzer VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================
# Include directories (shared by all targets)
# ============================================================
include_directories(${CMAKE_SOURCE_DIR}/include)

# ============================================================
# Shared source files used by DPI targets
# ============================================================
set(DPI_COMMON_SOURCES
    src/pcap_reader.cpp
    src/packet_parser.cpp
    src/sni_extractor.cpp
    src/types.cpp
    src/connection_tracker.cpp
    src/rule_manager.cpp
    src/dpi_engine.cpp
    src/fast_path.cpp
    src/load_balancer.cpp
    src/flow_exporter.cpp
)

# ============================================================
# Target 1: packet_analyzer
# Simple packet viewer
# Usage: ./packet_analyzer capture.pcap [max_packets]
# ============================================================
add_executable(packet_analyzer
    src/main.cpp
    src/pcap_reader.cpp
    src/packet_parser.cpp
)

# ============================================================
# Target 2: dpi_working
# Single-threaded DPI engine
# Usage: ./dpi_working input.pcap output.pcap
# ============================================================
add_executable(dpi_working
    src/main_working.cpp
    ${DPI_COMMON_SOURCES}
)

# ============================================================
# Target 3: dpi_engine
# Multi-threaded DPI engine with LB -> FP pipeline
# Usage: ./dpi_engine input.pcap output.pcap [--block-app YouTube] [--lbs 2] [--fps 2]
# ============================================================
add_executable(dpi_engine
    src/main_dpi.cpp
    ${DPI_COMMON_SOURCES}
)

# ============================================================
# Target 4: dpi_mt
# Self-contained multi-threaded version
# Usage: ./dpi_mt input.pcap output.pcap
# ============================================================
add_executable(dpi_mt
    src/dpi_mt.cpp
    src/pcap_reader.cpp
    src/packet_parser.cpp
    src/sni_extractor.cpp
    src/types.cpp
)

# ============================================================
# Platform-specific settings
# ============================================================
if(APPLE)
    target_compile_definitions(packet_analyzer PRIVATE PLATFORM_MACOS)
    target_compile_definitions(dpi_engine      PRIVATE PLATFORM_MACOS)
    target_compile_definitions(dpi_working     PRIVATE PLATFORM_MACOS)
    target_compile_definitions(dpi_mt          PRIVATE PLATFORM_MACOS)
endif()

# Link threads (required for multi-threaded targets)
find_package(Threads REQUIRED)
target_link_libraries(dpi_engine  Threads::Threads)
target_link_libraries(dpi_working Threads::Threads)
target_link_libraries(dpi_mt      Threads::Threads)

# ============================================================
# Google Test setup
# ============================================================
include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK   ON  CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

enable_testing()

# ============================================================
# Test executable
# ============================================================
add_executable(run_tests
    tests/test_packet_parser.cpp
    tests/test_sni_extractor.cpp
    src/pcap_reader.cpp
    src/packet_parser.cpp
    src/sni_extractor.cpp
    src/types.cpp
)

target_include_directories(run_tests PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${gtest_SOURCE_DIR}/include
)
target_link_libraries(run_tests GTest::gtest_main GTest::gmock)

include(GoogleTest)
gtest_discover_tests(run_tests)
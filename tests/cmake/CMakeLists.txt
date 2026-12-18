# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST cvcuda_test_cuda_architecture_policy)
configure_file(
    test_cuda_architecture_policy.py
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST}"
    COPYONLY
)

set(CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST_DATA_DIR
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
)
file(MAKE_DIRECTORY "${CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST_DATA_DIR}")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/CUDAArchitecturePolicy.cmake"
    "${CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST_DATA_DIR}/CUDAArchitecturePolicy.cmake"
    COPYONLY
)

install(
    FILES "${CMAKE_SOURCE_DIR}/cmake/CUDAArchitecturePolicy.cmake"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
    COMPONENT tests
)

nvcv_add_test(
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_CUDA_ARCHITECTURE_POLICY_TEST}"
    cmake
)

set(CVCUDA_HOST_COMPILER_POLICY_TEST cvcuda_test_host_compiler_policy)
configure_file(
    test_host_compiler_policy.py
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_HOST_COMPILER_POLICY_TEST}"
    COPYONLY
)

set(CVCUDA_HOST_COMPILER_POLICY_TEST_DATA_DIR
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
)
file(MAKE_DIRECTORY "${CVCUDA_HOST_COMPILER_POLICY_TEST_DATA_DIR}")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/HostCompilerPolicy.cmake"
    "${CVCUDA_HOST_COMPILER_POLICY_TEST_DATA_DIR}/HostCompilerPolicy.cmake"
    COPYONLY
)

install(
    FILES "${CMAKE_SOURCE_DIR}/cmake/HostCompilerPolicy.cmake"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
    COMPONENT tests
)

nvcv_add_test(
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_HOST_COMPILER_POLICY_TEST}"
    cmake
)

set(CVCUDA_PACKAGE_CONFIG_TEST cvcuda_test_package_config)
configure_file(
    test_package_config.py
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_PACKAGE_CONFIG_TEST}"
    @ONLY
)

nvcv_add_test(
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_PACKAGE_CONFIG_TEST}"
    cmake
)

# Sanitizer flag contract for cmake/ConfigCompiler.cmake. Source-level
# check (no compiler/GPU needed) so it runs in the Sanitize tar test itself.
set(CVCUDA_SANITIZER_FLAGS_TEST cvcuda_test_sanitizer_flags)
configure_file(
    test_sanitizer_flags.py
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_SANITIZER_FLAGS_TEST}"
    COPYONLY
)

set(CVCUDA_SANITIZER_FLAGS_TEST_DATA_DIR
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
)
file(MAKE_DIRECTORY "${CVCUDA_SANITIZER_FLAGS_TEST_DATA_DIR}")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/ConfigCompiler.cmake"
    "${CVCUDA_SANITIZER_FLAGS_TEST_DATA_DIR}/ConfigCompiler.cmake"
    COPYONLY
)

install(
    FILES "${CMAKE_SOURCE_DIR}/cmake/ConfigCompiler.cmake"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
    COMPONENT tests
)

nvcv_add_test(
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_SANITIZER_FLAGS_TEST}"
    cmake
)

# Old-glibc symbol pins that keep the wheels at manylinux_2_17. Source-level
# check; the symbol list ships next to ConfigCompiler.cmake.
set(CVCUDA_COMPAT_SYMBOLS_TEST cvcuda_test_compat_symbols)
configure_file(
    test_compat_symbols.py
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_COMPAT_SYMBOLS_TEST}"
    COPYONLY
)
configure_file(
    "${CMAKE_SOURCE_DIR}/src/nvcv/util/compat_symbols.txt"
    "${CVCUDA_SANITIZER_FLAGS_TEST_DATA_DIR}/compat_symbols.txt"
    COPYONLY
)
install(
    FILES "${CMAKE_SOURCE_DIR}/src/nvcv/util/compat_symbols.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/cvcuda/tests/cmake"
    COMPONENT tests
)
nvcv_add_test(
    "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${CVCUDA_COMPAT_SYMBOLS_TEST}"
    cmake
)

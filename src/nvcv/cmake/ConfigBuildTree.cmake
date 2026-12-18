# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(CMAKE_DEBUG_POSTFIX "_d")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# PIC must be enabled if building a shared lib
if(NVCV_BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE on)
else()
    set(BUILD_SHARED_LIBS OFF)
endif()

include(GNUInstallDirs)

# CMake derives CMAKE_LIBRARY_ARCHITECTURE from the compiler's implicit link directories. GCC on the
# RHEL-based manylinux images yields none (plain lib/) and Debian toolchains yield the multiarch
# tuple, but the prebuilt LLVM toolchain reports its own target triple (x86_64-unknown-linux-gnu),
# which would move the installed libraries and CMake package files to a directory no consumer
# searches. Map such a triple back to what the host's GCC would give.
if(CMAKE_LIBRARY_ARCHITECTURE MATCHES "-unknown-")
    string(REPLACE "-unknown" "" _nvcv_multiarch "${CMAKE_LIBRARY_ARCHITECTURE}")
    if(IS_DIRECTORY "/usr/lib/${_nvcv_multiarch}")
        set(CMAKE_LIBRARY_ARCHITECTURE "${_nvcv_multiarch}")
    else()
        set(CMAKE_LIBRARY_ARCHITECTURE "")
    endif()
    unset(_nvcv_multiarch)
endif()

set(CMAKE_INSTALL_LIBDIR "lib/${CMAKE_LIBRARY_ARCHITECTURE}")
set(CMAKE_INSTALL_RPATH ${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR})

# Executables try to find libnvvpi library relative to themselves.
set(CMAKE_BUILD_RPATH_USE_ORIGIN true)

# Whether assert dumps expose code
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(DEFAULT_EXPOSE_CODE OFF)
else()
    set(DEFAULT_EXPOSE_CODE ON)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|x64)$")
    set(ARCH_X86_64 ON)
else()
    set(ARCH_X86_64 OFF)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64)$")
    set(ARCH_AARCH64 ON)
else()
    set(ARCH_AARCH64 OFF)
endif()

# Ensure at least one supported architecture is detected
if(NOT ARCH_X86_64 AND NOT ARCH_AARCH64)
    message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}. "
                        "CV-CUDA only supports x86_64 and aarch64 architectures.")
endif()

# Platform detection
if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    set(PLATFORM_IS_LINUX ON)
elseif(CMAKE_SYSTEM_NAME MATCHES "QNX")
    set(PLATFORM_IS_LINUX OFF)
else()
    set(PLATFORM_IS_LINUX OFF)
endif()

include(CMakeDependentOption)

option(EXPOSE_CODE "Expose in resulting binaries parts of our code" ${DEFAULT_EXPOSE_CODE})
option(WARNINGS_AS_ERRORS "Treat compilation warnings as errors" OFF)
cmake_dependent_option(ENABLE_COMPAT_OLD_GLIBC "Generates binaries that work with old distros, with old glibc" ON "NOT ARCH_AARCH64" OFF)
cmake_dependent_option(ENABLE_QNX "Enable QNX support" OFF "ARCH_AARCH64" OFF)

if(ENABLE_QNX)
    set(PLATFORM_IS_QNX ON)
else()
    set(PLATFORM_IS_QNX OFF)
endif()

# Needed to get cuda version
find_package(CUDAToolkit REQUIRED)

# Are we inside a git repo and it has submodules enabled?
if(EXISTS ${CMAKE_SOURCE_DIR}/.git AND EXISTS ${CMAKE_SOURCE_DIR}/.gitmodules)
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/.git/modules)
        message(FATAL_ERROR "git submodules not initialized. Did you forget to run 'git submodule update --init'?")
    endif()
endif()

if(PLATFORM_IS_LINUX)
    set(NVCV_SYSTEM_NAME "${CMAKE_SYSTEM_PROCESSOR}-linux")
elseif(PLATFORM_IS_QNX)
    set(NVCV_SYSTEM_NAME "${CMAKE_SYSTEM_PROCESSOR}-qnx")
else()
    message(FATAL_ERROR "Unsupported platform: ${CMAKE_SYSTEM_NAME}. "
                        "CV-CUDA only supports Linux and QNX platforms.")
endif()

set(NVCV_BUILD_SUFFIX "cuda${CUDAToolkit_VERSION_MAJOR}-${NVCV_SYSTEM_NAME}")

function(setup_dso target version)
    string(REGEX MATCHALL "[0-9]+" version_list "${version}")
    list(GET version_list 0 VERSION_MAJOR)
    list(GET version_list 1 VERSION_MINOR)
    list(GET version_list 2 VERSION_PATCH)

    set_target_properties(${target} PROPERTIES
        VERSION "${VERSION_MAJOR}.${VERSION_MINOR}.${VERSION_PATCH}"
        SOVERSION "${VERSION_MAJOR}"
    )

    # Reduce executable size ==========================

    # Configure the library linker to remove unused code
    target_link_options(${target} PRIVATE -Wl,--exclude-libs,ALL -Wl,--gc-sections -Wl,--as-needed)
    # Clang links its sanitizer runtimes only into executables: an instrumented shared library leaves
    # the __asan_*/__ubsan_* symbols to the executable that loads it, so it cannot demand
    # --no-undefined. GCC links the runtimes into the library and keeps the check.
    if(NOT (ENABLE_SANITIZER AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
        target_link_options(${target} PRIVATE -Wl,--no-undefined)
    endif()
    # Put each function and it's data into separate linker sections
    target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections)

    if(PLATFORM_IS_QNX)
        # For QNX, explicitly link libc++ as the C++ Standard Library and Math library
        target_link_libraries(${target} PRIVATE
            c++
            m
        )
    else()
        # Link with static C/C++ libs
        target_link_libraries(${target} PRIVATE
            -static-libstdc++
            -static-libgcc
        )
    endif()

    #   Configure symbol visibility ---------------------------------------------
    set_target_properties(${target} PROPERTIES VISIBILITY_INLINES_HIDDEN on
                                               C_VISIBILITY_PRESET hidden
                                               CXX_VISIBILITY_PRESET hidden
                                               CUDA_VISIBILITY_PRESET hidden)
endfunction()

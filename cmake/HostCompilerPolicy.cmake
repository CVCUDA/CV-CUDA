# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

include_guard(GLOBAL)

# cvcuda_select_host_compiler(): default to the unversioned clang/clang++ pair
# on PATH only when the user named no host compiler at all. Empty CC/CXX or
# an empty CMAKE_TOOLCHAIN_FILE env count as unset (matching CMake); any
# non-empty cache, toolchain-file, or env hint is deferred to CMake's native
# resolution, so a partial override does not force a mismatched pair here.
macro(cvcuda_select_host_compiler)
    if(NOT DEFINED CMAKE_C_COMPILER
       AND NOT DEFINED CMAKE_CXX_COMPILER
       AND NOT DEFINED CMAKE_TOOLCHAIN_FILE
       AND "$ENV{CMAKE_TOOLCHAIN_FILE}" STREQUAL ""
       AND "$ENV{CC}" STREQUAL ""
       AND "$ENV{CXX}" STREQUAL "")
        find_program(_cvcuda_hcp_cc NAMES clang)
        find_program(_cvcuda_hcp_cxx NAMES clang++)
        if(NOT _cvcuda_hcp_cc OR NOT _cvcuda_hcp_cxx)
            message(FATAL_ERROR
                "CV-CUDA defaults the host compiler to the unversioned "
                "clang/clang++ pair on PATH, but one or both were not found. "
                "Install clang/clang++ (the Docker images ship them), or name a "
                "host compiler explicitly via CC/CXX, "
                "-DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER, or a "
                "CMAKE_TOOLCHAIN_FILE.")
        endif()
        set(CMAKE_C_COMPILER "${_cvcuda_hcp_cc}"
            CACHE FILEPATH "C compiler (CV-CUDA default clang)" FORCE)
        set(CMAKE_CXX_COMPILER "${_cvcuda_hcp_cxx}"
            CACHE FILEPATH "C++ compiler (CV-CUDA default clang)" FORCE)
        unset(_cvcuda_hcp_cc)
        unset(_cvcuda_hcp_cxx)
        unset(_cvcuda_hcp_cc CACHE)
        unset(_cvcuda_hcp_cxx CACHE)
    endif()
endmacro()

# cvcuda_set_cuda_host_compiler(): align NVCC's host compiler (-ccbin) with the
# selected C++ compiler unless the user set CMAKE_CUDA_HOST_COMPILER or a
# non-empty CUDAHOSTCXX env (empty is treated as unset, matching CMake).
macro(cvcuda_set_cuda_host_compiler)
    if("$ENV{CUDAHOSTCXX}" STREQUAL "" AND NOT CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif()
endmacro()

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

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO} -O3 -ggdb")
set(CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO} -O3 -ggdb")

# Use new behavior (CMake 3.20+) for Ninja DEPFILES generators
cmake_policy(SET CMP0116 NEW)

if(WARNINGS_AS_ERRORS)
    set(C_WARNING_ERROR_FLAG "-Werror")
    set(CUDA_WARNING_ERROR_FLAG "-Werror all-warnings")
endif()

# Match warning setup with GVS
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # clang has no -Wredundant-decls, and spells the typedef warning in the singular.
    set(C_WARNING_FLAGS "-Wall -Wno-unknown-pragmas -Wpointer-arith -Wmissing-declarations -Wmultichar -Wno-unused-local-typedef -Wunused")
else()
    set(C_WARNING_FLAGS "-Wall -Wno-unknown-pragmas -Wpointer-arith -Wmissing-declarations -Wredundant-decls -Wmultichar -Wno-unused-local-typedefs -Wunused")
endif()

# let the compiler help us marking virtual functions with override
set(CXX_WARNING_FLAGS "-Wsuggest-override")

# This is a bogus warning, safe to ignore.
set(CUDA_WARNING_FLAGS "-Wno-tautological-compare")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${C_WARNING_ERROR_FLAG} ${C_WARNING_FLAGS} ${CXX_WARNING_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${C_WARNING_ERROR_FLAG} ${C_WARNING_FLAGS}")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CUDA_WARNING_ERROR_FLAG} ${C_WARNING_FLAGS} ${CXX_WARNING_FLAGS} ${CUDA_WARNING_FLAGS}")

# CUDA 12.2-12.3 host-side half arithmetic uses type punning that is unsafe
# under strict aliasing, and can return incorrect values on aarch64.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.4)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-strict-aliasing")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-fno-strict-aliasing")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 10.0)
    message(FATAL_ERROR "Must use gcc>=10.0 to compile CV-CUDA, you're using ${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}")
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT LTO_SUPPORTED)

# The prebuilt LLVM on the manylinux builder images ships no LLVMgold.so, so ld.bfd cannot link
# Clang's LTO bitcode. Its bundled ld.lld can, and without LTO the Python bindings' per-call
# overhead is 10-25% higher than with the GCC-built wheels. check_ipo_supported() does not pass
# linker flags to its test project, so probe the lld link directly.
if(NOT LTO_SUPPORTED AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Resolve the tools through the compiler: the images' clang wrappers live outside the LLVM bin
    # directory, so CMake's own search misses llvm-ar, which LTO needs for static archives.
    foreach(tool ld.lld llvm-ar llvm-ranlib)
        string(MAKE_C_IDENTIFIER "${tool}" _tool_var)
        execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" -print-prog-name=${tool}
            OUTPUT_VARIABLE CVCUDA_CLANG_${_tool_var}
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
    endforeach()
    set(_llvm_tools_found ON)
    foreach(path "${CVCUDA_CLANG_ld_lld}" "${CVCUDA_CLANG_llvm_ar}" "${CVCUDA_CLANG_llvm_ranlib}")
        if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}")
            set(_llvm_tools_found OFF)
        endif()
    endforeach()
    if(_llvm_tools_found)
        set(_lld_lto_probe "${CMAKE_BINARY_DIR}/CMakeFiles/cvcuda_lld_lto_probe.cpp")
        file(WRITE "${_lld_lto_probe}" "int probe(int x) { return x + 1; }\nint main() { return probe(-1); }\n")
        try_compile(CVCUDA_LLD_LTO_WORKS "${CMAKE_BINARY_DIR}/CMakeFiles/cvcuda_lld_lto_probe"
            SOURCES "${_lld_lto_probe}"
            COMPILE_DEFINITIONS -flto=thin
            LINK_OPTIONS -fuse-ld=lld -flto=thin)
        if(CVCUDA_LLD_LTO_WORKS)
            foreach(kind EXE SHARED MODULE)
                string(APPEND CMAKE_${kind}_LINKER_FLAGS " -fuse-ld=lld")
            endforeach()
            # CMake's Clang module baked the missing archiver into these rules at project().
            foreach(lang C CXX)
                if(NOT CMAKE_${lang}_COMPILER_AR OR NOT CMAKE_${lang}_COMPILER_RANLIB)
                    set(CMAKE_${lang}_ARCHIVE_CREATE_IPO "\"${CVCUDA_CLANG_llvm_ar}\" cr <TARGET> <LINK_FLAGS> <OBJECTS>")
                    set(CMAKE_${lang}_ARCHIVE_APPEND_IPO "\"${CVCUDA_CLANG_llvm_ar}\" r <TARGET> <LINK_FLAGS> <OBJECTS>")
                    set(CMAKE_${lang}_ARCHIVE_FINISH_IPO "\"${CVCUDA_CLANG_llvm_ranlib}\" <TARGET>")
                endif()
            endforeach()
            set(LTO_SUPPORTED ON)
            message(STATUS "LTO: linking with ${CVCUDA_CLANG_ld_lld}, the default linker cannot load Clang's LTO plugin")
        endif()
    endif()
endif()

if(LTO_SUPPORTED)
    set(LTO_ENABLED ON)
else()
    set(LTO_ENABLED OFF)
endif()

# LLVM 14 sizes the ThinLTO backend pool from the physical-core count, which it can only read on
# x86 Linux. On aarch64 that falls back to a single thread, so every LTO link ran 10-20x slower than
# on x86 and the ARM builds took ~3.5x longer than with GCC. "all" uses every hardware thread.
if(LTO_SUPPORTED AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    foreach(lang C CXX)
        list(APPEND CMAKE_${lang}_LINK_OPTIONS_IPO -flto-jobs=all)
    endforeach()
endif()

# Set IPO globally so every target — including tests that link src/'s static
# archives — participates in the same LTO build graph.  Previously this was
# set only in src/CMakeLists.txt; with Clang that scope bug causes a link
# failure because Clang emits pure bitcode (-flto=thin), not fat objects, so
# a non-LTO consumer link sees only bitcode archive members and ld.bfd rejects
# them.  GCC fat objects masked the same scoping bug silently.  Enabling IPO
# globally is the correct fix regardless of compiler. Under Clang,
# tests/CMakeLists.txt compiles the test sources natively again and keeps only
# their links LTO-capable, so ccache still covers the tests' code generation.
# The nvcv_util_symver -fno-lto gcc<10 carve-out (src/nvcv/util/CMakeLists.txt)
# is preserved: its guard condition (GNU AND < 10) cannot be triggered by any
# supported CI image, and the interface-level -fno-lto on that INTERFACE library
# is narrower than any directory-level setting.
if(LTO_ENABLED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION on)
endif()

if(ENABLE_SANITIZER)
    set(COMPILER_SANITIZER_FLAGS
        -fsanitize=address
        -fsanitize-address-use-after-scope
        -fsanitize=leak
        -fsanitize=undefined
        -fno-sanitize-recover=all
        -DENABLE_SANITIZER)

    # -static-libasan/-static-liblsan/-static-libubsan are GCC-only link flags.
    # Clang does not recognize them ("error: unknown argument '-static-liblsan';
    # did you mean '-static-libsan'?") and already links its sanitizer runtimes
    # statically by default, so they are neither accepted nor needed under Clang.
    # Keep them for GCC, where they avoid a runtime dependency on the libasan6 /
    # libubsan1 shared libraries (see cmake/InstallNVCVLib.cmake).
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        list(APPEND COMPILER_SANITIZER_FLAGS
            # not properly supported, see https://gcc.gnu.org/bugzilla/show_bug.cgi?id=64234
            #-static-libasan
            -static-liblsan
            -static-libubsan)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Clang's -fsanitize=undefined also enables the enum check, which GCC's does not have.
        # The C API takes enums from callers as plain integers and validates them at runtime,
        # and the tests pass out-of-range values on purpose, so that check would flag the
        # validation itself. Keep UBSan coverage equal to the GCC sanitize build.
        list(APPEND COMPILER_SANITIZER_FLAGS -fno-sanitize=enum)
    endif()

    string(REPLACE ";" " " COMPILER_SANITIZER_FLAGS "${COMPILER_SANITIZER_FLAGS}" )

    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COMPILER_SANITIZER_FLAGS}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COMPILER_SANITIZER_FLAGS}")
endif()

if(BUILD_TESTS OR BUILD_TESTS_CPP OR BUILD_TESTS_WHEELS OR BUILD_TESTS_PYTHON)
    # Set up the compilers we'll use to check public API compatibility

    # Are they already specified?
    if(PUBLIC_API_COMPILERS)
        # Use them
        set(candidate_compilers ${PUBLIC_API_COMPILERS})
    else()
        # If not, by default, we'll try these.
        set(candidate_compilers gcc-11 gcc-10 clang-11 clang-14)
    endif()

    unset(valid_compilers)
    set(at_least_one_compiler_found OFF)

    foreach(comp ${candidate_compilers})
        string(MAKE_C_IDENTIFIER "${comp}" comp_str)
        string(TOUPPER "${comp_str}" COMP_STR)

        find_program(COMPILER_EXEC_${COMP_STR} ${comp})
        if(COMPILER_EXEC_${COMP_STR})
            list(APPEND valid_compilers ${comp})
            set(at_least_one_compiler_found ON)
        else()
            if(PUBLIC_API_COMPILERS)
                message(FATAL_ERROR "Compiler '${comp}' not found")
            endif()
        endif()
    endforeach()

    if(NOT at_least_one_compiler_found)
        foreach(comp ${candidate_compilers})
            message(WARNING "Compiler '${comp}' not found, skipping public API checks for it")
        endforeach()
    endif()

    set(PUBLIC_API_COMPILERS "${valid_compilers}")
endif()

function(add_header_compat_test)
    cmake_parse_arguments(ARG "" "TARGET;SOURCE;DEPENDS;STANDARD" "HEADERS" ${ARGN})

    if(NOT ARG_TARGET)
        message(FATAL_ERROR "TARGET must be specified")
    endif()

    if(NOT ARG_SOURCE)
        message(FATAL_ERROR "SOURCE must be specified")
    endif()

    if(NOT ARG_DEPENDS)
        message(FATAL_ERROR "DEPENDS must be specified")
    endif()

    if(NOT ARG_STANDARD)
        message(FATAL_ERROR "STANDARD must be specified")
    endif()

    unset(ALL_HEADERS)
    foreach(hdr ${ARG_HEADERS})
        set(ALL_HEADERS "${ALL_HEADERS}#include <${hdr}>\n")
    endforeach()

    # We compile and link the source twice in order to
    # test if headers included from multiple sources causes
    # link errors (multiple definitions). It must not.
    configure_file(${ARG_SOURCE}.in a_${ARG_SOURCE})
    configure_file(${ARG_SOURCE}.in b_${ARG_SOURCE})

    if(${ARG_SOURCE} MATCHES "\.c$")
        set(lang_flag -x c)
    elseif(${ARG_SOURCE} MATCHES "\.cpp$" OR ${ARG_SOURCE} MATCHES "\.cxx$")
        set(lang_flag -x c++)
    else()
        message(FATAL_ERROR "Can't deduce language of '${ARG_SOURCE}'")
    endif()

    unset(${ARG_TARGET}_files)

    foreach(comp ${PUBLIC_API_COMPILERS})
        string(MAKE_C_IDENTIFIER "${comp}" comp_str)
        string(TOUPPER "${comp_str}" COMP_STR)
        if(COMPILER_EXEC_${COMP_STR})
            if(WARNINGS_AS_ERRORS)
                set(extra_flags "-Werror")
            else()
                unset(extra_flags)
            endif()
            set(inc_paths
                "$<FILTER:$<TARGET_GENEX_EVAL:${ARG_DEPENDS},$<TARGET_PROPERTY:${ARG_DEPENDS},INTERFACE_INCLUDE_DIRECTORIES>>,EXCLUDE,'^ *$'>")

            set(bindir ${CMAKE_CURRENT_BINARY_DIR}/${ARG_TARGET}/${comp_str})
            file(MAKE_DIRECTORY ${bindir})

            add_custom_command(OUTPUT ${bindir}/${ARG_SOURCE}.d
                COMMAND ${COMPILER_EXEC_${COMP_STR}} ${CMAKE_CURRENT_BINARY_DIR}/a_${ARG_SOURCE} -M -MT ${bindir}/${ARG_SOURCE}.so -MF ${bindir}/${ARG_SOURCE}.d
                        "-I$<JOIN:${inc_paths},;-I>"
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/a_${ARG_SOURCE}
                COMMAND_EXPAND_LISTS
            )
            add_custom_command(OUTPUT ${bindir}/${ARG_SOURCE}.so
                COMMAND ${COMPILER_EXEC_${COMP_STR}}
                        ${lang_flag}
                        -o ${bindir}/${ARG_SOURCE}.so
                        ${extra_flags}
                        -std=${ARG_STANDARD}
                        -Wall -Wextra
                        -fPIC -shared
                        "-I$<JOIN:${inc_paths},;-I>"
                        ${CMAKE_CURRENT_BINARY_DIR}/a_${ARG_SOURCE}
                        ${CMAKE_CURRENT_BINARY_DIR}/b_${ARG_SOURCE}
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/a_${ARG_SOURCE} ${CMAKE_CURRENT_BINARY_DIR}/b_${ARG_SOURCE} ${bindir}/${ARG_SOURCE}.d
                DEPFILE ${bindir}/${ARG_SOURCE}.d
                COMMAND_EXPAND_LISTS
            )
            list(APPEND ${ARG_TARGET}_files ${bindir}/${ARG_SOURCE}.so)
        endif()
    endforeach()

    if(${ARG_TARGET}_files)
        add_custom_target(${ARG_TARGET} ALL DEPENDS ${${ARG_TARGET}_files})
    endif()
endfunction()

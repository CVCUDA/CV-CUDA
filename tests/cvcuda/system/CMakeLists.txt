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

# system core -------------------------------------------------

set(CVCUDA_TEST_SOURCES
    TestOpDebayer.cpp
    TestOpLUT.cpp
    TestOpAlphaComposite.cpp
    TestOpPaste.cpp
    TestOpElastic.cpp
    TestOpMerge.cpp
    TestOpSplit.cpp
    TestOpTvResize.cpp
    TestOpTvResizeIndex.cu
    TestOpConstantCoverage.cpp
    TestCAPIEnum.cpp
    TestCAPIEnum.c
    TestTypes.cpp
    TestOpJpegCompressionDistortion.cpp
    TestOpAdjustHue.cpp
    TestOpAdjustSaturation.cpp
    TestOpAdjustSharpness.cpp
    TestOpAdjustContrast.cpp
    TestOpInvert.cpp
    TestOpSolarize.cpp
    TestOpPosterize.cpp
    TestOpAutoContrast.cpp
    TestOpPairwiseMatcher.cpp
    TestOpStack.cpp
    TestOpLabel.cpp
    TestOpHistogramEq.cpp
    TestOpAdvCvtColor.cpp
    TestOpMinMaxLoc.cpp
    TestOpHistogram.cpp
    TestOpMinAreaRect.cpp
    TestOpMinMaxLoc.cpp
    TestOpBrightnessContrast.cpp
    TestOpColorTwist.cpp
    FlipUtils.cpp
    ConvUtils.cpp
    CvtColorUtils.cpp
    ResizeUtils.cpp
    TestUtils.cpp
    TestOpNonMaximumSuppression.cpp
    TestOpReformat.cpp
    TestOpReformatForwardRGB.cpp
    TestOpResize.cpp
    TestOpCustomCrop.cpp
    TestOpNormalize.cpp
    TestOpPadAndStack.cpp
    TestOpConvertTo.cpp
    TestOpConvertToLifetime.cpp
    TestOpCopyMakeBorder.cpp
    TestOpCenterCrop.cpp
    TestOpRotate.cpp
    TestOpLaplacian.cpp
    TestOpGaussian.cpp
    TestOpErase.cpp
    TestOpAverageBlur.cpp
    TestOpConv2D.cpp
    TestOpMedianBlur.cpp
    TestOpMorphology.cpp
    TestOpCvtColor.cpp
    TestOpCvtColorValidation.cu
    TestOpWarpAffine.cpp
    TestOpBilateralFilter.cpp
    TestOpJointBilateralFilter.cpp
    TestOpWarpPerspective.cpp
    TestOpWarpPerspectiveAlignment.cpp
    TestOpWarpPerspectiveCubicGold.cpp
    TestOpComposite.cpp
    TestOpChannelReorder.cpp
    TestOpFlip.cpp
    TestOpGammaContrast.cpp
    TestOpPillowResize.cpp
    TestOpThreshold.cpp
    TestOpAdaptiveThreshold.cpp
    TestOpRandomResizedCrop.cpp
    TestOpGaussianNoise.cpp
    GaussianNoiseUtils.cu
    TestOpInpaint.cpp
    TestOpFindHomography.cpp
    TestOpHQResize.cpp
    TestOpHQResizeLoad.cu
    TestOpOSD.cpp
    TestOsdMemory.cpp
    TestOpBndBox.cpp
    TestOpBoxBlur.cpp
    TestOpCLAHE.cpp
    TestOperatorWrapperCopy.cpp
)

set(CVCUDA_SMOKE_TEST_SOURCES
    TestOpBndBox_Smoke.cpp
    TestOpBoxBlur_Smoke.cpp
)

# Test files that require C++20 (use floating-point values as template non-type parameters)
# These are incompatible with GCC-10 which doesn't fully support NTTPs for floating-point types
set(CVCUDA_TEST_SOURCES_CPP20
    TestOpResizeCropConvertReformat.cpp
    TestOpRemap.cpp
    TestOpCropFlipNormalizeReformat.cpp
    TestOpSIFT.cpp
)

# Build smoke tests unconditionally - they work on all compilers
add_executable(cvcuda_test_system_smoke ${CVCUDA_SMOKE_TEST_SOURCES})

target_link_libraries(cvcuda_test_system_smoke
    PUBLIC
        cvcuda
        nvcv_test_common_system
)

nvcv_add_test(cvcuda_test_system_smoke cvcuda cpp)

# Include C++20-requiring tests only if compiler supports them (see tests/CMakeLists.txt)
if(NVCV_TESTS_CXX20_NTTP)
    list(APPEND CVCUDA_TEST_SOURCES ${CVCUDA_TEST_SOURCES_CPP20})
endif()

add_executable(cvcuda_test_system ${CVCUDA_TEST_SOURCES})

# The Elastic gold reference reproduces torch's rounding step by step; a contracted mul+add would fuse two.
set_source_files_properties(TestOpElastic.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

# CLAHE spells required FMAs with std::fma; its coordinate products must round separately.
set_source_files_properties(TestOpCLAHE.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_link_libraries(cvcuda_test_system
    PUBLIC
        cvcuda
        nvcv_test_common_system
    PRIVATE
        CUDA::cuda_driver
)

if(NOT NVCV_TESTS_CXX20_NTTP)
    message(STATUS "${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}: Building cvcuda_test_system without C++20 NTTP tests.")
endif()

nvcv_add_test(cvcuda_test_system cvcuda cpp)

if(UNIX)
    add_executable(cvcuda_test_resize_prefix TestResizePrefix.cpp)
    target_link_libraries(cvcuda_test_resize_prefix
        PRIVATE cvcuda nvcv_test_common_system CUDA::cudart ${CMAKE_DL_LIBS})
    target_link_options(cvcuda_test_resize_prefix PRIVATE -rdynamic)
    nvcv_add_test(cvcuda_test_resize_prefix cvcuda cpp)
endif()

set(HQRESIZE_LANE_REFERENCE "${CMAKE_CURRENT_BINARY_DIR}/hqresize-lane-reference.bin")
if(UNIX)
    configure_file(RunHQResizeEnvTests.sh.in
                   "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/cvcuda_test_system_hqresize_env"
                   @ONLY)
    nvcv_add_test("${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/cvcuda_test_system_hqresize_env" cvcuda cpp)
else()
    add_test(NAME cvcuda_test_system_hqresize_env
        COMMAND ${CMAKE_COMMAND}
            -DTEST_EXECUTABLE=$<TARGET_FILE:cvcuda_test_system>
            -DREFERENCE_FILE=${HQRESIZE_LANE_REFERENCE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/RunHQResizeEnvTests.cmake)
    set_tests_properties(cvcuda_test_system_hqresize_env PROPERTIES TIMEOUT 620)
endif()

# header compatibility tests ---------------------------------------------

get_target_property(CVCUDA_SOURCE_DIR cvcuda SOURCE_DIR)

# Gather C headers
file(GLOB_RECURSE CAPI_HEADERS RELATIVE "${CVCUDA_SOURCE_DIR}/include" CONFIGURE_DEPENDS "${CVCUDA_SOURCE_DIR}/include/*.h")
add_header_compat_test(TARGET cvcuda_test_capi_header_compat
                       SOURCE TestAPI.c
                       STANDARD c11
                       DEPENDS cvcuda
                       HEADERS ${CAPI_HEADERS})

# Gather C++ headers
file(GLOB_RECURSE CXXAPI_HEADERS RELATIVE "${CVCUDA_SOURCE_DIR}/include" CONFIGURE_DEPENDS "${CVCUDA_SOURCE_DIR}/include/*.hpp")
# remove optools files, they are c++17
list(FILTER CXXAPI_HEADERS EXCLUDE REGEX "cuda_tools/")

add_header_compat_test(TARGET cvcuda_test_cxxapi_header_compat
                       SOURCE TestAPI.cpp
                       STANDARD c++11
                       DEPENDS cvcuda
                       HEADERS ${CXXAPI_HEADERS})

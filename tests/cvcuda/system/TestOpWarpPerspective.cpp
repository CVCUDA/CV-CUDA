/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Definitions.hpp"
#include "HalfTestUtils.hpp"
#include "PlanarParityUtils.hpp"

#include <common/BorderUtils.hpp>
#include <common/ValueTests.hpp>
#include <cvcuda/OpWarpPerspective.hpp>
#include <cvcuda/cuda_tools/TypeTraits.hpp>
#include <cvcuda/cuda_tools/math/LinAlg.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorDataAccess.hpp>

#include <array>
#include <cmath>
#include <map>
#include <random>
#include <string_view>
#include <type_traits>

namespace cuda = nvcv::cuda;
namespace test = nvcv::test;

// #define DBG_WARP_PERSPECTIVE 1

static void printVec([[maybe_unused]] const std::vector<uint8_t> &vec, [[maybe_unused]] int height,
                     [[maybe_unused]] int rowStride, [[maybe_unused]] int bytesPerPixel,
                     [[maybe_unused]] std::string_view name)
{
#if DBG_WARP_PERSPECTIVE
    for (int i = 0; i < bytesPerPixel; i++)
    {
        std::cout << "\nPrint " << name << " for channel: " << i << std::endl;

        for (int k = 0; k < height; k++)
        {
            for (int j = 0; j < static_cast<int>(rowStride / bytesPerPixel); j++)
            {
                printf("%4d, ", static_cast<int>(vec[k * rowStride + j * bytesPerPixel + i]));
            }
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;
#endif
}

// Strides are in T elements (identical to bytes for the uint8 suite); the F16 suite runs the
// reference with T=float on the widened half input.
template<typename T>
struct PerspectiveSource
{
    const T       *ptr;
    nvcv::Size2D   size;
    int            rowStride;
    int            elementsPerPixel;
    NVCVBorderType borderMode;
    float4         borderVal;
};

struct WarpPerspectiveGoldParams
{
    int                             dstRowStride;
    nvcv::Size2D                    dstSize;
    int                             srcRowStride;
    nvcv::Size2D                    srcSize;
    nvcv::ImageFormat               fmt;
    const NVCVPerspectiveTransform &transMatrix;
    int                             flags;
    NVCVBorderType                  borderMode;
    float4                          borderVal;
};

template<typename T>
static T getPixelForPerspectiveTransform(const PerspectiveSource<T> &src, const int y, const int x, int k)
{
    const int width  = src.size.w;
    const int height = src.size.h;
    int2      coord  = {x, y};
    int2      size   = {width, height};
    if (src.borderMode == NVCV_BORDER_CONSTANT)
    {
        return (x >= 0 && x < width && y >= 0 && y < height) ? src.ptr[y * src.rowStride + x * src.elementsPerPixel + k]
                                                             : static_cast<T>(cuda::GetElement(src.borderVal, k));
    }
    else if (src.borderMode == NVCV_BORDER_REPLICATE)
    {
        test::ReplicateBorderIndex(coord, size);
        return src.ptr[coord.y * src.rowStride + coord.x * src.elementsPerPixel + k];
    }
    else if (src.borderMode == NVCV_BORDER_REFLECT)
    {
        test::ReflectBorderIndex(coord, size);
        return src.ptr[coord.y * src.rowStride + coord.x * src.elementsPerPixel + k];
    }
    else if (src.borderMode == NVCV_BORDER_REFLECT101)
    {
        test::Reflect101BorderIndex(coord, size);
        return src.ptr[coord.y * src.rowStride + coord.x * src.elementsPerPixel + k];
    }
    else if (src.borderMode == NVCV_BORDER_WRAP)
    {
        test::WrapBorderIndex(coord, size);
        return src.ptr[coord.y * src.rowStride + coord.x * src.elementsPerPixel + k];
    }
    else
    {
        return 0;
    }
}

inline float calcBicubicCoeff(float x_)
{
    float x = std::abs(x_);
    if (x <= 1.0f)
    {
        return x * x * (1.5f * x - 2.5f) + 1.0f;
    }
    else if (x < 2.0f)
    {
        return x * (x * (-0.5f * x + 2.5f) - 4.0f) + 2.0f;
    }
    else
    {
        return 0.0f;
    }
}

template<typename T>
inline T clampU8(float value)
{
    // Floating-point destinations keep the interpolated value: the CUDA kernel only rounds and
    // saturates integer element types (the FP32/F16 gold paths reuse this template with T=float).
    if constexpr (std::is_floating_point_v<T>)
    {
        return value;
    }
    const float rounded = std::rint(value);
    if (rounded < 0.0f)
    {
        return static_cast<T>(0);
    }
    if (rounded > 255.0f)
    {
        return static_cast<T>(255);
    }
    return static_cast<T>(rounded);
}

template<typename T>
static void StoreLinearPixel(T *dstPtr, int dstBase, const PerspectiveSource<T> &src, float src_x, float src_y)
{
    const auto x1 = static_cast<int>(std::floor(src_x));
    const auto y1 = static_cast<int>(std::floor(src_y));

    const int x2 = x1 + 1;
    const int y2 = y1 + 1;

    for (int k = 0; k < src.elementsPerPixel; k++)
    {
        // Match InterpolationWrap's left-associated tap product and the device FMA used to
        // accumulate it, so the CPU oracle can remain bit-exact.
        float out = 0;

        T srcReg = getPixelForPerspectiveTransform(src, y1, x1, k);
        out = std::fma(static_cast<float>(srcReg) * (static_cast<float>(x2) - src_x), static_cast<float>(y2) - src_y,
                       out);

        srcReg = getPixelForPerspectiveTransform(src, y1, x2, k);
        out    = std::fma(static_cast<float>(srcReg) * (src_x - static_cast<float>(x1)), static_cast<float>(y2) - src_y,
                          out);

        srcReg = getPixelForPerspectiveTransform(src, y2, x1, k);
        out    = std::fma(static_cast<float>(srcReg) * (static_cast<float>(x2) - src_x), src_y - static_cast<float>(y1),
                          out);

        srcReg = getPixelForPerspectiveTransform(src, y2, x2, k);
        out    = std::fma(static_cast<float>(srcReg) * (src_x - static_cast<float>(x1)), src_y - static_cast<float>(y1),
                          out);

        dstPtr[dstBase + k] = clampU8<T>(out);
    }
}

template<typename T>
static void StoreNearestPixel(T *dstPtr, int dstBase, const PerspectiveSource<T> &src, float src_x, float src_y)
{
    const auto x1 = static_cast<int>(std::floor(src_x + .5f));
    const auto y1 = static_cast<int>(std::floor(src_y + .5f));

    for (int k = 0; k < src.elementsPerPixel; k++)
    {
        dstPtr[dstBase + k] = getPixelForPerspectiveTransform(src, y1, x1, k);
    }
}

template<typename T>
static void StoreCubicPixel(T *dstPtr, int dstBase, const PerspectiveSource<T> &src, float src_x, float src_y)
{
    const auto xmin = static_cast<int>(std::ceil(src_x - 2.0f));
    const auto xmax = static_cast<int>(std::floor(src_x + 2.0f));

    const auto ymin = static_cast<int>(std::ceil(src_y - 2.0f));
    const auto ymax = static_cast<int>(std::floor(src_y + 2.0f));

    for (int k = 0; k < src.elementsPerPixel; k++)
    {
        float sum  = 0;
        float wsum = 0;

        for (int cy = ymin; cy <= ymax; cy += 1)
        {
            for (int cx = xmin; cx <= xmax; cx += 1)
            {
                const float w = calcBicubicCoeff(src_x - static_cast<float>(cx))
                              * calcBicubicCoeff(src_y - static_cast<float>(cy));
                T srcReg = getPixelForPerspectiveTransform(src, cy, cx, k);
                sum += w * static_cast<float>(srcReg);
                wsum += w;
            }
        }

        dstPtr[dstBase + k] = clampU8<T>(wsum == 0.0f ? 0.0f : sum / wsum);
    }
}

template<typename T>
static void WarpPerspectiveGold(std::vector<T> &hDst, const std::vector<T> &hSrc,
                                const WarpPerspectiveGoldParams &params)
{
    assert(params.fmt.numPlanes() == 1);

    PerspectiveSource<T> src{hSrc.data(),       params.srcSize,  params.srcRowStride, params.fmt.numChannels(),
                             params.borderMode, params.borderVal};

    T        *dstPtr           = hDst.data();
    const int elementsPerPixel = src.elementsPerPixel;
    const int interpolation    = params.flags & NVCV_INTERP_MAX;

    NVCVPerspectiveTransform finalTransformMatrix;

    if (!(params.flags & NVCV_WARP_INVERSE_MAP))
    {
        cuda::math::Matrix<float, 3, 3> tempMatrixForInverse;

        tempMatrixForInverse[0][0] = params.transMatrix[0];
        tempMatrixForInverse[0][1] = params.transMatrix[1];
        tempMatrixForInverse[0][2] = params.transMatrix[2];
        tempMatrixForInverse[1][0] = params.transMatrix[3];
        tempMatrixForInverse[1][1] = params.transMatrix[4];
        tempMatrixForInverse[1][2] = params.transMatrix[5];
        tempMatrixForInverse[2][0] = params.transMatrix[6];
        tempMatrixForInverse[2][1] = params.transMatrix[7];
        tempMatrixForInverse[2][2] = params.transMatrix[8];

        cuda::math::inv_inplace(tempMatrixForInverse);

        finalTransformMatrix[0] = tempMatrixForInverse[0][0];
        finalTransformMatrix[1] = tempMatrixForInverse[0][1];
        finalTransformMatrix[2] = tempMatrixForInverse[0][2];
        finalTransformMatrix[3] = tempMatrixForInverse[1][0];
        finalTransformMatrix[4] = tempMatrixForInverse[1][1];
        finalTransformMatrix[5] = tempMatrixForInverse[1][2];
        finalTransformMatrix[6] = tempMatrixForInverse[2][0];
        finalTransformMatrix[7] = tempMatrixForInverse[2][1];
        finalTransformMatrix[8] = tempMatrixForInverse[2][2];
    }
    else
    {
        for (int i = 0; i < 9; i++)
        {
            finalTransformMatrix[i] = params.transMatrix[i];
        }
    }

    for (int dst_y = 0; dst_y < params.dstSize.h; dst_y++)
    {
        for (int dst_x = 0; dst_x < params.dstSize.w; dst_x++)
        {
            const auto dstX = static_cast<float>(dst_x);
            const auto dstY = static_cast<float>(dst_y);

            // Mirror PerspectiveTransform::calcCoord exactly, fusion included. The kernel pins
            // the established row to __fmaf_rn(fx, c0, fy * c1) + c2.
            const float coeff
                = 1.0f
                / (std::fma(dstX, finalTransformMatrix[6], dstY * finalTransformMatrix[7]) + finalTransformMatrix[8]);
            const float src_x
                = coeff
                * (std::fma(dstX, finalTransformMatrix[0], dstY * finalTransformMatrix[1]) + finalTransformMatrix[2]);
            const float src_y
                = coeff
                * (std::fma(dstX, finalTransformMatrix[3], dstY * finalTransformMatrix[4]) + finalTransformMatrix[5]);

            if (interpolation == NVCV_INTERP_LINEAR)
            {
                StoreLinearPixel(dstPtr, dst_y * params.dstRowStride + dst_x * elementsPerPixel, src, src_x, src_y);
            }
            else if (interpolation == NVCV_INTERP_NEAREST)
            {
                StoreNearestPixel(dstPtr, dst_y * params.dstRowStride + dst_x * elementsPerPixel, src, src_x, src_y);
            }
            else if (interpolation == NVCV_INTERP_CUBIC)
            {
                StoreCubicPixel(dstPtr, dst_y * params.dstRowStride + dst_x * elementsPerPixel, src, src_x, src_y);
            }
            else
            {
                return;
            }
        }
    }
}

// Non-trivial projection matrices use the four input image corners and map them
// to scaled output-image corner positions.

const std::map<std::vector<int>, std::vector<std::vector<float>>> mapOfTransformationMatrix = {
    {{5, 4, 5, 4},
     {{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.5f, 2.0f, 1.0f, 0.75f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.50f, 0.47f, 0.00f, -0.13f, 1.14f, 0.52f, -0.14f, 0.14f, 1.00f}}},
    {{5, 4, 6, 8},
     {{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.5f, 2.0f, 1.0f, 0.75f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.60f, 0.56f, 0.00f, -0.26f, 2.28f, 1.04f, -0.14f, 0.14f, 1.00f}}},
    {{7, 8, 4, 5},
     {{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.5f, 2.0f, 1.0f, 0.75f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
     {0.27f, 0.16f, 0.00f, -0.11f, 0.61f, 0.65f, -0.09f, 0.06f, 1.00f}}}
};

// clang-format off
NVCV_TEST_SUITE_P(OpWarpPerspective, test::ValueList<int, int, int, int, float, float, float, float, float, float, float, float, float, NVCVInterpolationType, NVCVBorderType, float, float, float, float, int, bool>
{
    // srcWidth, srcHeight, dstWidth, dstHeight,     transformation_matrix,                                         interpolation,              borderType,  borderValue, batchSize, inverse
    // vary transformation matrix and border type
    {         5,         4,        5,         4,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to larger image
    {         5,         4,        6,         8,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to smaller image
    {         7,         8,        4,         5,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_NEAREST,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_NEAREST,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},

    //------------------ LINEAR INTERP ------------------//
    // vary transformation matrix and border type
    {         5,         4,        5,         4,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,      0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,      0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,      0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,      0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,      0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to larger image
    {         5,         4,        6,         8,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to smaller image
    {         7,         8,        4,         5,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5, 0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00,      NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5, 0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00,      NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5, 0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00,      NVCV_INTERP_LINEAR,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5, 0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00,      NVCV_INTERP_LINEAR,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5, 0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00,      NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},

    //------------------ CUBIC INTERP ------------------//
    // vary transformation matrix and border type
    {         5,         4,        5,         4,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        5,         4,    0.50, 0.47, 0.00, -0.13, 1.14, 0.52, -0.14, 0.14, 1.00,   NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to larger image
    {         5,         4,        6,         8,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         5,         4,        6,         8,      0.60, 0.56, 0.00, -0.26, 2.28, 1.04, -0.14, 0.14, 1.00, NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},


    // change output size to smaller image
    {         7,         8,        4,         5,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, false},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, false},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, false},

    // change output size to smaller image
    {         7,         8,        4,         5,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,          1, 0, 1, 0, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,          1, 2, 1, 2, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, true},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, true},
 // {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         4, true},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,  NVCV_BORDER_REFLECT101,   1, 2, 3, 4,         4, true},
 // {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT,   1, 2, 3, 4,         4, true},
    {         7,         8,        4,         5,      0.27, 0.16, 0.00, -0.11, 0.61, 0.65, -0.09, 0.06, 1.00, NVCV_INTERP_CUBIC,        NVCV_BORDER_WRAP,   1, 2, 3, 4,         4, true},

    // Widths past one block's worth of output. TensorWarpXUnroll<I>() outputs per thread
    // are strided by blockDim.x (32), so for the unrolled modes a thread writes at dstX0,
    // +32, +64 and +96; every other width in this suite is under 32, which guards all but
    // the first iteration off and leaves the unrolled coordinate math uncompared against
    // the gold. 100 exercises all four with a ragged tail and 128 an exact multiple -- but
    // both fit one block (grid.x = ceil(w / 128) = 1), so 300 is here to drive blockIdx.x
    // past zero and exercise the block-origin arithmetic the unroll multiplies. 129 is the
    // narrowest tail: block 1 keeps a single live column at dstX = 128 and guards the other
    // three lanes off entirely, where 100, 128 and 300 leave tails of 4, 32 and 12 columns and
    // never take the guard on fewer than four.
    //
    // The height is 27, deliberately not a multiple of blockDim.y (kBlock / 4 == 8). grid.y then
    // covers 32 rows, so in the last block dstY 24 through 26 do the work and dstY 27 through 31
    // take the unrolled kernel's `dstY >= dstSize.y` early return -- divergently, within one
    // block. Small rows elsewhere already reach that return; what no row reached before is
    // taking it while also driving the unroll lanes and blockIdx.x past zero, because every
    // wide row here was 24 high, an exact multiple of 8. Keep these heights off multiples of 8.
    {        64,        48,      100,        27,          1, 0, 0, 0, 1, 0, 0, 0, 1,                           NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, false},
    {        64,        48,      100,        27,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                           NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, false},
    {        64,        48,      100,        27,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                           NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         2, false},
    {        64,        48,      128,        27,          1, 0, 0, 0, 1, 0, 0, 0, 1,                          NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, false},
    {        64,        48,      100,        27,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                           NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      300,        27,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                           NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, false},
    {        64,        48,      300,        27,     0.5, 2, 1, 0.75, 1, 2, 0, 0, 1,                          NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         2, false},

    // The rows above are affine (c6 = c7 = 0) and, once inverted, reach only 4-13% of the
    // destination in bounds -- lanes 0 and 1 of the unroll, block 0 only. Past that both
    // gold and kernel return border and agree whatever the unrolled coordinate math does.
    // These are genuinely projective (the divisor runs 1.000 to 1.351 across width 300) and
    // sample in bounds at every destination pixel, across every live unroll lane and with
    // blockIdx.x past zero, so they are what actually compares interpolated taps.
    {        64,        48,      100,        27, 0.45f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,      NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      128,        27, 0.36f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,      NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         2, true},
    {        64,        48,      128,        27, 0.36f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,     NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      129,        27, 0.36f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,      NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      129,        27, 0.36f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,     NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      300,        27, 0.18f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,      NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT,   1, 2, 3, 4,         2, true},
    {        64,        48,      300,        27, 0.18f, 0.1f, 0.5f, 0.05f, 0.5f, 1.f, 0.001f, 0.002f, 1.f,     NVCV_INTERP_NEAREST,   NVCV_BORDER_REPLICATE,   1, 2, 3, 4,         2, true},
});

// clang-format on

TEST_P(OpWarpPerspective, tensor_correct_output)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int srcWidth  = GetParamValue<0>();
    int srcHeight = GetParamValue<1>();
    int dstWidth  = GetParamValue<2>();
    int dstHeight = GetParamValue<3>();

    NVCVPerspectiveTransform transMatrix;
    transMatrix[0] = GetParamValue<4>();
    transMatrix[1] = GetParamValue<5>();
    transMatrix[2] = GetParamValue<6>();
    transMatrix[3] = GetParamValue<7>();
    transMatrix[4] = GetParamValue<8>();
    transMatrix[5] = GetParamValue<9>();
    transMatrix[6] = GetParamValue<10>();
    transMatrix[7] = GetParamValue<11>();
    transMatrix[8] = GetParamValue<12>();

    NVCVInterpolationType interpolation = GetParamValue<13>();

    NVCVBorderType borderMode = GetParamValue<14>();

    const float4 borderValue = {GetParamValue<15>(), GetParamValue<16>(), GetParamValue<17>(), GetParamValue<18>()};

    int numberOfImages = GetParamValue<19>();

    bool inverseMap = GetParamValue<20>();

    const nvcv::ImageFormat fmt           = nvcv::FMT_RGBA8;
    const int               bytesPerPixel = 4;

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    // Generate input
    nvcv::Tensor imgSrc(numberOfImages, {srcWidth, srcHeight}, fmt);

    auto srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();

    ASSERT_NE(nullptr, srcData);

    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<uint8_t>> srcVec(numberOfImages);
    int                               srcVecRowStride = srcWidth * fmt.planePixelStrideBytes(0);

    std::default_random_engine randEng; // NOSONAR: test data only.

    for (int i = 0; i < numberOfImages; ++i)
    {
        std::uniform_int_distribution<uint8_t> rand(0, 255);

        srcVec[i].resize(srcHeight * srcVecRowStride);
        std::ranges::generate(srcVec[i], [&rand, &randEng]() { return rand(randEng); });

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i].data(), srcVecRowStride,
                               srcVecRowStride, // vec has no padding
                               srcHeight, cudaMemcpyHostToDevice));
    }

    // Generate test result
    nvcv::Tensor imgDst(numberOfImages, {dstWidth, dstHeight}, nvcv::FMT_RGBA8);

    cvcuda::WarpPerspective warpPerspectiveOp(0);
    EXPECT_NO_THROW(warpPerspectiveOp(stream, imgSrc, imgDst, transMatrix, flags, borderMode, borderValue));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // Check result
    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);

    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    int dstVecRowStride = dstWidth * fmt.planePixelStrideBytes(0);
    for (int i = 0; i < numberOfImages; ++i)
    {
        SCOPED_TRACE(i);

        std::vector<uint8_t> testVec(dstHeight * dstVecRowStride);

        // Copy output data to Host
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), dstVecRowStride, dstAccess->sampleData(i), dstAccess->rowStride(),
                               dstVecRowStride, // vec has no padding
                               dstHeight, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> goldVec(dstHeight * dstVecRowStride);
        std::ranges::generate(goldVec, []() { return 0; });

        // Generate gold result
        const WarpPerspectiveGoldParams goldParams{
            dstVecRowStride,
            {dstWidth, dstHeight},
            srcVecRowStride,
            {srcWidth, srcHeight},
            fmt,
            transMatrix,
            flags,
            borderMode,
            borderValue
        };
        WarpPerspectiveGold(goldVec, srcVec[i], goldParams);

        printVec(srcVec[i], srcHeight, srcVecRowStride, bytesPerPixel, "src vec");
        printVec(goldVec, dstHeight, dstVecRowStride, bytesPerPixel, "golden output");
        printVec(testVec, dstHeight, dstVecRowStride, bytesPerPixel, "warped output");

        EXPECT_EQ(goldVec, testVec);
    }
}

TEST_P(OpWarpPerspective, varshape_correct_output)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int srcWidth  = GetParamValue<0>();
    int srcHeight = GetParamValue<1>();
    int dstWidth  = GetParamValue<2>();
    int dstHeight = GetParamValue<3>();

    std::vector<float> transMatrix;
    transMatrix.resize(9);
    transMatrix[0] = GetParamValue<4>();
    transMatrix[1] = GetParamValue<5>();
    transMatrix[2] = GetParamValue<6>();
    transMatrix[3] = GetParamValue<7>();
    transMatrix[4] = GetParamValue<8>();
    transMatrix[5] = GetParamValue<9>();
    transMatrix[6] = GetParamValue<10>();
    transMatrix[7] = GetParamValue<11>();
    transMatrix[8] = GetParamValue<12>();

    NVCVInterpolationType interpolation = GetParamValue<13>();

    NVCVBorderType borderMode = GetParamValue<14>();

    const float4 borderValue = {GetParamValue<15>(), GetParamValue<16>(), GetParamValue<17>(), GetParamValue<18>()};

    int numberOfImages = GetParamValue<19>();

    bool inverseMap = GetParamValue<20>();

    const nvcv::ImageFormat fmt           = nvcv::FMT_RGBA8;
    const int               bytesPerPixel = 4;

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numberOfImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    auto         transMatrixTensorData = transMatrixTensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, transMatrixTensorData);

    auto transMatrixTensorDataAccess = nvcv::TensorDataAccessStrided::Create(*transMatrixTensorData);
    ASSERT_TRUE(transMatrixTensorDataAccess);

    // Create input and output
    std::default_random_engine    randEng; // NOSONAR: test data only.
    std::uniform_int_distribution rndInputDimsIndex(0, static_cast<int>(mapOfTransformationMatrix.size()) - 1);
    std::uniform_int_distribution rndTransformationMatrixIndex(0, 4);

    std::vector<nvcv::Image>        imgSrc;
    std::vector<nvcv::Image>        imgDst;
    std::vector<std::vector<float>> transMatrixHostVec;
    transMatrixHostVec.resize(numberOfImages);

    // List the keys from the map for easy access
    std::vector<std::vector<int>> keysOfMapOfTransformationMatrix;
    for (const auto &[key, transformationMatrices] : mapOfTransformationMatrix)
    {
        keysOfMapOfTransformationMatrix.push_back(key);
    }

    for (int i = 0; i < numberOfImages; ++i)
    {
        int tmpSrcWidth  = srcWidth;
        int tmpSrcHeight = srcHeight;

        int tmpDstWidth  = dstWidth;
        int tmpDstHeight = dstHeight;

        std::vector<float> tmpTransMatrix(transMatrix);

        int dictInputIndex          = rndInputDimsIndex(randEng);
        int dictTransformationIndex = rndTransformationMatrixIndex(randEng);

        const std::vector<int>   &key = keysOfMapOfTransformationMatrix[dictInputIndex];
        const std::vector<float> &chosenTransformationMatrix
            = mapOfTransformationMatrix.at(key)[dictTransformationIndex];
        if (i > 0)
        {
            tmpSrcWidth  = key[0];
            tmpSrcHeight = key[1];

            tmpDstWidth  = key[2];
            tmpDstHeight = key[3];

            tmpTransMatrix = chosenTransformationMatrix;
        }

        imgSrc.emplace_back(nvcv::Size2D{tmpSrcWidth, tmpSrcHeight}, fmt);

        imgDst.emplace_back(nvcv::Size2D{tmpDstWidth, tmpDstHeight}, fmt);

        transMatrixHostVec[i] = tmpTransMatrix;

        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2DAsync(transMatrixTensorDataAccess->sampleData(i),
                                    transMatrixTensorDataAccess->sampleStride(), transMatrixHostVec[i].data(),
                                    sizeof(float) * 9, sizeof(float) * 9, 1, cudaMemcpyHostToDevice, stream));
    }

    nvcv::ImageBatchVarShape batchSrc(numberOfImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::ImageBatchVarShape batchDst(numberOfImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    std::vector<std::vector<uint8_t>> srcVec(numberOfImages);
    std::vector<int>                  srcVecRowStride(numberOfImages);

    // Populate input
    for (int i = 0; i < numberOfImages; ++i)
    {
        const auto srcData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        assert(srcData->numPlanes() == 1);

        int currentSrcWidth  = srcData->plane(0).width;
        int currentSrcHeight = srcData->plane(0).height;

        int srcRowStride = currentSrcWidth * fmt.planePixelStrideBytes(0);

        srcVecRowStride[i] = srcRowStride;

        std::uniform_int_distribution<uint8_t> rand(0, 255);

        srcVec[i].resize(currentSrcHeight * srcRowStride);
        std::ranges::generate(srcVec[i], [&rand, &randEng]() { return rand(randEng); });

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVec[i].data(), srcRowStride,
                               srcRowStride, // vec has no padding
                               currentSrcHeight, cudaMemcpyHostToDevice));
    }

    // Generate test result
    cvcuda::WarpPerspective warpPerspectiveOp(numberOfImages);
    EXPECT_NO_THROW(warpPerspectiveOp(stream, batchSrc, batchDst, transMatrixTensor, flags, borderMode, borderValue));

    // Get test data back
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // Check test data against gold
    for (int i = 0; i < numberOfImages; ++i)
    {
        SCOPED_TRACE(i);

        const auto srcData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        assert(srcData->numPlanes() == 1);
        int currentSrcWidth  = srcData->plane(0).width;
        int currentSrcHeight = srcData->plane(0).height;

        const auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        assert(dstData->numPlanes() == 1);

        int currentDstWidth  = dstData->plane(0).width;
        int currentDstHeight = dstData->plane(0).height;

        int srcRowStride = currentSrcWidth * fmt.planePixelStrideBytes(0);
        int dstRowStride = currentDstWidth * fmt.planePixelStrideBytes(0);

        std::vector<uint8_t> testVec(currentDstHeight * dstRowStride);

        // Copy output data to Host
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), dstRowStride, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowStride, // vec has no padding
                               currentDstHeight, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> goldVec(currentDstHeight * dstRowStride);
        std::ranges::generate(goldVec, []() { return 0; });

        NVCVPerspectiveTransform transMatrixForGold;
        transMatrixForGold[0] = transMatrixHostVec[i][0];
        transMatrixForGold[1] = transMatrixHostVec[i][1];
        transMatrixForGold[2] = transMatrixHostVec[i][2];
        transMatrixForGold[3] = transMatrixHostVec[i][3];
        transMatrixForGold[4] = transMatrixHostVec[i][4];
        transMatrixForGold[5] = transMatrixHostVec[i][5];
        transMatrixForGold[6] = transMatrixHostVec[i][6];
        transMatrixForGold[7] = transMatrixHostVec[i][7];
        transMatrixForGold[8] = transMatrixHostVec[i][8];

        // Generate gold result
        const WarpPerspectiveGoldParams goldParams{
            dstRowStride, {currentDstWidth, currentDstHeight},
            srcRowStride, {currentSrcWidth, currentSrcHeight},
            fmt,          transMatrixForGold,
            flags,        borderMode,
            borderValue
        };
        WarpPerspectiveGold(goldVec, srcVec[i], goldParams);

        printVec(srcVec[i], currentSrcHeight, srcRowStride, bytesPerPixel, "src vec");
        printVec(goldVec, currentDstHeight, dstRowStride, bytesPerPixel, "golden output");
        printVec(testVec, currentDstHeight, dstRowStride, bytesPerPixel, "warped output");

        EXPECT_EQ(goldVec, testVec);
    }
}

// =============================================================================
// Planar (NCHW/CHW) layout support
//
// WarpPerspective samples every channel at the same transformed coordinate, so
// planar output must match the equivalent interleaved output bit-for-bit after
// re-interleaving. CONSTANT border uses a non-uniform border value to exercise
// per-channel border handling in the planar path.
// =============================================================================

namespace {

inline std::array<float, 9> PlanarPerspective()
{
    return {1.05f, 0.03f, 2.0f, -0.02f, 0.98f, 1.0f, 0.0008f, -0.0004f, 1.0f};
}

void RunPlanarParityTensorCase(nvcv::ImageFormat planarFmt, nvcv::ImageFormat interleavedFmt, int srcW, int srcH,
                               int dstW, int dstH, NVCVInterpolationType interp, NVCVBorderType borderMode,
                               int numImages)
{
    const std::array<float, 9> xform       = PlanarPerspective();
    const float4               borderValue = {13.f, 57.f, 101.f, 211.f};
    const int32_t              flags       = interp;

    test::planar::RunTensorParity(planarFmt, interleavedFmt, srcW, srcH, dstW, dstH, numImages,
                                  [xform, flags, borderMode, borderValue](cudaStream_t s, const nvcv::Tensor &src,
                                                                          const nvcv::Tensor &dst, nvcv::ImageFormat)
                                  {
                                      cvcuda::WarpPerspective op(0);
                                      EXPECT_NO_THROW(op(s, src, dst, xform.data(), flags, borderMode, borderValue));
                                  });
}

void RunPlanarParityVarShapeCase(nvcv::ImageFormat planarFmt, nvcv::ImageFormat interleavedFmt, int srcW, int srcH,
                                 int dstW, int dstH, NVCVInterpolationType interp, NVCVBorderType borderMode,
                                 int numImages)
{
    const std::array<float, 9> xform       = PlanarPerspective();
    const float4               borderValue = {13.f, 57.f, 101.f, 211.f};
    const int32_t              flags       = interp;

    nvcv::Tensor transMatrix(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    {
        auto data = transMatrix.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(data, nullptr);
        auto acc = nvcv::TensorDataAccessStrided::Create(*data);
        ASSERT_TRUE(acc);
        for (int i = 0; i < numImages; ++i)
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(acc->sampleData(i), acc->sampleStride(), xform.data(),
                                                sizeof(float) * 9, sizeof(float) * 9, 1, cudaMemcpyHostToDevice));
        }
    }

    test::planar::RunVarShapeParity(
        planarFmt, interleavedFmt, srcW, srcH, dstW, dstH, numImages,
        [&transMatrix, flags, borderMode, borderValue, numImages](
            cudaStream_t s, const nvcv::ImageBatchVarShape &src, const nvcv::ImageBatchVarShape &dst, nvcv::ImageFormat)
        {
            cvcuda::WarpPerspective op(numImages);
            EXPECT_NO_THROW(op(s, src, dst, transMatrix, flags, borderMode, borderValue));
        });
}

} // namespace

// Parameters: planarFmt, interleavedFmt, interpolation, borderMode, numImages, srcW, srcH, dstW, dstH
// clang-format off
NVCV_TEST_SUITE_P(OpWarpPerspectivePlanar,
    test::ValueList<nvcv::ImageFormat, nvcv::ImageFormat, NVCVInterpolationType, NVCVBorderType, int, int, int, int, int>{
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8, NVCV_INTERP_NEAREST,  NVCV_BORDER_CONSTANT,  2, 64, 48, 64, 48},
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8,  NVCV_INTERP_LINEAR,  NVCV_BORDER_CONSTANT,  2, 64, 48, 96, 72},
    // 300 is the only width here past one block's worth of unrolled output (32 * 4), so it is the
    // only row that drives the fourth unroll lane and blockIdx.x > 0 through a bit-exact
    // comparison; every other row fits one block in x. Mirrors the same row in OpWarpAffinePlanar,
    // including the wide source: the operator inverts PlanarPerspective(), which maps dst_x to
    // about 0.95*dst_x before the projective divide, so a 64-wide source runs out at dst_x 66 and
    // the unrolled lanes past it would compare constant border against constant border. At 384x48
    // the taps stay inside the source across the whole destination (src_x reaches 366, src_y 41).
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8,  NVCV_INTERP_LINEAR,  NVCV_BORDER_CONSTANT,  2, 384, 48, 300, 27},
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8,   NVCV_INTERP_CUBIC, NVCV_BORDER_REPLICATE,  1, 80, 60, 64, 48},
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8,  NVCV_INTERP_LINEAR,      NVCV_BORDER_WRAP,  1, 64, 48, 64, 48},
    {  nvcv::FMT_RGBA8p,   nvcv::FMT_RGBA8, NVCV_INTERP_NEAREST,  NVCV_BORDER_CONSTANT,  2, 50, 40, 60, 50},
    {  nvcv::FMT_RGBA8p,   nvcv::FMT_RGBA8,  NVCV_INTERP_LINEAR, NVCV_BORDER_REPLICATE,  1, 50, 40, 50, 40},
    {  nvcv::FMT_RGBA8p,   nvcv::FMT_RGBA8,   NVCV_INTERP_CUBIC,  NVCV_BORDER_CONSTANT,  2, 53, 41, 67, 55},
    { nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32,   NVCV_INTERP_CUBIC,  NVCV_BORDER_CONSTANT,  1, 64, 48, 96, 72},
    {nvcv::FMT_RGBAf32p, nvcv::FMT_RGBAf32,  NVCV_INTERP_LINEAR,  NVCV_BORDER_CONSTANT,  2, 64, 48, 64, 48},
    // F32 fusion: C3 exercises folded borders; C4 exercises distinct constant values per plane.
    { nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32,   NVCV_INTERP_CUBIC,   NVCV_BORDER_REFLECT,  2, 80, 60, 128, 96},
    {nvcv::FMT_RGBAf32p, nvcv::FMT_RGBAf32,   NVCV_INTERP_CUBIC,  NVCV_BORDER_CONSTANT,  1, 80, 60, 128, 96},
    // Odd destination height exercises the final row tile for byte and float planes.
    {   nvcv::FMT_RGB8p,    nvcv::FMT_RGB8,  NVCV_INTERP_LINEAR,NVCV_BORDER_REFLECT101,  2, 80, 60, 128, 97},
    {nvcv::FMT_RGBAf32p, nvcv::FMT_RGBAf32,  NVCV_INTERP_LINEAR,   NVCV_BORDER_REFLECT,  1, 80, 60, 128, 97},
    // F16 planes run the same half kernel as interleaved single-channel F16, so parity stays
    // bit-exact; the CUBIC row is the device coverage for the cubic half kernel (the F16 gold
    // suite below sticks to gather/linear cases it can bound).
    { nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16,  NVCV_INTERP_LINEAR,  NVCV_BORDER_CONSTANT,  2, 64, 48, 96, 72},
    {nvcv::FMT_RGBAf16p, nvcv::FMT_RGBAf16, NVCV_INTERP_NEAREST, NVCV_BORDER_REPLICATE,  1, 50, 40, 50, 40},
    { nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16,   NVCV_INTERP_CUBIC,  NVCV_BORDER_CONSTANT,  2, 64, 48, 64, 48},
});

// clang-format on

TEST_P(OpWarpPerspectivePlanar, tensor_matches_interleaved)
{
    RunPlanarParityTensorCase(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<5>(), GetParamValue<6>(),
                              GetParamValue<7>(), GetParamValue<8>(), GetParamValue<2>(), GetParamValue<3>(),
                              GetParamValue<4>());
}

TEST_P(OpWarpPerspectivePlanar, varshape_matches_interleaved)
{
    RunPlanarParityVarShapeCase(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<5>(), GetParamValue<6>(),
                                GetParamValue<7>(), GetParamValue<8>(), GetParamValue<2>(), GetParamValue<3>(),
                                GetParamValue<4>());
}

// A finite, invertible inverse map whose homogeneous denominator nearly cancels at y=3.
// The exact denominator is 2^-25: LINEAR samples x=0.335544318 from [0,255], yielding 86.
// Advancing the denominator between rows instead gives 2^-26 and incorrectly yields 171.
TEST(OpWarpPerspective, finite_perspective_cancellation)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor src(1, {2, 2}, nvcv::FMT_U8);
    nvcv::Tensor dst(1, {1, 4}, nvcv::FMT_U8);
    auto         srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);
    const uint8_t input[] = {0, 255, 0, 255};
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy2D(srcAccess->sampleData(0), srcAccess->rowStride(), input, 2, 2, 2, cudaMemcpyHostToDevice));

    const NVCVPerspectiveTransform matrix = {1.f, 0.f, 1e-8f, 0.f, 0.f, 1e-8f, 0.f, 0.1f, std::nextafter(-0.3f, 0.f)};
    cvcuda::WarpPerspective        op(0);
    op(stream, src, dst, matrix, NVCV_INTERP_LINEAR | NVCV_WARP_INVERSE_MAP, NVCV_BORDER_REPLICATE, {0, 0, 0, 0});
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    auto dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);
    std::array<uint8_t, 4> output;
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(output.data(), 1, dstAccess->sampleData(0), dstAccess->rowStride(), 1, 4,
                                        cudaMemcpyDeviceToHost));
    EXPECT_EQ(86, output[3]);
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// Tensor and VarShape use different X fanout. They must retain identical coordinate rounding.
TEST(OpWarpPerspective, linear_tensor_matches_varshape)
{
    const NVCVInterpolationType interpolation = NVCV_INTERP_LINEAR;
    const NVCVBorderType        borderMode    = NVCV_BORDER_REFLECT;

    const int    srcWidth       = 129;
    const int    srcHeight      = 97;
    const int    dstWidth       = 257;
    const int    dstHeight      = 193;
    const int    numberOfImages = 2;
    const float4 borderValue    = {11.f, 37.f, 73.f, 151.f};
    const int    flags          = interpolation | NVCV_WARP_INVERSE_MAP;

    const std::array<float, 9> xformArr = PlanarPerspective();
    NVCVPerspectiveTransform   transMatrix;
    std::ranges::copy(xformArr, std::begin(transMatrix));

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const nvcv::ImageFormat fmt = nvcv::FMT_RGB8;
    const int               bpp = 3;

    nvcv::Tensor tensorSrc(numberOfImages, {srcWidth, srcHeight}, fmt);
    nvcv::Tensor tensorDst(numberOfImages, {dstWidth, dstHeight}, fmt);

    auto srcData = tensorSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    const int                         srcVecRowStride = srcWidth * bpp;
    std::vector<std::vector<uint8_t>> srcVec(numberOfImages);
    std::default_random_engine        randEng(4242); // NOSONAR: test data only.

    for (int i = 0; i < numberOfImages; ++i)
    {
        std::uniform_int_distribution<uint8_t> rand(0, 255);
        srcVec[i].resize(srcHeight * srcVecRowStride);
        std::ranges::generate(srcVec[i], [&rand, &randEng]() { return rand(randEng); });
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i].data(),
                                            srcVecRowStride, srcVecRowStride, srcHeight, cudaMemcpyHostToDevice));
    }

    {
        cvcuda::WarpPerspective op(0);
        EXPECT_NO_THROW(op(stream, tensorSrc, tensorDst, transMatrix, flags, borderMode, borderValue));
    }

    // Same pixels, same transform, submitted through the var-shape entry point.
    std::vector<nvcv::Image> srcImages;
    std::vector<nvcv::Image> dstImages;
    nvcv::ImageBatchVarShape batchSrc(numberOfImages);
    nvcv::ImageBatchVarShape batchDst(numberOfImages);
    for (int i = 0; i < numberOfImages; ++i)
    {
        srcImages.emplace_back(nvcv::Size2D{srcWidth, srcHeight}, fmt);
        dstImages.emplace_back(nvcv::Size2D{dstWidth, dstHeight}, fmt);
        auto imgData = srcImages.back().exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(imgData);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i].data(),
                                            srcVecRowStride, srcVecRowStride, srcHeight, cudaMemcpyHostToDevice));
    }
    batchSrc.pushBack(srcImages.begin(), srcImages.end());
    batchDst.pushBack(dstImages.begin(), dstImages.end());

    nvcv::Tensor xformTensor(nvcv::TensorShape({numberOfImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    {
        auto data = xformTensor.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(data, nullptr);
        auto acc = nvcv::TensorDataAccessStrided::Create(*data);
        ASSERT_TRUE(acc);
        for (int i = 0; i < numberOfImages; ++i)
        {
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy(acc->sampleData(i), xformArr.data(), sizeof(float) * 9, cudaMemcpyHostToDevice));
        }
    }

    {
        cvcuda::WarpPerspective op(numberOfImages);
        EXPECT_NO_THROW(op(stream, batchSrc, batchDst, xformTensor, flags, borderMode, borderValue));
    }

    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = tensorDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    const int dstVecRowStride = dstWidth * bpp;
    for (int i = 0; i < numberOfImages; ++i)
    {
        SCOPED_TRACE(i);

        std::vector<uint8_t> tensorVec(dstHeight * dstVecRowStride);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(tensorVec.data(), dstVecRowStride, dstAccess->sampleData(i), dstAccess->rowStride(),
                               dstVecRowStride, dstHeight, cudaMemcpyDeviceToHost));

        auto imgData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(imgData);
        std::vector<uint8_t> varShapeVec(dstHeight * dstVecRowStride);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(varShapeVec.data(), dstVecRowStride, imgData->plane(0).basePtr,
                               imgData->plane(0).rowStride, dstVecRowStride, dstHeight, cudaMemcpyDeviceToHost));

        EXPECT_EQ(tensorVec, varShapeVec) << "Tensor and VarShape produced different pixels for the same image";
    }
}

// =============================================================================
// F16 correctness
//
// The main OpWarpPerspective suite has no format axis (it is fixed to RGBA8), so F16 gets a
// dedicated suite. Inputs are half-quantized so kernel and reference consume identical values;
// the gold is the in-file FP32 reference run on the widened input, per the F16 tolerance policy
// in HalfTestUtils.hpp. NEAREST rows use dyadic (power-of-two-fraction) matrices with an
// affine bottom row so the FP32 source coordinates are exact on host and device and the gather
// cannot diverge; LINEAR rows also cover a real projective division, which is safe under the ULP
// bound because LINEAR responds continuously to sub-ULP coordinate differences. Inputs sit in
// [16, 38] so the relative half-ULP bound stays well above residual FP32 ordering noise. CUBIC
// rows keep integer or dyadic shifts (fractional-cubic device coverage across arbitrary
// transforms is the planar-parity CUBIC row above).
// =============================================================================

// clang-format off
NVCV_TEST_SUITE_P(OpWarpPerspectiveF16, test::ValueList<int, int, int, int, float, float, float, float, float, float, float, float, float, NVCVInterpolationType, NVCVBorderType, float, float, float, float, int, bool, nvcv::ImageFormat>
{
    {24, 18, 24, 18,          1, 0, 0.5f, 0, 1, 0.25f, 0, 0, 1,               NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true, nvcv::FMT_RGBAf16}, // C4, fractional translation
    {24, 18, 30, 22, 0.5f, 0.25f, 1.5f, 0.25f, 0.75f, 2, 0, 0, 1,             NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true,  nvcv::FMT_RGBf16}, // C3, general dyadic, upscale
    {25, 17, 20, 15,       0.5f, 2, 1, 0.75f, 1, 2, 0, 0, 1,                  NVCV_INTERP_LINEAR,        NVCV_BORDER_WRAP, 32.5f, 100.7f, 96.125f, 200.3f, 3,  true,     nvcv::FMT_F16}, // C1 scalar kernel
    {24, 18, 24, 18, 0.50f, 0.47f, 0, -0.13f, 1.14f, 0.52f, -0.14f, 0.14f, 1, NVCV_INTERP_LINEAR,   NVCV_BORDER_REPLICATE, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true,  nvcv::FMT_RGBf16}, // C3, real projective division
    {24, 18, 24, 18,          2, 2, 1, 3, 1, 2, 0, 0, 1,                     NVCV_INTERP_NEAREST,    NVCV_BORDER_CONSTANT, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true,  nvcv::FMT_RGBf16}, // C3, gather + constant border
    {24, 18, 20, 16,          1, 0, 0.5f, 0, 1, 0.25f, 0, 0, 1,              NVCV_INTERP_NEAREST,  NVCV_BORDER_REFLECT101, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true, nvcv::FMT_RGBAf16}, // C4, fractional gather
    {24, 18, 24, 18,          1, 0, 1, 0, 1, 2, 0, 0, 1,                       NVCV_INTERP_CUBIC,    NVCV_BORDER_CONSTANT, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true, nvcv::FMT_RGBAf16}, // C4, integer-shift cubic
    {26, 19, 22, 16, 0.5f, 0.25f, 1.5f, 0.25f, 0.75f, 2, 0, 0, 1,              NVCV_INTERP_CUBIC,     NVCV_BORDER_REFLECT, 32.5f, 100.7f, 96.125f, 200.3f, 2,  true,  nvcv::FMT_RGBf16}, // C3, dyadic fractional cubic
    {24, 18, 24, 18,          1, 0, 1, 0, 1, 2, 0, 0, 1,                      NVCV_INTERP_LINEAR,    NVCV_BORDER_CONSTANT, 32.5f, 100.7f, 96.125f, 200.3f, 2, false, nvcv::FMT_RGBAf16}, // C4, forward map (exactly invertible)
});

// clang-format on

TEST_P(OpWarpPerspectiveF16, tensor_matches_fp32_gold)
{
    const int srcWidth  = GetParamValue<0>();
    const int srcHeight = GetParamValue<1>();
    const int dstWidth  = GetParamValue<2>();
    const int dstHeight = GetParamValue<3>();

    NVCVPerspectiveTransform transMatrix;
    transMatrix[0] = GetParamValue<4>();
    transMatrix[1] = GetParamValue<5>();
    transMatrix[2] = GetParamValue<6>();
    transMatrix[3] = GetParamValue<7>();
    transMatrix[4] = GetParamValue<8>();
    transMatrix[5] = GetParamValue<9>();
    transMatrix[6] = GetParamValue<10>();
    transMatrix[7] = GetParamValue<11>();
    transMatrix[8] = GetParamValue<12>();

    const NVCVInterpolationType interpolation = GetParamValue<13>();
    const NVCVBorderType        borderMode    = GetParamValue<14>();
    const float4                borderValue   = test::QuantizeToHalf(
                         float4{GetParamValue<15>(), GetParamValue<16>(), GetParamValue<17>(), GetParamValue<18>()});
    const int               numberOfImages = GetParamValue<19>();
    const bool              inverseMap     = GetParamValue<20>();
    const nvcv::ImageFormat fmt            = GetParamValue<21>();

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    const int srcRowElems = srcWidth * fmt.numChannels();
    const int srcRowBytes = srcWidth * fmt.planePixelStrideBytes(0);
    const int dstRowElems = dstWidth * fmt.numChannels();
    const int dstRowBytes = dstWidth * fmt.planePixelStrideBytes(0);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor imgSrc(numberOfImages, {srcWidth, srcHeight}, fmt);
    nvcv::Tensor imgDst(numberOfImages, {dstWidth, dstHeight}, fmt);

    auto srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<float>> srcFloat(numberOfImages);
    for (int i = 0; i < numberOfImages; ++i)
    {
        srcFloat[i] = test::MakeHalfQuantizedPattern(srcHeight * srcRowElems, i, 16.f, 0.25f,
                                                     89); // quarter steps over [16, 38]

        std::vector<uint8_t> srcHalf = test::FloatToHalfBytes(srcFloat[i]);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcHalf.data(),
                                            srcRowBytes, srcRowBytes, srcHeight, cudaMemcpyHostToDevice));
    }

    cvcuda::WarpPerspective warpPerspectiveOp(0);
    EXPECT_NO_THROW(warpPerspectiveOp(stream, imgSrc, imgDst, transMatrix, flags, borderMode, borderValue));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    for (int i = 0; i < numberOfImages; ++i)
    {
        SCOPED_TRACE(i);

        std::vector<uint8_t> testHalf(dstHeight * dstRowBytes);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testHalf.data(), dstRowBytes, dstAccess->sampleData(i),
                                            dstAccess->rowStride(), dstRowBytes, dstHeight, cudaMemcpyDeviceToHost));

        std::vector<float> goldFloat(dstHeight * dstRowElems);

        const WarpPerspectiveGoldParams goldParams{
            dstRowElems, {dstWidth, dstHeight},
             srcRowElems, {srcWidth, srcHeight},
             fmt, transMatrix, flags, borderMode,
            borderValue
        };
        WarpPerspectiveGold<float>(goldFloat, srcFloat[i], goldParams);

        test::ExpectF16InterpOutput(goldFloat, testHalf, interpolation);
    }
}

TEST_P(OpWarpPerspectiveF16, varshape_matches_fp32_gold)
{
    const int srcWidthBase  = GetParamValue<0>();
    const int srcHeightBase = GetParamValue<1>();
    const int dstWidthBase  = GetParamValue<2>();
    const int dstHeightBase = GetParamValue<3>();

    NVCVPerspectiveTransform transMatrix;
    transMatrix[0] = GetParamValue<4>();
    transMatrix[1] = GetParamValue<5>();
    transMatrix[2] = GetParamValue<6>();
    transMatrix[3] = GetParamValue<7>();
    transMatrix[4] = GetParamValue<8>();
    transMatrix[5] = GetParamValue<9>();
    transMatrix[6] = GetParamValue<10>();
    transMatrix[7] = GetParamValue<11>();
    transMatrix[8] = GetParamValue<12>();

    const NVCVInterpolationType interpolation = GetParamValue<13>();
    const NVCVBorderType        borderMode    = GetParamValue<14>();
    const float4                borderValue   = test::QuantizeToHalf(
                         float4{GetParamValue<15>(), GetParamValue<16>(), GetParamValue<17>(), GetParamValue<18>()});
    const int               numberOfImages = GetParamValue<19>();
    const bool              inverseMap     = GetParamValue<20>();
    const nvcv::ImageFormat fmt            = GetParamValue<21>();

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    // Deterministically vary the per-image size so the var-shape path is exercised for real.
    // REFLECT/REFLECT101 keep uniform sizes, matching the caveat in the main var-shape suite
    // (legacy reflect borders misbehave with mixed sizes).
    const bool varySizes = !(borderMode == NVCV_BORDER_REFLECT || borderMode == NVCV_BORDER_REFLECT101);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numberOfImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    {
        auto data = transMatrixTensor.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, data);
        auto acc = nvcv::TensorDataAccessStrided::Create(*data);
        ASSERT_TRUE(acc);
        for (int i = 0; i < numberOfImages; ++i)
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(acc->sampleData(i), acc->sampleStride(), transMatrix, sizeof(float) * 9,
                                                sizeof(float) * 9, 1, cudaMemcpyHostToDevice));
        }
    }

    std::vector<nvcv::Image>        imgSrc;
    std::vector<nvcv::Image>        imgDst;
    std::vector<std::vector<float>> srcFloat(numberOfImages);

    for (int i = 0; i < numberOfImages; ++i)
    {
        const int srcWidth  = srcWidthBase + (varySizes ? 3 * i : 0);
        const int srcHeight = srcHeightBase + (varySizes ? 2 * i : 0);
        const int dstWidth  = dstWidthBase + (varySizes ? 2 * i : 0);
        const int dstHeight = dstHeightBase + (varySizes ? 3 * i : 0);

        imgSrc.emplace_back(nvcv::Size2D{srcWidth, srcHeight}, fmt);
        imgDst.emplace_back(nvcv::Size2D{dstWidth, dstHeight}, fmt);

        const int srcRowElems = srcWidth * fmt.numChannels();
        const int srcRowBytes = srcWidth * fmt.planePixelStrideBytes(0);

        srcFloat[i] = test::MakeHalfQuantizedPattern(srcHeight * srcRowElems, i, 16.f, 0.25f,
                                                     89); // quarter steps over [16, 38]

        std::vector<uint8_t> srcHalf = test::FloatToHalfBytes(srcFloat[i]);

        const auto data = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(data, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(data->plane(0).basePtr, data->plane(0).rowStride, srcHalf.data(),
                                            srcRowBytes, srcRowBytes, srcHeight, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape batchSrc(numberOfImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::ImageBatchVarShape batchDst(numberOfImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::WarpPerspective warpPerspectiveOp(numberOfImages);
    EXPECT_NO_THROW(warpPerspectiveOp(stream, batchSrc, batchDst, transMatrixTensor, flags, borderMode, borderValue));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numberOfImages; ++i)
    {
        SCOPED_TRACE(i);

        const auto srcData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        const auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(srcData, nvcv::NullOpt);
        ASSERT_NE(dstData, nvcv::NullOpt);

        const int srcWidth    = srcData->plane(0).width;
        const int srcHeight   = srcData->plane(0).height;
        const int dstWidth    = dstData->plane(0).width;
        const int dstHeight   = dstData->plane(0).height;
        const int srcRowElems = srcWidth * fmt.numChannels();
        const int dstRowElems = dstWidth * fmt.numChannels();
        const int dstRowBytes = dstWidth * fmt.planePixelStrideBytes(0);

        std::vector<uint8_t> testHalf(dstHeight * dstRowBytes);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testHalf.data(), dstRowBytes, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowBytes, dstHeight, cudaMemcpyDeviceToHost));

        std::vector<float> goldFloat(dstHeight * dstRowElems);

        const WarpPerspectiveGoldParams goldParams{
            dstRowElems, {dstWidth, dstHeight},
             srcRowElems, {srcWidth, srcHeight},
             fmt, transMatrix, flags, borderMode,
            borderValue
        };
        WarpPerspectiveGold<float>(goldFloat, srcFloat[i], goldParams);

        test::ExpectF16InterpOutput(goldFloat, testHalf, interpolation);
    }
}

TEST(OpWarpPerspectivePlanar, single_channel_tensor_matches_interleaved)
{
    const std::array<float, 9> xform       = PlanarPerspective();
    const float4               borderValue = {13.f, 57.f, 101.f, 211.f};

    test::planar::RunTensorSingleChannelLayoutParity(
        57, 43, 71, 59, 2, nvcv::TYPE_U8,
        [xform, borderValue](cudaStream_t stream, const nvcv::Tensor &src, const nvcv::Tensor &dst)
        {
            cvcuda::WarpPerspective op(2);
            EXPECT_NO_THROW(op(stream, src, dst, xform.data(), NVCV_INTERP_CUBIC, NVCV_BORDER_CONSTANT, borderValue));
        });
}

// clang-format off
NVCV_TEST_SUITE_P(OpWarpPerspective_Negative, test::ValueList<nvcv::ImageFormat, nvcv::ImageFormat>{
    // input format, output format,
    {nvcv::FMT_RGBA8, nvcv::FMT_RGBA8p},
    {nvcv::FMT_RGBA8p, nvcv::FMT_RGBA8},
    {nvcv::FMT_F64, nvcv::FMT_F64}  // unsupported data type (64-bit float)
});

NVCV_TEST_SUITE_P(OpWarpPerspectiveVarshape_Negative, test::ValueList<int, int, nvcv::ImageFormat, nvcv::ImageFormat>{
    // maxBatchSize, numImages, input format, output format
    {5, 5, nvcv::FMT_RGBA8, nvcv::FMT_RGBA8p},
    {5, 5, nvcv::FMT_RGBA8p, nvcv::FMT_RGBA8},
    {5, 5, nvcv::FMT_F64, nvcv::FMT_F64},  // unsupported data type (64-bit float)
    {0, 5, nvcv::FMT_RGBA8, nvcv::FMT_RGBA8},
    {2, 5, nvcv::FMT_RGBA8, nvcv::FMT_RGBA8}
});

// clang-format on

TEST_P(OpWarpPerspective_Negative, op)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const nvcv::ImageFormat inFmt  = GetParamValue<0>();
    const nvcv::ImageFormat outFmt = GetParamValue<1>();

    NVCVPerspectiveTransform transMatrix   = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    NVCVInterpolationType    interpolation = NVCV_INTERP_NEAREST;
    NVCVBorderType           borderMode    = NVCV_BORDER_CONSTANT;
    const float4             borderValue   = {1, 2, 3, 4};
    bool                     inverseMap    = true;

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    // Create input and output
    nvcv::Tensor imgSrc(2, {5, 4}, inFmt);
    nvcv::Tensor imgDst(2, {5, 4}, outFmt);

    cvcuda::WarpPerspective warpPerspectiveOp(0);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&warpPerspectiveOp, &stream, &imgSrc, &imgDst, &transMatrix, &flags, &borderMode, &borderValue]
                  { warpPerspectiveOp(stream, imgSrc, imgDst, transMatrix, flags, borderMode, borderValue); }));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST_P(OpWarpPerspectiveVarshape_Negative, op)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int                     maxBatchSize = GetParamValue<0>();
    int                     numImages    = GetParamValue<1>();
    const nvcv::ImageFormat inFmt        = GetParamValue<2>();
    const nvcv::ImageFormat outFmt       = GetParamValue<3>();

    NVCVInterpolationType interpolation = NVCV_INTERP_NEAREST;
    NVCVBorderType        borderMode    = NVCV_BORDER_CONSTANT;
    const float4          borderValue   = {1, 2, 3, 4};
    bool                  inverseMap    = true;

    const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

    nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);

    // Create input and output
    std::vector<nvcv::Image> imgSrc;
    std::vector<nvcv::Image> imgDst;

    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{5, 4}, inFmt);
        imgDst.emplace_back(nvcv::Size2D{5, 4}, outFmt);
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::WarpPerspective warpPerspectiveOp(maxBatchSize);
    EXPECT_EQ(
        NVCV_ERROR_INVALID_ARGUMENT,
        nvcv::ProtectCall(
            [&warpPerspectiveOp, &stream, &batchSrc, &batchDst, &transMatrixTensor, &flags, &borderMode, &borderValue]
            { warpPerspectiveOp(stream, batchSrc, batchDst, transMatrixTensor, flags, borderMode, borderValue); }));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective_Negative, create_null_handle)
{
    EXPECT_EQ(cvcudaWarpPerspectiveCreate(nullptr, 2), NVCV_ERROR_INVALID_ARGUMENT);
}

// Regression test for CVCUDA issue #249: a projective matrix whose singular line
// falls inside the destination image produces source coordinates near
// +/-INT32_MAX. With BORDER_REPLICATE this used to dereference a wild index,
// triggering cudaErrorIllegalAddress. A plain stream sync is enough to surface
// the kernel crash; the output values are not checked because the test-side
// gold implementation has the same host-side float-to-int saturation hazard as
// the kernel and would need its own hardening to match the fix exactly.
TEST(OpWarpPerspective, extreme_projection_replicate_issue_249)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const int               srcWidth  = 1928;
    const int               srcHeight = 1208;
    const int               dstWidth  = 1928;
    const int               dstHeight = 1208;
    const int               batchSize = 1;
    const nvcv::ImageFormat fmt       = nvcv::FMT_RGB8;

    nvcv::Tensor imgSrc(batchSize, {srcWidth, srcHeight}, fmt);
    nvcv::Tensor imgDst(batchSize, {dstWidth, dstHeight}, fmt);

    NVCVPerspectiveTransform transMatrix = {
        8.08776838e-02f,  2.36326631e+00f,  -4.08795000e+02f, -1.28514739e-02f, 2.55201343e-01f,
        -8.45896673e+01f, -2.68404432e-04f, -6.57235630e-04f, 1.00000000e+00f,
    };

    const int    flags       = NVCV_INTERP_LINEAR;
    const float4 borderValue = {0, 0, 0, 0};

    cvcuda::WarpPerspective warpPerspectiveOp(0);
    EXPECT_NO_THROW(warpPerspectiveOp(stream, imgSrc, imgDst, transMatrix, flags, NVCV_BORDER_REPLICATE, borderValue));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective, varshape_inverse_map_uses_per_image_matrices)
{
    constexpr int                                     numImages = 2;
    constexpr int                                     width     = 4;
    constexpr int                                     height    = 3;
    const nvcv::ImageFormat                           fmt       = nvcv::FMT_RGBA8;
    const int                                         rowStride = width * fmt.planePixelStrideBytes(0);
    const float4                                      borderValue{233.f, 234.f, 235.f, 236.f};
    const int                                         flags      = NVCV_INTERP_NEAREST | NVCV_WARP_INVERSE_MAP;
    const std::array<std::array<float, 9>, numImages> transforms = {
        {{{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}}, {{1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f}}}
    };

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor transMatrix(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    auto         transMatrixData = transMatrix.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, transMatrixData);
    auto transMatrixAccess = nvcv::TensorDataAccessStrided::Create(*transMatrixData);
    ASSERT_TRUE(transMatrixAccess);
    for (int i = 0; i < numImages; ++i)
    {
        ASSERT_EQ(cudaSuccess, cudaMemcpy2DAsync(transMatrixAccess->sampleData(i), transMatrixAccess->sampleStride(),
                                                 transforms[i].data(), sizeof(float) * 9, sizeof(float) * 9, 1,
                                                 cudaMemcpyHostToDevice, stream));
    }

    std::vector<nvcv::Image>          srcImages;
    std::vector<nvcv::Image>          dstImages;
    std::vector<std::vector<uint8_t>> srcVectors(numImages, std::vector<uint8_t>(height * rowStride));
    for (int i = 0; i < numImages; ++i)
    {
        srcImages.emplace_back(nvcv::Size2D{width, height}, fmt);
        dstImages.emplace_back(nvcv::Size2D{width, height}, fmt);

        for (size_t j = 0; j < srcVectors[i].size(); ++j)
        {
            srcVectors[i][j] = static_cast<uint8_t>(17 + 31 * i + (j % 211));
        }

        const auto srcData = srcImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(srcData, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVectors[i].data(), rowStride,
                               rowStride, height, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(srcImages.begin(), srcImages.end());
    batchDst.pushBack(dstImages.begin(), dstImages.end());

    cvcuda::WarpPerspective op(numImages);
    EXPECT_NO_THROW(op(stream, batchSrc, batchDst, transMatrix, flags, NVCV_BORDER_CONSTANT, borderValue));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);

        const auto dstData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);

        std::vector<uint8_t> actual(height * rowStride);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(actual.data(), rowStride, dstData->plane(0).basePtr,
                                            dstData->plane(0).rowStride, rowStride, height, cudaMemcpyDeviceToHost));

        NVCVPerspectiveTransform transformForGold;
        for (int j = 0; j < 9; ++j)
        {
            transformForGold[j] = transforms[i][j];
        }
        std::vector<uint8_t>            expected(actual.size(), 0);
        const WarpPerspectiveGoldParams goldParams{
            rowStride, {width, height},
             rowStride,  {width, height},
             fmt, transformForGold,
            flags,     NVCV_BORDER_CONSTANT, borderValue
        };
        WarpPerspectiveGold(expected, srcVectors[i], goldParams);

        EXPECT_EQ(expected, actual);
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective, varshape_inverse_map_copies_padded_matrix_rows)
{
    constexpr int               numImages = 1;
    constexpr int               width     = 4;
    constexpr int               height    = 3;
    const nvcv::ImageFormat     fmt       = nvcv::FMT_RGBA8;
    const int                   rowStride = width * fmt.planePixelStrideBytes(0);
    const int                   flags     = NVCV_INTERP_NEAREST | NVCV_WARP_INVERSE_MAP;
    const float4                borderValue{233.f, 234.f, 235.f, 236.f};
    const std::array<float, 10> paddedTransform{1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 777.f};

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor transMatrix(nvcv::TensorShape({numImages, 10}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    auto         transMatrixData = transMatrix.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, transMatrixData);
    auto transMatrixAccess = nvcv::TensorDataAccessStrided::Create(*transMatrixData);
    ASSERT_TRUE(transMatrixAccess);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(transMatrixAccess->sampleData(0), transMatrixAccess->sampleStride(),
                                        paddedTransform.data(), sizeof(float) * paddedTransform.size(),
                                        sizeof(float) * paddedTransform.size(), 1, cudaMemcpyHostToDevice));

    std::vector<nvcv::Image> srcImages;
    std::vector<nvcv::Image> dstImages;
    srcImages.emplace_back(nvcv::Size2D{width, height}, fmt);
    dstImages.emplace_back(nvcv::Size2D{width, height}, fmt);

    std::vector<uint8_t> srcVector(height * rowStride);
    for (size_t i = 0; i < srcVector.size(); ++i)
    {
        srcVector[i] = static_cast<uint8_t>(17 + (i % 211));
    }
    const auto srcData = srcImages[0].exportData<nvcv::ImageDataStridedCuda>();
    ASSERT_NE(srcData, nvcv::NullOpt);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVector.data(),
                                        rowStride, rowStride, height, cudaMemcpyHostToDevice));

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(srcImages.begin(), srcImages.end());
    batchDst.pushBack(dstImages.begin(), dstImages.end());

    cvcuda::WarpPerspective op(numImages);
    EXPECT_NO_THROW(op(stream, batchSrc, batchDst, transMatrix, flags, NVCV_BORDER_CONSTANT, borderValue));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    const auto dstData = dstImages[0].exportData<nvcv::ImageDataStridedCuda>();
    ASSERT_NE(dstData, nvcv::NullOpt);
    std::vector<uint8_t> actual(height * rowStride);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(actual.data(), rowStride, dstData->plane(0).basePtr,
                                        dstData->plane(0).rowStride, rowStride, height, cudaMemcpyDeviceToHost));

    NVCVPerspectiveTransform transformForGold;
    for (int i = 0; i < 9; ++i)
    {
        transformForGold[i] = paddedTransform[i];
    }
    std::vector<uint8_t>            expected(actual.size(), 0);
    const WarpPerspectiveGoldParams goldParams{
        rowStride, {width, height},
         rowStride,  {width, height},
         fmt, transformForGold,
        flags,     NVCV_BORDER_CONSTANT, borderValue
    };
    WarpPerspectiveGold(expected, srcVector, goldParams);

    EXPECT_EQ(expected, actual);
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective, varshape_inverse_map_copies_padded_rows_for_multiple_images)
{
    constexpr int                             numImages = 2;
    const std::array<nvcv::Size2D, numImages> sizes{
        {{4, 3}, {5, 4}}
    };
    const nvcv::ImageFormat                            fmt = nvcv::FMT_RGB8;
    const float4                                       borderValue{233.f, 234.f, 235.f, 236.f};
    const int                                          flags = NVCV_INTERP_NEAREST | NVCV_WARP_INVERSE_MAP;
    const std::array<std::array<float, 10>, numImages> transforms{
        {{{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 901.f}},
         {{1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 902.f}}}
    };

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor transMatrix(nvcv::TensorShape({numImages, 10}, nvcv::TENSOR_NW), nvcv::TYPE_F32);
    auto         transMatrixData = transMatrix.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, transMatrixData);
    auto transMatrixAccess = nvcv::TensorDataAccessStrided::Create(*transMatrixData);
    ASSERT_TRUE(transMatrixAccess);
    for (int i = 0; i < numImages; ++i)
    {
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2DAsync(transMatrixAccess->sampleData(i), transMatrixAccess->sampleStride(),
                                    transforms[i].data(), sizeof(float) * transforms[i].size(),
                                    sizeof(float) * transforms[i].size(), 1, cudaMemcpyHostToDevice, stream));
    }

    std::vector<nvcv::Image>          srcImages;
    std::vector<nvcv::Image>          dstImages;
    std::vector<std::vector<uint8_t>> srcVectors;
    for (int i = 0; i < numImages; ++i)
    {
        srcImages.emplace_back(sizes[i], fmt);
        dstImages.emplace_back(sizes[i], fmt);

        const int rowStride = sizes[i].w * fmt.planePixelStrideBytes(0);
        srcVectors.emplace_back(sizes[i].h * rowStride);
        for (size_t j = 0; j < srcVectors[i].size(); ++j)
        {
            srcVectors[i][j] = static_cast<uint8_t>(19 + 17 * i + (j % 211));
        }

        const auto srcData = srcImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(srcData, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVectors[i].data(), rowStride,
                               rowStride, sizes[i].h, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(srcImages.begin(), srcImages.end());
    batchDst.pushBack(dstImages.begin(), dstImages.end());

    cvcuda::WarpPerspective op(numImages);
    EXPECT_NO_THROW(op(stream, batchSrc, batchDst, transMatrix, flags, NVCV_BORDER_CONSTANT, borderValue));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);

        const int            rowStride = sizes[i].w * fmt.planePixelStrideBytes(0);
        std::vector<uint8_t> actual(sizes[i].h * rowStride);
        const auto           dstData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(actual.data(), rowStride, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               rowStride, sizes[i].h, cudaMemcpyDeviceToHost));

        NVCVPerspectiveTransform transformForGold;
        for (int j = 0; j < 9; ++j)
        {
            transformForGold[j] = transforms[i][j];
        }
        std::vector<uint8_t>            expected(actual.size(), 0);
        const WarpPerspectiveGoldParams goldParams{
            rowStride, sizes[i], rowStride, sizes[i], fmt, transformForGold, flags, NVCV_BORDER_CONSTANT, borderValue};
        WarpPerspectiveGold(expected, srcVectors[i], goldParams);

        EXPECT_EQ(expected, actual);
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective_Negative, invalid_border_mode)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    NVCVPerspectiveTransform transMatrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float4             borderValue = {0, 0, 0, 0};
    const int                flags       = NVCV_INTERP_NEAREST | NVCV_WARP_INVERSE_MAP;

    nvcv::Tensor imgSrc(1, {4, 4}, nvcv::FMT_U8);
    nvcv::Tensor imgDst(1, {4, 4}, nvcv::FMT_U8);

    cvcuda::WarpPerspective op(0);

    const int invalidBorder = 255;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaWarpPerspectiveSubmit(op.handle(), stream, imgSrc.handle(), imgDst.handle(), transMatrix, flags,
                                          static_cast<NVCVBorderType>(invalidBorder), borderValue));

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspective_Negative, invalid_interpolation)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    NVCVPerspectiveTransform transMatrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float4             borderValue = {0, 0, 0, 0};

    nvcv::Tensor imgSrc(1, {4, 4}, nvcv::FMT_U8);
    nvcv::Tensor imgDst(1, {4, 4}, nvcv::FMT_U8);

    cvcuda::WarpPerspective op(0);

    // NVCV_INTERP_AREA (3) is not supported by the warp ops
    const int flags = static_cast<int>(NVCV_INTERP_AREA) | NVCV_WARP_INVERSE_MAP;
    EXPECT_EQ(
        NVCV_ERROR_INVALID_ARGUMENT,
        nvcv::ProtectCall([&op, &stream, &imgSrc, &imgDst, &transMatrix, &borderValue]
                          { op(stream, imgSrc, imgDst, transMatrix, flags, NVCV_BORDER_CONSTANT, borderValue); }));

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspectiveVarshape_Negative, invalid_border_mode)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const int    numImages   = 2;
    const float4 borderValue = {0, 0, 0, 0};
    const int    flags       = NVCV_INTERP_NEAREST | NVCV_WARP_INVERSE_MAP;

    nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);

    std::vector<nvcv::Image> imgSrc;
    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{4, 4}, nvcv::FMT_U8);
        imgDst.emplace_back(nvcv::Size2D{4, 4}, nvcv::FMT_U8);
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::WarpPerspective op(numImages);

    constexpr NVCVBorderType border = NVCV_BORDER_CONSTANT_COVERAGE;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&op, &stream, &batchSrc, &batchDst, &transMatrixTensor, &borderValue]
                                { op(stream, batchSrc, batchDst, transMatrixTensor, flags, border, borderValue); }));

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspectiveVarshape_Negative, invalid_interpolation)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const int    numImages   = 2;
    const float4 borderValue = {0, 0, 0, 0};

    nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);

    std::vector<nvcv::Image> imgSrc;
    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{4, 4}, nvcv::FMT_U8);
        imgDst.emplace_back(nvcv::Size2D{4, 4}, nvcv::FMT_U8);
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::WarpPerspective op(numImages);

    // NVCV_INTERP_AREA (3) is not supported by the warp ops
    const int flags = static_cast<int>(NVCV_INTERP_AREA) | NVCV_WARP_INVERSE_MAP;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&op, &stream, &batchSrc, &batchDst, &transMatrixTensor, &borderValue]
                  { op(stream, batchSrc, batchDst, transMatrixTensor, flags, NVCV_BORDER_CONSTANT, borderValue); }));

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpWarpPerspectiveVarshape_Negative, different_format_varshape)
{
    std::vector<std::pair<nvcv::ImageFormat, nvcv::ImageFormat>> extraFmts{
        { nvcv::FMT_RGB8, nvcv::FMT_RGBA8},
        {nvcv::FMT_RGBA8,  nvcv::FMT_RGB8}
    };

    for (const auto &[extraFmtSrc, extraFmtDst] : extraFmts)
    {
        cudaStream_t stream;
        EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

        const int               numImages = 10;
        const nvcv::ImageFormat fmt       = nvcv::FMT_RGB8;

        NVCVInterpolationType interpolation = NVCV_INTERP_NEAREST;
        NVCVBorderType        borderMode    = NVCV_BORDER_CONSTANT;
        const float4          borderValue   = {1, 2, 3, 4};
        bool                  inverseMap    = true;

        const int flags = interpolation | (inverseMap ? NVCV_WARP_INVERSE_MAP : 0);

        nvcv::Tensor transMatrixTensor(nvcv::TensorShape({numImages, 9}, nvcv::TENSOR_NW), nvcv::TYPE_F32);

        // Create input and output
        std::vector<nvcv::Image> imgSrc;
        std::vector<nvcv::Image> imgDst;

        for (int i = 0; i < numImages - 1; ++i)
        {
            imgSrc.emplace_back(nvcv::Size2D{5, 4}, fmt);
            imgDst.emplace_back(nvcv::Size2D{5, 4}, fmt);
        }
        imgSrc.emplace_back(nvcv::Size2D{5, 4}, extraFmtSrc);
        imgDst.emplace_back(nvcv::Size2D{5, 4}, extraFmtDst);

        nvcv::ImageBatchVarShape batchSrc(numImages);
        batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

        nvcv::ImageBatchVarShape batchDst(numImages);
        batchDst.pushBack(imgDst.begin(), imgDst.end());

        cvcuda::WarpPerspective warpPerspectiveOp(numImages);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall(
                                                   [&warpPerspectiveOp, &stream, &batchSrc, &batchDst,
                                                    &transMatrixTensor, &flags, &borderMode, &borderValue] {
                                                       warpPerspectiveOp(stream, batchSrc, batchDst, transMatrixTensor,
                                                                         flags, borderMode, borderValue);
                                                   }));

        EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
    }
}

// Both var-shape branches read all nine coefficients for every image out of the matrix tensor.
TEST(OpWarpPerspectiveVarshape_Negative, rejects_short_transformation_matrix)
{
    constexpr int numImages = 2;

    std::vector<nvcv::Image> srcImages;
    std::vector<nvcv::Image> dstImages;
    for (int i = 0; i < numImages; ++i)
    {
        srcImages.emplace_back(nvcv::Size2D{16, 16}, nvcv::FMT_RGBA8);
        dstImages.emplace_back(nvcv::Size2D{16, 16}, nvcv::FMT_RGBA8);
    }
    nvcv::ImageBatchVarShape src(numImages);
    nvcv::ImageBatchVarShape dst(numImages);
    src.pushBack(srcImages.begin(), srcImages.end());
    dst.pushBack(dstImages.begin(), dstImages.end());

    // Six columns is an affine matrix, not a perspective one.
    nvcv::Tensor shortMatrix(nvcv::TensorShape({numImages, 6}, nvcv::TENSOR_NW), nvcv::TYPE_F32);

    cvcuda::WarpPerspective op(numImages);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&] {
                      op(nullptr, src, dst, shortMatrix, NVCV_INTERP_NEAREST, NVCV_BORDER_CONSTANT, float4{0, 0, 0, 0});
                  }));
}

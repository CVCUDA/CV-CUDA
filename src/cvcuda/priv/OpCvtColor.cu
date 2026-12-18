/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
 * Copyright (C) 2009-2010, Willow Garage Inc., all rights reserved.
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

#include "CudaDeviceUtils.hpp"
#include "LegacyFormatClassify.hpp"
#include "Nvtx.hpp"
#include "OpCvtColor.hpp"
#include "TensorAccessValidation.hpp"

#include "Bt601LimitedColorConversion.cuh"
#include "ElementStreamCommon.cuh"
#include "LabColorConversion.cuh"
#include "PhotometricBound.cuh"

#include <cvcuda/cuda_tools/Compat.hpp>
#include <cvcuda/cuda_tools/HalfTypes.hpp>
#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <cvcuda/cuda_tools/MathWrappers.hpp>
#include <cvcuda/cuda_tools/SaturateCast.hpp>
#include <cvcuda/cuda_tools/TensorWrap.hpp>
#include <cvcuda/cuda_tools/TypeTraits.hpp>
#include <nvcv/DataType.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/ImageFormat.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/TensorLayout.hpp>
#include <nvcv/util/Assert.h>
#include <nvcv/util/CheckError.hpp>
#include <nvcv/util/Math.hpp>

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace cuda        = nvcv::cuda;
namespace elem_stream = cvcuda::priv::elem_stream;
namespace util        = nvcv::util;

// NOTE: Below are the "standard" (NTSC and ITU Rec.601) RGB to luma conversion
// coefficients. More accurate coefficents, given as comments on the right, are
// found at http://www.brucelindbloom.com/index.html?WorkingSpaceInfo.html and
// https://www.imagemagick.org/include/api/pixel.php.
static constexpr float R2YF = 0.299f; // 0.298839
static constexpr float G2YF = 0.587f; // 0.586811
static constexpr float B2YF = 0.114f; // 0.114350

static constexpr int gray_shift = 15;
static constexpr int yuv_shift  = 14;
static constexpr int RY15       = 9798;  // == R2YF*32768 + 0.5
static constexpr int GY15       = 19235; // == G2YF*32768 + 0.5
static constexpr int BY15       = 3735;  // == B2YF*32768 + 0.5

static constexpr int R2Y = 4899; // == R2YF*16384
static constexpr int G2Y = 9617; // == G2YF*16384
static constexpr int B2Y = 1868; // == B2YF*16384
static_assert(R2Y + G2Y + B2Y == (1 << yuv_shift), "BT.601 luma row must be normalized");
static constexpr int R2VI = 14369; // == R2VF*16384
static constexpr int B2UI = 8061;  // == B2UF*16384

static constexpr float B2UF = 0.492f; // 0.492111: U = (B - Y) * B2UF + 0.5
static constexpr float R2VF = 0.877f; // 0.877283: V = (R - Y) * R2VF + 0.5

static constexpr int U2BI = 33292;
static constexpr int U2GI = -6472;
static constexpr int V2GI = -9519;
static constexpr int V2RI = 18678;

static constexpr float U2BF = 2.032f;
static constexpr float U2GF = -0.395f;
static constexpr float V2GF = -0.581f;
static constexpr float V2RF = 1.140f;

// Coefficients for YUV420sp to RGB conversion
static constexpr int ITUR_BT_601_CY    = 1220542;
static constexpr int ITUR_BT_601_CUB   = 2116026;
static constexpr int ITUR_BT_601_CUG   = -409993;
static constexpr int ITUR_BT_601_CVG   = -852492;
static constexpr int ITUR_BT_601_CVR   = 1673527;
static constexpr int ITUR_BT_601_SHIFT = 20;
// Coefficients for RGB to YUV420p conversion
static constexpr int ITUR_BT_601_CRY = 269484;
static constexpr int ITUR_BT_601_CGY = 528482;
static constexpr int ITUR_BT_601_CBY = 102760;
static constexpr int ITUR_BT_601_CRU = -155188;
static constexpr int ITUR_BT_601_CGU = -305135;
static constexpr int ITUR_BT_601_CBU = 460324;
static constexpr int ITUR_BT_601_CGV = -385875;
static constexpr int ITUR_BT_601_CBV = -74448;

#define CV_DESCALE(x, n) (((x) + (1 << ((n)-1))) >> (n))

#define BLOCK 32

#define DEVICE_INLINE __device__ __forceinline__
#define GLOBAL_BOUNDS __global__ __launch_bounds__(Policy::BlockSize)

namespace {

using uchar = unsigned char;

// Opaque alpha for an image with base type BT: the dtype maximum for integers, 1 for the float
// family (including __half, whose maximum is not a constant expression).
template<typename BT>
inline __host__ __device__ BT Alpha()
{
    return cvcuda::priv::PhotometricUpperBound<BT>();
}

// The planar kernels map the batch onto grid dimension z, which CUDA caps at 65535.
inline void RequirePlanarBatchFitsGridZ(int numSamples)
{
    if (numSamples > 65535)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor requires numImages <= 65535 (CUDA grid-z limit)");
    }
}

using ElemType    = cvcuda::priv::legacy_format::DataTypeCode;
using ImageLayout = cvcuda::priv::legacy_format::DataFormatCode;
using cvcuda::priv::legacy_format::ClassifyDataFormat;
using cvcuda::priv::legacy_format::ClassifyDataType;
using cvcuda::priv::legacy_format::IsPlanar;

struct ImageShape
{
    int N; // batch
    int C; // channel
    int H; // height
    int W; // width

    bool operator==(const ImageShape &s) const
    {
        return s.N == N && s.H == H && s.W == W && s.C == C;
    }

    bool operator!=(const ImageShape &s) const
    {
        return !(*this == s);
    }
};

inline ImageShape GetImageShape(const nvcv::TensorDataAccessStridedImagePlanar &access)
{
    return ImageShape{static_cast<int>(access.numSamples()), access.numChannels(), access.numRows(), access.numCols()};
}

// Unbatched tensors have no sample stride; check every stored stride and the full address span.
inline bool NeedsWideStrides(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData)
{
    for (const auto *data : {&inData, &outData})
    {
        int64_t offset = 0;
        for (int dim = 0; dim < data->rank(); ++dim)
        {
            const int64_t stride = data->stride(dim);
            if (stride < 0 || stride > cuda::TypeTraits<int32_t>::max
                || (stride > 0 && data->shape(dim) - 1 > (cuda::TypeTraits<int32_t>::max - offset) / stride))
            {
                return true;
            }
            offset += (data->shape(dim) - 1) * stride;
        }
    }
    return false;
}

// Calls `launch` with interleaved (NHW) source/destination wrappers whose stride type follows `wide`.
template<typename SrcT, typename DstT, bool ForceWideHalf = true, class LaunchOpT>
inline void WithTensorWrapsNHW(bool wide, const nvcv::TensorDataStridedCuda &inData,
                               const nvcv::TensorDataStridedCuda &outData, LaunchOpT &&launch)
{
    if (wide || (ForceWideHalf && std::is_same_v<cuda::BaseType<SrcT>, __half>))
    {
        launch(cuda::CreateTensorWrapNHW<const SrcT>(inData), cuda::CreateTensorWrapNHW<DstT>(outData));
    }
    else
    {
        launch(cuda::CreateTensorWrapNHW<const SrcT, int32_t>(inData),
               cuda::CreateTensorWrapNHW<DstT, int32_t>(outData));
    }
}

// Calls `launch` with planar (NCHW) source/destination wrappers whose stride type follows `wide`.
template<typename SrcT, typename DstT, bool ForceWideHalf = true, class LaunchOpT>
inline void WithTensorWrapsNCHW(bool wide, const nvcv::TensorDataStridedCuda &inData,
                                const nvcv::TensorDataStridedCuda &outData, LaunchOpT &&launch)
{
    if (wide || (ForceWideHalf && std::is_same_v<cuda::BaseType<SrcT>, __half>))
    {
        launch(cuda::CreateTensorWrapNCHW<const SrcT>(inData), cuda::CreateTensorWrapNCHW<DstT>(outData));
    }
    else
    {
        launch(cuda::CreateTensorWrapNCHW<const SrcT, int32_t>(inData),
               cuda::CreateTensorWrapNCHW<DstT, int32_t>(outData));
    }
}

namespace tensor {

using AlphaTensorWrap      = cuda::TensorWrap<uchar, -1, -1, -1, -1>;
using ConstAlphaTensorWrap = cuda::TensorWrap<const uchar, -1, -1, -1, -1>;

inline bool IsAlphaConversion(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_RGBA2mRGBA || code == NVCV_COLOR_mRGBA2RGBA || code == NVCV_COLOR_LA2mLA
        || code == NVCV_COLOR_mLA2LA;
}

inline bool IsPremultiply(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_RGBA2mRGBA || code == NVCV_COLOR_LA2mLA;
}

inline int AlphaChannels(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_LA2mLA || code == NVCV_COLOR_mLA2LA ? 2 : 4;
}

inline __device__ uchar ConvertAlphaComponent(uchar color, uchar alpha, bool premultiply)
{
    if (premultiply)
        return static_cast<uchar>((static_cast<unsigned>(color) * alpha + 127) / 255);
    if (alpha == 0 || alpha == 255)
        return color;
    return static_cast<uchar>(min(255u, static_cast<unsigned>(color) * 255 / alpha));
}

template<class Value>
inline __device__ Value *AlphaPtr(const cuda::TensorWrap<Value, -1, -1, -1, -1> &data, int sample, int row, int col,
                                  int channel, int, bool)
{
    return data.ptr(sample, row, col, channel);
}

template<class Value>
inline __device__ Value *AlphaPtr(const cuda::ImageBatchVarShapeWrap<Value> &images, int sample, int row, int col,
                                  int channel, int channels, bool planar)
{
    const int     plane  = planar ? channel : 0;
    const int64_t offset = static_cast<int64_t>(row) * images.rowStride(sample, plane)
                         + (planar ? col : static_cast<int64_t>(col) * channels + channel);
    return images.ptr(sample, plane, 0, 0) + offset;
}

template<int Channels, class SrcWrap, class DstWrap>
__global__ void AlphaKernel(SrcWrap src, DstWrap dst, bool premultiply, int width = 0, int height = 0,
                            bool planar = false)
{
    const int col    = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    const int row    = blockIdx.y * blockDim.y + threadIdx.y;
    const int sample = blockIdx.z;
    if constexpr (!std::is_same_v<SrcWrap, ConstAlphaTensorWrap>)
    {
        width  = src.width(sample);
        height = src.height(sample);
    }
    if (col >= width || row >= height)
        return;
    for (int pixel = 0; pixel < 2; ++pixel)
    {
        if (pixel * blockDim.x >= width - col)
            return;
        const int   pixelCol = col + pixel * blockDim.x;
        const uchar alpha    = *AlphaPtr(src, sample, row, pixelCol, Channels - 1, Channels, planar);
        for (int channel = 0; channel < Channels - 1; ++channel)
            *AlphaPtr(dst, sample, row, pixelCol, channel, Channels, planar) = ConvertAlphaComponent(
                *AlphaPtr(src, sample, row, pixelCol, channel, Channels, planar), alpha, premultiply);
        *AlphaPtr(dst, sample, row, pixelCol, Channels - 1, Channels, planar) = alpha;
    }
}

inline uint64_t AlphaTensorSpan(const nvcv::TensorDataStridedCuda &data)
{
    uint64_t span = 1;
    for (int axis = data.rank() - 1; axis >= 0; --axis)
    {
        const int64_t extent = data.shape(axis), stride = data.stride(axis);
        if (extent == 1)
            continue;
        if (stride <= 0
            || static_cast<uint64_t>(extent - 1)
                   > (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - span) / stride)
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid alpha conversion tensor strides");
        span += static_cast<uint64_t>(extent - 1) * stride;
    }
    if (span > std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(data.basePtr()))
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Alpha conversion tensor address overflow");
    return span;
}

inline void AlphaConvert(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                         NVCVColorConversionCode code, cudaStream_t stream)
{
    if (inData.layout() != outData.layout() || inData.shape() != outData.shape())
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Alpha conversion tensor shapes and layouts must match");
    for (int axis = 0; axis < inData.rank(); ++axis)
        if (inData.shape(axis) <= 0 || inData.shape(axis) > std::numeric_limits<int>::max())
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                  "Alpha conversion tensor dimensions must fit positive int32");
    const auto input    = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    const auto output   = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    const int  channels = AlphaChannels(code);
    if (!input || !output || inData.dtype() != nvcv::TYPE_U8 || outData.dtype() != nvcv::TYPE_U8
        || input->numChannels() != channels || input->numSamples() > 65535)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Alpha conversion requires matching U8 LA/RGBA tensors");
    const uint64_t  inputSpan = AlphaTensorSpan(inData), outputSpan = AlphaTensorSpan(outData);
    const uintptr_t inputBase  = reinterpret_cast<uintptr_t>(inData.basePtr());
    const uintptr_t outputBase = reinterpret_cast<uintptr_t>(outData.basePtr());
    if (inputBase < outputBase + outputSpan && outputBase < inputBase + inputSpan)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Alpha conversion input/output storage must not overlap");
    ConstAlphaTensorWrap src{inData.basePtr(), input->sampleStride(), input->rowStride(), input->colStride(),
                             input->chStride()};
    AlphaTensorWrap      dst{outData.basePtr(), output->sampleStride(), output->rowStride(), output->colStride(),
                        output->chStride()};
    const dim3           block{32, 8};
    const dim3           grid{static_cast<unsigned>(util::DivUp(static_cast<int64_t>(input->numCols()), 64)),
                    static_cast<unsigned>(util::DivUp(input->numRows(), 8)),
                    static_cast<unsigned>(input->numSamples())};
    if (channels == 2)
        AlphaKernel<2><<<grid, block, 0, stream>>>(src, dst, IsPremultiply(code), input->numCols(), input->numRows());
    else
        AlphaKernel<4><<<grid, block, 0, stream>>>(src, dst, IsPremultiply(code), input->numCols(), input->numRows());
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T, typename StrideT>
using TensorWrap3D = nvcv::cuda::Tensor3DWrap<T, StrideT>;

template<typename T, typename StrideT>
using TensorWrap4D = nvcv::cuda::Tensor4DWrap<T, StrideT>;

template<int BlockWidth_, int BlockHeight_, int RowsPerThread_>
struct CvtKernelPolicy
{
    static_assert(BlockWidth_ % 32 == 0);
    static constexpr int BlockWidth      = BlockWidth_;
    static constexpr int BlockHeight     = BlockHeight_;
    static constexpr int BlockSize       = BlockWidth * BlockHeight;
    static constexpr int RowsPerThread   = RowsPerThread_;
    static constexpr int TileWidth       = BlockWidth;
    static constexpr int TileHeight      = BlockHeight * RowsPerThread;
    static constexpr int ThreadRowStride = BlockHeight;
};

template<typename Policy, int N_IN, int N_OUT, typename EltT, typename LoadOpT, typename ConvOpT, typename StoreOpT>
DEVICE_INLINE void color_conversion_common(LoadOpT load_op, ConvOpT conv_op, StoreOpT store_op, int2 size)
{
    const int x         = blockIdx.x * Policy::TileWidth + threadIdx.x;
    const int y0        = blockIdx.y * Policy::TileHeight + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (x >= size.x)
    {
        return;
    }

    // Branchless efficient path for inner blocks.
    if (y0 + Policy::TileHeight <= size.y)
    {
        EltT r_in[Policy::RowsPerThread][N_IN];
        EltT r_out[Policy::RowsPerThread][N_OUT];

#pragma unroll
        for (int i = 0; i < Policy::RowsPerThread; i++)
        {
            const int y = y0 + Policy::ThreadRowStride * i;
            load_op(r_in[i], batch_idx, x, y);
        }
#pragma unroll
        for (int i = 0; i < Policy::RowsPerThread; i++) conv_op(r_in[i], r_out[i]);
#pragma unroll
        for (int i = 0; i < Policy::RowsPerThread; i++)
        {
            const int y = y0 + Policy::ThreadRowStride * i;
            store_op(r_out[i], batch_idx, x, y);
        }
    }
    else
    {
        int y = y0;
        for (int i = 0; i < Policy::RowsPerThread && y < size.y; i++)
        {
            EltT r_in[N_IN];
            EltT r_out[N_OUT];

            load_op(r_in, batch_idx, x, y);
            conv_op(r_in, r_out);
            store_op(r_out, batch_idx, x, y);

            y += Policy::ThreadRowStride;
        }
    }
}

template<typename SrcT, typename EltT, typename StrideT>
DEVICE_INLINE void load3(const TensorWrap3D<const SrcT, StrideT> &src, EltT &C0, EltT &C1, EltT &C2, int batch_idx,
                         int x, int y)
{
    SrcT vec = *src.ptr(batch_idx, y, x);
    C0       = vec.x;
    C1       = vec.y;
    C2       = vec.z;
}

template<typename DstT, typename EltT, typename StrideT>
DEVICE_INLINE void store3(const TensorWrap3D<DstT, StrideT> &dst, EltT C0, EltT C1, EltT C2, int batch_idx, int x,
                          int y)
{
    DstT vec;
    vec.x                     = C0;
    vec.y                     = C1;
    vec.z                     = C2;
    *dst.ptr(batch_idx, y, x) = vec;
}

template<typename SrcT, typename EltT, typename StrideT>
DEVICE_INLINE void load_bgra(const TensorWrap3D<const SrcT, StrideT> &src, EltT &B, EltT &G, EltT &R, EltT &A,
                             int batch_idx, int x, int y, int bidx, int = 0)
{
    SrcT vec = *src.ptr(batch_idx, y, x);
    B        = bidx == 0 ? vec.x : vec.z;
    G        = vec.y;
    R        = bidx == 0 ? vec.z : vec.x;
    if constexpr (nvcv::cuda::NumComponents<SrcT> == 4)
    {
        A = vec.w;
    }
    else
    {
        A = Alpha<EltT>();
    }
}

template<typename DstT, typename EltT, typename StrideT>
DEVICE_INLINE void store_bgra(const TensorWrap3D<DstT, StrideT> &dst, EltT B, EltT G, EltT R, EltT A, int batch_idx,
                              int x, int y, int bidx, int = 0)
{
    DstT vec;
    vec.x = bidx == 0 ? B : R;
    vec.y = G;
    vec.z = bidx == 0 ? R : B;
    if constexpr (nvcv::cuda::NumComponents<DstT> == 4)
    {
        vec.w = A;
    }
    *dst.ptr(batch_idx, y, x) = vec;
}

template<typename SrcT, typename EltT, typename StrideT>
DEVICE_INLINE void load3(const TensorWrap4D<const SrcT, StrideT> &src, EltT &C0, EltT &C1, EltT &C2, int batch_idx,
                         int x, int y)
{
    C0 = *src.ptr(batch_idx, 0, y, x);
    C1 = *src.ptr(batch_idx, 1, y, x);
    C2 = *src.ptr(batch_idx, 2, y, x);
}

template<typename DstT, typename EltT, typename StrideT>
DEVICE_INLINE void store3(const TensorWrap4D<DstT, StrideT> &dst, EltT C0, EltT C1, EltT C2, int batch_idx, int x,
                          int y)
{
    *dst.ptr(batch_idx, 0, y, x) = C0;
    *dst.ptr(batch_idx, 1, y, x) = C1;
    *dst.ptr(batch_idx, 2, y, x) = C2;
}

template<typename SrcT, typename EltT, typename StrideT>
DEVICE_INLINE void load_bgra(const TensorWrap4D<const SrcT, StrideT> &src, EltT &B, EltT &G, EltT &R, EltT &A,
                             int batch_idx, int x, int y, int bidx, int srcChannels)
{
    B = *src.ptr(batch_idx, bidx, y, x);
    G = *src.ptr(batch_idx, 1, y, x);
    R = *src.ptr(batch_idx, bidx ^ 2, y, x);
    A = srcChannels == 4 ? *src.ptr(batch_idx, 3, y, x) : Alpha<EltT>();
}

template<class DstWrapper, typename EltT>
DEVICE_INLINE void store_bgra(const DstWrapper &dst, EltT B, EltT G, EltT R, EltT A, int batch_idx, int x, int y,
                              int bidx, int dstChannels)
{
    *dst.ptr(batch_idx, bidx, y, x)     = B;
    *dst.ptr(batch_idx, 1, y, x)        = G;
    *dst.ptr(batch_idx, bidx ^ 2, y, x) = R;
    if (dstChannels == 4)
    {
        *dst.ptr(batch_idx, 3, y, x) = A;
    }
}

template<typename SrcT, typename StrideT>
DEVICE_INLINE auto load_gray(const TensorWrap3D<const SrcT, StrideT> &src, int batch_idx, int col, int row)
{
    return *src.ptr(batch_idx, row, col);
}

template<typename SrcT, typename StrideT>
DEVICE_INLINE auto load_gray(const TensorWrap4D<const SrcT, StrideT> &src, int batch_idx, int col, int row)
{
    return *src.ptr(batch_idx, 0, row, col);
}

template<typename DstT, typename StrideT>
DEVICE_INLINE void store_gray(const TensorWrap3D<DstT, StrideT> &dst, DstT gray, int batch_idx, int col, int row)
{
    *dst.ptr(batch_idx, row, col) = gray;
}

template<typename DstT, typename StrideT>
DEVICE_INLINE void store_gray(const TensorWrap4D<DstT, StrideT> &dst, DstT gray, int batch_idx, int col, int row)
{
    *dst.ptr(batch_idx, 0, row, col) = gray;
}

template<typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void rgb_to_bgr(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int bidx, int srcChannels = 0,
                              int dstChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 4, 4, EltT>(
        [&src, bidx, srcChannels] __device__(EltT(&r_in)[4], int batch_idx, int x, int y)
        { load_bgra(src, r_in[0], r_in[1], r_in[2], r_in[3], batch_idx, x, y, bidx, srcChannels); },
        [] __device__(const EltT(&r_in)[4], EltT(&r_out)[4])
        {
#pragma unroll
            for (int i = 0; i < 4; i++) r_out[i] = r_in[i];
        },
        [&dst, dstChannels] __device__(const EltT(&r_out)[4], int batch_idx, int x, int y)
        { store_bgra(dst, r_out[0], r_out[1], r_out[2], r_out[3], batch_idx, x, y, 0, dstChannels); },
        dstSize);
}

template<typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void gray_to_bgr(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int dstChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 1, 4, EltT>(
        [&src] __device__(EltT(&r_gray)[1], int batch_idx, int x, int y)
        { r_gray[0] = load_gray(src, batch_idx, x, y); },
        [] __device__(const EltT(&r_gray)[1], EltT(&r_BGRA)[4])
        {
#pragma unroll
            for (int i = 0; i < 4; i++) r_BGRA[i] = r_gray[0];
        },
        [&dst, dstChannels] __device__(const EltT(&r_BGRA)[4], int batch_idx, int x, int y)
        { store_bgra(dst, r_BGRA[0], r_BGRA[1], r_BGRA[2], r_BGRA[3], batch_idx, x, y, 0, dstChannels); },
        dstSize);
}

// Maps a *_GRAY_TV code to its OpenCV-rounding twin; other codes pass through unchanged.
inline NVCVColorConversionCode GrayBaseCode(NVCVColorConversionCode code)
{
    switch (code)
    {
    case NVCV_COLOR_RGB2GRAY_TV:
        return NVCV_COLOR_RGB2GRAY;
    case NVCV_COLOR_BGR2GRAY_TV:
        return NVCV_COLOR_BGR2GRAY;
    case NVCV_COLOR_RGBA2GRAY_TV:
        return NVCV_COLOR_RGBA2GRAY;
    case NVCV_COLOR_BGRA2GRAY_TV:
        return NVCV_COLOR_BGRA2GRAY;
    default:
        return code;
    }
}

template<typename T>
DEVICE_INLINE T TorchVisionGray(T b, T g, T r)
{
    float gray = __fmul_rn((float)r, 0.2989f);
    if constexpr (std::is_same_v<T, __half>)
    {
        gray = (float)__float2half_rn(gray);
        gray = (float)__float2half_rn(__fmaf_rn((float)g, 0.587f, gray));
        return __float2half_rn(__fmaf_rn((float)b, 0.114f, gray));
    }
    else
    {
        gray = __fmaf_rn((float)g, 0.587f, gray);
        gray = __fmaf_rn((float)b, 0.114f, gray);
        return static_cast<T>(gray);
    }
}

template<typename Policy, bool TorchVision, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void bgr_to_gray(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int bidx, int srcChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 3, 1, EltT>(
        [&src, bidx, srcChannels] __device__(EltT(&r_BGR)[3], int batch_idx, int x, int y)
        {
            EltT A;
            load_bgra(src, r_BGR[0], r_BGR[1], r_BGR[2], A, batch_idx, x, y, bidx, srcChannels);
        },
        [] __device__(const EltT(&r_BGR)[3], EltT(&r_gray)[1])
        {
            if constexpr (TorchVision)
                r_gray[0] = TorchVisionGray(r_BGR[0], r_BGR[1], r_BGR[2]);
            else if constexpr (std::is_integral_v<EltT>)
                r_gray[0]
                    = (EltT)CV_DESCALE((int)r_BGR[0] * BY15 + (int)r_BGR[1] * GY15 + (int)r_BGR[2] * RY15, gray_shift);
            else
                r_gray[0] = (EltT)(r_BGR[0] * B2YF + r_BGR[1] * G2YF + r_BGR[2] * R2YF);
        },
        [&dst] __device__(const EltT(&r_gray)[1], int batch_idx, int x, int y)
        { store_gray(dst, r_gray[0], batch_idx, x, y); },
        dstSize);
}

template<typename T>
DEVICE_INLINE void bgr_to_yuv_int(T B_, T G_, T R_, T &Y_, T &Cb_, T &Cr_)
{
    constexpr int C0 = R2Y, C1 = G2Y, C2 = B2Y, C3 = R2VI, C4 = B2UI;
    constexpr int delta = ((T)(cuda::TypeTraits<T>::max / 2 + 1)) << yuv_shift;

    const int B = B_, G = G_, R = R_;

    const int Y  = CV_DESCALE(R * C0 + G * C1 + B * C2, yuv_shift);
    const int Cr = CV_DESCALE((R - Y) * C3 + delta, yuv_shift);
    const int Cb = CV_DESCALE((B - Y) * C4 + delta, yuv_shift);

    Y_  = cuda::SaturateCast<T>(Y);
    Cb_ = cuda::SaturateCast<T>(Cb);
    Cr_ = cuda::SaturateCast<T>(Cr);
}

DEVICE_INLINE void bgr_to_yuv_float(float B, float G, float R, float &Y, float &Cb, float &Cr)
{
    constexpr float C0 = R2YF, C1 = G2YF, C2 = B2YF, C3 = R2VF, C4 = B2UF;
    constexpr float delta = 0.5f;

    Y  = R * C0 + G * C1 + B * C2;
    Cr = (R - Y) * C3 + delta;
    Cb = (B - Y) * C4 + delta;
}

// __half overload: the float helper's reference outputs cannot bind to __half, so compute in
// float (the __half inputs widen losslessly) and round once on the outputs.
DEVICE_INLINE void bgr_to_yuv_half(__half B, __half G, __half R, __half &Y_, __half &Cb_, __half &Cr_)
{
    float Y, Cb, Cr;
    bgr_to_yuv_float(B, G, R, Y, Cb, Cr);
    Y_  = cuda::SaturateCast<__half>(Y);
    Cb_ = cuda::SaturateCast<__half>(Cb);
    Cr_ = cuda::SaturateCast<__half>(Cr);
}

template<typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void bgr_to_yuv(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int bidx, int srcChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src, bidx, srcChannels] __device__(EltT(&r_BGR)[3], int batch_idx, int x, int y)
        {
            EltT A;
            load_bgra(src, r_BGR[0], r_BGR[1], r_BGR[2], A, batch_idx, x, y, bidx, srcChannels);
        },
        [] __device__(const EltT(&r_BGR)[3], EltT(&r_YCbCr)[3])
        {
            if constexpr (std::is_integral_v<EltT>)
                bgr_to_yuv_int(r_BGR[0], r_BGR[1], r_BGR[2], r_YCbCr[0], r_YCbCr[1], r_YCbCr[2]);
            else if constexpr (std::is_same_v<EltT, __half>)
                bgr_to_yuv_half(r_BGR[0], r_BGR[1], r_BGR[2], r_YCbCr[0], r_YCbCr[1], r_YCbCr[2]);
            else
                bgr_to_yuv_float(r_BGR[0], r_BGR[1], r_BGR[2], r_YCbCr[0], r_YCbCr[1], r_YCbCr[2]);
        },
        [&dst] __device__(const EltT(&r_YCbCr)[3], int batch_idx, int x, int y)
        { store3(dst, r_YCbCr[0], r_YCbCr[1], r_YCbCr[2], batch_idx, x, y); },
        dstSize);
}

template<typename T>
DEVICE_INLINE void yuv_to_bgr_int(T Y_, T Cb_, T Cr_, T &B_, T &G_, T &R_)
{
    constexpr int C0 = V2RI, C1 = V2GI, C2 = U2GI, C3 = U2BI;
    constexpr int delta = ((T)(cuda::TypeTraits<T>::max / 2 + 1));

    const int Y = Y_, Cb = Cb_, Cr = Cr_;
    const int B = Y + CV_DESCALE((Cb - delta) * C3, yuv_shift);
    const int G = Y + CV_DESCALE((Cb - delta) * C2 + (Cr - delta) * C1, yuv_shift);
    const int R = Y + CV_DESCALE((Cr - delta) * C0, yuv_shift);

    B_ = cuda::SaturateCast<T>(B);
    G_ = cuda::SaturateCast<T>(G);
    R_ = cuda::SaturateCast<T>(R);
}

DEVICE_INLINE void yuv_to_bgr_flt(float Y, float Cb, float Cr, float &B, float &G, float &R)
{
    constexpr float C0 = V2RF, C1 = V2GF, C2 = U2GF, C3 = U2BF;
    constexpr float delta = 0.5f;

    B = Y + (Cb - delta) * C3;
    G = Y + (Cb - delta) * C2 + (Cr - delta) * C1;
    R = Y + (Cr - delta) * C0;
}

// __half overload: compute in float and round once on the outputs (see bgr_to_yuv_half).
DEVICE_INLINE void yuv_to_bgr_half(__half Y, __half Cb, __half Cr, __half &B_, __half &G_, __half &R_)
{
    float B, G, R;
    yuv_to_bgr_flt(Y, Cb, Cr, B, G, R);
    B_ = cuda::SaturateCast<__half>(B);
    G_ = cuda::SaturateCast<__half>(G);
    R_ = cuda::SaturateCast<__half>(R);
}

template<typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void yuv_to_bgr(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int bidx, int dstChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src] __device__(EltT(&r_YCbCr)[3], int batch_idx, int x, int y)
        { load3(src, r_YCbCr[0], r_YCbCr[1], r_YCbCr[2], batch_idx, x, y); },
        [] __device__(const EltT(&r_YCbCr)[3], EltT(&r_BGR)[3])
        {
            if constexpr (std::is_integral_v<EltT>)
                yuv_to_bgr_int(r_YCbCr[0], r_YCbCr[1], r_YCbCr[2], r_BGR[0], r_BGR[1], r_BGR[2]);
            else if constexpr (std::is_same_v<EltT, __half>)
                yuv_to_bgr_half(r_YCbCr[0], r_YCbCr[1], r_YCbCr[2], r_BGR[0], r_BGR[1], r_BGR[2]);
            else
                yuv_to_bgr_flt(r_YCbCr[0], r_YCbCr[1], r_YCbCr[2], r_BGR[0], r_BGR[1], r_BGR[2]);
        },
        [&dst, bidx, dstChannels] __device__(const EltT(&r_BGR)[3], int batch_idx, int x, int y)
        { store_bgra(dst, r_BGR[0], r_BGR[1], r_BGR[2], Alpha<EltT>(), batch_idx, x, y, bidx, dstChannels); },
        dstSize);
}

DEVICE_INLINE void bgr_to_hsv_uchar(uchar b8, uchar g8, uchar r8, uchar &h8, uchar &s8, uchar &v8, bool isFullRange)
{
    const int hrange    = isFullRange ? 256 : 180;
    const int hsv_shift = 12;

    const int b = (int)b8;
    const int g = (int)g8;
    const int r = (int)r8;

    const int vmin = cuda::min(b, cuda::min(g, r));
    const int v    = cuda::max(b, cuda::max(g, r));

    const int diff = v - vmin;
    const int vr   = v == r ? -1 : 0;
    const int vg   = v == g ? -1 : 0;

    const int hdiv_table = diff == 0 ? 0 : cuda::SaturateCast<int>((hrange << hsv_shift) / (6.f * diff));
    const int sdiv_table = v == 0 ? 0 : cuda::SaturateCast<int>((255 << hsv_shift) / (float)v);

    const int s = (diff * sdiv_table + (1 << (hsv_shift - 1))) >> hsv_shift;
    int       h = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));

    h = (h * hdiv_table + (1 << (hsv_shift - 1))) >> hsv_shift;
    h += h < 0 ? hrange : 0;

    h8 = cuda::SaturateCast<uint8_t>(h);
    s8 = (uint8_t)s;
    v8 = (uint8_t)v;
}

DEVICE_INLINE void bgr_to_hsv_float(float b, float g, float r, float &h, float &s, float &v)
{
    float vmin = cuda::min(r, cuda::min(g, b));
    v          = cuda::max(r, cuda::max(g, b));
    float diff = v - vmin;
    s          = diff / (fabs(v) + FLT_EPSILON);
    diff       = 60.f / (diff + FLT_EPSILON);

    // clang-format off
    if      (v == r) h = (g - b) * diff;
    else if (v == g) h = (b - r) * diff + 120.f;
    else             h = (r - g) * diff + 240.f;

    if (h < 0.f) h += 360.f;
    // clang-format on
}

// __half overload: compute in float and round once on the outputs (see bgr_to_yuv_half). Hue
// keeps the float path's [0, 360) range; the FULL-range flag only affects 8-bit inputs.
DEVICE_INLINE void bgr_to_hsv_half(__half b, __half g, __half r, __half &h_, __half &s_, __half &v_)
{
    float h, s, v;
    bgr_to_hsv_float(b, g, r, h, s, v);
    h_ = cuda::SaturateCast<__half>(h);
    s_ = cuda::SaturateCast<__half>(s);
    v_ = cuda::SaturateCast<__half>(v);
}

template<typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void bgr_to_hsv(const SrcWrapper src, const DstWrapper dst, int2 dstSize, int bidx, bool isFullRange,
                              int srcChannels = 0)
{
    using EltT = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src, bidx, srcChannels] __device__(EltT(&r_BGR)[3], int batch_idx, int x, int y)
        {
            EltT A;
            load_bgra(src, r_BGR[0], r_BGR[1], r_BGR[2], A, batch_idx, x, y, bidx, srcChannels);
        },
        [isFullRange] __device__(const EltT(&r_BGR)[3], EltT(&r_HSV)[3])
        {
            if constexpr (std::is_integral_v<EltT>)
                bgr_to_hsv_uchar(r_BGR[0], r_BGR[1], r_BGR[2], r_HSV[0], r_HSV[1], r_HSV[2], isFullRange);
            else if constexpr (std::is_same_v<EltT, __half>)
                bgr_to_hsv_half(r_BGR[0], r_BGR[1], r_BGR[2], r_HSV[0], r_HSV[1], r_HSV[2]);
            else
                bgr_to_hsv_float(r_BGR[0], r_BGR[1], r_BGR[2], r_HSV[0], r_HSV[1], r_HSV[2]);
        },
        [&dst] __device__(const EltT(&r_HSV)[3], int batch_idx, int x, int y)
        { store3(dst, r_HSV[0], r_HSV[1], r_HSV[2], batch_idx, x, y); },
        dstSize);
}

template<bool RGB2Lab, bool BGR, bool SRGB, typename Policy, class SrcWrapper, class DstWrapper>
GLOBAL_BOUNDS void rgb_lab(const SrcWrapper src, const DstWrapper dst, int2 dstSize)
{
    using T = std::remove_const_t<cuda::BaseType<typename SrcWrapper::ValueType>>;
    color_conversion_common<Policy, 3, 3, T>(
        [&src] __device__(T(&r_in)[3], int batch_idx, int x, int y)
        { load3(src, r_in[0], r_in[1], r_in[2], batch_idx, x, y); },
        [] __device__(const T(&r_in)[3], T(&r_out)[3])
        {
            if constexpr (RGB2Lab)
            {
                cvcuda::priv::lab::RGBToLab<SRGB, false>(r_in[BGR ? 2 : 0], r_in[1], r_in[BGR ? 0 : 2], r_out[0],
                                                         r_out[1], r_out[2]);
            }
            else
            {
                cvcuda::priv::lab::LabToRGB<SRGB, false>(r_in[0], r_in[1], r_in[2], r_out[BGR ? 2 : 0], r_out[1],
                                                         r_out[BGR ? 0 : 2]);
            }
        },
        [&dst] __device__(const T(&r_out)[3], int batch_idx, int x, int y)
        { store3(dst, r_out[0], r_out[1], r_out[2], batch_idx, x, y); },
        dstSize);
}

template<typename T>
DEVICE_INLINE T select4_reg(const T (&tab)[4], int idx)
{
    // Random access in a register array of size 4, with 6 instructions.
    // The compiler was generating 10 instructions for tab[idx].
    T out;
    out = idx == 1 ? tab[1] : tab[0];
    out = idx == 2 ? tab[2] : out;
    out = idx == 3 ? tab[3] : out;
    return out;
}

DEVICE_INLINE void hsv_to_bgr_float(float h, float s, float v, float &b, float &g, float &r)
{
    if (s == 0)
        b = g = r = v;
    else
    {
        h += 6 * (h < 0);
        int idx = static_cast<int>(h); // Sector index.
        h -= idx;                      // Fractional part of h.
        idx = (idx % 6) << 2;          // Shift index for sector LUT.

        // clang-format off
        const float tab[4] {v,
                            v * (1 - s),
                            v * (1 - s * h),
                            v * (1 - s * (1 - h))};
        // clang-format on

        constexpr int32_t idx_lutb = 0x00200311;
        constexpr int32_t idx_lutg = 0x00112003;
        constexpr int32_t idx_lutr = 0x00031120;

        b = select4_reg(tab, (idx_lutb >> idx) & 0xf);
        g = select4_reg(tab, (idx_lutg >> idx) & 0xf);
        r = select4_reg(tab, (idx_lutr >> idx) & 0xf);
    }
}

template<typename Policy, typename SrcT, typename DstT, typename StrideT>
GLOBAL_BOUNDS void hsv_to_bgr_nhwc(const TensorWrap3D<const SrcT, StrideT> src, const TensorWrap3D<DstT, StrideT> dst,
                                   int2 dstSize, int bidx, bool isFullRange)
{
    using EltT = nvcv::cuda::BaseType<SrcT>;
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src] __device__(EltT(&r_HSV)[3], int batch_idx, int x, int y)
        { load3(src, r_HSV[0], r_HSV[1], r_HSV[2], batch_idx, x, y); },
        [isFullRange] __device__(const EltT(&r_HSV)[3], EltT(&r_BGR)[3])
        {
            if constexpr (std::is_same_v<EltT, uchar>)
            {
                const float     scaleH  = isFullRange ? (6.0f / 256.0f) : (6.0f / 180.0f);
                constexpr float scaleSV = 1.0f / 255.0f;

                float Bf, Gf, Rf;

                hsv_to_bgr_float((float)r_HSV[0] * scaleH, r_HSV[1] * scaleSV, r_HSV[2] * scaleSV, Bf, Gf, Rf);

                r_BGR[0] = cuda::SaturateCast<uchar>(Bf * 255.0f);
                r_BGR[1] = cuda::SaturateCast<uchar>(Gf * 255.0f);
                r_BGR[2] = cuda::SaturateCast<uchar>(Rf * 255.0f);
            }
            else if constexpr (std::is_same_v<EltT, __half>)
            {
                // hsv_to_bgr_float's reference outputs cannot bind to __half: compute in float
                // (H scaling matches the float path) and round once on the stores.
                constexpr float scaleH = 6.0f / 360.0f;

                float B, G, R;

                hsv_to_bgr_float(r_HSV[0] * scaleH, r_HSV[1], r_HSV[2], B, G, R);

                r_BGR[0] = cuda::SaturateCast<EltT>(B);
                r_BGR[1] = cuda::SaturateCast<EltT>(G);
                r_BGR[2] = cuda::SaturateCast<EltT>(R);
            }
            else
            {
                constexpr float scaleH = 6.0f / 360.0f;

                hsv_to_bgr_float(r_HSV[0] * scaleH, r_HSV[1], r_HSV[2], r_BGR[0], r_BGR[1], r_BGR[2]);
            }
        },
        [&dst, bidx] __device__(const EltT(&r_BGR)[3], int batch_idx, int x, int y)
        { store_bgra(dst, r_BGR[0], r_BGR[1], r_BGR[2], Alpha<EltT>(), batch_idx, x, y, bidx); },
        dstSize);
}

template<typename Policy, typename SrcT, typename DstT, typename StrideT>
GLOBAL_BOUNDS void hsv_to_bgr_nchw(const TensorWrap4D<const SrcT, StrideT> src, const TensorWrap4D<DstT, StrideT> dst,
                                   int2 dstSize, int bidx, bool isFullRange, int dstChannels)
{
    using EltT = nvcv::cuda::BaseType<SrcT>;
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src] __device__(EltT(&r_HSV)[3], int batch_idx, int x, int y)
        { load3(src, r_HSV[0], r_HSV[1], r_HSV[2], batch_idx, x, y); },
        [isFullRange] __device__(const EltT(&r_HSV)[3], EltT(&r_BGR)[3])
        {
            if constexpr (std::is_same_v<EltT, uchar>)
            {
                const float     scaleH  = isFullRange ? (6.0f / 256.0f) : (6.0f / 180.0f);
                constexpr float scaleSV = 1.0f / 255.0f;

                float Bf, Gf, Rf;

                hsv_to_bgr_float((float)r_HSV[0] * scaleH, r_HSV[1] * scaleSV, r_HSV[2] * scaleSV, Bf, Gf, Rf);

                r_BGR[0] = cuda::SaturateCast<uchar>(Bf * 255.0f);
                r_BGR[1] = cuda::SaturateCast<uchar>(Gf * 255.0f);
                r_BGR[2] = cuda::SaturateCast<uchar>(Rf * 255.0f);
            }
            else if constexpr (std::is_same_v<EltT, __half>)
            {
                // hsv_to_bgr_float's reference outputs cannot bind to __half: compute in float
                // (H scaling matches the float path) and round once on the stores.
                constexpr float scaleH = 6.0f / 360.0f;

                float B, G, R;

                hsv_to_bgr_float(r_HSV[0] * scaleH, r_HSV[1], r_HSV[2], B, G, R);

                r_BGR[0] = cuda::SaturateCast<EltT>(B);
                r_BGR[1] = cuda::SaturateCast<EltT>(G);
                r_BGR[2] = cuda::SaturateCast<EltT>(R);
            }
            else
            {
                constexpr float scaleH = 6.0f / 360.0f;

                hsv_to_bgr_float(r_HSV[0] * scaleH, r_HSV[1], r_HSV[2], r_BGR[0], r_BGR[1], r_BGR[2]);
            }
        },
        [&dst, bidx, dstChannels] __device__(const EltT(&r_BGR)[3], int batch_idx, int x, int y)
        { store_bgra(dst, r_BGR[0], r_BGR[1], r_BGR[2], Alpha<EltT>(), batch_idx, x, y, bidx, dstChannels); },
        dstSize);
}

template<bool IsSemiPlanar, typename EltT, typename StrideT>
DEVICE_INLINE void load_yuv420(const nvcv::cuda::Tensor4DWrap<const EltT, StrideT> &src, EltT &Y, EltT &U, EltT &V,
                               int2 size, int batch_idx, int x, int y, int uidx)
{
    if constexpr (IsSemiPlanar)
    {
        // U and V are subsampled at half the full resolution (in both x and y), combined (i.e., interleaved), and
        // arranged as full rows after the full resolution Y data. Example memory layout for 4 x 4 image (NV12):
        //   Y_00 Y_01 Y_02 Y_03
        //   Y_10 Y_11 Y_12 Y_13
        //   Y_20 Y_21 Y_22 Y_23
        //   Y_30 Y_31 Y_32 Y_33
        //   U_00 V_00 U_02 V_02
        //   U_20 V_20 U_22 V_22
        // Each U and V value corresponds to a 2x2 block of Y values--e.g. U_00 and V_00 correspond to Y_00, Y_01, Y_10,
        // and Y_11. Each full U-V row represents 2 rows of Y values. Some layouts (e.g., NV21) swap the location
        // of the U and V values in each U-V pair (indicated by the uidx parameter).

        const int uv_y = size.y + y / 2; // The interleaved U-V semi-plane is 1/2 the height of the Y data.
        const int uv_x = (x & ~1);       // Convert x to even # (set lowest bit to 0).

        Y = *src.ptr(batch_idx, y, x);                    // Y (luma) is at full resolution.
        U = *src.ptr(batch_idx, uv_y, uv_x + uidx);       // Some formats swap the U and V elements (as indicated
        V = *src.ptr(batch_idx, uv_y, uv_x + (uidx ^ 1)); //   by the uidx parameter).
    }
    else
    {
        // U and V are subsampled at half the full resolution (in both x and y) and arranged as non-interleaved planes
        // (i.e., planar format). Each subsampled U and V "plane" is arranged as full rows after the full resolution Y
        // data--so two consecutive subsampled U or V rows are combined into one row spanning the same width as the Y
        // plane. Example memory layout for 4 x 4 image (e.g. I420):
        //   Y_00 Y_01 Y_02 Y_03
        //   Y_10 Y_11 Y_12 Y_13
        //   Y_20 Y_21 Y_22 Y_23
        //   Y_30 Y_31 Y_32 Y_33
        //   U_00 U_02 U_20 U_22
        //   V_00 V_02 V_20 V_22
        // Each U and V value corresponds to a 2x2 block of Y values--e.g. U_00 and V_00 correspond to Y_00, Y_01, Y_10,
        // and Y_11. Each full U and V row represents 4 rows of Y values. Some layouts (e.g., YV12) swap the location
        // of the U and V planes (indicated by the uidx parameter).

        const int by = size.y + y / 4; // Base row coordinate for U and V: subsampled plane is 1/4 the height.
        const int h4 = size.y / 4;     // Height (# of rows) of each subsampled U and V plane.

        // Compute x position that combines two subsampled rows into one.
        const int uv_x = (x / 2) + ((size.x / 2) & -((y / 2) & 1)); // Second half of row for odd y coordinates.

        Y = *src.ptr(batch_idx, y, x);                       // Y (luma) is at full resolution.
        U = *src.ptr(batch_idx, by + h4 * uidx, uv_x);       // Some formats swap the U and V "planes" (as indicated
        V = *src.ptr(batch_idx, by + h4 * (uidx ^ 1), uv_x); //   by the uidx parameter).
    }
}

template<bool IsSemiPlanar, typename EltT, typename StrideT>
DEVICE_INLINE void store_yuv420(const TensorWrap4D<EltT, StrideT> &dst, EltT Y, EltT U, EltT V, int2 size,
                                int batch_idx, int x, int y, int uidx)
{
    if constexpr (IsSemiPlanar)
    {
        // See YUV420 semi-planar layout commments in load_yuv420 above.
        *dst.ptr(batch_idx, y, x) = Y; // Y (luma) is at full resolution.
        if (y % 2 == 0 && x % 2 == 0)
        {
            const int uv_y = size.y + y / 2; // The interleaved U-V semi-plane is 1/2 the height of the Y data.
            const int uv_x = (x & ~1);       // Convert x to even # (set lowest bit to 0).

            *dst.ptr(batch_idx, uv_y, uv_x + uidx)       = U; // Some formats swap the U and V elements (as indicated
            *dst.ptr(batch_idx, uv_y, uv_x + (uidx ^ 1)) = V; //   by the uidx parameter).
        }
    }
    else
    {
        // See YUV420 planar layout commments in load_yuv420 above.
        *dst.ptr(batch_idx, y, x, 0) = Y; // Y (luma) is at full resolution.
        if (y % 2 == 0 && x % 2 == 0)
        {
            const int by = size.y + y / 4; // Base row coordinate for U and V: subsampled plane is 1/4 the height.
            const int h4 = size.y / 4;     // Height (# of rows) of each subsampled U and V plane.

            // Compute x position that combines two subsampled rows into one.
            const int uv_x = (x / 2) + ((size.x / 2) & -((y / 2) & 1)); // Second half of row for odd y coordinates.

            *dst.ptr(batch_idx, by + h4 * uidx, uv_x)       = U; // Some formats swap the U and V "planes" (as indicated
            *dst.ptr(batch_idx, by + h4 * (uidx ^ 1), uv_x) = V; //   by the uidx parameter).
        }
    }
}

DEVICE_INLINE void bgr_to_yuv42xxp(const uchar &b, const uchar &g, const uchar &r, uchar &Y, uchar &U, uchar &V)
{
    const int shifted16 = (16 << ITUR_BT_601_SHIFT);
    const int halfShift = (1 << (ITUR_BT_601_SHIFT - 1));
    int       yy        = ITUR_BT_601_CRY * r + ITUR_BT_601_CGY * g + ITUR_BT_601_CBY * b + halfShift + shifted16;

    Y = cuda::SaturateCast<uchar>(yy >> ITUR_BT_601_SHIFT);

    const int shifted128 = (128 << ITUR_BT_601_SHIFT);
    int       uu         = ITUR_BT_601_CRU * r + ITUR_BT_601_CGU * g + ITUR_BT_601_CBU * b + halfShift + shifted128;
    int       vv         = ITUR_BT_601_CBU * r + ITUR_BT_601_CGV * g + ITUR_BT_601_CBV * b + halfShift + shifted128;

    U = cuda::SaturateCast<uchar>(uu >> ITUR_BT_601_SHIFT);
    V = cuda::SaturateCast<uchar>(vv >> ITUR_BT_601_SHIFT);
}

DEVICE_INLINE void yuv42xxp_to_bgr(const int &Y, const int &U, const int &V, uchar &b, uchar &g, uchar &r)
{
    //R = 1.164(Y - 16) + 1.596(V - 128)
    //G = 1.164(Y - 16) - 0.813(V - 128) - 0.391(U - 128)
    //B = 1.164(Y - 16)                  + 2.018(U - 128)

    //R = (1220542(Y - 16) + 1673527(V - 128)                  + (1 << 19)) >> 20
    //G = (1220542(Y - 16) - 852492(V - 128) - 409993(U - 128) + (1 << 19)) >> 20
    //B = (1220542(Y - 16)                  + 2116026(U - 128) + (1 << 19)) >> 20
    const int C0 = ITUR_BT_601_CY, C1 = ITUR_BT_601_CVR, C2 = ITUR_BT_601_CVG, C3 = ITUR_BT_601_CUG,
              C4           = ITUR_BT_601_CUB;
    const int yuv4xx_shift = ITUR_BT_601_SHIFT;

    int yy = cuda::max(0, Y - 16) * C0;
    int uu = U - 128;
    int vv = V - 128;

    r = cuda::SaturateCast<uchar>(CV_DESCALE((yy + C1 * vv), yuv4xx_shift));
    g = cuda::SaturateCast<uchar>(CV_DESCALE((yy + C2 * vv + C3 * uu), yuv4xx_shift));
    b = cuda::SaturateCast<uchar>(CV_DESCALE((yy + C4 * uu), yuv4xx_shift));
}

template<bool IsSemiPlanar, typename Policy, typename SrcT, typename EltT, typename StrideT>
GLOBAL_BOUNDS void bgr_to_yuv420_char_nhwc(const TensorWrap3D<const SrcT, StrideT> src,
                                           const TensorWrap4D<EltT, StrideT> dst, int2 size, int bidx, int uidx)
{
    static_assert(std::is_same_v<nvcv::cuda::BaseType<SrcT>, EltT>);
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src, bidx] __device__(EltT(&r_BGR)[3], int batch_idx, int x, int y)
        {
            EltT A;
            load_bgra(src, r_BGR[0], r_BGR[1], r_BGR[2], A, batch_idx, x, y, bidx);
        },
        [] __device__(const EltT(&r_BGR)[3], EltT(&r_YUV)[3])
        { bgr_to_yuv42xxp(r_BGR[0], r_BGR[1], r_BGR[2], r_YUV[0], r_YUV[1], r_YUV[2]); },
        [&dst, uidx, size] __device__(const EltT(&r_YUV)[3], int batch_idx, int x, int y)
        { store_yuv420<IsSemiPlanar>(dst, r_YUV[0], r_YUV[1], r_YUV[2], size, batch_idx, x, y, uidx); },
        size);
}

template<bool IsSemiPlanar, typename Policy, typename EltT, typename DstT, typename StrideT>
GLOBAL_BOUNDS void yuv420_to_bgr_char_nhwc(const TensorWrap4D<const EltT, StrideT> src,
                                           const TensorWrap3D<DstT, StrideT> dst, int2 size, int bidx, int uidx)
{
    static_assert(std::is_same_v<nvcv::cuda::BaseType<DstT>, EltT>);
    color_conversion_common<Policy, 3, 3, EltT>(
        [&src, uidx, size] __device__(EltT(&r_YUV)[3], int batch_idx, int x, int y)
        { load_yuv420<IsSemiPlanar>(src, r_YUV[0], r_YUV[1], r_YUV[2], size, batch_idx, x, y, uidx); },
        [] __device__(const EltT(&r_YUV)[3], EltT(&r_BGR)[3])
        {
            yuv42xxp_to_bgr(static_cast<int>(r_YUV[0]), static_cast<int>(r_YUV[1]), static_cast<int>(r_YUV[2]),
                            r_BGR[0], r_BGR[1], r_BGR[2]);
        },
        [&dst, bidx] __device__(const EltT(&r_BGR)[3], int batch_idx, int x, int y)
        { store_bgra(dst, r_BGR[0], r_BGR[1], r_BGR[2], Alpha<EltT>(), batch_idx, x, y, bidx); },
        size);
}

// YUV 422 interleaved formats (e.g., YUYV, YVYU, and UYVY) group 2 pixels into groups of 4 elements. Each group of two
// pixels has two distinct luma (Y) values, one for each pixel. The chromaticity values (U and V) are subsampled by a
// factor of two so that there is only one U and one V value for each group of 2 pixels. Example memory layout for
// 4 x 4 image (UYVY format):
//   U_00 Y_00 V_00 Y_01 U_02 Y_02 V_02 Y_03
//   U_10 Y_10 V_10 Y_11 U_12 Y_12 V_12 Y_13
//   U_20 Y_20 V_20 Y_21 U_22 Y_22 V_22 Y_23
//   U_30 Y_30 V_30 Y_31 U_32 Y_32 V_32 Y_33
// Each U and V value corresponds to two Y values--e.g. U_00 and V_00 correspond to Y_00 and Y_10 while U_12 and V_12
// correspond to Y_12 and Y_13. Thus, a given Y value, Y_rc = Y(r,c) (where r is the row, or y coordinate, and c is the
// column, or x coordinate), corresponds to U(r,c') and V(r,c') where c' is the even column coordinate <= c -- that is,
// c' = 2 * floor(c/2) = (c & ~1). Some layouts swap the positions of the chromaticity and luma values (e.g., YUYV)
// (indicated by the yidx parameter) and / or swap the the positions of the U and V chromaticity valus (e.g., YVYU)
// (indicated by the uidx parameter).
// The data layout is treated as a single channel tensor, so each group of 4 values corresponds to two pixels. As such,
// the tensor width is twice the actual pixel width. Thus, it's easiest to process 4 consecutive values (2 pixels) per
// thread.
template<class SrcWrapper, class DstWrapper>
__global__ void yuv422_to_bgr_char_nhwc(SrcWrapper src, DstWrapper dst, int2 dstSize, int dcn, int bidx, int yidx,
                                        int uidx)
{
    using T = typename DstWrapper::ValueType;

    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_y >= dstSize.y)
        return;

    int dst_x = 2 * (blockIdx.x * blockDim.x + threadIdx.x); // Process 2 destination pixels/thread.
    if (dst_x >= dstSize.x)
        return;

    const int batch_idx = blockIdx.z;

    const int src_x = 2 * dst_x;    // Process 4 source elements/thread (i.e., 2 destination pixels).
    const int uv_x  = (src_x & ~3); // Compute "even" x coordinate for U and V (set lowest two bits to 0).

    const T Y0 = *src.ptr(batch_idx, dst_y, src_x + yidx);
    const T Y1 = *src.ptr(batch_idx, dst_y, src_x + yidx + 2);
    const T U  = *src.ptr(batch_idx, dst_y, uv_x + (yidx ^ 1) + uidx);
    const T V  = *src.ptr(batch_idx, dst_y, uv_x + (yidx ^ 1) + (uidx ^ 2));

    T r{0}, g{0}, b{0};

    yuv42xxp_to_bgr(int(Y0), int(U), int(V), b, g, r);

    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = b;
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = g;
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = r;
    if (dcn == 4)
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = Alpha<T>();

    dst_x++; // Move to next output pixel.
    yuv42xxp_to_bgr(int(Y1), int(U), int(V), b, g, r);

    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = b;
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = g;
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = r;
    if (dcn == 4)
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = Alpha<T>();
}

template<class SrcWrapper, class DstWrapper, typename T = typename DstWrapper::ValueType>
__global__ void yuv422_to_gray_char_nhwc(SrcWrapper src, DstWrapper dst, int2 dstSize, int yidx)
{
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_y >= dstSize.y)
        return;

    int dst_x = 2 * (blockIdx.x * blockDim.x + threadIdx.x); // Process 2 destination pixels/thread.
    if (dst_x >= dstSize.x)
        return;

    const int batch_idx = blockIdx.z;

    const int src_x = 2 * dst_x; // Process 4 source elements/thread.

    *dst.ptr(batch_idx, dst_y, dst_x++) = *src.ptr(batch_idx, dst_y, src_x + yidx);
    *dst.ptr(batch_idx, dst_y, dst_x)   = *src.ptr(batch_idx, dst_y, src_x + yidx + 2);
}

// ---------------------------------------------------------------------------------------------------
// Element stream: interleaved channel permutation.
//
// The BGR<->RGB family only moves each element to a different position inside the same pixel, so a
// carrier spanning a whole number of pixels does it with no cross-carrier dependence and no channel
// phase. That is worth doing because the pixel-shaped kernel's access is only as wide as the pixel: a
// uchar3 has alignment 1, so one RGB8 pixel is three 1-byte accesses. A four-pixel carrier moves the
// same bytes in three 4-byte accesses, or one 16-byte access for RGBA8 -- a quarter of the memory
// instructions, and none of the wrap's per-pixel stride arithmetic.
//
// Restricted to 1- and 2-byte element types: from four bytes up a pixel already fills a native vector
// access, so the carrier would be either one pixel wide (no gain) or wider than 16 bytes, which puts a
// warp's lanes far enough apart to lose the coalescing the wider access was for. The planar family
// permutes whole planes rather than elements inside a pixel, which the byte-run plan cannot express,
// and keeps its own kernel.
// ---------------------------------------------------------------------------------------------------

struct alignas(4) CvtStreamGroup12
{
    unsigned int a, b, c;
};

template<int Bytes>
struct CvtStreamGroup;

template<>
struct CvtStreamGroup<12>
{
    using type = CvtStreamGroup12;
};

template<>
struct CvtStreamGroup<16>
{
    using type = uint4;
};

// Four bytes of each channel per carrier -- 4 pixels for a 1-byte element, 2 for a 2-byte one -- so
// the group is 12 bytes for three channels and 16 for four, either way.
template<typename T>
inline constexpr int kCvtStreamPixels = 4 / static_cast<int>(sizeof(T));

constexpr int kCvtStreamGroups = 4;

template<typename T, int SrcC, int DstC, bool Swap>
struct CvtSwapCarrier
{
    static constexpr int kPixels = kCvtStreamPixels<T>;
    static constexpr int kElem   = static_cast<int>(sizeof(T));

    static constexpr bool kSupported = true;
    using type                       = typename CvtStreamGroup<kPixels * SrcC * kElem>::type;
    using dst_type                   = typename CvtStreamGroup<kPixels * DstC * kElem>::type;
    using Param                      = elem_stream::NoParam;

    union SrcGroup
    {
        type wide;
        T    elem[kPixels * SrcC];
    };

    union DstGroup
    {
        dst_type wide;
        T        elem[kPixels * DstC];
    };

    // Matches load_bgra + store_bgra: bidx == 2 swaps the outer two channels, an added
    // alpha is the opaque value for the element type, and a dropped alpha is discarded.
    inline static __device__ void ApplyPixel(const T *s, T *d)
    {
        const T c0 = s[0], c1 = s[1], c2 = s[2];
        d[0] = Swap ? c2 : c0;
        d[1] = c1;
        d[2] = Swap ? c0 : c2;
        if constexpr (DstC == 4)
        {
            if constexpr (SrcC == 4)
            {
                d[3] = s[3];
            }
            else
            {
                d[3] = Alpha<T>();
            }
        }
    }

    inline static __device__ dst_type Apply(type v, Param)
    {
        SrcGroup in;
        in.wide = v;
        DstGroup out;
#pragma unroll
        for (int p = 0; p < kPixels; ++p)
        {
            ApplyPixel(in.elem + p * SrcC, out.elem + p * DstC);
        }
        return out.wide;
    }

    // A run is a whole number of pixels, so the trailing partial carrier is too.
    inline static __device__ void Tail(const unsigned char *s, unsigned char *d, int srcBytes, Param)
    {
        const T  *se     = reinterpret_cast<const T *>(s);
        T        *de     = reinterpret_cast<T *>(d);
        const int pixels = srcBytes / (SrcC * kElem);
        for (int p = 0; p < pixels; ++p)
        {
            ApplyPixel(se + p * SrcC, de + p * DstC);
        }
    }
};

template<typename T, int SrcC, int DstC, bool Swap>
inline bool TryCvtSwapStreamAs(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                               const nvcv::TensorDataAccessStridedImagePlanar &inAccess,
                               const nvcv::TensorDataAccessStridedImagePlanar &outAccess, cudaStream_t stream)
{
    using Carrier = CvtSwapCarrier<T, SrcC, DstC, Swap>;
    return elem_stream::TryRunBytes<kCvtStreamGroups, Carrier>(stream, inData, outData, inAccess, outAccess,
                                                               SrcC * static_cast<int64_t>(sizeof(T)),
                                                               DstC * static_cast<int64_t>(sizeof(T)), false, {});
}

template<typename T, bool Swap>
inline bool TryCvtSwapStreamCh(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                               const nvcv::TensorDataAccessStridedImagePlanar &inAccess,
                               const nvcv::TensorDataAccessStridedImagePlanar &outAccess, int sch, int dch,
                               cudaStream_t stream)
{
    if (sch == 3 && dch == 3)
        return TryCvtSwapStreamAs<T, 3, 3, Swap>(inData, outData, inAccess, outAccess, stream);
    if (sch == 3 && dch == 4)
        return TryCvtSwapStreamAs<T, 3, 4, Swap>(inData, outData, inAccess, outAccess, stream);
    if (sch == 4 && dch == 3)
        return TryCvtSwapStreamAs<T, 4, 3, Swap>(inData, outData, inAccess, outAccess, stream);
    if (sch == 4 && dch == 4)
        return TryCvtSwapStreamAs<T, 4, 4, Swap>(inData, outData, inAccess, outAccess, stream);
    return false;
}

// False when the stream does not apply and the caller must keep the pixel-shaped kernel.
inline bool TryCvtSwapStream(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                             const nvcv::TensorDataAccessStridedImagePlanar &inAccess,
                             const nvcv::TensorDataAccessStridedImagePlanar &outAccess, ElemType elemType, int sch,
                             int dch, int bidx, cudaStream_t stream)
{
    const bool swap = bidx == 2;

    auto run = [&](auto tag)
    {
        using T = decltype(tag);
        return swap ? TryCvtSwapStreamCh<T, true>(inData, outData, inAccess, outAccess, sch, dch, stream)
                    : TryCvtSwapStreamCh<T, false>(inData, outData, inAccess, outAccess, sch, dch, stream);
    };

    // One-byte elements only. A 16-byte carrier holds 16 of them, so a three-channel pixel group is
    // more than five pixels wide and the permutation buys a genuinely wider access; that is where the
    // measured wins are (1.06x for RGB to RGBA, 1.05x for RGB to BGR on an A100). At two bytes the
    // carrier holds half as many elements and the win disappears: across 47 float16 configurations the
    // stream measured no gain anywhere and 0.97x on RGB to RGBA. The 16-bit integer types are left off
    // for the same reason -- there is no benchmark configuration covering them, so nothing shows the
    // stream pays there either.
    switch (elemType)
    {
    case ElemType::kU8:
    case ElemType::kS8:
        return run(uchar{});
    default:
        return false;
    }
}

template<typename SrcT, typename DstT>
inline void Launch_BGR_to_RGB(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                              ImageShape shape, int bidx, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);
    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<SrcT, DstT>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { rgb_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_BGR_to_RGB_Planar(const nvcv::TensorDataStridedCuda &inData,
                                     const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                     int srcChannels, int dstChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);
    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T>(NeedsWideStrides(inData, outData), inData, outData,
                              [&](auto srcWrap, auto dstWrap) {
                                  rgb_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(
                                      srcWrap, dstWrap, dstSize, bidx, srcChannels, dstChannels);
                              });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_RGB(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                       NVCVColorConversionCode code, cudaStream_t stream)
{
    int sch  = (code == NVCV_COLOR_BGRA2BGR || code == NVCV_COLOR_RGBA2BGR || code == NVCV_COLOR_BGRA2RGBA) ? 4 : 3;
    int dch  = (code == NVCV_COLOR_BGR2BGRA || code == NVCV_COLOR_BGR2RGBA || code == NVCV_COLOR_BGRA2RGBA) ? 4 : 3;
    int bidx = (code != NVCV_COLOR_BGRA2BGR && code != NVCV_COLOR_BGR2BGRA) ? 2 : 0;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != sch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d -- expecting %d",
                              inputShape.C, sch);
    }
    if (outputShape.C != dch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d -- expecting %d",
                              outputShape.C, dch);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Mismatched input / output DataTypes");
    }
    if (outputShape.H != inputShape.H || outputShape.W != inputShape.W || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Shape mismatch -- output tensor shape doesn't match input tensor shape");
    }
    if (!isPlanar && TryCvtSwapStream(inData, outData, *inAccess, *outAccess, inDataType, sch, dch, bidx, stream))
    {
        return;
    }

    if (isPlanar)
    {
#define CVCUDA_BGR2RGB_PLANAR_CASE(T) \
    return Launch_BGR_to_RGB_Planar<T>(inData, outData, inputShape, bidx, sch, dch, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
        case ElemType::kS8:
            CVCUDA_BGR2RGB_PLANAR_CASE(uchar);
        // F16 runs real __half kernels: pure channel swaps stay bit-identical to the former
        // 16-bit integer route, and an added alpha channel becomes 1.0 (the floating-point
        // opaque value) instead of a reinterpreted integer max.
        case ElemType::kF16:
            CVCUDA_BGR2RGB_PLANAR_CASE(__half);
        case ElemType::kU16:
        case ElemType::kS16:
            CVCUDA_BGR2RGB_PLANAR_CASE(ushort);
        case ElemType::kS32:
            CVCUDA_BGR2RGB_PLANAR_CASE(int);
        case ElemType::kF32:
            CVCUDA_BGR2RGB_PLANAR_CASE(float);
        case ElemType::kF64:
            CVCUDA_BGR2RGB_PLANAR_CASE(double);
        }
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
#undef CVCUDA_BGR2RGB_PLANAR_CASE
    }

#define CVCUDA_BGR2RGB_IF(SCH, DCH, SRC_T, DST_T) \
    if (sch == SCH && dch == DCH)                 \
    return Launch_BGR_to_RGB<SRC_T, DST_T>(inData, outData, inputShape, bidx, stream)

#define CVCUDA_BGR2RGB_CASE(T3, T4)                                                                                    \
    CVCUDA_BGR2RGB_IF(3, 3, T3, T3);                                                                                   \
    else CVCUDA_BGR2RGB_IF(3, 4, T3, T4);                                                                              \
    else CVCUDA_BGR2RGB_IF(4, 3, T4, T3);                                                                              \
    else CVCUDA_BGR2RGB_IF(4, 4, T4, T4);                                                                              \
    else throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input / output channel numbers %d / %d", \
                               sch, dch)

    switch (inDataType)
    {
    case ElemType::kU8:
    case ElemType::kS8:
        CVCUDA_BGR2RGB_CASE(uchar3, uchar4);
    case ElemType::kF16: // Real __half kernels; alpha (when added) becomes 1.0, swaps stay bit-exact.
        CVCUDA_BGR2RGB_CASE(half3, half4);
    case ElemType::kU16:
    case ElemType::kS16:
        CVCUDA_BGR2RGB_CASE(ushort3, ushort4);
    case ElemType::kS32:
        CVCUDA_BGR2RGB_CASE(int3, int4);
    case ElemType::kF32:
        CVCUDA_BGR2RGB_CASE(float3, float4);
    case ElemType::kF64:
        CVCUDA_BGR2RGB_CASE(double3, double4_16a);
    }
    throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
#undef CVCUDA_BGR2RGB_CASE
#undef CVCUDA_BGR2RGB_IF
}

template<typename SrcT, typename DstT>
inline void Launch_GRAY_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                               ImageShape shape, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 8>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<SrcT, DstT>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { gray_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_GRAY_to_BGR_Planar(const nvcv::TensorDataStridedCuda &inData,
                                      const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int dstChannels,
                                      cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 8>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { gray_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, dstChannels); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void GRAY_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                        NVCVColorConversionCode code, cudaStream_t stream)
{
    int dch = (code == NVCV_COLOR_GRAY2BGRA) ? 4 : 3;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d -- expecting 1",
                              inputShape.C);
    }
    if (outputShape.C != dch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d -- expecting %d",
                              outputShape.C, dch);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Mismatched input / output DataTypes");
    }
    if (outputShape.H != inputShape.H || outputShape.W != inputShape.W || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Shape mismatch -- output tensor shape doesn't match input tensor shape");
    }
    if (isPlanar)
    {
#define CVCUDA_GRAY2BGR_PLANAR_CASE(T) return Launch_GRAY_to_BGR_Planar<T>(inData, outData, inputShape, dch, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
        case ElemType::kS8:
            CVCUDA_GRAY2BGR_PLANAR_CASE(uchar);
        // F16 runs real __half kernels; the broadcast (including the 4th channel, which copies
        // the gray value like every other dtype) stays bit-identical to the former integer route.
        case ElemType::kF16:
            CVCUDA_GRAY2BGR_PLANAR_CASE(__half);
        case ElemType::kU16:
        case ElemType::kS16:
            CVCUDA_GRAY2BGR_PLANAR_CASE(ushort);
        case ElemType::kS32:
            CVCUDA_GRAY2BGR_PLANAR_CASE(int);
        case ElemType::kF32:
            CVCUDA_GRAY2BGR_PLANAR_CASE(float);
        case ElemType::kF64:
            CVCUDA_GRAY2BGR_PLANAR_CASE(double);
        }
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
#undef CVCUDA_GRAY2BGR_PLANAR_CASE
    }

#define CVCUDA_GRAY2BGR_IF(DCH, SRC_T, DST_T) \
    if (dch == DCH)                           \
    return Launch_GRAY_to_BGR<SRC_T, DST_T>(inData, outData, inputShape, stream)

#define CVCUDA_GRAY2BGR_CASE(T, T3, T4) \
    CVCUDA_GRAY2BGR_IF(3, T, T3);       \
    else CVCUDA_GRAY2BGR_IF(4, T, T4);  \
    else throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", dch)

    switch (inDataType)
    {
    case ElemType::kU8:
    case ElemType::kS8:
        CVCUDA_GRAY2BGR_CASE(uchar, uchar3, uchar4);
    case ElemType::kF16: // Real __half kernels; the gray broadcast stays bit-exact.
        CVCUDA_GRAY2BGR_CASE(__half, half3, half4);
    case ElemType::kU16:
    case ElemType::kS16:
        CVCUDA_GRAY2BGR_CASE(ushort, ushort3, ushort4);
    case ElemType::kS32:
        CVCUDA_GRAY2BGR_CASE(int, int3, int4);
    case ElemType::kF32:
        CVCUDA_GRAY2BGR_CASE(float, float3, float4);
    case ElemType::kF64:
        CVCUDA_GRAY2BGR_CASE(double, double3, double4_16a);
    }
    throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
#undef CVCUDA_GRAY2BGR_CASE
#undef CVCUDA_GRAY2BGR_IF
}

template<bool TorchVision, typename SrcT, typename DstT>
inline void Launch_BGR_to_GRAY(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                               ImageShape shape, int bidx, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<SrcT, DstT>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { bgr_to_gray<Policy, TorchVision><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<bool TorchVision, typename T>
inline void Launch_BGR_to_GRAY_Planar(const nvcv::TensorDataStridedCuda &inData,
                                      const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                      int srcChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T>(NeedsWideStrides(inData, outData), inData, outData,
                              [&](auto srcWrap, auto dstWrap)
                              {
                                  bgr_to_gray<Policy, TorchVision><<<gridSize, blockSize, 0, stream>>>(
                                      srcWrap, dstWrap, dstSize, bidx, srcChannels);
                              });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_GRAY(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                        NVCVColorConversionCode code, cudaStream_t stream)
{
    const NVCVColorConversionCode base = GrayBaseCode(code);
    const bool                    tv   = base != code;

    int bidx = (base == NVCV_COLOR_RGBA2GRAY || base == NVCV_COLOR_RGB2GRAY) ? 2 : 0;
    int sch  = (base == NVCV_COLOR_RGBA2GRAY || base == NVCV_COLOR_BGRA2GRAY) ? 4 : 3;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != sch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d -- expecting %d",
                              inputShape.C, sch);
    }
    if (outputShape.C != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d -- expecting 1",
                              outputShape.C);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Mismatched input / output DataTypes");
    }
    if (outputShape.H != inputShape.H || outputShape.W != inputShape.W || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Shape mismatch -- output tensor shape doesn't match input tensor shape");
    }

    if (isPlanar)
    {
#define CVCUDA_BGR2GRAY_PLANAR_CASE(T)                                                             \
    return tv ? Launch_BGR_to_GRAY_Planar<true, T>(inData, outData, inputShape, bidx, sch, stream) \
              : Launch_BGR_to_GRAY_Planar<false, T>(inData, outData, inputShape, bidx, sch, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
            CVCUDA_BGR2GRAY_PLANAR_CASE(uchar);
        case ElemType::kU16:
            CVCUDA_BGR2GRAY_PLANAR_CASE(ushort);
        case ElemType::kF16: // Non-TV: float accumulate, round on store. TV: see TorchVisionGray.
            CVCUDA_BGR2GRAY_PLANAR_CASE(__half);
        case ElemType::kF32:
            CVCUDA_BGR2GRAY_PLANAR_CASE(float);
        default:
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
        }
#undef CVCUDA_BGR2GRAY_PLANAR_CASE
    }

#define CVCUDA_BGR2GRAY_IF(SCH, SRC_T, DST_T)                                                     \
    if (sch == SCH)                                                                               \
    return tv ? Launch_BGR_to_GRAY<true, SRC_T, DST_T>(inData, outData, inputShape, bidx, stream) \
              : Launch_BGR_to_GRAY<false, SRC_T, DST_T>(inData, outData, inputShape, bidx, stream)

#define CVCUDA_BGR2GRAY_CASE(T, T3, T4) \
    CVCUDA_BGR2GRAY_IF(3, T3, T);       \
    else CVCUDA_BGR2GRAY_IF(4, T4, T);  \
    else throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", sch)

    switch (inDataType)
    {
    case ElemType::kU8:
        CVCUDA_BGR2GRAY_CASE(uchar, uchar3, uchar4);
    case ElemType::kU16:
        CVCUDA_BGR2GRAY_CASE(ushort, ushort3, ushort4);
    case ElemType::kF16: // Non-TV: float accumulate, round on store. TV: see TorchVisionGray.
        CVCUDA_BGR2GRAY_CASE(__half, half3, half4);
    case ElemType::kF32:
        CVCUDA_BGR2GRAY_CASE(float, float3, float4);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_BGR2GRAY_CASE
#undef CVCUDA_BGR2GRAY_IF
}

template<typename SrcT, typename DstT>
inline void Launch_BGR_to_YUV(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                              ImageShape shape, int bidx, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    bool wide = NeedsWideStrides(inData, outData);
    if constexpr (__CUDACC_VER_MAJOR__ == 13 && std::is_same_v<cuda::BaseType<SrcT>, uchar>)
    {
        // Retain the baseline U8 specialization for the CUDA 13 SM90 regression.
        int sm = 0;
        NVCV_CHECK_THROW(cvcuda::priv::GetCurrentDeviceSM(sm));
        wide |= sm == 90;
    }
    WithTensorWrapsNHW<SrcT, DstT>(
        wide, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { bgr_to_yuv<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_BGR_to_YUV_Planar(const nvcv::TensorDataStridedCuda &inData,
                                     const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                     int srcChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { bgr_to_yuv<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, srcChannels); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_YUV(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                       NVCVColorConversionCode code, cudaStream_t stream)
{
    int bidx = code == NVCV_COLOR_BGR2YUV ? 0 : 2;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }
    if (outputShape != inputShape)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape different than output shape");
    }

    if (isPlanar)
    {
#define CVCUDA_BGR2YUV_PLANAR_CASE(T) \
    return Launch_BGR_to_YUV_Planar<T>(inData, outData, inputShape, bidx, inputShape.C, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
            CVCUDA_BGR2YUV_PLANAR_CASE(uchar);
        case ElemType::kU16:
            CVCUDA_BGR2YUV_PLANAR_CASE(ushort);
        case ElemType::kF16: // Follows the float path (bgr_to_yuv_half computes in float).
            CVCUDA_BGR2YUV_PLANAR_CASE(__half);
        case ElemType::kF32:
            CVCUDA_BGR2YUV_PLANAR_CASE(float);
        default:
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
        }
#undef CVCUDA_BGR2YUV_PLANAR_CASE
    }

#define CVCUDA_BGR2YUV_CASE(T3) return Launch_BGR_to_YUV<T3, T3>(inData, outData, inputShape, bidx, stream)
    switch (inDataType)
    {
    case ElemType::kU8:
        CVCUDA_BGR2YUV_CASE(uchar3);
    case ElemType::kU16:
        CVCUDA_BGR2YUV_CASE(ushort3);
    case ElemType::kF16: // Follows the float path (bgr_to_yuv_half computes in float).
        CVCUDA_BGR2YUV_CASE(half3);
    case ElemType::kF32:
        CVCUDA_BGR2YUV_CASE(float3);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_BGR2YUV_CASE
}

template<typename SrcT, typename DstT>
inline void Launch_YUV_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                              ImageShape shape, int bidx, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    bool wide = NeedsWideStrides(inData, outData);
    if constexpr (__CUDACC_VER_MAJOR__ == 13 && std::is_same_v<cuda::BaseType<SrcT>, uchar>)
    {
        // Retain the baseline U8 specialization for the CUDA 13 SM90 regression.
        int sm = 0;
        NVCV_CHECK_THROW(cvcuda::priv::GetCurrentDeviceSM(sm));
        wide |= sm == 90;
    }
    WithTensorWrapsNHW<SrcT, DstT>(
        wide, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { yuv_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_YUV_to_BGR_Planar(const nvcv::TensorDataStridedCuda &inData,
                                     const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                     int dstChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T>(
        NeedsWideStrides(inData, outData), inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { yuv_to_bgr<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, dstChannels); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void YUV_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                       NVCVColorConversionCode code, cudaStream_t stream)
{
    int bidx = code == NVCV_COLOR_YUV2BGR ? 0 : 2;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }
    if (outputShape != inputShape)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape different than output shape");
    }

    if (isPlanar)
    {
#define CVCUDA_YUV2BGR_PLANAR_CASE(T) \
    return Launch_YUV_to_BGR_Planar<T>(inData, outData, inputShape, bidx, outputShape.C, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
            CVCUDA_YUV2BGR_PLANAR_CASE(uchar);
        case ElemType::kU16:
            CVCUDA_YUV2BGR_PLANAR_CASE(ushort);
        case ElemType::kF16: // Follows the float path (yuv_to_bgr_half computes in float).
            CVCUDA_YUV2BGR_PLANAR_CASE(__half);
        case ElemType::kF32:
            CVCUDA_YUV2BGR_PLANAR_CASE(float);
        default:
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
        }
#undef CVCUDA_YUV2BGR_PLANAR_CASE
    }

#define CVCUDA_YUV2BGR_CASE(T3) return Launch_YUV_to_BGR<T3, T3>(inData, outData, inputShape, bidx, stream)
    switch (inDataType)
    {
    case ElemType::kU8:
        CVCUDA_YUV2BGR_CASE(uchar3);
    case ElemType::kU16:
        CVCUDA_YUV2BGR_CASE(ushort3);
    case ElemType::kF16: // Follows the float path (yuv_to_bgr_half computes in float).
        CVCUDA_YUV2BGR_CASE(half3);
    case ElemType::kF32:
        CVCUDA_YUV2BGR_CASE(float3);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_YUV2BGR_CASE
}

template<bool RGB2Lab, bool BGR, bool SRGB, typename T3>
inline void Launch_RGB_Lab(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                           ImageShape shape, bool strides_64b, cudaStream_t stream)
{
    constexpr int kRowsPerThread = RGB2Lab && std::is_same_v<nvcv::cuda::BaseType<T3>, __half>
                                     ? 8
                                     : (RGB2Lab && std::is_same_v<nvcv::cuda::BaseType<T3>, unsigned char> ? 2 : 4);
    using Policy                 = CvtKernelPolicy<32, 4, kRowsPerThread>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);
    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<T3, T3, false>(
        strides_64b, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { rgb_lab<RGB2Lab, BGR, SRGB, Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<bool RGB2Lab, bool BGR, bool SRGB, typename T>
inline void Launch_RGB_Lab_Planar(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                                  ImageShape shape, bool strides_64b, cudaStream_t stream)
{
    constexpr int kRowsPerThread = RGB2Lab && (std::is_same_v<T, __half> || std::is_same_v<T, unsigned char>) ? 8 : 4;
    using Policy                 = CvtKernelPolicy<32, 4, kRowsPerThread>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);
    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T, false>(
        strides_64b, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { rgb_lab<RGB2Lab, BGR, SRGB, Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T3>
inline void Dispatch_RGB_Lab(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                             ImageShape shape, bool strides_64b, NVCVColorConversionCode code, cudaStream_t stream)
{
#define CVCUDA_RGB_LAB_CASE(CODE, RGB2LAB, BGR, SRGB) \
    case CODE:                                        \
        return Launch_RGB_Lab<RGB2LAB, BGR, SRGB, T3>(inData, outData, shape, strides_64b, stream)

    switch (code)
    {
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_BGR2Lab, true, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_RGB2Lab, true, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2BGR, false, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2RGB, false, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LBGR2Lab, true, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LRGB2Lab, true, false, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LBGR, false, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LRGB, false, false, false);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid Lab conversion code");
    }

#undef CVCUDA_RGB_LAB_CASE
}

template<typename T>
inline void Dispatch_RGB_Lab_Planar(const nvcv::TensorDataStridedCuda &inData,
                                    const nvcv::TensorDataStridedCuda &outData, ImageShape shape, bool strides_64b,
                                    NVCVColorConversionCode code, cudaStream_t stream)
{
#define CVCUDA_RGB_LAB_CASE(CODE, RGB2LAB, BGR, SRGB) \
    case CODE:                                        \
        return Launch_RGB_Lab_Planar<RGB2LAB, BGR, SRGB, T>(inData, outData, shape, strides_64b, stream)

    switch (code)
    {
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_BGR2Lab, true, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_RGB2Lab, true, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2BGR, false, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2RGB, false, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LBGR2Lab, true, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LRGB2Lab, true, false, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LBGR, false, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LRGB, false, false, false);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid Lab conversion code");
    }

#undef CVCUDA_RGB_LAB_CASE
}

inline void RGB_Lab(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                    NVCVColorConversionCode code, cudaStream_t stream)
{
    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);
    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    ElemType   inDataType  = ClassifyDataType(inData.dtype());
    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape inputShape  = GetImageShape(*inAccess);
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 3 || outputShape.C != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "RGB/Lab conversion requires 3-channel input and output");
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }
    if (outputShape != inputShape)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape different than output shape");
    }

    const bool isPlanar    = IsPlanar(ClassifyDataFormat(inData.layout()));
    const bool strides_64b = NeedsWideStrides(inData, outData);

    switch (inDataType)
    {
    case ElemType::kU8:
        if (isPlanar)
            return Dispatch_RGB_Lab_Planar<uchar>(inData, outData, inputShape, strides_64b, code, stream);
        return Dispatch_RGB_Lab<uchar3>(inData, outData, inputShape, strides_64b, code, stream);
    case ElemType::kF16:
        if (isPlanar)
            return Dispatch_RGB_Lab_Planar<__half>(inData, outData, inputShape, strides_64b, code, stream);
        return Dispatch_RGB_Lab<half3>(inData, outData, inputShape, strides_64b, code, stream);
    case ElemType::kF32:
        if (isPlanar)
            return Dispatch_RGB_Lab_Planar<float>(inData, outData, inputShape, strides_64b, code, stream);
        return Dispatch_RGB_Lab<float3>(inData, outData, inputShape, strides_64b, code, stream);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
}

template<typename SrcT, typename DstT>
inline void Launch_BGR_to_HSV(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                              ImageShape shape, int bidx, bool isFullRange, bool strides_64b, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<SrcT, DstT, false>(
        strides_64b, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { bgr_to_hsv<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, isFullRange); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_BGR_to_HSV_Planar(const nvcv::TensorDataStridedCuda &inData,
                                     const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                     bool isFullRange, bool strides_64b, int srcChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T, false>(strides_64b, inData, outData,
                                     [&](auto srcWrap, auto dstWrap) {
                                         bgr_to_hsv<Policy><<<gridSize, blockSize, 0, stream>>>(
                                             srcWrap, dstWrap, dstSize, bidx, isFullRange, srcChannels);
                                     });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_HSV(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                       NVCVColorConversionCode code, cudaStream_t stream)
{
    bool isFullRange = (code == NVCV_COLOR_BGR2HSV_FULL || code == NVCV_COLOR_RGB2HSV_FULL);
    int  bidx        = (code == NVCV_COLOR_BGR2HSV || code == NVCV_COLOR_BGR2HSV_FULL) ? 0 : 2;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }
    if (outputShape != inputShape)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape different than output shape");
    }

    const bool strides_64b = NeedsWideStrides(inData, outData);

#define CVCUDA_BGR2HSV_CASE(T3) \
    return Launch_BGR_to_HSV<T3, T3>(inData, outData, inputShape, bidx, isFullRange, strides_64b, stream)

    if (isPlanar)
    {
#define CVCUDA_BGR2HSV_PLANAR_CASE(T)                                                                             \
    return Launch_BGR_to_HSV_Planar<T>(inData, outData, inputShape, bidx, isFullRange, strides_64b, inputShape.C, \
                                       stream)
        switch (inDataType)
        {
        case ElemType::kU8:
            CVCUDA_BGR2HSV_PLANAR_CASE(uchar);
        case ElemType::kF16: // Follows the float path (hue in [0, 360); FULL only affects 8-bit).
            CVCUDA_BGR2HSV_PLANAR_CASE(__half);
        case ElemType::kF32:
            CVCUDA_BGR2HSV_PLANAR_CASE(float);
        default:
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
        }
#undef CVCUDA_BGR2HSV_PLANAR_CASE
    }

    switch (inDataType)
    {
    case ElemType::kU8:
        CVCUDA_BGR2HSV_CASE(uchar3);
    case ElemType::kF16: // Follows the float path (hue in [0, 360); FULL only affects 8-bit).
        CVCUDA_BGR2HSV_CASE(half3);
    case ElemType::kF32:
        CVCUDA_BGR2HSV_CASE(float3);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_BGR2HSV_CASE
}

template<typename SrcT, typename DstT>
inline void Launch_HSV_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                              ImageShape shape, int bidx, bool isFullRange, bool strides_64b, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNHW<SrcT, DstT, false>(
        strides_64b, inData, outData,
        [&](auto srcWrap, auto dstWrap)
        { hsv_to_bgr_nhwc<Policy><<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, isFullRange); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T>
inline void Launch_HSV_to_BGR_Planar(const nvcv::TensorDataStridedCuda &inData,
                                     const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx,
                                     bool isFullRange, bool strides_64b, int dstChannels, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    RequirePlanarBatchFitsGridZ(shape.N);

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    WithTensorWrapsNCHW<T, T, false>(strides_64b, inData, outData,
                                     [&](auto srcWrap, auto dstWrap)
                                     {
                                         hsv_to_bgr_nchw<Policy><<<gridSize, blockSize, 0, stream>>>(
                                             srcWrap, dstWrap, dstSize, bidx, isFullRange, dstChannels);
                                     });
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void HSV_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                       NVCVColorConversionCode code, cudaStream_t stream)
{
    bool isFullRange = (code == NVCV_COLOR_HSV2BGR_FULL || code == NVCV_COLOR_HSV2RGB_FULL);
    int  bidx        = (code == NVCV_COLOR_HSV2BGR || code == NVCV_COLOR_HSV2BGR_FULL) ? 0 : 2;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    const bool isPlanar = IsPlanar(ClassifyDataFormat(inData.layout()));

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (outputShape.C != 3 && outputShape.C != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", outputShape.C);
    }
    if (inputShape.C != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (outDataType != inDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }
    if (outputShape.H != inputShape.H || outputShape.W != inputShape.W || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output shape");
    }

    const int  dcn         = outputShape.C;
    const bool strides_64b = NeedsWideStrides(inData, outData);

#define CVCUDA_HSV2BGR_CASE(T3, T4)                                                                            \
    if (dcn == 3)                                                                                              \
        return Launch_HSV_to_BGR<T3, T3>(inData, outData, inputShape, bidx, isFullRange, strides_64b, stream); \
    else                                                                                                       \
        return Launch_HSV_to_BGR<T3, T4>(inData, outData, inputShape, bidx, isFullRange, strides_64b, stream)

    if (isPlanar)
    {
#define CVCUDA_HSV2BGR_PLANAR_CASE(T) \
    return Launch_HSV_to_BGR_Planar<T>(inData, outData, inputShape, bidx, isFullRange, strides_64b, dcn, stream)
        switch (inDataType)
        {
        case ElemType::kU8:
            CVCUDA_HSV2BGR_PLANAR_CASE(uchar);
        case ElemType::kF16: // Follows the float path; an added alpha channel becomes 1.0.
            CVCUDA_HSV2BGR_PLANAR_CASE(__half);
        case ElemType::kF32:
            CVCUDA_HSV2BGR_PLANAR_CASE(float);
        default:
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
        }
#undef CVCUDA_HSV2BGR_PLANAR_CASE
    }

    switch (inDataType)
    {
    case ElemType::kU8:
        CVCUDA_HSV2BGR_CASE(uchar3, uchar4);
    case ElemType::kF16: // Follows the float path; an added alpha channel becomes 1.0.
        CVCUDA_HSV2BGR_CASE(half3, half4);
    case ElemType::kF32:
        CVCUDA_HSV2BGR_CASE(float3, float4);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_HSV2BGR_CASE
}

template<bool IsSemiPlanar, typename SrcT, typename DstT>
inline void Launch_YUV420xp_to_BGR(const nvcv::TensorDataStridedCuda &inData,
                                   const nvcv::TensorDataStridedCuda &outData, ImageShape shape, int bidx, int uidx,
                                   bool strides_64b, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(shape.W, Policy::TileWidth), util::DivUp(shape.H, Policy::TileHeight), shape.N);

    int2 dstSize{shape.W, shape.H};

    if (strides_64b)
    {
        // YUV420 input: 4D tensor with scalar type.
        auto srcWrap = cuda::CreateTensorWrapNHWC<const SrcT, int64_t>(inData);
        // BGR output: 3D tensor with vector type.
        auto dstWrap = cuda::CreateTensorWrapNHW<DstT, int64_t>(outData);
        yuv420_to_bgr_char_nhwc<IsSemiPlanar, Policy>
            <<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, uidx);
    }
    else
    {
        // YUV420 input: 4D tensor with scalar type.
        auto srcWrap = cuda::CreateTensorWrapNHWC<const SrcT, int32_t>(inData);
        // BGR output: 3D tensor with vector type.
        auto dstWrap = cuda::CreateTensorWrapNHW<DstT, int32_t>(outData);
        yuv420_to_bgr_char_nhwc<IsSemiPlanar, Policy>
            <<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, bidx, uidx);
    }
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void YUV420xp_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                            NVCVColorConversionCode code, cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData.layout())))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support subsampled YUV420 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_YUV2BGR_NV12 || code == NVCV_COLOR_YUV2BGRA_NV12 || code == NVCV_COLOR_YUV2BGR_NV21
           || code == NVCV_COLOR_YUV2BGRA_NV21 || code == NVCV_COLOR_YUV2BGR_YV12 || code == NVCV_COLOR_YUV2BGRA_YV12
           || code == NVCV_COLOR_YUV2BGR_IYUV || code == NVCV_COLOR_YUV2BGRA_IYUV)
            ? 0
            : 2;

    int uidx
        = (code == NVCV_COLOR_YUV2BGR_NV12 || code == NVCV_COLOR_YUV2BGRA_NV12 || code == NVCV_COLOR_YUV2RGB_NV12
           || code == NVCV_COLOR_YUV2RGBA_NV12 || code == NVCV_COLOR_YUV2BGR_IYUV || code == NVCV_COLOR_YUV2BGRA_IYUV
           || code == NVCV_COLOR_YUV2RGB_IYUV || code == NVCV_COLOR_YUV2RGBA_IYUV)
            ? 0
            : 1;

    // clang-format off
    bool p420 = (code == NVCV_COLOR_YUV2BGR_YV12 || code == NVCV_COLOR_YUV2BGRA_YV12 ||
                 code == NVCV_COLOR_YUV2RGB_YV12 || code == NVCV_COLOR_YUV2RGBA_YV12 ||
                 code == NVCV_COLOR_YUV2BGR_IYUV || code == NVCV_COLOR_YUV2BGRA_IYUV ||
                 code == NVCV_COLOR_YUV2RGB_IYUV || code == NVCV_COLOR_YUV2RGBA_IYUV);
    // clang-format on

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if ((code != NVCV_COLOR_YUV2GRAY_420 || outputShape.C != 1) && outputShape.C != 3 && outputShape.C != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", outputShape.C);
    }
    if (inputShape.C != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (inputShape.H % 3 != 0 || inputShape.W % 2 != 0)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape");
    }
    if (inDataType != ElemType::kU8 || outDataType != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int rgb_width  = inputShape.W;
    int rgb_height = inputShape.H * 2 / 3;

    if (outputShape.H != rgb_height || outputShape.W != rgb_width || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output shape");
    }
    if (p420 && rgb_height % 4 != 0) // YUV 420 planar formats need 4 rows of Y for every full row of U or V.
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid input shape: to convert from YUV 420 planar formats, the output "
                              "tensor height must be a multiple of 4; height = %d",
                              rgb_height);
    }

    const int  dcn         = outputShape.C;
    const bool strides_64b = NeedsWideStrides(inData, outData);

    switch (code)
    {
    case NVCV_COLOR_YUV2GRAY_420:
    {
        int dpitch = static_cast<int>(outAccess->rowStride());
        int spitch = static_cast<int>(inAccess->rowStride());

        for (int i = 0; i < inputShape.N; i++)
        {
            const void *srcPtr = inData.basePtr() + (size_t)i * inAccess->sampleStride();

            void *dstPtr = outData.basePtr() + (size_t)i * outAccess->sampleStride();

            NVCV_CHECK_THROW(cudaMemcpy2DAsync(dstPtr, dpitch, srcPtr, spitch, rgb_width, rgb_height,
                                               cudaMemcpyDeviceToDevice, stream));
        }
    }
    break;
    case NVCV_COLOR_YUV2BGR_NV12:
    case NVCV_COLOR_YUV2BGR_NV21:
    case NVCV_COLOR_YUV2BGRA_NV12:
    case NVCV_COLOR_YUV2BGRA_NV21:
    case NVCV_COLOR_YUV2RGB_NV12:
    case NVCV_COLOR_YUV2RGB_NV21:
    case NVCV_COLOR_YUV2RGBA_NV12:
    case NVCV_COLOR_YUV2RGBA_NV21:
        if (dcn == 3)
            return Launch_YUV420xp_to_BGR<true, uchar, uchar3>(inData, outData, outputShape, bidx, uidx, strides_64b,
                                                               stream);
        else
            return Launch_YUV420xp_to_BGR<true, uchar, uchar4>(inData, outData, outputShape, bidx, uidx, strides_64b,
                                                               stream);
    case NVCV_COLOR_YUV2BGR_YV12:
    case NVCV_COLOR_YUV2BGR_IYUV:
    case NVCV_COLOR_YUV2BGRA_YV12:
    case NVCV_COLOR_YUV2BGRA_IYUV:
    case NVCV_COLOR_YUV2RGB_YV12:
    case NVCV_COLOR_YUV2RGB_IYUV:
    case NVCV_COLOR_YUV2RGBA_YV12:
    case NVCV_COLOR_YUV2RGBA_IYUV:
        if (dcn == 3)
            return Launch_YUV420xp_to_BGR<false, uchar, uchar3>(inData, outData, outputShape, bidx, uidx, strides_64b,
                                                                stream);
        else
            return Launch_YUV420xp_to_BGR<false, uchar, uchar4>(inData, outData, outputShape, bidx, uidx, strides_64b,
                                                                stream);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

template<bool IsSemiPlanar, typename SrcT, typename DstT>
inline void Launch_BGR_to_YUV420xp(const nvcv::TensorDataStridedCuda &inData,
                                   const nvcv::TensorDataStridedCuda &outData, ImageShape inputShape, int bidx,
                                   int uidx, bool strides_64b, cudaStream_t stream)
{
    using Policy = CvtKernelPolicy<32, 4, 4>;

    int2 srcSize{inputShape.W, inputShape.H};

    dim3 blockSize(Policy::BlockWidth, Policy::BlockHeight);
    dim3 gridSize(util::DivUp(inputShape.W, Policy::TileWidth), util::DivUp(inputShape.H, Policy::TileHeight),
                  inputShape.N);

    if (strides_64b)
    {
        auto srcWrap = cuda::CreateTensorWrapNHW<const SrcT, int64_t>(inData); // RGB input: 3D tensor with vector type.
        auto dstWrap = cuda::CreateTensorWrapNHWC<DstT, int64_t>(outData);     // YUV420 output: 4D scalar tensor.

        bgr_to_yuv420_char_nhwc<IsSemiPlanar, Policy>
            <<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, srcSize, bidx, uidx);
    }
    else
    {
        auto srcWrap = cuda::CreateTensorWrapNHW<const SrcT, int32_t>(inData); // RGB input: 3D tensor with vector type.
        auto dstWrap = cuda::CreateTensorWrapNHWC<DstT, int32_t>(outData);     // YUV420 output: 4D scalar tensor.

        bgr_to_yuv420_char_nhwc<IsSemiPlanar, Policy>
            <<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, srcSize, bidx, uidx);
    }
    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_YUV420xp(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                            NVCVColorConversionCode code, cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData.layout())))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support subsampled YUV420 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_BGR2YUV_NV12 || code == NVCV_COLOR_BGRA2YUV_NV12 || code == NVCV_COLOR_BGR2YUV_NV21
           || code == NVCV_COLOR_BGRA2YUV_NV21 || code == NVCV_COLOR_BGR2YUV_YV12 || code == NVCV_COLOR_BGRA2YUV_YV12
           || code == NVCV_COLOR_BGR2YUV_IYUV || code == NVCV_COLOR_BGRA2YUV_IYUV)
            ? 0
            : 2;

    int uidx
        = (code == NVCV_COLOR_BGR2YUV_NV12 || code == NVCV_COLOR_BGRA2YUV_NV12 || code == NVCV_COLOR_RGB2YUV_NV12
           || code == NVCV_COLOR_RGBA2YUV_NV12 || code == NVCV_COLOR_BGR2YUV_IYUV || code == NVCV_COLOR_BGRA2YUV_IYUV
           || code == NVCV_COLOR_RGB2YUV_IYUV || code == NVCV_COLOR_RGBA2YUV_IYUV)
            ? 0
            : 1;

    // clang-format off
    bool p420 = (code == NVCV_COLOR_BGR2YUV_YV12 || code == NVCV_COLOR_BGRA2YUV_YV12 ||
                 code == NVCV_COLOR_RGB2YUV_YV12 || code == NVCV_COLOR_RGBA2YUV_YV12 ||
                 code == NVCV_COLOR_BGR2YUV_IYUV || code == NVCV_COLOR_BGRA2YUV_IYUV ||
                 code == NVCV_COLOR_RGB2YUV_IYUV || code == NVCV_COLOR_RGBA2YUV_IYUV);
    // clang-format on

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.C != 3 && inputShape.C != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", inputShape.C);
    }
    if (inputShape.H % 2 != 0 || inputShape.W % 2 != 0)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input shape");
    }
    if (p420 && inputShape.H % 4 != 0) // YUV 420 planar formats need 4 rows of Y for every full row of U or V.
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid input shape: to convert to YUV 420 planar formats, the input "
                              "tensor height must be a multiple of 4; height = %d",
                              inputShape.H);
    }
    if (inDataType != ElemType::kU8 || outDataType != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int yuv420_width  = inputShape.W;
    int yuv420_height = inputShape.H / 2 * 3;

    if (outputShape.H != yuv420_height || outputShape.W != yuv420_width || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output shape");
    }

    const bool strides_64b = NeedsWideStrides(inData, outData);

    switch (code)
    {
    case NVCV_COLOR_BGR2YUV_NV12:
    case NVCV_COLOR_BGR2YUV_NV21:
    case NVCV_COLOR_BGRA2YUV_NV12:
    case NVCV_COLOR_BGRA2YUV_NV21:
    case NVCV_COLOR_RGB2YUV_NV12:
    case NVCV_COLOR_RGB2YUV_NV21:
    case NVCV_COLOR_RGBA2YUV_NV12:
    case NVCV_COLOR_RGBA2YUV_NV21:
        if (inputShape.C == 3)
            return Launch_BGR_to_YUV420xp<true, uchar3, uchar>(inData, outData, inputShape, bidx, uidx, strides_64b,
                                                               stream);
        else
            return Launch_BGR_to_YUV420xp<true, uchar4, uchar>(inData, outData, inputShape, bidx, uidx, strides_64b,
                                                               stream);
    case NVCV_COLOR_BGR2YUV_YV12:
    case NVCV_COLOR_BGR2YUV_IYUV:
    case NVCV_COLOR_BGRA2YUV_YV12:
    case NVCV_COLOR_BGRA2YUV_IYUV:
    case NVCV_COLOR_RGB2YUV_YV12:
    case NVCV_COLOR_RGB2YUV_IYUV:
    case NVCV_COLOR_RGBA2YUV_YV12:
    case NVCV_COLOR_RGBA2YUV_IYUV:
        if (inputShape.C == 3)
            return Launch_BGR_to_YUV420xp<false, uchar3, uchar>(inData, outData, inputShape, bidx, uidx, strides_64b,
                                                                stream);
        else
            return Launch_BGR_to_YUV420xp<false, uchar4, uchar>(inData, outData, inputShape, bidx, uidx, strides_64b,
                                                                stream);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

inline void YUV422_to_BGR(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                          NVCVColorConversionCode code, cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData.layout())))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support packed YUV422 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2BGR_YVYU
           || code == NVCV_COLOR_YUV2BGRA_YVYU || code == NVCV_COLOR_YUV2BGR_UYVY || code == NVCV_COLOR_YUV2BGRA_UYVY)
            ? 0
            : 2;

    int yidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2RGB_YUY2
           || code == NVCV_COLOR_YUV2RGBA_YUY2 || code == NVCV_COLOR_YUV2BGR_YVYU || code == NVCV_COLOR_YUV2BGRA_YVYU
           || code == NVCV_COLOR_YUV2RGB_YVYU || code == NVCV_COLOR_YUV2RGBA_YVYU || code == NVCV_COLOR_YUV2GRAY_YUY2)
            ? 0
            : 1;

    int uidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2RGB_YUY2
           || code == NVCV_COLOR_YUV2RGBA_YUY2 || code == NVCV_COLOR_YUV2BGR_UYVY || code == NVCV_COLOR_YUV2BGRA_UYVY
           || code == NVCV_COLOR_YUV2RGB_UYVY || code == NVCV_COLOR_YUV2RGBA_UYVY)
            ? 0
            : 2;

    auto inAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(inData);
    NVCV_ASSERT(inAccess);

    ElemType   inDataType = ClassifyDataType(inData.dtype());
    ImageShape inputShape = GetImageShape(*inAccess);

    auto outAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(outData);
    NVCV_ASSERT(outAccess);

    ElemType   outDataType = ClassifyDataType(outData.dtype());
    ImageShape outputShape = GetImageShape(*outAccess);

    if (inputShape.W % 4 != 0)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid input shape -- width must be a multiple of 4");
    }

    if ((code != NVCV_COLOR_YUV2GRAY_UYVY && code != NVCV_COLOR_YUV2GRAY_YUY2 || outputShape.C != 1)
        && outputShape.C != 3 && outputShape.C != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid output channel number %d -- RGB output must have 3 or 4 channels and "
                              "grayscale output must have 1 channel",
                              outputShape.C);
    }
    if (inputShape.C != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid input channel number %d -- input must have 1 channel", inputShape.C);
    }
    if (inDataType != ElemType::kU8 || outDataType != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input / output DataType");
    }
    if (outputShape.H != inputShape.H || 2 * outputShape.W != inputShape.W || outputShape.N != inputShape.N)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output shape");
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(inputShape.W / 4, static_cast<int>(blockSize.x)),
                  util::DivUp(inputShape.H, static_cast<int>(blockSize.y)), inputShape.N);

    int2 dstSize{outputShape.W, outputShape.H};
    int  dcn = outputShape.C;

    auto srcWrap = cuda::CreateTensorWrapNHWC<uint8_t>(inData);
    auto dstWrap = cuda::CreateTensorWrapNHWC<uint8_t>(outData);

    switch (code)
    {
    case NVCV_COLOR_YUV2GRAY_YUY2:
    case NVCV_COLOR_YUV2GRAY_UYVY:
    {
        yuv422_to_gray_char_nhwc<<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, yidx);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    case NVCV_COLOR_YUV2BGR_YUY2:
    case NVCV_COLOR_YUV2BGR_YVYU:
    case NVCV_COLOR_YUV2BGRA_YUY2:
    case NVCV_COLOR_YUV2BGRA_YVYU:
    case NVCV_COLOR_YUV2RGB_YUY2:
    case NVCV_COLOR_YUV2RGB_YVYU:
    case NVCV_COLOR_YUV2RGBA_YUY2:
    case NVCV_COLOR_YUV2RGBA_YVYU:
    case NVCV_COLOR_YUV2RGB_UYVY:
    case NVCV_COLOR_YUV2BGR_UYVY:
    case NVCV_COLOR_YUV2RGBA_UYVY:
    case NVCV_COLOR_YUV2BGRA_UYVY:
    {
        yuv422_to_bgr_char_nhwc<<<gridSize, blockSize, 0, stream>>>(srcWrap, dstWrap, dstSize, dcn, bidx, yidx, uidx);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

inline void Infer(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                  NVCVColorConversionCode code, cudaStream_t stream)
{
    ImageLayout input_format  = ClassifyDataFormat(inData.layout());
    ImageLayout output_format = ClassifyDataFormat(outData.layout());

    if (input_format != output_format)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid DataFormat between input and output tensors");
    }

    using func_t = void (*)(const nvcv::TensorDataStridedCuda &inData, const nvcv::TensorDataStridedCuda &outData,
                            NVCVColorConversionCode code, cudaStream_t stream);

    // The set of supported NVCVColorConversionCode values is defined by this table: a null entry is
    // a code the operator rejects. Indices and comments are kept verbatim so the supported set can
    // be diffed against the public NVCVColorConversionCode enum by eye.
    static const func_t funcs[] = {
        BGR_to_RGB, // CV_BGR2BGRA    =0
        BGR_to_RGB, // CV_BGRA2BGR    =1
        BGR_to_RGB, // CV_BGR2RGBA    =2
        BGR_to_RGB, // CV_RGBA2BGR    =3
        BGR_to_RGB, // CV_BGR2RGB     =4
        BGR_to_RGB, // CV_BGRA2RGBA   =5

        BGR_to_GRAY, // CV_BGR2GRAY    =6
        BGR_to_GRAY, // CV_RGB2GRAY    =7
        GRAY_to_BGR, // CV_GRAY2BGR    =8
        GRAY_to_BGR, // CV_GRAY2BGRA, CV_GRAY2RGBA   =9
        BGR_to_GRAY, // CV_BGRA2GRAY   =10
        BGR_to_GRAY, // CV_RGBA2GRAY   =11

        nullptr, //BGR_to_BGR565,          // CV_BGR2BGR565  =12
        nullptr, //RGB_to_BGR565,          // CV_RGB2BGR565  =13
        nullptr, //BGR565_to_BGR,          // CV_BGR5652BGR  =14
        nullptr, //BGR565_to_RGB,          // CV_BGR5652RGB  =15
        nullptr, //BGRA_to_BGR565,         // CV_BGRA2BGR565 =16
        nullptr, //RGBA_to_BGR565,         // CV_RGBA2BGR565 =17
        nullptr, //BGR565_to_BGRA,         // CV_BGR5652BGRA =18
        nullptr, //BGR565_to_RGBA,         // CV_BGR5652RGBA =19

        nullptr, //GRAY_to_BGR565,         // CV_GRAY2BGR565 =20
        nullptr, //BGR565_to_GRAY,         // CV_BGR5652GRAY =21

        nullptr, //BGR_to_BGR555,          // CV_BGR2BGR555  =22
        nullptr, //RGB_to_BGR555,          // CV_RGB2BGR555  =23
        nullptr, //BGR555_to_BGR,          // CV_BGR5552BGR  =24
        nullptr, //BGR555_to_RGB,          // CV_BGR5552RGB  =25
        nullptr, //BGRA_to_BGR555,         // CV_BGRA2BGR555 =26
        nullptr, //RGBA_to_BGR555,         // CV_RGBA2BGR555 =27
        nullptr, //BGR555_to_BGRA,         // CV_BGR5552BGRA =28
        nullptr, //BGR555_to_RGBA,         // CV_BGR5552RGBA =29

        nullptr, //GRAY_to_BGR555,         // CV_GRAY2BGR555 =30
        nullptr, //BGR555_to_GRAY,         // CV_BGR5552GRAY =31

        nullptr, //BGR_to_XYZ,             // CV_BGR2XYZ     =32
        nullptr, //RGB_to_XYZ,             // CV_RGB2XYZ     =33
        nullptr, //XYZ_to_BGR,             // CV_XYZ2BGR     =34
        nullptr, //XYZ_to_RGB,             // CV_XYZ2RGB     =35

        nullptr, //BGR_to_YCrCb,           // CV_BGR2YCrCb   =36
        nullptr, //RGB_to_YCrCb,           // CV_RGB2YCrCb   =37
        nullptr, //YCrCb_to_BGR,           // CV_YCrCb2BGR   =38
        nullptr, //YCrCb_to_RGB,           // CV_YCrCb2RGB   =39

        BGR_to_HSV, //BGR_to_HSV,             // CV_BGR2HSV     =40
        BGR_to_HSV, //RGB_to_HSV,             // CV_RGB2HSV     =41

        nullptr, //                =42
        nullptr, //                =43

        RGB_Lab, //BGR_to_Lab,             // CV_BGR2Lab     =44
        RGB_Lab, //RGB_to_Lab,             // CV_RGB2Lab     =45

        nullptr, //bayerBG_to_BGR,         // CV_BayerBG2BGR =46
        nullptr, //bayeRGB_to_BGR,         // CV_BayeRGB2BGR =47
        nullptr, //bayerRG_to_BGR,         // CV_BayerRG2BGR =48
        nullptr, //bayerGR_to_BGR,         // CV_BayerGR2BGR =49

        nullptr, //BGR_to_Luv,             // CV_BGR2Luv     =50
        nullptr, //RGB_to_Luv,             // CV_RGB2Luv     =51

        nullptr, //BGR_to_HLS,             // CV_BGR2HLS     =52
        nullptr, //RGB_to_HLS,             // CV_RGB2HLS     =53

        HSV_to_BGR, // CV_HSV2BGR     =54
        HSV_to_BGR, // CV_HSV2RGB     =55

        RGB_Lab, //Lab_to_BGR,             // CV_Lab2BGR     =56
        RGB_Lab, //Lab_to_RGB,             // CV_Lab2RGB     =57
        nullptr, //Luv_to_BGR,             // CV_Luv2BGR     =58
        nullptr, //Luv_to_RGB,             // CV_Luv2RGB     =59

        nullptr, //HLS_to_BGR,             // CV_HLS2BGR     =60
        nullptr, //HLS_to_RGB,             // CV_HLS2RGB     =61

        nullptr, // CV_BayerBG2BGR_VNG =62
        nullptr, // CV_BayeRGB2BGR_VNG =63
        nullptr, // CV_BayerRG2BGR_VNG =64
        nullptr, // CV_BayerGR2BGR_VNG =65

        BGR_to_HSV, //BGR_to_HSV_FULL,        // CV_BGR2HSV_FULL = 66
        BGR_to_HSV, //RGB_to_HSV_FULL,        // CV_RGB2HSV_FULL = 67
        nullptr,    //BGR_to_HLS_FULL,        // CV_BGR2HLS_FULL = 68
        nullptr,    //RGB_to_HLS_FULL,        // CV_RGB2HLS_FULL = 69

        HSV_to_BGR, // CV_HSV2BGR_FULL = 70
        HSV_to_BGR, // CV_HSV2RGB_FULL = 71
        nullptr,    //HLS_to_BGR_FULL,        // CV_HLS2BGR_FULL = 72
        nullptr,    //HLS_to_RGB_FULL,        // CV_HLS2RGB_FULL = 73

        RGB_Lab, //LBGR_to_Lab,            // CV_LBGR2Lab     = 74
        RGB_Lab, //LRGB_to_Lab,            // CV_LRGB2Lab     = 75
        nullptr, //LBGR_to_Luv,            // CV_LBGR2Luv     = 76
        nullptr, //LRGB_to_Luv,            // CV_LRGB2Luv     = 77

        RGB_Lab, //Lab_to_LBGR,            // CV_Lab2LBGR     = 78
        RGB_Lab, //Lab_to_LRGB,            // CV_Lab2LRGB     = 79
        nullptr, //Luv_to_LBGR,            // CV_Luv2LBGR     = 80
        nullptr, //Luv_to_LRGB,            // CV_Luv2LRGB     = 81

        BGR_to_YUV, // CV_BGR2YUV      = 82
        BGR_to_YUV, // CV_RGB2YUV      = 83
        YUV_to_BGR, // CV_YUV2BGR      = 84
        YUV_to_BGR, // CV_YUV2RGB      = 85

        nullptr, //bayerBG_to_gray,        // CV_BayerBG2GRAY = 86
        nullptr, //bayeRGB_to_GRAY,        // CV_BayeRGB2GRAY = 87
        nullptr, //bayerRG_to_gray,        // CV_BayerRG2GRAY = 88
        nullptr, //bayerGR_to_gray,        // CV_BayerGR2GRAY = 89

        //! YUV 4:2:0 family to RGB
        YUV420xp_to_BGR, // CV_YUV2RGB_NV12 = 90,
        YUV420xp_to_BGR, // CV_YUV2BGR_NV12 = 91,
        YUV420xp_to_BGR, // CV_YUV2RGB_NV21 = 92, CV_YUV420sp2RGB
        YUV420xp_to_BGR, // CV_YUV2BGR_NV21 = 93, CV_YUV420sp2BGR

        YUV420xp_to_BGR, // CV_YUV2RGBA_NV12 = 94,
        YUV420xp_to_BGR, // CV_YUV2BGRA_NV12 = 95,
        YUV420xp_to_BGR, // CV_YUV2RGBA_NV21 = 96, CV_YUV420sp2RGBA
        YUV420xp_to_BGR, // CV_YUV2BGRA_NV21 = 97, CV_YUV420sp2BGRA

        YUV420xp_to_BGR, // CV_YUV2RGB_YV12 = 98, CV_YUV420p2RGB
        YUV420xp_to_BGR, // CV_YUV2BGR_YV12 = 99, CV_YUV420p2BGR
        YUV420xp_to_BGR, // CV_YUV2RGB_IYUV = 100, CV_YUV2RGB_I420
        YUV420xp_to_BGR, // CV_YUV2BGR_IYUV = 101, CV_YUV2BGR_I420

        YUV420xp_to_BGR, // CV_YUV2RGBA_YV12 = 102, CV_YUV420p2RGBA
        YUV420xp_to_BGR, // CV_YUV2BGRA_YV12 = 103, CV_YUV420p2BGRA
        YUV420xp_to_BGR, // CV_YUV2RGBA_IYUV = 104, CV_YUV2RGBA_I420
        YUV420xp_to_BGR, // CV_YUV2BGRA_IYUV = 105, CV_YUV2BGRA_I420

        YUV420xp_to_BGR, // CV_YUV2GRAY_420 = 106,
        // CV_YUV2GRAY_NV21,
        // CV_YUV2GRAY_NV12,
        // CV_YUV2GRAY_YV12,
        // CV_YUV2GRAY_IYUV,
        // CV_YUV2GRAY_I420,
        // CV_YUV420sp2GRAY,
        // CV_YUV420p2GRAY ,

        //! YUV 4:2:2 family to RGB
        YUV422_to_BGR, // CV_YUV2RGB_UYVY = 107, CV_YUV2RGB_Y422, CV_YUV2RGB_UYNV
        YUV422_to_BGR, // CV_YUV2BGR_UYVY = 108, CV_YUV2BGR_Y422, CV_YUV2BGR_UYNV
        nullptr,       // CV_YUV2RGB_VYUY = 109,
        nullptr,       // CV_YUV2BGR_VYUY = 110,

        YUV422_to_BGR, // CV_YUV2RGBA_UYVY = 111, CV_YUV2RGBA_Y422, CV_YUV2RGBA_UYNV
        YUV422_to_BGR, // CV_YUV2BGRA_UYVY = 112, CV_YUV2BGRA_Y422, CV_YUV2BGRA_UYNV
        nullptr,       // CV_YUV2RGBA_VYUY = 113,
        nullptr,       // CV_YUV2BGRA_VYUY = 114,

        YUV422_to_BGR, // CV_YUV2RGB_YUY2 = 115, CV_YUV2RGB_YUYV, CV_YUV2RGB_YUNV
        YUV422_to_BGR, // CV_YUV2BGR_YUY2 = 116, CV_YUV2BGR_YUYV, CV_YUV2BGR_YUNV
        YUV422_to_BGR, // CV_YUV2RGB_YVYU = 117,
        YUV422_to_BGR, // CV_YUV2BGR_YVYU = 118,

        YUV422_to_BGR, // CV_YUV2RGBA_YUY2 = 119, CV_YUV2RGBA_YUYV, CV_YUV2RGBA_YUNV
        YUV422_to_BGR, // CV_YUV2BGRA_YUY2 = 120, CV_YUV2BGRA_YUYV, CV_YUV2BGRA_YUNV
        YUV422_to_BGR, // CV_YUV2RGBA_YVYU = 121,
        YUV422_to_BGR, // CV_YUV2BGRA_YVYU = 122,

        YUV422_to_BGR, // CV_YUV2GRAY_UYVY = 123, CV_YUV2GRAY_Y422, CV_YUV2GRAY_UYNV
        YUV422_to_BGR, // CV_YUV2GRAY_YUY2 = 124, CV_YUV2GRAY_YVYU, CV_YUV2GRAY_YUYV, CV_YUV2GRAY_YUNV

        //! alpha premultiplication
        AlphaConvert,
        AlphaConvert,

        //! RGB to YUV 4:2:0 family (three plane YUV)
        BGR_to_YUV420xp, // CV_RGB2YUV_I420  = 127, CV_RGB2YUV_IYUV
        BGR_to_YUV420xp, // CV_BGR2YUV_I420  = 128, CV_BGR2YUV_IYUV

        BGR_to_YUV420xp, // CV_RGBA2YUV_I420 = 129, CV_RGBA2YUV_IYUV
        BGR_to_YUV420xp, // CV_BGRA2YUV_I420 = 130, CV_BGRA2YUV_IYUV
        BGR_to_YUV420xp, // CV_RGB2YUV_YV12  = 131,
        BGR_to_YUV420xp, // CV_BGR2YUV_YV12  = 132,
        BGR_to_YUV420xp, // CV_RGBA2YUV_YV12 = 133,
        BGR_to_YUV420xp, // CV_BGRA2YUV_YV12 = 134,

        //! Edge-Aware Demosaicing
        nullptr, // CV_BayerBG2BGR_EA  = 135,
        nullptr, // CV_BayerGB2BGR_EA  = 136,
        nullptr, // CV_BayerRG2BGR_EA  = 137,
        nullptr, // CV_BayerGR2BGR_EA  = 138,

        nullptr, // OpenCV COLORCVT_MAX = 139

        //! RGB to YUV 4:2:0 family (two plane YUV, not in OpenCV)
        BGR_to_YUV420xp, // CV_RGB2YUV_NV12 = 140,
        BGR_to_YUV420xp, // CV_BGR2YUV_NV12 = 141,
        BGR_to_YUV420xp, // CV_RGB2YUV_NV21 = 142, CV_RGB2YUV420sp
        BGR_to_YUV420xp, // CV_BGR2YUV_NV21 = 143, CV_BGR2YUV420sp

        BGR_to_YUV420xp, // CV_RGBA2YUV_NV12 = 144,
        BGR_to_YUV420xp, // CV_BGRA2YUV_NV12 = 145,
        BGR_to_YUV420xp, // CV_RGBA2YUV_NV21 = 146, CV_RGBA2YUV420sp
        BGR_to_YUV420xp, // CV_BGRA2YUV_NV21 = 147, CV_BGRA2YUV420sp

        BGR_to_GRAY, // NVCV_COLOR_RGB2GRAY_TV  = 148
        BGR_to_GRAY, // NVCV_COLOR_BGR2GRAY_TV  = 149
        BGR_to_GRAY, // NVCV_COLOR_RGBA2GRAY_TV = 150
        BGR_to_GRAY, // NVCV_COLOR_BGRA2GRAY_TV = 151
        AlphaConvert,
        AlphaConvert,
        nullptr,
    };

    if (code < 0 || static_cast<size_t>(code) >= sizeof(funcs) / sizeof(funcs[0]))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid convert color code: %d", (int)code);
    }

    func_t func = funcs[code];

    if (func == nullptr)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid convert color code: %d", (int)code);
    }

    func(inData, outData, code, stream);
}

} // namespace tensor

namespace varshape {

using tensor::TorchVisionGray;

inline void AlphaConvert(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                         const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                         cudaStream_t stream)
{
    if (inData.numImages() == 0)
        return;
    const bool planar   = inData.uniqueFormat().numPlanes() > 1;
    const int  channels = tensor::AlphaChannels(code);
    const dim3 block{32, 8};
    const dim3 grid{static_cast<unsigned>(util::DivUp(static_cast<int64_t>(inData.maxSize().w), 64)),
                    static_cast<unsigned>(util::DivUp(inData.maxSize().h, 8)),
                    static_cast<unsigned>(inData.numImages())};

    const cuda::ImageBatchVarShapeWrap<const uchar> src{inData};
    const cuda::ImageBatchVarShapeWrap<uchar>       dst{outData};
    if (channels == 2)
        tensor::AlphaKernel<2><<<grid, block, 0, stream>>>(src, dst, tensor::IsPremultiply(code), 0, 0, planar);
    else
        tensor::AlphaKernel<4><<<grid, block, 0, stream>>>(src, dst, tensor::IsPremultiply(code), 0, 0, planar);
    NVCV_CHECK_THROW(cudaGetLastError());
}

// Only used in assert() — omit from release builds to avoid NVCC warning #177-D
// ("declared but never referenced" on device functions absent from non-debug paths).
#ifndef NDEBUG
inline __device__ bool checkShapeFromYUV420(int rows, int cols, NVCVColorConversionCode code)
{
    int valid_row = 1, valid_col = 1;
    switch (code)
    {
    case NVCV_COLOR_YUV2BGR_NV12:
    case NVCV_COLOR_YUV2BGR_NV21:
    case NVCV_COLOR_YUV2BGRA_NV12:
    case NVCV_COLOR_YUV2BGRA_NV21:
    case NVCV_COLOR_YUV2RGB_NV12:
    case NVCV_COLOR_YUV2RGB_NV21:
    case NVCV_COLOR_YUV2RGBA_NV12:
    case NVCV_COLOR_YUV2RGBA_NV21:
    case NVCV_COLOR_YUV2BGR_YV12:
    case NVCV_COLOR_YUV2BGR_IYUV:
    case NVCV_COLOR_YUV2BGRA_YV12:
    case NVCV_COLOR_YUV2BGRA_IYUV:
    case NVCV_COLOR_YUV2RGB_YV12:
    case NVCV_COLOR_YUV2RGB_IYUV:
    case NVCV_COLOR_YUV2RGBA_YV12:
    case NVCV_COLOR_YUV2RGBA_IYUV:
    case NVCV_COLOR_YUV2GRAY_420:
        valid_row = 3;
        valid_col = 2;
        break;
    case NVCV_COLOR_BGR2YUV_NV12:
    case NVCV_COLOR_BGR2YUV_NV21:
    case NVCV_COLOR_BGRA2YUV_NV12:
    case NVCV_COLOR_BGRA2YUV_NV21:
    case NVCV_COLOR_RGB2YUV_NV12:
    case NVCV_COLOR_RGB2YUV_NV21:
    case NVCV_COLOR_RGBA2YUV_NV12:
    case NVCV_COLOR_RGBA2YUV_NV21:
    case NVCV_COLOR_BGR2YUV_YV12:
    case NVCV_COLOR_BGR2YUV_IYUV:
    case NVCV_COLOR_BGRA2YUV_YV12:
    case NVCV_COLOR_BGRA2YUV_IYUV:
    case NVCV_COLOR_RGB2YUV_YV12:
    case NVCV_COLOR_RGB2YUV_IYUV:
    case NVCV_COLOR_RGBA2YUV_YV12:
    case NVCV_COLOR_RGBA2YUV_IYUV:
        valid_row = 2;
        valid_col = 2;
        break;
    default:
        return false;
    }
    if (rows % valid_row != 0 || cols % valid_col != 0)
    {
        return false;
    }
    return true;
}
#endif // NDEBUG

template<class T>
DEVICE_INLINE T *pixel_ptr(const cuda::ImageBatchVarShapeWrapNHWC<T> &image, int sample, int row, int col, int channel)
{
    return image.ptr(sample, row, col, channel);
}

template<class T>
DEVICE_INLINE T *pixel_ptr(const cuda::ImageBatchVarShapeWrap<T> &image, int sample, int row, int col, int channel)
{
    return image.ptr(sample, channel, row, col);
}

template<class T>
DEVICE_INLINE int image_width(const cuda::ImageBatchVarShapeWrapNHWC<T> &image, int sample)
{
    return image.width(sample);
}

template<class T>
DEVICE_INLINE int image_width(const cuda::ImageBatchVarShapeWrap<T> &image, int sample)
{
    return image.width(sample, 0);
}

template<class T>
DEVICE_INLINE int image_height(const cuda::ImageBatchVarShapeWrapNHWC<T> &image, int sample)
{
    return image.height(sample);
}

template<class T>
DEVICE_INLINE int image_height(const cuda::ImageBatchVarShapeWrap<T> &image, int sample)
{
    return image.height(sample, 0);
}

template<class T>
DEVICE_INLINE int image_channels(const cuda::ImageBatchVarShapeWrapNHWC<T> &image, int)
{
    return image.numChannels();
}

template<class T>
DEVICE_INLINE int image_channels(const cuda::ImageBatchVarShapeWrap<T> &, int channels)
{
    return channels;
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void rgb_to_bgr(SrcWrapper src, DstWrapper dst, int bidx, int srcChannels = 0, int dstChannels = 0)
{
    constexpr int pixels    = sizeof(T) <= 2 ? 2 : 1;
    const int     dst_x0    = blockIdx.x * blockDim.x * pixels + threadIdx.x;
    int           dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int     batch_idx = blockIdx.z;
    const int     dst_width = image_width(dst, batch_idx);
    if (dst_x0 >= dst_width || dst_y >= image_height(dst, batch_idx))
        return;

    for (int pixel = 0; pixel < pixels; ++pixel)
    {
        if (pixel * blockDim.x >= dst_width - dst_x0)
            return;
        const int dst_x = dst_x0 + pixel * blockDim.x;
        T         b     = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
        T         g     = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
        T         r     = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);

        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = b;
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = g;
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = r;

        if (image_channels(dst, dstChannels) == 4)
        {
            T alpha = image_channels(src, srcChannels) == 4 ? *pixel_ptr(src, batch_idx, dst_y, dst_x, 3) : Alpha<T>();
            *pixel_ptr(dst, batch_idx, dst_y, dst_x, 3) = alpha;
        }
    }
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void gray_to_bgr(SrcWrapper src, DstWrapper dst, int dstChannels = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    T g = *pixel_ptr(src, batch_idx, dst_y, dst_x, 0);

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = g;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = g;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = g;
    if (image_channels(dst, dstChannels) == 4)
    {
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 3) = g;
    }
}

template<int NIX, bool TorchVision, class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_gray_char(SrcWrapper src, DstWrapper dst, int bidx, int = 0)
{
    int       dst_x0    = (blockIdx.x * blockDim.x + threadIdx.x) * NIX;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    const int dst_width = image_width(dst, batch_idx);
    if (dst_x0 >= dst_width || dst_y >= image_height(dst, batch_idx))
        return;

#pragma unroll
    for (int i = 0; i < NIX; ++i)
    {
        int dst_x = dst_x0 + i;
        if (dst_x >= dst_width)
            break;

        int b = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
        int g = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
        int r = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);

        T gray = TorchVision ? TorchVisionGray(b, g, r) : (T)CV_DESCALE(b * BY15 + g * GY15 + r * RY15, gray_shift);
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = gray;
    }
}

template<bool TorchVision, class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_gray_float(SrcWrapper src, DstWrapper dst, int bidx, int = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    T b = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
    T g = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    T r = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);

    T gray = TorchVision ? TorchVisionGray(b, g, r) : (T)(b * B2YF + g * G2YF + r * R2YF);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = gray;
}

template<class SrcWrapper, typename T>
__device__ __forceinline__ void load_bgra_chw(SrcWrapper src, T &B, T &G, T &R, T &A, int batch_idx, int x, int y,
                                              int bidx, int srcChannels)
{
    B = *src.ptr(batch_idx, bidx, y, x);
    G = *src.ptr(batch_idx, 1, y, x);
    R = *src.ptr(batch_idx, bidx ^ 2, y, x);
    A = srcChannels == 4 ? *src.ptr(batch_idx, 3, y, x) : Alpha<T>();
}

template<class T>
__global__ void bgr_to_yuv_char_chw(cuda::ImageBatchVarShapeWrap<T> src, cuda::ImageBatchVarShapeWrap<T> dst, int bidx,
                                    int srcChannels)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= dst.width(batch_idx, 0) || dst_y >= dst.height(batch_idx, 0))
        return;

    T unusedA;
    T B, G, R;
    load_bgra_chw(src, B, G, R, unusedA, batch_idx, dst_x, dst_y, bidx, srcChannels);

    int C0 = R2Y, C1 = G2Y, C2 = B2Y, C3 = R2VI, C4 = B2UI;
    int delta = ((T)(cuda::TypeTraits<T>::max / 2 + 1)) * (1 << yuv_shift);
    int Y     = CV_DESCALE(R * C0 + G * C1 + B * C2, yuv_shift);
    int Cr    = CV_DESCALE((R - Y) * C3 + delta, yuv_shift);
    int Cb    = CV_DESCALE((B - Y) * C4 + delta, yuv_shift);

    *dst.ptr(batch_idx, 0, dst_y, dst_x) = cuda::SaturateCast<T>(Y);
    *dst.ptr(batch_idx, 1, dst_y, dst_x) = cuda::SaturateCast<T>(Cb);
    *dst.ptr(batch_idx, 2, dst_y, dst_x) = cuda::SaturateCast<T>(Cr);
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_yuv_char(SrcWrapper src, DstWrapper dst, int bidx, int = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    int B = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
    int G = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    int R = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);

    int C0 = R2Y, C1 = G2Y, C2 = B2Y, C3 = R2VI, C4 = B2UI;
    int delta = ((T)(cuda::TypeTraits<T>::max / 2 + 1)) * (1 << yuv_shift);
    int Y     = CV_DESCALE(R * C0 + G * C1 + B * C2, yuv_shift);
    int Cr    = CV_DESCALE((R - Y) * C3 + delta, yuv_shift);
    int Cb    = CV_DESCALE((B - Y) * C4 + delta, yuv_shift);

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = cuda::SaturateCast<T>(Y);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = cuda::SaturateCast<T>(Cb);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = cuda::SaturateCast<T>(Cr);
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_yuv_float(SrcWrapper src, DstWrapper dst, int bidx, int = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    // Coefficients and accumulation stay in float regardless of T: identical to the previous
    // all-T code for T=float, and the compute-in-float-round-once path for T=__half (whose
    // native arithmetic would also round the coefficients). SaturateCast is a float identity.
    float B = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
    float G = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    float R = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);

    float C0 = R2YF, C1 = G2YF, C2 = B2YF, C3 = R2VF, C4 = B2UF;
    float delta                                 = 0.5f;
    float Y                                     = R * C0 + G * C1 + B * C2;
    float Cr                                    = (R - Y) * C3 + delta;
    float Cb                                    = (B - Y) * C4 + delta;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = cuda::SaturateCast<T>(Y);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = cuda::SaturateCast<T>(Cb);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = cuda::SaturateCast<T>(Cr);
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void yuv_to_bgr_char(SrcWrapper src, DstWrapper dst, int bidx, int dstChannels = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    T Y  = *pixel_ptr(src, batch_idx, dst_y, dst_x, 0);
    T Cb = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    T Cr = *pixel_ptr(src, batch_idx, dst_y, dst_x, 2);

    int C0 = V2RI, C1 = V2GI, C2 = U2GI, C3 = U2BI;
    int delta = ((T)(cuda::TypeTraits<T>::max / 2 + 1));
    int b     = Y + CV_DESCALE((Cb - delta) * C3, yuv_shift);
    int g     = Y + CV_DESCALE((Cb - delta) * C2 + (Cr - delta) * C1, yuv_shift);
    int r     = Y + CV_DESCALE((Cr - delta) * C0, yuv_shift);

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx)     = cuda::SaturateCast<T>(b);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1)        = cuda::SaturateCast<T>(g);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx ^ 2) = cuda::SaturateCast<T>(r);
    if constexpr (std::is_same_v<DstWrapper, cuda::ImageBatchVarShapeWrap<T>>)
    {
        if (dstChannels == 4)
            *pixel_ptr(dst, batch_idx, dst_y, dst_x, 3) = cuda::TypeTraits<T>::max;
    }
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void yuv_to_bgr_float(SrcWrapper src, DstWrapper dst, int bidx, int dstChannels = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    // Float working type: see bgr_to_yuv_float.
    float Y  = *pixel_ptr(src, batch_idx, dst_y, dst_x, 0);
    float Cb = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    float Cr = *pixel_ptr(src, batch_idx, dst_y, dst_x, 2);

    float C0 = V2RF, C1 = V2GF, C2 = U2GF, C3 = U2BF;
    float delta = 0.5f;
    float b     = Y + (Cb - delta) * C3;
    float g     = Y + (Cb - delta) * C2 + (Cr - delta) * C1;
    float r     = Y + (Cr - delta) * C0;

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx)     = cuda::SaturateCast<T>(b);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1)        = cuda::SaturateCast<T>(g);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx ^ 2) = cuda::SaturateCast<T>(r);
    if constexpr (std::is_same_v<DstWrapper, cuda::ImageBatchVarShapeWrap<T>>)
    {
        if (dstChannels == 4)
            *pixel_ptr(dst, batch_idx, dst_y, dst_x, 3) = Alpha<T>();
    }
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_hsv_char(SrcWrapper src, DstWrapper dst, int bidx, bool isFullRange, int = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    int       b         = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
    int       g         = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    int       r         = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);
    int       hrange    = isFullRange ? 256 : 180;
    int       hr        = hrange;
    const int hsv_shift = 12;
    int       h, s, v = b;
    int       vmin = b;
    int       vr, vg;

    v    = cuda::max(v, g);
    v    = cuda::max(v, r);
    vmin = min(vmin, g);
    vmin = min(vmin, r);

    uint8_t diff = cuda::SaturateCast<uint8_t>(v - vmin);
    vr           = v == r ? -1 : 0;
    vg           = v == g ? -1 : 0;

    int hdiv_table = diff == 0 ? 0 : cuda::SaturateCast<int>((hrange << hsv_shift) / (6. * diff));
    int sdiv_table = v == 0 ? 0 : cuda::SaturateCast<int>((255 << hsv_shift) / (1. * v));
    s              = (diff * sdiv_table + (1 << (hsv_shift - 1))) >> hsv_shift;
    h              = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    h              = (h * hdiv_table + (1 << (hsv_shift - 1))) >> hsv_shift;
    h += h < 0 ? hr : 0;

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = cuda::SaturateCast<uint8_t>(h);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = (uint8_t)s;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = (uint8_t)v;
}

template<class T, class SrcWrapper, class DstWrapper>
__global__ void bgr_to_hsv_float(SrcWrapper src, DstWrapper dst, int bidx, int = 0)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    float b = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx);
    float g = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    float r = *pixel_ptr(src, batch_idx, dst_y, dst_x, bidx ^ 2);
    float h, s, v;
    float hrange = 360.0;
    float hscale = hrange * (1.f / 360.f);

    float vmin, diff;

    v = vmin = r;
    if (v < g)
        v = g;
    if (v < b)
        v = b;
    if (vmin > g)
        vmin = g;
    if (vmin > b)
        vmin = b;

    diff = v - vmin;
    s    = diff / (float)(fabs(v) + FLT_EPSILON);
    diff = (float)(60. / (diff + FLT_EPSILON));
    if (v == r)
        h = (g - b) * diff;
    else if (v == g)
        h = (b - r) * diff + 120.f;
    else
        h = (r - g) * diff + 240.f;

    if (h < 0)
        h += 360.f;

    // SaturateCast is a float identity; it rounds the float result once for T=__half.
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = cuda::SaturateCast<T>(h * hscale);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = cuda::SaturateCast<T>(s);
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = cuda::SaturateCast<T>(v);
}

inline __device__ void HSV2RGB_native_var_shape(float h, float s, float v, float &b, float &g, float &r)
{
    if (s == 0)
        b = g = r = v;
    else
    {
        h += 6 * (h < 0);              // Add 6 if h < 0.
        int idx = static_cast<int>(h); // Sector index.
        h -= idx;                      // Fractional part of h.
        idx %= 6;                      // Make sure index is in valid range.

        const float p = v * (1 - s);
        const float q = v * (1 - s * h);
        const float t = v * (1 - s * (1 - h));
        switch (idx)
        {
        case 0:
            b = p;
            g = t;
            r = v;
            break;
        case 1:
            b = p;
            g = v;
            r = q;
            break;
        case 2:
            b = t;
            g = v;
            r = p;
            break;
        case 3:
            b = v;
            g = q;
            r = p;
            break;
        case 4:
            b = v;
            g = p;
            r = t;
            break;
        default:
            b = q;
            g = p;
            r = v;
            break;
        }
    }
}

template<int NIX, class T, class SrcWrapper, class DstWrapper>
__global__ void hsv_to_bgr_char(SrcWrapper src, DstWrapper dst, int bidx, bool isFullRange, int dstChannels = 0)
{
    int       dst_x0    = (blockIdx.x * blockDim.x + threadIdx.x) * NIX;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    const int dst_width = image_width(dst, batch_idx);
    if (dst_x0 >= dst_width || dst_y >= image_height(dst, batch_idx))
        return;

    const float     scaleH  = 6.f / (isFullRange ? 256 : 180);
    constexpr float scaleSV = 1.0f / 255.0f;
    constexpr T     alpha   = cuda::TypeTraits<T>::max;

#pragma unroll
    for (int i = 0; i < NIX; ++i)
    {
        int dst_x = dst_x0 + i;
        if (dst_x >= dst_width)
            break;

        float h = *pixel_ptr(src, batch_idx, dst_y, dst_x, 0) * scaleH;
        float s = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1) * scaleSV;
        float v = *pixel_ptr(src, batch_idx, dst_y, dst_x, 2) * scaleSV;

        float b, g, r;
        HSV2RGB_native_var_shape(h, s, v, b, g, r);

        *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx)     = cuda::SaturateCast<uchar>(b * 255.0f);
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1)        = cuda::SaturateCast<uchar>(g * 255.0f);
        *pixel_ptr(dst, batch_idx, dst_y, dst_x, bidx ^ 2) = cuda::SaturateCast<uchar>(r * 255.0f);
        if (image_channels(dst, dstChannels) == 4)
            *pixel_ptr(dst, batch_idx, dst_y, dst_x, 3) = alpha;
    }
}

template<class T>
__global__ void hsv_to_bgr_float_nhwc(cuda::ImageBatchVarShapeWrapNHWC<T> src, cuda::ImageBatchVarShapeWrapNHWC<T> dst,
                                      int bidx)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= dst.width(batch_idx) || dst_y >= dst.height(batch_idx))
        return;

    constexpr float scaleH = 6.0f / 360.0f;
    constexpr float alpha  = 1.0f;

    float h = *src.ptr(batch_idx, dst_y, dst_x, 0) * scaleH;
    float s = *src.ptr(batch_idx, dst_y, dst_x, 1);
    float v = *src.ptr(batch_idx, dst_y, dst_x, 2);

    float b, g, r;
    HSV2RGB_native_var_shape(h, s, v, b, g, r);

    // SaturateCast is a float identity; it rounds the float result once for T=__half.
    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = cuda::SaturateCast<T>(b);
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = cuda::SaturateCast<T>(g);
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = cuda::SaturateCast<T>(r);
    if (dst.numChannels() == 4)
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = cuda::SaturateCast<T>(alpha);
}

template<class T>
__global__ void hsv_to_bgr_float_chw(cuda::ImageBatchVarShapeWrap<T> src, cuda::ImageBatchVarShapeWrap<T> dst, int bidx,
                                     int dstChannels)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= dst.width(batch_idx, 0) || dst_y >= dst.height(batch_idx, 0))
        return;

    constexpr float scaleH = 6.0f / 360.0f;
    constexpr float alpha  = 1.0f;

    float h = *src.ptr(batch_idx, 0, dst_y, dst_x) * scaleH;
    float s = *src.ptr(batch_idx, 1, dst_y, dst_x);
    float v = *src.ptr(batch_idx, 2, dst_y, dst_x);

    float b, g, r;
    HSV2RGB_native_var_shape(h, s, v, b, g, r);

    tensor::store_bgra(dst, static_cast<T>(b), static_cast<T>(g), static_cast<T>(r), static_cast<T>(alpha), batch_idx,
                       dst_x, dst_y, bidx, dstChannels);
}

template<bool IsSemiPlanar, class T>
__global__ void bgr_to_yuv420_char_nhwc(cuda::ImageBatchVarShapeWrapNHWC<T> src,
                                        cuda::ImageBatchVarShapeWrapNHWC<T> dst, int bidx, int uidx,
                                        NVCVColorConversionCode code)
{
    int       src_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       src_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    int       src_cols  = src.width(batch_idx);
    int       src_rows  = src.height(batch_idx);
    if (src_x >= src_cols || src_y >= src_rows)
        return;

    assert(checkShapeFromYUV420(dst.height(batch_idx), dst.width(batch_idx), code));

    uchar b = static_cast<uchar>(*src.ptr(batch_idx, src_y, src_x, bidx));
    uchar g = static_cast<uchar>(*src.ptr(batch_idx, src_y, src_x, 1));
    uchar r = static_cast<uchar>(*src.ptr(batch_idx, src_y, src_x, bidx ^ 2));
    // Ignore alpha channel if input is RGBA.

    uchar Y{0}, U{0}, V{0};
    tensor::bgr_to_yuv42xxp(b, g, r, Y, U, V);

    if constexpr (IsSemiPlanar)
    {
        // U and V are subsampled at half the full resolution (both in x and y), combined (i.e., interleaved), and arranged
        // as full rows after the full resolution Y data. Example memory layout for 4 x 4 image (NV12):
        //   Y_00 Y_01 Y_02 Y_03
        //   Y_10 Y_11 Y_12 Y_13
        //   Y_20 Y_21 Y_22 Y_23
        //   Y_30 Y_31 Y_32 Y_33
        //   U_00 V_00 U_02 V_02
        //   U_20 V_20 U_22 V_22
        // Each U and V value corresponds to a 2x2 block of Y values--e.g. U_00 and V_00 correspond to Y_00, Y_01, Y_10,
        // and Y_11. Each full U-V row represents 2 rows of Y values. Some layouts (e.g., NV21) swap the location
        // of the U and V values in each U-V pair.

        *dst.ptr(batch_idx, src_y, src_x) = Y;
        if (src_y % 2 == 0 && src_x % 2 == 0)
        {
            const int uv_y = src_rows + src_y / 2; // The interleaved U-V semi-plane is 1/2 the height of the Y data.
            const int uv_x = (src_x & ~1);         // Convert x to even # (set lowest bit to 0).

            *dst.ptr(batch_idx, uv_y, uv_x + uidx)       = U; // Some formats swap the U and V elements (as indicated
            *dst.ptr(batch_idx, uv_y, uv_x + (uidx ^ 1)) = V; //   by the uidx parameter).
        }
    }
    else
    {
        // U and V are sampled at half the full resolution (in both x and y) and arranged as non-interleaved planes
        // (i.e., planar format). Each subsampled U and V "plane" is arranged as full rows after the full resolution Y
        // data--so two consecutive subsampled U or V rows are combined into one row spanning the same width as the Y
        // plane. Example memory layout for 4 x 4 image (e.g. I420):
        //   Y_00 Y_01 Y_02 Y_03
        //   Y_10 Y_11 Y_12 Y_13
        //   Y_20 Y_21 Y_22 Y_23
        //   Y_30 Y_31 Y_32 Y_33
        //   U_00 U_02 U_20 U_22
        //   V_00 V_02 V_20 V_22
        // Each U and V value corresponds to a 2x2 block of Y values--e.g. U_00 and V_00 correspond to Y_00, Y_01, Y_10,
        // and Y_11. Each full U and V row represents 4 rows of Y values. Some layouts (e.g., YV12) swap the location
        // of the U and V planes.

        *dst.ptr(batch_idx, src_y, src_x) = Y;
        if (src_y % 2 == 0 && src_x % 2 == 0)
        {
            const int by = src_rows + src_y / 4; // Base row index for U and V: subsampled plane is 1/4 the height.
            const int h4 = src_rows / 4;         // Height (# of rows) of each subsampled U and V plane.

            // Compute x position that combines two subsampled rows into one.
            const int uv_x = (src_x / 2) + ((src_cols / 2) & -((src_y / 2) & 1));

            *dst.ptr(batch_idx, by + h4 * uidx, uv_x)       = U; // Some formats swap the U and V "planes" (as indicated
            *dst.ptr(batch_idx, by + h4 * (uidx ^ 1), uv_x) = V; //   by the uidx parameter).
        }
    }
}

template<bool IsSemiPlanar, class T>
__global__ void yuv420_to_bgr_char_nhwc(cuda::ImageBatchVarShapeWrapNHWC<T> src,
                                        cuda::ImageBatchVarShapeWrapNHWC<T> dst, int bidx, int uidx,
                                        NVCVColorConversionCode code)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    int       dst_cols  = dst.width(batch_idx);
    int       dst_rows  = dst.height(batch_idx);
    if (dst_x >= dst_cols || dst_y >= dst_rows)
        return;

    assert(checkShapeFromYUV420(src.height(batch_idx), src.width(batch_idx), code));

    T Y, U, V;
    if constexpr (IsSemiPlanar)
    {
        // See layout commments in bgr_to_yuv420_char_nhwc.
        const int uv_y = dst_rows + dst_y / 2; // The interleaved U-V semi-plane is 1/2 the height of the Y data.
        const int uv_x = (dst_x & ~1);         // Convert x to even # (set lowest bit to 0).

        Y = *src.ptr(batch_idx, dst_y, dst_x);
        U = *src.ptr(batch_idx, uv_y, uv_x + uidx);       // Some formats swap the U and V elements (as indicated
        V = *src.ptr(batch_idx, uv_y, uv_x + (uidx ^ 1)); //   by the uidx parameter).
    }
    else
    {
        // See layout commments in bgr_to_yuv420_char_nhwc.
        const int by = dst_rows + dst_y / 4; // Base row index for U and V: subsampled plane is 1/4 the height.
        const int h4 = dst_rows / 4;         // Height (# of rows) of each subsampled U and V plane.

        // Compute x position that combines two subsampled rows into one.
        const int uv_x = (dst_x / 2) + ((dst_cols / 2) & -((dst_y / 2) & 1));

        Y = *src.ptr(batch_idx, dst_y, dst_x);
        U = *src.ptr(batch_idx, by + h4 * uidx, uv_x);       // Some formats swap the U and V "planes" (as indicated
        V = *src.ptr(batch_idx, by + h4 * (uidx ^ 1), uv_x); //   by the uidx parameter).
    }

    uchar r{0}, g{0}, b{0}, a{0xff};
    tensor::yuv42xxp_to_bgr(int(Y), int(U), int(V), b, g, r);

    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = b;
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = g;
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = r;
    if (dst.numChannels() == 4)
    {
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = a;
    }
}

// YUV 422 interleaved formats (e.g., YUYV, YVYU, and UYVY) group 2 pixels into groups of 4 elements. Each group of two
// pixels has two distinct luma (Y) values, one for each pixel. The chromaticity values (U and V) are subsampled by a
// factor of two so that there is only one U and one V value for each group of 2 pixels. Example memory layout for
// 4 x 4 image (UYVY format):
//   U_00 Y_00 V_00 Y_01 U_02 Y_02 V_02 Y_03
//   U_10 Y_10 V_10 Y_11 U_12 Y_12 V_12 Y_13
//   U_20 Y_20 V_20 Y_21 U_22 Y_22 V_22 Y_23
//   U_30 Y_30 V_30 Y_31 U_32 Y_32 V_32 Y_33
// Each U and V value corresponds to two Y values--e.g. U_00 and V_00 correspond to Y_00 and Y_10 while U_12 and V_12
// correspond to Y_12 and Y_13. Thus, a given Y value, Y_rc = Y(r,c) (where r is the row, or y coordinate, and c is the
// column, or x coordinate), corresponds to U(r,c') and V(r,c') where c' is the even column coordinate <= c -- that is,
// c' = 2 * floor(c/2) = (c & ~1). Some layouts swap the positions of the chromaticity and luma values (e.g., YUYV)
// (indicated by the yidx parameter) and / or swap the the positions of the U and V chromaticity valus (e.g., YVYU)
// (indicated by the uidx parameter).
// The data layout is treated as a single channel tensor, so each group of 4 values corresponds to two pixels. As such,
// the tensor width is twice the actual pixel width. Thus, it's easiest to process 4 consecutive values (2 pixels) per
// thread.
template<class T>
__global__ void yuv422_to_bgr_char_nhwc(cuda::ImageBatchVarShapeWrap<T> src, cuda::ImageBatchVarShapeWrapNHWC<T> dst,
                                        int dcn, int bidx, int yidx, int uidx)
{
    const int batch_idx = blockIdx.z;

    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_y >= dst.height(batch_idx))
        return;

    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_x >= dst.width(batch_idx))
        return;

    int src_x = 2 * dst_x;    // Process 4 source elements/thread (i.e., 2 destination pixels).
    int uv_x  = (src_x & ~3); // Compute "even" x coordinate for U and V (set lowest two bits to 0).

    T Y0 = *src.ptr(batch_idx, dst_y, src_x + yidx);
    T Y1 = *src.ptr(batch_idx, dst_y, src_x + yidx + 2);
    T U  = *src.ptr(batch_idx, dst_y, uv_x + (yidx ^ 1) + uidx);
    T V  = *src.ptr(batch_idx, dst_y, uv_x + (yidx ^ 1) + (uidx ^ 2));

    uchar r{0}, g{0}, b{0}, a{0xff};

    tensor::yuv42xxp_to_bgr(int(Y0), int(U), int(V), b, g, r);

    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = b;
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = g;
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = r;
    if (dcn == 4)
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = a;

    dst_x++; // Move to next output pixel.
    tensor::yuv42xxp_to_bgr(int(Y1), int(U), int(V), b, g, r);

    *dst.ptr(batch_idx, dst_y, dst_x, bidx)     = b;
    *dst.ptr(batch_idx, dst_y, dst_x, 1)        = g;
    *dst.ptr(batch_idx, dst_y, dst_x, bidx ^ 2) = r;
    if (dcn == 4)
        *dst.ptr(batch_idx, dst_y, dst_x, 3) = a;
}

template<class T>
__global__ void yuv420_to_gray_char_nhwc(cuda::ImageBatchVarShapeWrapNHWC<T> src,
                                         cuda::ImageBatchVarShapeWrapNHWC<T> dst, NVCVColorConversionCode code)
{
    int       dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    int       dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= dst.width(batch_idx) || dst_y >= dst.height(batch_idx))
        return;

    assert(checkShapeFromYUV420(src.height(batch_idx), src.width(batch_idx), code));

    T Y                                  = *src.ptr(batch_idx, dst_y, dst_x, 0);
    *dst.ptr(batch_idx, dst_y, dst_x, 0) = Y;
}

// See layout comment before yuv422_to_bgr_char_nhwc.
template<class T>
__global__ void yuv422_to_gray_char_nhwc(cuda::ImageBatchVarShapeWrap<T> src, cuda::ImageBatchVarShapeWrapNHWC<T> dst,
                                         int yidx)
{
    const int batch_idx = blockIdx.z;

    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_y >= dst.height(batch_idx))
        return;

    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_x >= dst.width(batch_idx))
        return;

    int src_x = 2 * dst_x; // Process 4 source elements/thread (i.e., 2 destination pixels).

    *dst.ptr(batch_idx, dst_y, dst_x++) = *src.ptr(batch_idx, dst_y, src_x + yidx);
    *dst.ptr(batch_idx, dst_y, dst_x)   = *src.ptr(batch_idx, dst_y, src_x + yidx + 2);
}

template<class T, class LaunchOpT>
inline void WithVarShapeWraps(bool isPlanar, const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                              const nvcv::ImageBatchVarShapeDataStridedCuda &outData, int srcChannels, int dstChannels,
                              LaunchOpT &&launch)
{
    if (isPlanar)
    {
        launch(cuda::ImageBatchVarShapeWrap<T>(inData), cuda::ImageBatchVarShapeWrap<T>(outData));
    }
    else
    {
        launch(cuda::ImageBatchVarShapeWrapNHWC<T>(inData, srcChannels),
               cuda::ImageBatchVarShapeWrapNHWC<T>(outData, dstChannels));
    }
}

inline void BGR_to_RGB(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                       const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                       cudaStream_t stream)
{
    int sch  = (code == NVCV_COLOR_BGRA2BGR || code == NVCV_COLOR_RGBA2BGR || code == NVCV_COLOR_BGRA2RGBA) ? 4 : 3;
    int dch  = (code == NVCV_COLOR_BGR2BGRA || code == NVCV_COLOR_BGR2RGBA || code == NVCV_COLOR_BGRA2RGBA) ? 4 : 3;
    int bidx = (code == NVCV_COLOR_BGR2RGB || code == NVCV_COLOR_RGBA2BGR || code == NVCV_COLOR_BGRA2RGBA
                || code == NVCV_COLOR_BGR2RGBA)
                 ? 2
                 : 0;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != sch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d expecting: %d",
                              channels, sch);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != dch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d expecting: %d",
                              dcn, dch);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);

#define CVCUDA_RUN_BGR2RGB(T)                                                                                            \
    do                                                                                                                   \
    {                                                                                                                    \
        constexpr int pixels = sizeof(T) <= 2 ? 2 : 1;                                                                   \
        dim3          gridSize(util::DivUp(static_cast<int64_t>(max_width), static_cast<int64_t>(blockSize.x * pixels)), \
                               util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);                      \
        WithVarShapeWraps<T>(isPlanar, inData, outData, sch, dch,                                                        \
                             [&](auto src_ptr, auto dst_ptr) {                                                           \
                                 rgb_to_bgr<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, sch, dch);    \
                             });                                                                                         \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                            \
    }                                                                                                                    \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    case ElemType::kS8:
    {
        CVCUDA_RUN_BGR2RGB(unsigned char);
    }
    break;
    // F16 runs real __half kernels: pure channel swaps stay bit-identical to the former 16-bit
    // integer route, and an added alpha channel becomes 1.0 (the floating-point opaque value).
    case ElemType::kF16:
    {
        CVCUDA_RUN_BGR2RGB(__half);
    }
    break;
    case ElemType::kU16:
    case ElemType::kS16:
    {
        CVCUDA_RUN_BGR2RGB(uint16_t);
    }
    break;
    case ElemType::kS32:
    {
        CVCUDA_RUN_BGR2RGB(int32_t);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_BGR2RGB(float);
    }
    break;
    case ElemType::kF64:
    {
        CVCUDA_RUN_BGR2RGB(double);
    }
    break;
    }
#undef CVCUDA_RUN_BGR2RGB
}

inline void GRAY_to_BGR(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                        const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                        cudaStream_t stream)
{
    int dch = (code == NVCV_COLOR_GRAY2BGRA) ? 4 : 3;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d expecting: 1",
                              channels);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != dch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d expecting: %d",
                              dcn, dch);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);

#define CVCUDA_RUN_GRAY2BGR(T)                                                                                \
    do                                                                                                        \
    {                                                                                                         \
        WithVarShapeWraps<T>(isPlanar, inData, outData, channels, dch,                                        \
                             [&](auto src_ptr, auto dst_ptr)                                                  \
                             { gray_to_bgr<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, dch); }); \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                 \
    }                                                                                                         \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    case ElemType::kS8:
    {
        CVCUDA_RUN_GRAY2BGR(unsigned char);
    }
    break;
    case ElemType::kF16: // Real __half kernels; the gray broadcast stays bit-exact.
    {
        CVCUDA_RUN_GRAY2BGR(__half);
    }
    break;
    case ElemType::kU16:
    case ElemType::kS16:
    {
        CVCUDA_RUN_GRAY2BGR(uint16_t);
    }
    break;
    case ElemType::kS32:
    {
        CVCUDA_RUN_GRAY2BGR(int32_t);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_GRAY2BGR(float);
    }
    break;
    case ElemType::kF64:
    {
        CVCUDA_RUN_GRAY2BGR(double);
    }
    break;
    }
#undef CVCUDA_RUN_GRAY2BGR
}

inline void BGR_to_GRAY(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                        const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                        cudaStream_t stream)
{
    const NVCVColorConversionCode base = tensor::GrayBaseCode(code);
    const bool                    tv   = base != code;

    int bidx = (base == NVCV_COLOR_RGBA2GRAY || base == NVCV_COLOR_RGB2GRAY) ? 2 : 0;
    int sch  = (base == NVCV_COLOR_RGBA2GRAY || base == NVCV_COLOR_BGRA2GRAY) ? 4 : 3;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != sch)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d expecting: %d",
                              channels, sch);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d expecting: 1",
                              dcn);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);
    dim3 gridSize4(util::DivUp(max_width, static_cast<int>(blockSize.x * 4)), gridSize.y, gridSize.z);

#define CVCUDA_RUN_BGR2GRAY_CHAR(T, NIX)                                                                             \
    do                                                                                                               \
    {                                                                                                                \
        WithVarShapeWraps<T>(                                                                                        \
            isPlanar, inData, outData, channels, dcn,                                                                \
            [&](auto src_ptr, auto dst_ptr)                                                                          \
            {                                                                                                        \
                constexpr int pixels = std::is_same_v<decltype(src_ptr), cuda::ImageBatchVarShapeWrap<T>> ? 1 : NIX; \
                dim3          grid   = pixels == 4 ? gridSize4 : gridSize;                                           \
                if (tv)                                                                                              \
                    bgr_to_gray_char<pixels, true, T><<<grid, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, sch);  \
                else                                                                                                 \
                    bgr_to_gray_char<pixels, false, T><<<grid, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, sch); \
            });                                                                                                      \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                        \
    }                                                                                                                \
    while (0)

#define CVCUDA_RUN_BGR2GRAY_FLOAT(T)                                                                              \
    do                                                                                                            \
    {                                                                                                             \
        WithVarShapeWraps<T>(                                                                                     \
            isPlanar, inData, outData, channels, dcn,                                                             \
            [&](auto src_ptr, auto dst_ptr)                                                                       \
            {                                                                                                     \
                if (tv)                                                                                           \
                    bgr_to_gray_float<true, T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, sch);  \
                else                                                                                              \
                    bgr_to_gray_float<false, T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, sch); \
            });                                                                                                   \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                     \
    }                                                                                                             \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    {
        CVCUDA_RUN_BGR2GRAY_CHAR(unsigned char, 4);
    }
    break;
    case ElemType::kU16:
    {
        CVCUDA_RUN_BGR2GRAY_CHAR(unsigned short, 1);
    }
    break;
    case ElemType::kF16: // Non-TV: float accumulate, round on store. TV: see TorchVisionGray.
    {
        CVCUDA_RUN_BGR2GRAY_FLOAT(__half);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_BGR2GRAY_FLOAT(float);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_RUN_BGR2GRAY_FLOAT
#undef CVCUDA_RUN_BGR2GRAY_CHAR
}

inline void BGR_to_YUV(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                       const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                       cudaStream_t stream)
{
    int bidx = code == NVCV_COLOR_BGR2YUV ? 0 : 2;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d expecting: 3",
                              dcn);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);

#define CVCUDA_RUN_BGR2YUV_CHAR(T)                                                                        \
    do                                                                                                    \
    {                                                                                                     \
        if (isPlanar)                                                                                     \
        {                                                                                                 \
            cuda::ImageBatchVarShapeWrap<T> src_ptr(inData);                                              \
            cuda::ImageBatchVarShapeWrap<T> dst_ptr(outData);                                             \
            bgr_to_yuv_char_chw<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, channels); \
        }                                                                                                 \
        else                                                                                              \
        {                                                                                                 \
            cuda::ImageBatchVarShapeWrapNHWC<T> src_ptr(inData, channels);                                \
            cuda::ImageBatchVarShapeWrapNHWC<T> dst_ptr(outData, dcn);                                    \
            bgr_to_yuv_char<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx);               \
        }                                                                                                 \
        NVCV_CHECK_THROW(cudaGetLastError());                                                             \
    }                                                                                                     \
    while (0)

#define CVCUDA_RUN_BGR2YUV_FLOAT(T)                                                                          \
    do                                                                                                       \
    {                                                                                                        \
        WithVarShapeWraps<T>(                                                                                \
            isPlanar, inData, outData, channels, dcn,                                                        \
            [&](auto src_ptr, auto dst_ptr)                                                                  \
            { bgr_to_yuv_float<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, channels); }); \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                \
    }                                                                                                        \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    {
        CVCUDA_RUN_BGR2YUV_CHAR(unsigned char);
    }
    break;
    case ElemType::kU16:
    {
        CVCUDA_RUN_BGR2YUV_CHAR(unsigned short);
    }
    break;
    case ElemType::kF16: // Follows the float path (the kernels compute in float, round on store).
    {
        CVCUDA_RUN_BGR2YUV_FLOAT(__half);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_BGR2YUV_FLOAT(float);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_RUN_BGR2YUV_FLOAT
#undef CVCUDA_RUN_BGR2YUV_CHAR
}

inline void YUV_to_BGR(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                       const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                       cudaStream_t stream)
{
    int bidx = code == NVCV_COLOR_YUV2BGR ? 0 : 2;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != channels)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid output channel number %d different than input channel %d", dcn, channels);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);

#define CVCUDA_RUN_YUV2BGR_CHAR(T)                                                                                    \
    do                                                                                                                \
    {                                                                                                                 \
        WithVarShapeWraps<T>(isPlanar, inData, outData, channels, dcn,                                                \
                             [&](auto src_ptr, auto dst_ptr) {                                                        \
                                 yuv_to_bgr_char<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, dcn); \
                             });                                                                                      \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                         \
    }                                                                                                                 \
    while (0)

#define CVCUDA_RUN_YUV2BGR_FLOAT(T)                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        WithVarShapeWraps<T>(isPlanar, inData, outData, channels, dcn,                                                 \
                             [&](auto src_ptr, auto dst_ptr) {                                                         \
                                 yuv_to_bgr_float<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, dcn); \
                             });                                                                                       \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                          \
    }                                                                                                                  \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    {
        CVCUDA_RUN_YUV2BGR_CHAR(unsigned char);
    }
    break;
    case ElemType::kU16:
    {
        CVCUDA_RUN_YUV2BGR_CHAR(unsigned short);
    }
    break;
    case ElemType::kF16: // Follows the float path (the kernels compute in float, round on store).
    {
        CVCUDA_RUN_YUV2BGR_FLOAT(__half);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_YUV2BGR_FLOAT(float);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_RUN_YUV2BGR_FLOAT
#undef CVCUDA_RUN_YUV2BGR_CHAR
}

template<bool RGB2Lab, bool BGR, bool SRGB, class SrcWrapper, class DstWrapper>
__global__ void rgb_lab(SrcWrapper src, DstWrapper dst)
{
    using T             = typename SrcWrapper::ValueType;
    const int dst_x     = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch_idx = blockIdx.z;
    if (dst_x >= image_width(dst, batch_idx) || dst_y >= image_height(dst, batch_idx))
        return;

    const T in0 = *pixel_ptr(src, batch_idx, dst_y, dst_x, 0);
    const T in1 = *pixel_ptr(src, batch_idx, dst_y, dst_x, 1);
    const T in2 = *pixel_ptr(src, batch_idx, dst_y, dst_x, 2);

    T out0, out1, out2;
    if constexpr (RGB2Lab)
    {
        cvcuda::priv::lab::RGBToLab<SRGB, true>(BGR ? in2 : in0, in1, BGR ? in0 : in2, out0, out1, out2);
    }
    else
    {
        cvcuda::priv::lab::LabToRGB<SRGB, true>(in0, in1, in2, BGR ? out2 : out0, out1, BGR ? out0 : out2);
    }

    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 0) = out0;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 1) = out1;
    *pixel_ptr(dst, batch_idx, dst_y, dst_x, 2) = out2;
}

template<bool RGB2Lab, bool BGR, bool SRGB, class T>
inline void Launch_RGB_Lab(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                           const nvcv::ImageBatchVarShapeDataStridedCuda &outData, bool isPlanar, dim3 gridSize,
                           dim3 blockSize, cudaStream_t stream)
{
    constexpr int channels = 3;
    WithVarShapeWraps<T>(isPlanar, inData, outData, channels, channels,
                         [&](auto src, auto dst)
                         { rgb_lab<RGB2Lab, BGR, SRGB><<<gridSize, blockSize, 0, stream>>>(src, dst); });
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<class T>
inline void Dispatch_RGB_Lab(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                             const nvcv::ImageBatchVarShapeDataStridedCuda &outData, bool isPlanar, dim3 gridSize,
                             dim3 blockSize, NVCVColorConversionCode code, cudaStream_t stream)
{
#define CVCUDA_RGB_LAB_CASE(CODE, RGB2LAB, BGR, SRGB) \
    case CODE:                                        \
        return Launch_RGB_Lab<RGB2LAB, BGR, SRGB, T>(inData, outData, isPlanar, gridSize, blockSize, stream)

    switch (code)
    {
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_BGR2Lab, true, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_RGB2Lab, true, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2BGR, false, true, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2RGB, false, false, true);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LBGR2Lab, true, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_LRGB2Lab, true, false, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LBGR, false, true, false);
        CVCUDA_RGB_LAB_CASE(NVCV_COLOR_Lab2LRGB, false, false, false);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid Lab conversion code");
    }

#undef CVCUDA_RGB_LAB_CASE
}

inline void RGB_Lab(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                    const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                    cudaStream_t stream)
{
    constexpr int channels       = 3;
    const bool    fastF16Reverse = code == NVCV_COLOR_Lab2BGR || code == NVCV_COLOR_Lab2RGB;
    const bool    isPlanar       = IsPlanar(ClassifyDataFormat(inData));

    const int srcChannels = inData.uniqueFormat().numChannels();
    const int dstChannels = outData.uniqueFormat().numChannels();
    if (srcChannels != channels || dstChannels != channels)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "RGB/Lab conversion requires 3-channel input and output");
    }

    ElemType dataType    = ClassifyDataType(inData.uniqueFormat());
    ElemType outDataType = ClassifyDataType(outData.uniqueFormat());
    if (dataType != outDataType)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    const int batchSize = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batchSize);
    }

    const int maxWidth    = inData.maxSize().w;
    const int maxHeight   = inData.maxSize().h;
    const int blockHeight = dataType == ElemType::kF16 && fastF16Reverse ? BLOCK / 8 : BLOCK / 4;
    dim3      blockSize(BLOCK, blockHeight, 1);
    dim3      gridSize(util::DivUp(maxWidth, static_cast<int>(blockSize.x)),
                       util::DivUp(maxHeight, static_cast<int>(blockSize.y)), batchSize);

    switch (dataType)
    {
    case ElemType::kU8:
        return Dispatch_RGB_Lab<unsigned char>(inData, outData, isPlanar, gridSize, blockSize, code, stream);
    case ElemType::kF16:
        return Dispatch_RGB_Lab<__half>(inData, outData, isPlanar, gridSize, blockSize, code, stream);
    case ElemType::kF32:
        return Dispatch_RGB_Lab<float>(inData, outData, isPlanar, gridSize, blockSize, code, stream);
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
}

inline void BGR_to_HSV(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                       const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                       cudaStream_t stream)
{
    bool isFullRange = (code == NVCV_COLOR_BGR2HSV_FULL || code == NVCV_COLOR_RGB2HSV_FULL);
    int  bidx        = (code == NVCV_COLOR_BGR2HSV || code == NVCV_COLOR_BGR2HSV_FULL) ? 0 : 2;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != channels)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid output channel number %d different than input channel %d", dcn, channels);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);

#define CVCUDA_RUN_BGR2HSV_CHAR(T)                                                                              \
    do                                                                                                          \
    {                                                                                                           \
        WithVarShapeWraps<T>(isPlanar, inData, outData, channels, dcn,                                          \
                             [&](auto src_ptr, auto dst_ptr) {                                                  \
                                 bgr_to_hsv_char<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, \
                                                                                        isFullRange, channels); \
                             });                                                                                \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                   \
    }                                                                                                           \
    while (0)

#define CVCUDA_RUN_BGR2HSV_FLOAT(T)                                                                          \
    do                                                                                                       \
    {                                                                                                        \
        WithVarShapeWraps<T>(                                                                                \
            isPlanar, inData, outData, channels, dcn,                                                        \
            [&](auto src_ptr, auto dst_ptr)                                                                  \
            { bgr_to_hsv_float<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, channels); }); \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                \
    }                                                                                                        \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    {
        CVCUDA_RUN_BGR2HSV_CHAR(unsigned char);
    }
    break;
    case ElemType::kF16: // Follows the float path (hue in [0, 360); FULL only affects 8-bit).
    {
        CVCUDA_RUN_BGR2HSV_FLOAT(__half);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_BGR2HSV_FLOAT(float);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_RUN_BGR2HSV_FLOAT
#undef CVCUDA_RUN_BGR2HSV_CHAR
}

inline void HSV_to_BGR(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                       const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                       cudaStream_t stream)
{
    bool isFullRange = (code == NVCV_COLOR_HSV2BGR_FULL || code == NVCV_COLOR_HSV2RGB_FULL);
    int  bidx        = (code == NVCV_COLOR_HSV2BGR || code == NVCV_COLOR_HSV2BGR_FULL) ? 0 : 2;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());
    bool     isPlanar      = IsPlanar(ClassifyDataFormat(inData));

    if (channels != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }

    if (data_type != out_data_type)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if (dcn != 3 && dcn != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", dcn);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();
    if (isPlanar)
    {
        RequirePlanarBatchFitsGridZ(batch_size);
    }

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);
    dim3 gridSize2(util::DivUp(max_width, static_cast<int>(blockSize.x * 2)), gridSize.y, gridSize.z);

#define CVCUDA_RUN_HSV2BGR_CHAR(T)                                                                                 \
    do                                                                                                             \
    {                                                                                                              \
        WithVarShapeWraps<T>(                                                                                      \
            isPlanar, inData, outData, channels, dcn,                                                              \
            [&](auto src_ptr, auto dst_ptr)                                                                        \
            {                                                                                                      \
                constexpr int pixels = std::is_same_v<decltype(src_ptr), cuda::ImageBatchVarShapeWrap<T>> ? 1 : 2; \
                hsv_to_bgr_char<pixels, T><<<pixels == 2 ? gridSize2 : gridSize, blockSize, 0, stream>>>(          \
                    src_ptr, dst_ptr, bidx, isFullRange, dcn);                                                     \
            });                                                                                                    \
        NVCV_CHECK_THROW(cudaGetLastError());                                                                      \
    }                                                                                                              \
    while (0)

#define CVCUDA_RUN_HSV2BGR_FLOAT(T)                                                                   \
    do                                                                                                \
    {                                                                                                 \
        if (isPlanar)                                                                                 \
        {                                                                                             \
            cuda::ImageBatchVarShapeWrap<T> src_ptr(inData);                                          \
            cuda::ImageBatchVarShapeWrap<T> dst_ptr(outData);                                         \
            hsv_to_bgr_float_chw<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, dcn); \
        }                                                                                             \
        else                                                                                          \
        {                                                                                             \
            cuda::ImageBatchVarShapeWrapNHWC<T> src_ptr(inData, channels);                            \
            cuda::ImageBatchVarShapeWrapNHWC<T> dst_ptr(outData, dcn);                                \
            hsv_to_bgr_float_nhwc<T><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx);     \
        }                                                                                             \
        NVCV_CHECK_THROW(cudaGetLastError());                                                         \
    }                                                                                                 \
    while (0)

    switch (data_type)
    {
    case ElemType::kU8:
    {
        CVCUDA_RUN_HSV2BGR_CHAR(unsigned char);
    }
    break;
    case ElemType::kF16: // Follows the float path; an added alpha channel becomes 1.0.
    {
        CVCUDA_RUN_HSV2BGR_FLOAT(__half);
    }
    break;
    case ElemType::kF32:
    {
        CVCUDA_RUN_HSV2BGR_FLOAT(float);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported DataType");
    }
#undef CVCUDA_RUN_HSV2BGR_FLOAT
#undef CVCUDA_RUN_HSV2BGR_CHAR
}

inline void YUV420xp_to_BGR(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                            const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                            cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData)) || IsPlanar(ClassifyDataFormat(outData)))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support subsampled YUV420 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_YUV2BGR_NV12 || code == NVCV_COLOR_YUV2BGRA_NV12 || code == NVCV_COLOR_YUV2BGR_NV21
           || code == NVCV_COLOR_YUV2BGRA_NV21 || code == NVCV_COLOR_YUV2BGR_YV12 || code == NVCV_COLOR_YUV2BGRA_YV12
           || code == NVCV_COLOR_YUV2BGR_IYUV || code == NVCV_COLOR_YUV2BGRA_IYUV)
            ? 0
            : 2;

    int uidx
        = (code == NVCV_COLOR_YUV2BGR_NV12 || code == NVCV_COLOR_YUV2BGRA_NV12 || code == NVCV_COLOR_YUV2RGB_NV12
           || code == NVCV_COLOR_YUV2RGBA_NV12 || code == NVCV_COLOR_YUV2BGR_IYUV || code == NVCV_COLOR_YUV2BGRA_IYUV
           || code == NVCV_COLOR_YUV2RGB_IYUV || code == NVCV_COLOR_YUV2RGBA_IYUV)
            ? 0
            : 1;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());

    if (channels != 1)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }
    if (data_type != ElemType::kU8 || out_data_type != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if ((code != NVCV_COLOR_YUV2GRAY_420 || dcn != 1) && dcn != 3 && dcn != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", dcn);
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height * 2 / 3, static_cast<int>(blockSize.y)), batch_size);

    cuda::ImageBatchVarShapeWrapNHWC<unsigned char> src_ptr(inData, channels);
    cuda::ImageBatchVarShapeWrapNHWC<unsigned char> dst_ptr(outData, dcn);

    switch (code)
    {
    case NVCV_COLOR_YUV2GRAY_420:
    {
        yuv420_to_gray_char_nhwc<unsigned char><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, code);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    case NVCV_COLOR_YUV2BGR_NV12:
    case NVCV_COLOR_YUV2BGR_NV21:
    case NVCV_COLOR_YUV2BGRA_NV12:
    case NVCV_COLOR_YUV2BGRA_NV21:
    case NVCV_COLOR_YUV2RGB_NV12:
    case NVCV_COLOR_YUV2RGB_NV21:
    case NVCV_COLOR_YUV2RGBA_NV12:
    case NVCV_COLOR_YUV2RGBA_NV21:
    {
        yuv420_to_bgr_char_nhwc<true, unsigned char>
            <<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, uidx, code);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    case NVCV_COLOR_YUV2BGR_YV12:
    case NVCV_COLOR_YUV2BGR_IYUV:
    case NVCV_COLOR_YUV2BGRA_YV12:
    case NVCV_COLOR_YUV2BGRA_IYUV:
    case NVCV_COLOR_YUV2RGB_YV12:
    case NVCV_COLOR_YUV2RGB_IYUV:
    case NVCV_COLOR_YUV2RGBA_YV12:
    case NVCV_COLOR_YUV2RGBA_IYUV:
    {
        yuv420_to_bgr_char_nhwc<false, unsigned char>
            <<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, uidx, code);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

inline void YUV422_to_BGR(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                          const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                          cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData)) || IsPlanar(ClassifyDataFormat(outData)))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support packed YUV422 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2BGR_YVYU
           || code == NVCV_COLOR_YUV2BGRA_YVYU || code == NVCV_COLOR_YUV2BGR_UYVY || code == NVCV_COLOR_YUV2BGRA_UYVY)
            ? 0
            : 2;

    int yidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2RGB_YUY2
           || code == NVCV_COLOR_YUV2RGBA_YUY2 || code == NVCV_COLOR_YUV2BGR_YVYU || code == NVCV_COLOR_YUV2BGRA_YVYU
           || code == NVCV_COLOR_YUV2RGB_YVYU || code == NVCV_COLOR_YUV2RGBA_YVYU || code == NVCV_COLOR_YUV2GRAY_YUY2)
            ? 0
            : 1;

    int uidx
        = (code == NVCV_COLOR_YUV2BGR_YUY2 || code == NVCV_COLOR_YUV2BGRA_YUY2 || code == NVCV_COLOR_YUV2RGB_YUY2
           || code == NVCV_COLOR_YUV2RGBA_YUY2 || code == NVCV_COLOR_YUV2BGR_UYVY || code == NVCV_COLOR_YUV2BGRA_UYVY
           || code == NVCV_COLOR_YUV2RGB_UYVY || code == NVCV_COLOR_YUV2RGBA_UYVY)
            ? 0
            : 2;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());

    if (channels != 3)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }
    if (data_type != ElemType::kU8 || out_data_type != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    int dcn = outData.uniqueFormat().numChannels();

    if ((code != NVCV_COLOR_YUV2GRAY_UYVY && code != NVCV_COLOR_YUV2GRAY_YUY2 || dcn != 1) && dcn != 3 && dcn != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid output channel number %d", dcn);
    }

    auto inList = inData.imageList();

    for (int i = 0; i < inData.numImages(); i++)
    {
        if (inList[i].numPlanes != 1)
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                  "Input batch images must all be a single plane of data");
        }

        NVCVImagePlaneStrided plane = inList[i].planes[0];

        if (plane.width % 2 != 0)
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                  "Input batch images must all have a width that is a multiple of 2");
        }
        if (plane.rowStride < plane.width * 2)
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Insufficient input batch image stride");
        }
    }

    int max_width  = inData.maxSize().w;
    int max_height = inData.maxSize().h;
    int batch_size = inData.numImages();

    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(max_width / 2, static_cast<int>(blockSize.x)),
                  util::DivUp(max_height, static_cast<int>(blockSize.y)), batch_size);

    cuda::ImageBatchVarShapeWrap<uint8_t>     src_ptr(inData);
    cuda::ImageBatchVarShapeWrapNHWC<uint8_t> dst_ptr(outData, dcn);

    switch (code)
    {
    case NVCV_COLOR_YUV2GRAY_YUY2:
    case NVCV_COLOR_YUV2GRAY_UYVY:
    {
        yuv422_to_gray_char_nhwc<uint8_t><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, yidx);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    case NVCV_COLOR_YUV2BGR_YUY2:
    case NVCV_COLOR_YUV2BGR_YVYU:
    case NVCV_COLOR_YUV2BGRA_YUY2:
    case NVCV_COLOR_YUV2BGRA_YVYU:
    case NVCV_COLOR_YUV2RGB_YUY2:
    case NVCV_COLOR_YUV2RGB_YVYU:
    case NVCV_COLOR_YUV2RGBA_YUY2:
    case NVCV_COLOR_YUV2RGBA_YVYU:
    case NVCV_COLOR_YUV2RGB_UYVY:
    case NVCV_COLOR_YUV2BGR_UYVY:
    case NVCV_COLOR_YUV2RGBA_UYVY:
    case NVCV_COLOR_YUV2BGRA_UYVY:
    {
        yuv422_to_bgr_char_nhwc<uint8_t><<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, dcn, bidx, yidx, uidx);
        NVCV_CHECK_THROW(cudaGetLastError());
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

// The planar and semi-planar writers take the same arguments over the same grid; only the kernel
// differs, so it is selected at compile time.
template<bool IsSemiPlanar>
inline void bgr_to_yuv420_launcher(cuda::ImageBatchVarShapeWrapNHWC<uchar> src_ptr,
                                   cuda::ImageBatchVarShapeWrapNHWC<uchar> dst_ptr, ImageShape inputShape, int bidx,
                                   int uidx, NVCVColorConversionCode code, cudaStream_t stream)
{
    dim3 blockSize(BLOCK, BLOCK / 4, 1);
    dim3 gridSize(util::DivUp(inputShape.W, static_cast<int>(blockSize.x)),
                  util::DivUp(inputShape.H, static_cast<int>(blockSize.y)), inputShape.N);

    bgr_to_yuv420_char_nhwc<IsSemiPlanar, unsigned char>
        <<<gridSize, blockSize, 0, stream>>>(src_ptr, dst_ptr, bidx, uidx, code);

    NVCV_CHECK_THROW(cudaGetLastError());
}

inline void BGR_to_YUV420xp(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                            const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                            cudaStream_t stream)
{
    if (IsPlanar(ClassifyDataFormat(inData)) || IsPlanar(ClassifyDataFormat(outData)))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Planar CvtColor does not support subsampled YUV420 conversion codes");
    }

    int bidx
        = (code == NVCV_COLOR_BGR2YUV_NV12 || code == NVCV_COLOR_BGRA2YUV_NV12 || code == NVCV_COLOR_BGR2YUV_NV21
           || code == NVCV_COLOR_BGRA2YUV_NV21 || code == NVCV_COLOR_BGR2YUV_YV12 || code == NVCV_COLOR_BGRA2YUV_YV12
           || code == NVCV_COLOR_BGR2YUV_IYUV || code == NVCV_COLOR_BGRA2YUV_IYUV)
            ? 0
            : 2;

    int uidx
        = (code == NVCV_COLOR_BGR2YUV_NV12 || code == NVCV_COLOR_BGRA2YUV_NV12 || code == NVCV_COLOR_RGB2YUV_NV12
           || code == NVCV_COLOR_RGBA2YUV_NV12 || code == NVCV_COLOR_BGR2YUV_IYUV || code == NVCV_COLOR_BGRA2YUV_IYUV
           || code == NVCV_COLOR_RGB2YUV_IYUV || code == NVCV_COLOR_RGBA2YUV_IYUV)
            ? 0
            : 1;

    int      channels      = inData.uniqueFormat().numChannels();
    ElemType data_type     = ClassifyDataType(inData.uniqueFormat());
    ElemType out_data_type = ClassifyDataType(outData.uniqueFormat());

    if (channels != 3 && channels != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid input channel number %d", channels);
    }
    if (data_type != ElemType::kU8 || out_data_type != ElemType::kU8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported input/output DataType");
    }

    // The YUV420 writers address the destination as one interleaved single-channel plane, so the
    // wrapper is built with one channel whatever the output format reports.
    int dcn = 1;

    // BGR input
    cuda::ImageBatchVarShapeWrapNHWC<unsigned char> src_ptr(inData, channels);
    // YUV420xp output
    cuda::ImageBatchVarShapeWrapNHWC<unsigned char> dst_ptr(outData, dcn);

    ImageShape maxInputShape{inData.numImages(), channels, inData.maxSize().h, inData.maxSize().w};

    switch (code)
    {
    case NVCV_COLOR_BGR2YUV_NV12:
    case NVCV_COLOR_BGR2YUV_NV21:
    case NVCV_COLOR_BGRA2YUV_NV12:
    case NVCV_COLOR_BGRA2YUV_NV21:
    case NVCV_COLOR_RGB2YUV_NV12:
    case NVCV_COLOR_RGB2YUV_NV21:
    case NVCV_COLOR_RGBA2YUV_NV12:
    case NVCV_COLOR_RGBA2YUV_NV21:
    {
        bgr_to_yuv420_launcher<true>(src_ptr, dst_ptr, maxInputShape, bidx, uidx, code, stream);
    }
    break;
    case NVCV_COLOR_BGR2YUV_YV12:
    case NVCV_COLOR_BGR2YUV_IYUV:
    case NVCV_COLOR_BGRA2YUV_YV12:
    case NVCV_COLOR_BGRA2YUV_IYUV:
    case NVCV_COLOR_RGB2YUV_YV12:
    case NVCV_COLOR_RGB2YUV_IYUV:
    case NVCV_COLOR_RGBA2YUV_YV12:
    case NVCV_COLOR_RGBA2YUV_IYUV:
    {
        bgr_to_yuv420_launcher<false>(src_ptr, dst_ptr, maxInputShape, bidx, uidx, code, stream);
    }
    break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported conversion code %d", (int)code);
    }
}

inline void Infer(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                  const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                  cudaStream_t stream)
{
    if (tensor::IsAlphaConversion(code))
    {
        AlphaConvert(inData, outData, code, stream);
        return;
    }
    if (!inData.uniqueFormat())
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Images in the input batch must all have the same format");
    }
    if (!outData.uniqueFormat())
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Images in the output batch must all have the same format");
    }

    ImageLayout input_format  = ClassifyDataFormat(inData);
    ImageLayout output_format = ClassifyDataFormat(outData);
    if (input_format != output_format)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid DataFormat between input and output batches");
    }

    using func_t = void (*)(const nvcv::ImageBatchVarShapeDataStridedCuda &inData,
                            const nvcv::ImageBatchVarShapeDataStridedCuda &outData, NVCVColorConversionCode code,
                            cudaStream_t stream);

    // The set of supported NVCVColorConversionCode values is defined by this table: a null entry is
    // a code the operator rejects. Indices and comments are kept verbatim so the supported set can
    // be diffed against the public NVCVColorConversionCode enum by eye.
    static const func_t funcs[] = {
        BGR_to_RGB, // CV_BGR2BGRA    =0
        BGR_to_RGB, // CV_BGRA2BGR    =1
        BGR_to_RGB, // CV_BGR2RGBA    =2
        BGR_to_RGB, // CV_RGBA2BGR    =3
        BGR_to_RGB, // CV_BGR2RGB     =4
        BGR_to_RGB, // CV_BGRA2RGBA   =5

        BGR_to_GRAY, // CV_BGR2GRAY    =6
        BGR_to_GRAY, // CV_RGB2GRAY    =7
        GRAY_to_BGR, // CV_GRAY2BGR    =8
        GRAY_to_BGR, // CV_GRAY2BGRA, CV_GRAY2RGBA   =9
        BGR_to_GRAY, // CV_BGRA2GRAY   =10
        BGR_to_GRAY, // CV_RGBA2GRAY   =11

        nullptr, //BGR_to_BGR565,          // CV_BGR2BGR565  =12
        nullptr, //RGB_to_BGR565,          // CV_RGB2BGR565  =13
        nullptr, //BGR565_to_BGR,          // CV_BGR5652BGR  =14
        nullptr, //BGR565_to_RGB,          // CV_BGR5652RGB  =15
        nullptr, //BGRA_to_BGR565,         // CV_BGRA2BGR565 =16
        nullptr, //RGBA_to_BGR565,         // CV_RGBA2BGR565 =17
        nullptr, //BGR565_to_BGRA,         // CV_BGR5652BGRA =18
        nullptr, //BGR565_to_RGBA,         // CV_BGR5652RGBA =19

        nullptr, //GRAY_to_BGR565,         // CV_GRAY2BGR565 =20
        nullptr, //BGR565_to_GRAY,         // CV_BGR5652GRAY =21

        nullptr, //BGR_to_BGR555,          // CV_BGR2BGR555  =22
        nullptr, //RGB_to_BGR555,          // CV_RGB2BGR555  =23
        nullptr, //BGR555_to_BGR,          // CV_BGR5552BGR  =24
        nullptr, //BGR555_to_RGB,          // CV_BGR5552RGB  =25
        nullptr, //BGRA_to_BGR555,         // CV_BGRA2BGR555 =26
        nullptr, //RGBA_to_BGR555,         // CV_RGBA2BGR555 =27
        nullptr, //BGR555_to_BGRA,         // CV_BGR5552BGRA =28
        nullptr, //BGR555_to_RGBA,         // CV_BGR5552RGBA =29

        nullptr, //GRAY_to_BGR555,         // CV_GRAY2BGR555 =30
        nullptr, //BGR555_to_GRAY,         // CV_BGR5552GRAY =31

        nullptr, //BGR_to_XYZ,             // CV_BGR2XYZ     =32
        nullptr, //RGB_to_XYZ,             // CV_RGB2XYZ     =33
        nullptr, //XYZ_to_BGR,             // CV_XYZ2BGR     =34
        nullptr, //XYZ_to_RGB,             // CV_XYZ2RGB     =35

        nullptr, //BGR_to_YCrCb,           // CV_BGR2YCrCb   =36
        nullptr, //RGB_to_YCrCb,           // CV_RGB2YCrCb   =37
        nullptr, //YCrCb_to_BGR,           // CV_YCrCb2BGR   =38
        nullptr, //YCrCb_to_RGB,           // CV_YCrCb2RGB   =39

        BGR_to_HSV, //BGR_to_HSV,             // CV_BGR2HSV     =40
        BGR_to_HSV, //RGB_to_HSV,             // CV_RGB2HSV     =41

        nullptr, //                =42
        nullptr, //                =43

        RGB_Lab, //BGR_to_Lab,             // CV_BGR2Lab     =44
        RGB_Lab, //RGB_to_Lab,             // CV_RGB2Lab     =45

        nullptr, //bayerBG_to_BGR,         // CV_BayerBG2BGR =46
        nullptr, //bayeRGB_to_BGR,         // CV_BayeRGB2BGR =47
        nullptr, //bayerRG_to_BGR,         // CV_BayerRG2BGR =48
        nullptr, //bayerGR_to_BGR,         // CV_BayerGR2BGR =49

        nullptr, //BGR_to_Luv,             // CV_BGR2Luv     =50
        nullptr, //RGB_to_Luv,             // CV_RGB2Luv     =51

        nullptr, //BGR_to_HLS,             // CV_BGR2HLS     =52
        nullptr, //RGB_to_HLS,             // CV_RGB2HLS     =53

        HSV_to_BGR, // CV_HSV2BGR     =54
        HSV_to_BGR, // CV_HSV2RGB     =55

        RGB_Lab, //Lab_to_BGR,             // CV_Lab2BGR     =56
        RGB_Lab, //Lab_to_RGB,             // CV_Lab2RGB     =57
        nullptr, //Luv_to_BGR,             // CV_Luv2BGR     =58
        nullptr, //Luv_to_RGB,             // CV_Luv2RGB     =59

        nullptr, //HLS_to_BGR,             // CV_HLS2BGR     =60
        nullptr, //HLS_to_RGB,             // CV_HLS2RGB     =61

        nullptr, // CV_BayerBG2BGR_VNG =62
        nullptr, // CV_BayeRGB2BGR_VNG =63
        nullptr, // CV_BayerRG2BGR_VNG =64
        nullptr, // CV_BayerGR2BGR_VNG =65

        BGR_to_HSV, //BGR_to_HSV_FULL,        // CV_BGR2HSV_FULL = 66
        BGR_to_HSV, //RGB_to_HSV_FULL,        // CV_RGB2HSV_FULL = 67
        nullptr,    //BGR_to_HLS_FULL,        // CV_BGR2HLS_FULL = 68
        nullptr,    //RGB_to_HLS_FULL,        // CV_RGB2HLS_FULL = 69

        HSV_to_BGR, // CV_HSV2BGR_FULL = 70
        HSV_to_BGR, // CV_HSV2RGB_FULL = 71
        nullptr,    //HLS_to_BGR_FULL,        // CV_HLS2BGR_FULL = 72
        nullptr,    //HLS_to_RGB_FULL,        // CV_HLS2RGB_FULL = 73

        RGB_Lab, //LBGR_to_Lab,            // CV_LBGR2Lab     = 74
        RGB_Lab, //LRGB_to_Lab,            // CV_LRGB2Lab     = 75
        nullptr, //LBGR_to_Luv,            // CV_LBGR2Luv     = 76
        nullptr, //LRGB_to_Luv,            // CV_LRGB2Luv     = 77

        RGB_Lab, //Lab_to_LBGR,            // CV_Lab2LBGR     = 78
        RGB_Lab, //Lab_to_LRGB,            // CV_Lab2LRGB     = 79
        nullptr, //Luv_to_LBGR,            // CV_Luv2LBGR     = 80
        nullptr, //Luv_to_LRGB,            // CV_Luv2LRGB     = 81

        BGR_to_YUV, // CV_BGR2YUV      = 82
        BGR_to_YUV, // CV_RGB2YUV      = 83
        YUV_to_BGR, // CV_YUV2BGR      = 84
        YUV_to_BGR, // CV_YUV2RGB      = 85

        nullptr, //bayerBG_to_gray,        // CV_BayerBG2GRAY = 86
        nullptr, //bayeRGB_to_GRAY,        // CV_BayeRGB2GRAY = 87
        nullptr, //bayerRG_to_gray,        // CV_BayerRG2GRAY = 88
        nullptr, //bayerGR_to_gray,        // CV_BayerGR2GRAY = 89

        //! YUV 4:2:0 family to RGB
        YUV420xp_to_BGR, // CV_YUV2RGB_NV12 = 90,
        YUV420xp_to_BGR, // CV_YUV2BGR_NV12 = 91,
        YUV420xp_to_BGR, // CV_YUV2RGB_NV21 = 92, CV_YUV420sp2RGB
        YUV420xp_to_BGR, // CV_YUV2BGR_NV21 = 93, CV_YUV420sp2BGR

        YUV420xp_to_BGR, // CV_YUV2RGBA_NV12 = 94,
        YUV420xp_to_BGR, // CV_YUV2BGRA_NV12 = 95,
        YUV420xp_to_BGR, // CV_YUV2RGBA_NV21 = 96, CV_YUV420sp2RGBA
        YUV420xp_to_BGR, // CV_YUV2BGRA_NV21 = 97, CV_YUV420sp2BGRA

        YUV420xp_to_BGR, // CV_YUV2RGB_YV12 = 98, CV_YUV420p2RGB
        YUV420xp_to_BGR, // CV_YUV2BGR_YV12 = 99, CV_YUV420p2BGR
        YUV420xp_to_BGR, // CV_YUV2RGB_IYUV = 100, CV_YUV2RGB_I420
        YUV420xp_to_BGR, // CV_YUV2BGR_IYUV = 101, CV_YUV2BGR_I420

        YUV420xp_to_BGR, // CV_YUV2RGBA_YV12 = 102, CV_YUV420p2RGBA
        YUV420xp_to_BGR, // CV_YUV2BGRA_YV12 = 103, CV_YUV420p2BGRA
        YUV420xp_to_BGR, // CV_YUV2RGBA_IYUV = 104, CV_YUV2RGBA_I420
        YUV420xp_to_BGR, // CV_YUV2BGRA_IYUV = 105, CV_YUV2BGRA_I420

        YUV420xp_to_BGR, // CV_YUV2GRAY_420 = 106,
        // CV_YUV2GRAY_NV21,
        // CV_YUV2GRAY_NV12,
        // CV_YUV2GRAY_YV12,
        // CV_YUV2GRAY_IYUV,
        // CV_YUV2GRAY_I420,
        // CV_YUV420sp2GRAY,
        // CV_YUV420p2GRAY ,

        //! YUV 4:2:2 family to RGB
        YUV422_to_BGR, // CV_YUV2RGB_UYVY = 107, CV_YUV2RGB_Y422, CV_YUV2RGB_UYNV
        YUV422_to_BGR, // CV_YUV2BGR_UYVY = 108, CV_YUV2BGR_Y422, CV_YUV2BGR_UYNV
        nullptr,       // CV_YUV2RGB_VYUY = 109,
        nullptr,       // CV_YUV2BGR_VYUY = 110,

        YUV422_to_BGR, // CV_YUV2RGBA_UYVY = 111, CV_YUV2RGBA_Y422, CV_YUV2RGBA_UYNV
        YUV422_to_BGR, // CV_YUV2BGRA_UYVY = 112, CV_YUV2BGRA_Y422, CV_YUV2BGRA_UYNV
        nullptr,       // CV_YUV2RGBA_VYUY = 113,
        nullptr,       // CV_YUV2BGRA_VYUY = 114,

        YUV422_to_BGR, // CV_YUV2RGB_YUY2 = 115, CV_YUV2RGB_YUYV, CV_YUV2RGB_YUNV
        YUV422_to_BGR, // CV_YUV2BGR_YUY2 = 116, CV_YUV2BGR_YUYV, CV_YUV2BGR_YUNV
        YUV422_to_BGR, // CV_YUV2RGB_YVYU = 117,
        YUV422_to_BGR, // CV_YUV2BGR_YVYU = 118,

        YUV422_to_BGR, // CV_YUV2RGBA_YUY2 = 119, CV_YUV2RGBA_YUYV, CV_YUV2RGBA_YUNV
        YUV422_to_BGR, // CV_YUV2BGRA_YUY2 = 120, CV_YUV2BGRA_YUYV, CV_YUV2BGRA_YUNV
        YUV422_to_BGR, // CV_YUV2RGBA_YVYU = 121,
        YUV422_to_BGR, // CV_YUV2BGRA_YVYU = 122,

        YUV422_to_BGR, // CV_YUV2GRAY_UYVY = 123, CV_YUV2GRAY_Y422, CV_YUV2GRAY_UYNV
        YUV422_to_BGR, // CV_YUV2GRAY_YUY2 = 124, CV_YUV2GRAY_YVYU, CV_YUV2GRAY_YUYV, CV_YUV2GRAY_YUNV

        //! alpha premultiplication
        nullptr,
        nullptr,

        //! RGB to YUV 4:2:0 family (three plane YUV)
        BGR_to_YUV420xp, // CV_RGB2YUV_I420  = 127, CV_RGB2YUV_IYUV
        BGR_to_YUV420xp, // CV_BGR2YUV_I420  = 128, CV_BGR2YUV_IYUV

        BGR_to_YUV420xp, // CV_RGBA2YUV_I420 = 129, CV_RGBA2YUV_IYUV
        BGR_to_YUV420xp, // CV_BGRA2YUV_I420 = 130, CV_BGRA2YUV_IYUV
        BGR_to_YUV420xp, // CV_RGB2YUV_YV12  = 131,
        BGR_to_YUV420xp, // CV_BGR2YUV_YV12  = 132,
        BGR_to_YUV420xp, // CV_RGBA2YUV_YV12 = 133,
        BGR_to_YUV420xp, // CV_BGRA2YUV_YV12 = 134,

        //! Edge-Aware Demosaicing
        nullptr, // CV_BayerBG2BGR_EA  = 135,
        nullptr, // CV_BayerGB2BGR_EA  = 136,
        nullptr, // CV_BayerRG2BGR_EA  = 137,
        nullptr, // CV_BayerGR2BGR_EA  = 138,

        nullptr, // OpenCV COLORCVT_MAX = 139

        //! RGB to YUV 4:2:0 family (two plane YUV, not in OpenCV)
        BGR_to_YUV420xp, // CV_RGB2YUV_NV12 = 140,
        BGR_to_YUV420xp, // CV_BGR2YUV_NV12 = 141,
        BGR_to_YUV420xp, // CV_RGB2YUV_NV21 = 142, CV_RGB2YUV420sp
        BGR_to_YUV420xp, // CV_BGR2YUV_NV21 = 143, CV_BGR2YUV420sp

        BGR_to_YUV420xp, // CV_RGBA2YUV_NV12 = 144,
        BGR_to_YUV420xp, // CV_BGRA2YUV_NV12 = 145,
        BGR_to_YUV420xp, // CV_RGBA2YUV_NV21 = 146, CV_RGBA2YUV420sp
        BGR_to_YUV420xp, // CV_BGRA2YUV_NV21 = 147, CV_BGRA2YUV420sp

        BGR_to_GRAY, // NVCV_COLOR_RGB2GRAY_TV  = 148
        BGR_to_GRAY, // NVCV_COLOR_BGR2GRAY_TV  = 149
        BGR_to_GRAY, // NVCV_COLOR_RGBA2GRAY_TV = 150
        BGR_to_GRAY, // NVCV_COLOR_BGRA2GRAY_TV = 151
        nullptr,
        nullptr,
        nullptr,
    };

    if (code < 0 || static_cast<size_t>(code) >= sizeof(funcs) / sizeof(funcs[0]))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid convert color code: %d", (int)code);
    }

    func_t func = funcs[code];

    if (func == nullptr)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid convert color code: %d", (int)code);
    }

    func(inData, outData, code, stream);
}

} // namespace varshape

} // namespace

namespace cvcuda::priv {

static void ValidateAlphaImages(const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                                NVCVColorConversionCode code)
{
    if (in.numImages() != out.numImages() || in.numImages() > 65535)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Alpha conversion batch sizes must match and fit grid.z");
    if (in.numImages() == 0)
        return;
    const auto inputFormat = in.uniqueFormat(), outputFormat = out.uniqueFormat();
    if (!inputFormat || !outputFormat || inputFormat.numPlanes() != outputFormat.numPlanes()
        || inputFormat.swizzle() != outputFormat.swizzle())
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Alpha conversion requires uniform matching image storage");
    const int channels = tensor::AlphaChannels(code);
    for (const auto &format : {inputFormat, outputFormat})
    {
        NVCVExtraChannelInfo extra{};
        format.extraChannelInfo(&extra);
        const int  planes  = format.numPlanes();
        const auto swizzle = format.swizzle();
        if (format.numChannels() != channels || (planes != 1 && planes != channels) || extra.numChannels != 0
            || (channels == 4 && swizzle != nvcv::Swizzle::S_XYZW && swizzle != nvcv::Swizzle::S_ZYXW)
            || (channels == 2 && swizzle != nvcv::Swizzle::S_XXXY && swizzle != nvcv::Swizzle::S_XY00))
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported alpha conversion image format");
        for (int plane = 0; plane < planes; ++plane)
        {
            const auto type          = format.planeDataType(plane);
            const int  planeChannels = planes == 1 ? channels : 1;
            if (type.numChannels() != planeChannels || format.planePixelStrideBytes(plane) != planeChannels)
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Alpha conversion requires packed U8 planes");
            for (int channel = 0; channel < planeChannels; ++channel)
                if (type.channelType(channel) != nvcv::TYPE_U8)
                    throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                          "Alpha conversion requires U8 in every channel");
        }
    }

    struct Span
    {
        uintptr_t begin;
        uintptr_t end;
        bool      write;
    };

    std::vector<Span> spans;
    for (int sample = 0; sample < in.numImages(); ++sample)
    {
        const auto src = in[sample], dst = out[sample];
        if (src.size() != dst.size())
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Alpha conversion image sizes must match");
        for (const auto &entry : {
                 std::pair{src, false},
                 std::pair{dst,  true}
        })
        {
            const int  planes = inputFormat.numPlanes();
            const auto data   = entry.first.exportData<nvcv::ImageDataStridedCuda>().value();
            for (int plane = 0; plane < planes; ++plane)
            {
                const auto    &buffer        = data.plane(plane);
                const int      planeChannels = planes == 1 ? channels : 1;
                const uint64_t rowBytes      = static_cast<uint64_t>(src.size().w) * planeChannels;
                if (buffer.width != src.size().w || buffer.height != src.size().h)
                    throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                          "Alpha conversion requires full-resolution packed U8 planes");
                const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.basePtr);
                const uint64_t  span = static_cast<uint64_t>(buffer.height - 1) * buffer.rowStride + rowBytes;
                if (span > std::numeric_limits<uintptr_t>::max() - base)
                    throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                          "Alpha conversion image address overflow");
                spans.push_back({base, base + span, entry.second});
            }
        }
    }
    std::sort(spans.begin(), spans.end(), [](const Span &left, const Span &right) { return left.begin < right.begin; });
    uintptr_t readEnd = 0, writeEnd = 0;
    for (const auto &span : spans)
    {
        if (span.begin < writeEnd || (span.write && span.begin < readEnd))
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                  "Alpha conversion writable image storage must not overlap");
        if (span.write)
            writeEnd = std::max(writeEnd, span.end);
        else
            readEnd = std::max(readEnd, span.end);
    }
}

void CvtColor::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                          NVCVColorConversionCode code) const
{
    CVCUDA_NVTX_RANGE("cvcuda::CvtColor::operator()[Tensor]");
    if (bt601limited::IsConversion(code))
    {
        bt601limited::Submit(stream, in, out, code);
        return;
    }
    auto inData  = RequireCudaTensor(in, "Input");
    auto outData = RequireCudaTensor(out, "Output");

    tensor::Infer(*inData, *outData, code, stream);
}

void CvtColor::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                          NVCVColorConversionCode code) const
{
    CVCUDA_NVTX_RANGE("cvcuda::CvtColor::operator()[ImageBatchVarShape]");
    if (bt601limited::IsConversion(code))
    {
        bt601limited::Submit(stream, in, out, code);
        return;
    }
    if (tensor::IsAlphaConversion(code))
        ValidateAlphaImages(in, out, code);
    auto inData  = RequireCudaVarShape(in, stream, "Input");
    auto outData = RequireCudaVarShape(out, stream, "Output");

    varshape::Infer(*inData, *outData, code, stream);
}

} // namespace cvcuda::priv

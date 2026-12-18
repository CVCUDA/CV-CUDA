/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "CudaDeviceUtils.hpp"
#include "OpAdjustSaturation.hpp"
#include "TensorAccessValidation.hpp"

#include "ChannelAxisCommon.cuh"
#include "ElementStreamCommon.cuh"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <cvcuda/cuda_tools/MathOps.hpp>
#include <cvcuda/cuda_tools/MathWrappers.hpp>
#include <cvcuda/cuda_tools/SaturateCast.hpp>
#include <cvcuda/cuda_tools/StaticCast.hpp>
#include <cvcuda/cuda_tools/TensorWrap.hpp>
#include <cvcuda/cuda_tools/TypeTraits.hpp>
#include <nvcv/DataType.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageData.hpp>
#include <nvcv/TensorData.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/TensorLayout.hpp>
#include <nvcv/util/CheckError.hpp>
#include <nvcv/util/Math.hpp>

#include <type_traits>

namespace cuda         = nvcv::cuda;
namespace util         = nvcv::util;
namespace channel_axis = cvcuda::priv::channel_axis;
namespace elem_stream  = cvcuda::priv::elem_stream;

namespace {

// torchvision luminance coefficients. Intentionally NOT cvtcolor's 0.299 (see OpAdjustSaturation.h).
constexpr float kR2Y = 0.2989f;
constexpr float kG2Y = 0.587f;
constexpr float kB2Y = 0.114f;

// Clamp + store to the output element type. Integers truncate toward zero (matching torchvision's
// `.to(uint8)`): round<ZERO> drops the fractional part and SaturateCast clamps into the dtype range,
// the same sequence cvcuda's ConvertTo uses for NVCV_ROUND_TRUNCATE (priv/OpConvertTo.cu).
// Floats clamp to [0, 1] with no rounding. __half shares the float [0, 1] semantics but is not
// classified by std::is_floating_point, so it is routed explicitly — it must not take the integer
// truncation path.
template<typename BT>
inline __host__ __device__ BT StoreSaturation(float v)
{
    if constexpr (cuda::detail::IsFloatingPointV<BT>)
    {
        return static_cast<BT>(fminf(fmaxf(v, 0.0f), 1.0f));
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || __CUDA_ARCH__ == 800)
    else if constexpr (std::is_same_v<BT, unsigned char>)
    {
        // One saturating cvt instead of FRND.TRUNC + cvt, exact against the generic path over all 2^32 floats.
        // Per-arch because the u8 cvt asm doubled sm_80 planar spills, and either form slowed sm_90 NHWC by 10%.
#    if __CUDA_ARCH__ >= 1000
        unsigned int out;
        asm("cvt.rzi.sat.u8.f32 %0, %1;" : "=r"(out) : "f"(v));
        __builtin_assume(out <= 255u);
        return static_cast<BT>(out);
#    else
        unsigned int out;
        // PTX defines out-of-range clamping and NaN-to-zero; __float2uint_rz does not.
        asm("cvt.rzi.u32.f32 %0, %1;" : "=r"(out) : "f"(v));
        return static_cast<BT>(min(out, 255u));
#    endif
    }
#endif
    else
    {
        return cuda::SaturateCast<BT>(cuda::round<cuda::RoundMode::ZERO>(v));
    }
}

template<typename BT>
inline __host__ __device__ void AdjustSaturationChannels(BT r, BT g, BT b, float ratio, float oneMinus, BT &outR,
                                                         BT &outG, BT &outB)
{
    const float fr = static_cast<float>(r);
    const float fg = static_cast<float>(g);
    const float fb = static_cast<float>(b);

    // Explicit fma mirrors torchvision's CUDA `add_(x, alpha=a)` (= fma(a, x, acc)) bit-exactly.
    float gray = fmaf(kB2Y, fb, fmaf(kG2Y, fg, kR2Y * fr));
    // Match torchvision: floor integer grayscale before blending, but never floor __half or other floats.
    if constexpr (!cuda::detail::IsFloatingPointV<BT>)
    {
        gray = floorf(gray);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // Packed RN mul/fma round each lane exactly like the scalar ops; pairing R,G halves their issue cost.
    const float2 rg = __ffma2_rn(make_float2(oneMinus, oneMinus), make_float2(gray, gray),
                                 __fmul2_rn(make_float2(ratio, ratio), make_float2(fr, fg)));
    outR            = StoreSaturation<BT>(rg.x);
    outG            = StoreSaturation<BT>(rg.y);
#else
    outR                                 = StoreSaturation<BT>(fmaf(oneMinus, gray, ratio * fr));
    outG                                 = StoreSaturation<BT>(fmaf(oneMinus, gray, ratio * fg));
#endif
    outB = StoreSaturation<BT>(fmaf(oneMinus, gray, ratio * fb));
}

// Core per-pixel saturation blend, shared by the interleaved and planar paths (and mirrored by the
// CPU gold). 1-channel pixels are returned unchanged (torchvision returns the image as-is); a
// 3-channel pixel is blended toward its luminance by `ratio` with weight `oneMinus = 1 - ratio`.
template<typename T>
inline __host__ __device__ T AdjustSaturationPixel(T pixel, float ratio, float oneMinus)
{
    using BT               = cuda::BaseType<T>;
    constexpr int numChans = cuda::NumElements<T>;

    T out{};
    if constexpr (numChans == 1)
    {
        out = pixel;
    }
    else
    {
        static_assert(numChans == 3, "AdjustSaturation supports 1- or 3-channel pixels");
        AdjustSaturationChannels<BT>(cuda::GetElement(pixel, 0), cuda::GetElement(pixel, 1), cuda::GetElement(pixel, 2),
                                     ratio, oneMinus, cuda::GetElement(out, 0), cuda::GetElement(out, 1),
                                     cuda::GetElement(out, 2));
    }
    return out;
}

struct SaturationGroupOp
{
    // Keep enough U8 groups resident; the stream caps this request to each SM's thread capacity.
    // On sm_80, 8 x 256 threads caps the kernel at 32 registers, and the 16-byte planar group then spills heavily.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    static constexpr int kMinBlocksPerMP = 6;
#else
    static constexpr int kMinBlocksPerMP = 8;
#endif

    struct Param
    {
        float ratio;
        float oneMinus;
    };

    template<typename BT>
    inline static __device__ void Channels(BT r, BT g, BT b, const Param &p, BT &outR, BT &outG, BT &outB)
    {
        AdjustSaturationChannels<BT>(r, g, b, p.ratio, p.oneMinus, outR, outG, outB);
    }
};

template<bool kPlanar, bool kVarShape>
struct SaturationGroupLayoutOp : SaturationGroupOp
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    // Hopper needs more registers for planar groups; interleaved tensor and batch paths have different optima.
    static constexpr int kMinBlocksPerMP = kPlanar ? 6 : (kVarShape ? 8 : 4);
#endif
};

inline constexpr int kSatGroupBytes = 16;

// Interleaved ((N)HWC) kernels ----------------------------------------------------------

template<typename T, class SrcWrapper, class DstWrapper>
__global__ void AdjustSaturationInterleaved(SrcWrapper src, DstWrapper dst, int2 size, float ratio, float oneMinus)
{
    int3 coord = cuda::StaticCast<int>(blockIdx * blockDim + threadIdx);
    if (coord.x >= size.x || coord.y >= size.y)
    {
        return;
    }
    dst[coord] = AdjustSaturationPixel<T>(src[coord], ratio, oneMinus);
}

template<typename T, class SrcWrapper, class DstWrapper>
__global__ void AdjustSaturationInterleavedVarShape(SrcWrapper src, DstWrapper dst, float ratio, float oneMinus)
{
    const int  z = blockIdx.z;
    const int2 size{dst.width(z), dst.height(z)};
    int3       coord = cuda::StaticCast<int>(blockIdx * blockDim + threadIdx);
    if (coord.x >= size.x || coord.y >= size.y)
    {
        return;
    }
    dst[coord] = AdjustSaturationPixel<T>(src[coord], ratio, oneMinus);
}

// Planar ((N)CHW) kernels ---------------------------------------------------------------

template<typename BT, int numChannels, class SrcWrapper, class DstWrapper>
inline __device__ void DoAdjustSaturationPlanar(SrcWrapper src, DstWrapper dst, int2 size, int z, float ratio,
                                                float oneMinus)
{
    int3 coord = cuda::StaticCast<int>(blockIdx * blockDim + threadIdx);
    if (coord.x >= size.x || coord.y >= size.y)
    {
        return;
    }
    if constexpr (numChannels == 1)
    {
        *dst.ptr(z, 0, coord.y, coord.x) = *src.ptr(z, 0, coord.y, coord.x);
    }
    else
    {
        using Vec = cuda::MakeType<BT, 3>;
        Vec pixel;
        cuda::GetElement(pixel, 0) = *src.ptr(z, 0, coord.y, coord.x);
        cuda::GetElement(pixel, 1) = *src.ptr(z, 1, coord.y, coord.x);
        cuda::GetElement(pixel, 2) = *src.ptr(z, 2, coord.y, coord.x);

        const Vec out = AdjustSaturationPixel<Vec>(pixel, ratio, oneMinus);

        *dst.ptr(z, 0, coord.y, coord.x) = cuda::GetElement(out, 0);
        *dst.ptr(z, 1, coord.y, coord.x) = cuda::GetElement(out, 1);
        *dst.ptr(z, 2, coord.y, coord.x) = cuda::GetElement(out, 2);
    }
}

template<typename BT, int numChannels, class SrcWrapper, class DstWrapper>
__global__ void AdjustSaturationPlanar(SrcWrapper src, DstWrapper dst, int2 size, float ratio, float oneMinus)
{
    DoAdjustSaturationPlanar<BT, numChannels>(src, dst, size, blockIdx.z, ratio, oneMinus);
}

template<typename BT, int numChannels, class SrcWrapper, class DstWrapper>
__global__ void AdjustSaturationPlanarVarShape(SrcWrapper src, DstWrapper dst, float ratio, float oneMinus)
{
    const int  z = blockIdx.z;
    const int2 size{dst.width(z), dst.height(z)};
    DoAdjustSaturationPlanar<BT, numChannels>(src, dst, size, z, ratio, oneMinus);
}

// Launchers -----------------------------------------------------------------------------

constexpr int kGridZLimit = 65535;

inline void CheckBatchLimit(int numSamples)
{
    if (numSamples > kGridZLimit)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Batch size exceeds the CUDA grid.z limit of 65535");
    }
}

template<typename T, int numChannels>
inline void RunTensor(cudaStream_t stream, const nvcv::TensorDataStridedCuda &srcData,
                      const nvcv::TensorDataStridedCuda &dstData, bool isPlanar, float ratio, float oneMinus)
{
    using BT = cuda::BaseType<T>;

    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(srcData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(dstData);
    NVCV_ASSERT(srcAccess && dstAccess);

    const int2 size = cuda::StaticCast<int>(long2{srcAccess->numCols(), srcAccess->numRows()});
    CheckBatchLimit(static_cast<int>(srcAccess->numSamples()));

    const int64_t inMaxStride  = srcAccess->sampleStride() * srcAccess->numSamples();
    const int64_t outMaxStride = dstAccess->sampleStride() * dstAccess->numSamples();
    if (std::max(inMaxStride, outMaxStride) > cuda::TypeTraits<int32_t>::max)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_OVERFLOW, "Input or output size exceeds %d. Tensor is too large.",
                              cuda::TypeTraits<int32_t>::max);
    }

    if constexpr (numChannels == 3)
    {
        const SaturationGroupOp::Param param{ratio, oneMinus};
        bool                           ranGroup  = false;
        bool                           useGroups = true;
        if constexpr (sizeof(BT) == 1)
        {
            int sm = 0;
            NVCV_CHECK_THROW(cvcuda::priv::GetCurrentDeviceSM(sm));
            if (sm == 86)
            {
                ranGroup = isPlanar ? elem_stream::TryRunPixelGroup<8, BT, true, SaturationGroupOp>(
                               stream, srcData, dstData, *srcAccess, *dstAccess, param)
                                    : elem_stream::TryRunPixelGroup<8, BT, false, SaturationGroupOp>(
                                        stream, srcData, dstData, *srcAccess, *dstAccess, param);
                if (ranGroup)
                {
                    return;
                }
            }
            const auto fitsLegacy = [](const nvcv::TensorDataStridedCuda &data)
            {
                int64_t remaining = cuda::TypeTraits<int32_t>::max;
                for (int dimension = 0; dimension < data.rank(); ++dimension)
                {
                    const int64_t steps  = data.shape(dimension) - 1;
                    const int64_t stride = data.stride(dimension);
                    if (stride < 0 || stride > cuda::TypeTraits<int32_t>::max)
                        return false;
                    if (steps > 0)
                    {
                        if (stride > remaining / steps)
                            return false;
                        remaining -= steps * stride;
                    }
                }
                return true;
            };
            useGroups
                = sm != 89 || size.y > elem_stream::kMaxGridYZ * 4 || !fitsLegacy(srcData) || !fitsLegacy(dstData);
        }
        if (useGroups)
        {
            if (isPlanar)
            {
                ranGroup
                    = elem_stream::TryRunPixelGroup<kSatGroupBytes, BT, true, SaturationGroupLayoutOp<true, false>>(
                        stream, srcData, dstData, *srcAccess, *dstAccess, param);
            }
            else
            {
                if constexpr (sizeof(BT) == 1)
                {
                    ranGroup = elem_stream::TryRunPixelGroup<kSatGroupBytes, BT, false,
                                                             SaturationGroupLayoutOp<false, false>>(
                        stream, srcData, dstData, *srcAccess, *dstAccess, param);
                }
            }
        }
        if (ranGroup)
        {
            return;
        }
    }

    const dim3 block(32, 4, 1);
    const dim3 grid(util::DivUp(size.x, block.x), util::DivUp(size.y, block.y),
                    static_cast<unsigned int>(srcAccess->numSamples()));

    if (isPlanar)
    {
        auto src = cuda::CreateTensorWrapNCHW<const BT, int32_t>(srcData);
        auto dst = cuda::CreateTensorWrapNCHW<BT, int32_t>(dstData);
        AdjustSaturationPlanar<BT, numChannels><<<grid, block, 0, stream>>>(src, dst, size, ratio, oneMinus);
    }
    else
    {
        auto src = cuda::CreateTensorWrapNHW<const T, int32_t>(srcData);
        auto dst = cuda::CreateTensorWrapNHW<T, int32_t>(dstData);
        AdjustSaturationInterleaved<T><<<grid, block, 0, stream>>>(src, dst, size, ratio, oneMinus);
    }
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T, int numChannels>
inline void RunVarShape(cudaStream_t stream, const nvcv::ImageBatchVarShapeDataStridedCuda &srcData,
                        const nvcv::ImageBatchVarShapeDataStridedCuda &dstData, bool isPlanar,
                        const elem_stream::GroupBatchInfo &groupInfo, float ratio, float oneMinus)
{
    using BT = cuda::BaseType<T>;

    CheckBatchLimit(dstData.numImages());

    if constexpr (numChannels == 3)
    {
        const SaturationGroupOp::Param param{ratio, oneMinus};
        bool                           ranGroup = false;
        if (isPlanar)
        {
            ranGroup
                = elem_stream::TryRunPixelGroupVarShape<kSatGroupBytes, BT, true, SaturationGroupLayoutOp<true, true>>(
                    stream, srcData, dstData, groupInfo, param);
        }
        else
        {
            if constexpr (sizeof(BT) == 1)
            {
                ranGroup = elem_stream::TryRunPixelGroupVarShape<kSatGroupBytes, BT, false,
                                                                 SaturationGroupLayoutOp<false, true>>(
                    stream, srcData, dstData, groupInfo, param);
            }
        }
        if (ranGroup)
        {
            return;
        }
    }

    const int3 dstMaxSize{dstData.maxSize().w, dstData.maxSize().h, dstData.numImages()};
    const dim3 block(32, 4, 1);
    const dim3 grid(util::DivUp(dstMaxSize.x, block.x), util::DivUp(dstMaxSize.y, block.y),
                    static_cast<unsigned int>(dstMaxSize.z));

    if (isPlanar)
    {
        cuda::ImageBatchVarShapeWrap<const BT> src(srcData);
        cuda::ImageBatchVarShapeWrap<BT>       dst(dstData);
        AdjustSaturationPlanarVarShape<BT, numChannels><<<grid, block, 0, stream>>>(src, dst, ratio, oneMinus);
    }
    else
    {
        cuda::ImageBatchVarShapeWrap<const T> src(srcData);
        cuda::ImageBatchVarShapeWrap<T>       dst(dstData);
        AdjustSaturationInterleavedVarShape<T><<<grid, block, 0, stream>>>(src, dst, ratio, oneMinus);
    }
    NVCV_CHECK_THROW(cudaGetLastError());
}

// Dispatch over base dtype (u8 / f16 / f32) and channel count (1 / 3) -------------------

template<typename Cb>
inline void RunChannelSwitch(int numChannels, nvcv::DataType dtype, const Cb &cb)
{
    const bool isU8  = (dtype == nvcv::TYPE_U8 || dtype == nvcv::TYPE_3U8);
    const bool isF16 = (dtype == nvcv::TYPE_F16 || dtype == nvcv::TYPE_3F16);
    const bool isF32 = (dtype == nvcv::TYPE_F32 || dtype == nvcv::TYPE_3F32);

    if (!isU8 && !isF16 && !isF32)
    {
        throw nvcv::Exception(
            nvcv::Status::ERROR_INVALID_ARGUMENT,
            "Invalid data type: AdjustSaturation supports 8-bit unsigned, 16-bit float and 32-bit float");
    }

    if (numChannels == 1)
    {
        if (isU8)
        {
            cb(uchar1{}, std::integral_constant<int, 1>{});
        }
        else if (isF16)
        {
            cb(half1{}, std::integral_constant<int, 1>{});
        }
        else
        {
            cb(float1{}, std::integral_constant<int, 1>{});
        }
    }
    else if (numChannels == 3)
    {
        if (isU8)
        {
            cb(uchar3{}, std::integral_constant<int, 3>{});
        }
        else if (isF16)
        {
            cb(half3{}, std::integral_constant<int, 3>{});
        }
        else
        {
            cb(float3{}, std::integral_constant<int, 3>{});
        }
    }
    else
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Invalid number of channels: AdjustSaturation supports 1 or 3 channels");
    }
}

// Validation ----------------------------------------------------------------------------

inline void ValidateSaturation(double saturation)
{
    if (!(saturation >= 0.0))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "The saturation factor must be >= 0 (and not NaN)");
    }
}

} // anonymous namespace

namespace cvcuda::priv {

AdjustSaturation::AdjustSaturation() {}

// Tensor input variant
void AdjustSaturation::operator()(cudaStream_t stream, const nvcv::Tensor &src, const nvcv::Tensor &dst,
                                  double saturation) const
{
    ValidateSaturation(saturation);

    bool           isEmpty;
    int            numChannels;
    int            numSamples;
    nvcv::DataType dtype;
    auto           srcData = cvcuda::priv::RequireCudaTensor(src, "Input");
    auto           dstData = cvcuda::priv::RequireCudaTensor(dst, "Output");
    const bool     isPlanar
        = channel_axis::ValidateSrcDstTensors(isEmpty, numChannels, dtype, numSamples, srcData, dstData);
    if (isEmpty)
    {
        return;
    }

    const float ratio    = static_cast<float>(saturation);
    const float oneMinus = static_cast<float>(1.0 - saturation);

    RunChannelSwitch(numChannels, dtype,
                     [&](auto dummy, auto channelsIC)
                     {
                         using T                   = decltype(dummy);
                         constexpr int numChannels = decltype(channelsIC)::value;
                         RunTensor<T, numChannels>(stream, *srcData, *dstData, isPlanar, ratio, oneMinus);
                     });
}

// VarShape input variant
void AdjustSaturation::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &src,
                                  const nvcv::ImageBatchVarShape &dst, double saturation) const
{
    ValidateSaturation(saturation);

    bool                        isEmpty;
    int                         numChannels;
    nvcv::DataType              dtype;
    elem_stream::GroupBatchInfo groupInfo;
    auto                        srcData = cvcuda::priv::RequireCudaVarShape(src, stream, "Input");
    auto                        dstData = cvcuda::priv::RequireCudaVarShape(dst, stream, "Output");
    const bool                  isPlanar
        = channel_axis::ValidateSrcDstVarBatch(isEmpty, numChannels, dtype, src, dst, srcData, dstData, &groupInfo);
    if (isEmpty)
    {
        return;
    }

    const float ratio    = static_cast<float>(saturation);
    const float oneMinus = static_cast<float>(1.0 - saturation);

    RunChannelSwitch(numChannels, dtype,
                     [&](auto dummy, auto channelsIC)
                     {
                         using T                   = decltype(dummy);
                         constexpr int numChannels = decltype(channelsIC)::value;
                         RunVarShape<T, numChannels>(stream, *srcData, *dstData, isPlanar, groupInfo, ratio, oneMinus);
                     });
}

} // namespace cvcuda::priv

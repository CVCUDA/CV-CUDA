/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_LOOKUP_TABLE_COMMON_CUH
#define CVCUDA_PRIV_LOOKUP_TABLE_COMMON_CUH

#include <cvcuda/cuda_tools/SaturateCast.hpp>

#include <type_traits>

namespace {

namespace cuda = nvcv::cuda;
using uchar    = unsigned char;

// A 256-bin histogram has no reading of a continuous value other than binning it, so a
// floating-point image is quantized to 8 bits, equalized, and scaled back. The factors are the
// reference's: torchvision reaches equalize through to_dtype(uint8, scale=True), which multiplies
// by `255 + 1 - 1e-3` and truncates, and returns through to_dtype(float, scale=True), which
// divides by 255. An 8-bit image is already its own bin.
//
// half bins through float: `255.999` is not representable in half -- it rounds to 256 -- so
// binning in half would map 1.0 outside the table. float and double bin in their own precision,
// which is what makes them bit-exact against the reference.
template<typename T>
inline __device__ uchar ToBin(T v)
{
    if constexpr (std::is_same_v<std::remove_cv_t<T>, uchar>)
    {
        return v;
    }
    else
    {
        using AT            = std::conditional_t<std::is_same_v<std::remove_cv_t<T>, double>, double, float>;
        constexpr AT kScale = AT{255} + AT{1} - AT{1e-3};

        AT scaled = static_cast<AT>(v) * kScale;
        scaled    = scaled < AT{0} ? AT{0} : (scaled > AT{255} ? AT{255} : scaled);
        return static_cast<uchar>(scaled);
    }
}

template<typename T>
inline __device__ T FromBin(uchar v)
{
    if constexpr (std::is_same_v<std::remove_cv_t<T>, uchar>)
    {
        return v;
    }
    else
    {
        return cuda::SaturateCast<T>(static_cast<float>(v) * (1.0f / 255.0f));
    }
}

// The Tensor and var-shape paths differ only in how a (sample, row, column, channel) coordinate
// becomes an address and where the per-sample extent comes from; kernels are written once against
// this accessor pair. Each keeps the exact coordinate convention its wrapper
// expects -- the four spellings are not interchangeable.
template<typename T, bool IsPlanar, class Wrapper>
struct TensorImageAccessor
{
    using value_type                  = T;
    static constexpr bool kPrepareRow = false;

    Wrapper wrap;
    int     imgWidth;
    int     imgHeight;

    inline __device__ int width(int) const
    {
        return imgWidth;
    }

    inline __device__ int height(int) const
    {
        return imgHeight;
    }

    inline __device__ TensorImageAccessor row(int, int, int) const
    {
        return *this;
    }

    inline __device__ T &at(int batch, int y, int x, int ch) const
    {
        if constexpr (IsPlanar)
        {
            return wrap[int4{x, y, ch, batch}];
        }
        else
        {
            return wrap[int4{ch, x, y, batch}];
        }
    }
};

template<typename T, bool IsPlanar, class Wrapper>
struct VarShapeImageAccessor
{
    using value_type                  = T;
    static constexpr bool kPrepareRow = false;

    Wrapper wrap;

    inline __device__ int width(int batch) const
    {
        return wrap.width(batch);
    }

    inline __device__ int height(int batch) const
    {
        return wrap.height(batch);
    }

    inline __device__ VarShapeImageAccessor row(int, int, int) const
    {
        return *this;
    }

    inline __device__ T &at(int batch, int y, int x, int ch) const
    {
        if constexpr (IsPlanar)
        {
            return wrap[int4{x, y, ch, batch}];
        }
        else
        {
            return wrap[int4{batch, y, x, ch}];
        }
    }
};

template<int PixelsPerThreadX, typename T, class SrcAccessor, class DstAccessor, class CdfWrapper>
__global__ void HistogramEqLookupKernel(const SrcAccessor src, DstAccessor dst, CdfWrapper cdf, int channels)
{
    const int             src_x0    = blockIdx.x * blockDim.x * PixelsPerThreadX + threadIdx.x;
    const int             src_y     = blockIdx.y * blockDim.y + threadIdx.y;
    const int             batch_idx = blockIdx.z;
    const int             local_id  = threadIdx.y * blockDim.x + threadIdx.x;
    extern __shared__ int temp[];

    //copy the cdf to the block shared memory
    if (local_id < 256 * channels)
    {
        int2 coordHisto{local_id, batch_idx};
        temp[local_id] = cdf[coordHisto];
    }
    __syncthreads();

    if constexpr (SrcAccessor::kPrepareRow || DstAccessor::kPrepareRow)
    {
        if (src_y >= src.height(batch_idx) || src_y >= dst.height(batch_idx) || src_x0 >= src.width(batch_idx)
            || src_x0 >= dst.width(batch_idx))
        {
            return;
        }
    }
    const auto    srcRow             = src.row(batch_idx, src_y, channels);
    const auto    dstRow             = dst.row(batch_idx, src_y, channels);
    constexpr int pixelsPerIteration = SrcAccessor::kPrepareRow || DstAccessor::kPrepareRow ? 2 : 1;

#pragma unroll
    for (int i = 0; i < PixelsPerThreadX; i += pixelsPerIteration)
    {
        const int src_x = src_x0 + i * blockDim.x;

        if (src_x < dstRow.width(batch_idx) && src_y < dstRow.height(batch_idx))
        {
            const bool secondValid
                = pixelsPerIteration == 2 && i + 1 < PixelsPerThreadX && src_x + blockDim.x < dstRow.width(batch_idx);
            for (int ch = 0; ch < channels; ch++)
            {
                const int   offset    = 256 * ch;
                const uchar firstBin  = ToBin(srcRow.at(batch_idx, src_y, src_x, ch));
                uchar       secondBin = 0;
                if constexpr (pixelsPerIteration == 2)
                {
                    if (secondValid)
                    {
                        secondBin = ToBin(srcRow.at(batch_idx, src_y, src_x + blockDim.x, ch));
                    }
                }
#pragma unroll
                for (int pixel = 0; pixel < pixelsPerIteration; ++pixel)
                {
                    if (pixel == 0 || secondValid)
                    {
                        const int   pixel_x = src_x + pixel * blockDim.x;
                        const uchar bin     = pixel == 0 ? firstBin : secondBin;
                        dstRow.at(batch_idx, src_y, pixel_x, ch)
                            = FromBin<T>(cuda::SaturateCast<uchar>(temp[bin + offset]));
                    }
                }
            }
        }
    }
}

} // namespace

#endif

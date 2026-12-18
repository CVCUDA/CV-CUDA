/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_CLAHE_COLOR_CUH
#define CVCUDA_PRIV_CLAHE_COLOR_CUH

#include "LabColorConversion.cuh"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>

#include <cub/cub.cuh>

#include <climits>

namespace cvcuda::priv::clahe {

struct TensorColorView
{
    unsigned char *data;
    int64_t        sampleStride, rowStride, colStride, channelStride;
    int32_t        imageWidth, imageHeight;

    __device__ int32_t width(int32_t) const
    {
        return imageWidth;
    }

    __device__ int32_t height(int32_t) const
    {
        return imageHeight;
    }

    __device__ unsigned char &at(int32_t sample, int32_t row, int32_t col, int32_t channel) const
    {
        return data[sample * sampleStride + row * rowStride + col * colStride + channel * channelStride];
    }
};

struct BatchColorView
{
    nvcv::cuda::ImageBatchVarShapeWrap<unsigned char> images;
    bool                                              planar;

    __device__ int32_t width(int32_t sample) const
    {
        return images.width(sample);
    }

    __device__ int32_t height(int32_t sample) const
    {
        return images.height(sample);
    }

    __device__ unsigned char &at(int32_t sample, int32_t row, int32_t col, int32_t channel) const
    {
        const auto    plane  = images.plane(sample, planar ? channel : 0);
        const int64_t offset = static_cast<int64_t>(row) * plane.rowStride
                             + static_cast<int64_t>(col) * (planar ? 1 : 3) + (planar ? 0 : channel);
        return reinterpret_cast<unsigned char *>(plane.basePtr)[offset];
    }
};

inline __device__ int32_t Reflect(int64_t coordinate, int32_t extent)
{
    if (coordinate >= 0 && coordinate < extent)
        return static_cast<int32_t>(coordinate);
    if (extent == 1)
        return 0;
    const int64_t period = 2LL * (extent - 1);
    coordinate %= period;
    return static_cast<int32_t>(coordinate < extent ? coordinate : period - coordinate);
}

inline __device__ void RGBToLab(unsigned char red, unsigned char green, unsigned char blue, const float *linear,
                                unsigned char &lightness, unsigned char &chromaA, unsigned char &chromaB)
{
    float outL, outA, outB;
    lab::RGBToLabFloat<true, true, true, false>(linear[red], linear[green], linear[blue], outL, outA, outB);
    lightness = nvcv::cuda::SaturateCast<unsigned char>(outL * 255.f / 100.f);
    chromaA   = nvcv::cuda::SaturateCast<unsigned char>(outA + 128.f);
    chromaB   = nvcv::cuda::SaturateCast<unsigned char>(outB + 128.f);
}

template<bool LumaOnly, class View>
__device__ unsigned char Value(View source, int32_t sample, int32_t row, int32_t col, int32_t channel,
                               const float *linear)
{
    if constexpr (LumaOnly)
    {
        unsigned char lightness, chromaA, chromaB;
        RGBToLab(source.at(sample, row, col, 0), source.at(sample, row, col, 1), source.at(sample, row, col, 2), linear,
                 lightness, chromaA, chromaB);
        return lightness;
    }
    else
    {
        return source.at(sample, row, col, channel);
    }
}

template<bool LumaOnly, class View>
__global__ void BuildLUT(View source, unsigned char *luts, float clipLimit, int32_t tilesX, int32_t tilesY,
                         float *linearTable)
{
    constexpr int32_t planes  = LumaOnly ? 1 : 3;
    const int32_t     sample  = blockIdx.z;
    const int32_t     channel = blockIdx.x / tilesX;
    const int32_t     tileX   = blockIdx.x % tilesX;
    const int32_t     tileY   = blockIdx.y;
    const int32_t     bin     = threadIdx.x;
    const int32_t     width = source.width(sample), height = source.height(sample);
    const int64_t     tileWidth  = (static_cast<int64_t>(width) + tilesX - 1) / tilesX;
    const int64_t     tileHeight = (static_cast<int64_t>(height) + tilesY - 1) / tilesY;
    const int64_t     tileArea   = tileWidth * tileHeight;

    using Reduce = cub::BlockReduce<unsigned int, 256>;
    using Scan   = cub::BlockScan<unsigned int, 256>;
    __shared__ unsigned int                 histogram[256];
    __shared__ typename Reduce::TempStorage reduceStorage;
    __shared__ typename Scan::TempStorage   scanStorage;
    __shared__ unsigned int                 excess;
    __shared__ float                        linear[LumaOnly ? 256 : 1];
    if constexpr (LumaOnly)
    {
        linear[bin] = lab::InputToLinear<true, true>(static_cast<float>(bin) * (1.f / 255.f));
        if (sample == 0 && blockIdx.x == 0 && blockIdx.y == 0)
            linearTable[bin] = linear[bin];
    }

    histogram[bin] = 0;
    __syncthreads();
    for (int64_t offset = bin; offset < tileArea; offset += blockDim.x)
    {
        const int32_t row = Reflect(tileY * tileHeight + offset / tileWidth, height);
        const int32_t col = Reflect(tileX * tileWidth + offset % tileWidth, width);
        atomicAdd(&histogram[Value<LumaOnly>(source, sample, row, col, channel, linear)], 1U);
    }
    __syncthreads();
    const unsigned int clipCount = static_cast<unsigned int>(
        fmax(1.0, fmin(static_cast<double>(tileArea), static_cast<double>(clipLimit) * tileArea / 256.0)));
    const unsigned int removed = histogram[bin] > clipCount ? histogram[bin] - clipCount : 0U;
    histogram[bin] -= removed;
    const unsigned int total = Reduce(reduceStorage).Sum(removed);
    if (bin == 0)
        excess = total;
    __syncthreads();
    histogram[bin] += excess / 256U;
    const unsigned int remainder = excess % 256U;
    if (remainder)
    {
        const unsigned int step = 256U / remainder;
        if (static_cast<unsigned int>(bin) % step == 0U && static_cast<unsigned int>(bin) / step < remainder)
            histogram[bin]++;
    }
    __syncthreads();
    unsigned int cumulative;
    Scan(scanStorage).InclusiveSum(histogram[bin], cumulative);
    const size_t index = (((static_cast<size_t>(sample) * planes + channel) * tilesY + tileY) * tilesX + tileX) * 256;
    luts[index + bin] = static_cast<unsigned char>((static_cast<uint64_t>(cumulative) * 255 + tileArea / 2) / tileArea);
}

__device__ inline unsigned char Interpolate(const unsigned char *luts, size_t base, int32_t tilesX, int32_t tilesY,
                                            int32_t width, int32_t height, int32_t row, int32_t col,
                                            unsigned char value)
{
    const int64_t tileWidth  = (static_cast<int64_t>(width) + tilesX - 1) / tilesX;
    const int64_t tileHeight = (static_cast<int64_t>(height) + tilesY - 1) / tilesY;
    const float   gridX      = fminf(
               fmaxf(__fmul_rn(static_cast<float>(col), 1.f / static_cast<float>(tileWidth)) - 0.5f, 0.f), tilesX - 1.f);
    const float gridY = fminf(
        fmaxf(__fmul_rn(static_cast<float>(row), 1.f / static_cast<float>(tileHeight)) - 0.5f, 0.f), tilesY - 1.f);
    const int32_t left = static_cast<int32_t>(gridX), top = static_cast<int32_t>(gridY);
    const int32_t right = min(left + 1, tilesX - 1), bottom = min(top + 1, tilesY - 1);
    const float   weightX = gridX - left, weightY = gridY - top;
    const float   weight00 = __fmul_rn(1.f - weightX, 1.f - weightY);
    const float   weight10 = __fmul_rn(weightX, 1.f - weightY);
    const float   weight01 = __fmul_rn(1.f - weightX, weightY);
    const float   weight11 = __fmul_rn(weightX, weightY);
    const float topRight = __fmul_rn(weight10, luts[base + (static_cast<size_t>(top) * tilesX + right) * 256 + value]);
    const float topSum
        = __fmaf_rn(weight00, luts[base + (static_cast<size_t>(top) * tilesX + left) * 256 + value], topRight);
    const float bottomLeftSum
        = __fmaf_rn(weight01, luts[base + (static_cast<size_t>(bottom) * tilesX + left) * 256 + value], topSum);
    const float result
        = __fmaf_rn(weight11, luts[base + (static_cast<size_t>(bottom) * tilesX + right) * 256 + value], bottomLeftSum);
    return static_cast<unsigned char>(result + 0.5f);
}

template<bool LumaOnly, class View>
__global__ void Apply(View source, View destination, const unsigned char *luts, int32_t tilesX, int32_t tilesY,
                      const float *linearTable)
{
    constexpr int32_t planes = LumaOnly ? 1 : 3;
    const int32_t     sample = blockIdx.z;
    const int32_t     col    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t     row    = blockIdx.y * blockDim.y + threadIdx.y;
    const int32_t     width = source.width(sample), height = source.height(sample);
    __shared__ float  linear[LumaOnly ? 256 : 1];
    if constexpr (LumaOnly)
    {
        if (blockIdx.x * blockDim.x >= width || blockIdx.y * blockDim.y >= height)
            return;
        const int32_t index = threadIdx.y * blockDim.x + threadIdx.x;
        linear[index]       = linearTable[index];
        __syncthreads();
    }
    if (col >= width || row >= height)
        return;
    const size_t  sampleBase = static_cast<size_t>(sample) * planes * tilesY * tilesX * 256;
    unsigned char red        = source.at(sample, row, col, 0);
    unsigned char green      = source.at(sample, row, col, 1);
    unsigned char blue       = source.at(sample, row, col, 2);
    if constexpr (LumaOnly)
    {
        unsigned char lightness, chromaA, chromaB;
        RGBToLab(red, green, blue, linear, lightness, chromaA, chromaB);
        lightness = Interpolate(luts, sampleBase, tilesX, tilesY, width, height, row, col, lightness);
        lab::LabToRGB<true, false>(lightness, chromaA, chromaB, red, green, blue);
    }
    else
    {
        const size_t planeSize = static_cast<size_t>(tilesY) * tilesX * 256;
        red                    = Interpolate(luts, sampleBase, tilesX, tilesY, width, height, row, col, red);
        green = Interpolate(luts, sampleBase + planeSize, tilesX, tilesY, width, height, row, col, green);
        blue  = Interpolate(luts, sampleBase + planeSize * 2, tilesX, tilesY, width, height, row, col, blue);
    }
    destination.at(sample, row, col, 0) = red;
    destination.at(sample, row, col, 1) = green;
    destination.at(sample, row, col, 2) = blue;
}

template<bool LumaOnly, class View>
void Run(View source, View destination, int32_t samples, int32_t maxWidth, int32_t maxHeight, int32_t tilesX,
         int32_t tilesY, float clipLimit, unsigned char *luts, cudaStream_t stream)
{
    const int64_t tileWidth  = (static_cast<int64_t>(maxWidth) + tilesX - 1) / tilesX;
    const int64_t tileHeight = (static_cast<int64_t>(maxHeight) + tilesY - 1) / tilesY;
    if (maxWidth < 1 || maxHeight < 1 || tileWidth * tileHeight > UINT_MAX)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "CLAHE color image dimensions exceed histogram limits");
    }
    float *linearTable = nullptr;
    if constexpr (LumaOnly)
    {
        const size_t lutSize = static_cast<size_t>(samples) * tilesX * tilesY * 256;
        linearTable          = reinterpret_cast<float *>(luts + lutSize);
    }
    const dim3 lutGrid(tilesX * (LumaOnly ? 1 : 3), tilesY, samples);
    BuildLUT<LumaOnly><<<lutGrid, 256, 0, stream>>>(source, luts, clipLimit, tilesX, tilesY, linearTable);
    const dim3 block(16, 16);
    const dim3 grid((static_cast<uint32_t>(maxWidth) + 15) / 16, (static_cast<uint32_t>(maxHeight) + 15) / 16, samples);
    Apply<LumaOnly><<<grid, block, 0, stream>>>(source, destination, luts, tilesX, tilesY, linearTable);
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<class View>
void Run(View source, View destination, int32_t samples, int32_t maxWidth, int32_t maxHeight, int32_t tilesX,
         int32_t tilesY, float clipLimit, unsigned char *luts, cudaStream_t stream, bool lumaOnly)
{
    if (lumaOnly)
        Run<true>(source, destination, samples, maxWidth, maxHeight, tilesX, tilesY, clipLimit, luts, stream);
    else
        Run<false>(source, destination, samples, maxWidth, maxHeight, tilesX, tilesY, clipLimit, luts, stream);
}

} // namespace cvcuda::priv::clahe

#endif

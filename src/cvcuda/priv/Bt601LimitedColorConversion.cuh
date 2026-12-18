/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_BT601_LIMITED_COLOR_CONVERSION_CUH
#define CVCUDA_PRIV_BT601_LIMITED_COLOR_CONVERSION_CUH

#include <cuda_runtime.h>
#include <cvcuda/Types.h>
#include <nvcv/Exception.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/util/CheckError.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace cvcuda::priv::bt601limited {

inline bool IsConversion(NVCVColorConversionCode code)
{
    return code >= NVCV_COLOR_RGB2YCbCr_BT601_LIMITED && code <= NVCV_COLOR_YCbCr2GRAY_BT601_LIMITED;
}

inline void Require(bool condition, const char *message)
{
    if (!condition)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "%s", message);
}

struct StorageSpan
{
    uintptr_t begin;
    uintptr_t end;
    bool      writable;
};

inline StorageSpan MakeSpan(const void *base, uint64_t size, bool writable)
{
    uintptr_t address = reinterpret_cast<uintptr_t>(base);
    Require(address != 0 && size <= std::numeric_limits<uintptr_t>::max() - address,
            "Invalid BT.601 conversion storage extent");
    return {address, address + size, writable};
}

inline void CheckOverlap(std::vector<StorageSpan> spans)
{
    std::sort(spans.begin(), spans.end(),
              [](const auto &first, const auto &second) { return first.begin < second.begin; });
    uintptr_t readEnd = 0, writeEnd = 0;
    for (const auto &span : spans)
    {
        Require(span.begin >= writeEnd && (!span.writable || span.begin >= readEnd),
                "BT.601 conversion storage must not overlap");
        if (span.writable)
            writeEnd = std::max(writeEnd, span.end);
        else
            readEnd = std::max(readEnd, span.end);
    }
}

struct TensorAccessor
{
    uint8_t *base;
    int64_t  sampleStride, channelStride, rowStride, pixelStride;
    int      columns, rows, samples;

    __device__ int width(int) const
    {
        return columns;
    }

    __device__ int height(int) const
    {
        return rows;
    }

    __device__ int64_t pixelStep() const
    {
        return pixelStride;
    }

    __device__ uint8_t *ptr(int sample, int channel, int row, int column) const
    {
        return base + sample * sampleStride + channel * channelStride + row * rowStride + column * pixelStride;
    }
};

inline TensorAccessor MakeTensorAccessor(const nvcv::TensorDataStridedCuda &data, int channels,
                                         std::vector<StorageSpan> &spans, bool writable)
{
    Require(data.dtype() == nvcv::TYPE_U8, "BT.601 conversion requires scalar U8 tensors");
    const auto &layout = data.layout();
    Require(layout == nvcv::TENSOR_HWC || layout == nvcv::TENSOR_NHWC || layout == nvcv::TENSOR_CHW
                || layout == nvcv::TENSOR_NCHW,
            "BT.601 conversion requires HWC, NHWC, CHW or NCHW");
    Require(data.shape(layout.find('C')) == channels, "Invalid BT.601 conversion channel count");
    uint64_t extent = 1;
    for (int axis = data.rank() - 1; axis >= 0; --axis)
    {
        int64_t count = data.shape(axis), stride = data.stride(axis);
        Require(count > 0 && count <= std::numeric_limits<int>::max(), "Invalid BT.601 tensor dimensions");
        if (count > 1)
        {
            Require(stride > 0 && static_cast<uint64_t>(stride) >= extent,
                    "BT.601 conversion requires positive non-overlapping strides");
            Require(static_cast<uint64_t>(count - 1)
                        <= (std::numeric_limits<int64_t>::max() - extent) / static_cast<uint64_t>(stride),
                    "BT.601 tensor storage extent overflows");
            extent += static_cast<uint64_t>(count - 1) * stride;
        }
    }
    spans.push_back(MakeSpan(data.basePtr(), extent, writable));
    auto strideFor = [&](char axis)
    {
        int index = layout.find(axis);
        return index < 0 || data.shape(index) == 1 ? int64_t{0} : data.stride(index);
    };
    int sampleAxis = layout.find('N');
    int samples    = sampleAxis < 0 ? 1 : static_cast<int>(data.shape(sampleAxis));
    Require(samples <= 65535, "BT.601 conversion supports at most 65535 samples");
    return {reinterpret_cast<uint8_t *>(data.basePtr()),
            strideFor('N'),
            strideFor('C'),
            strideFor('H'),
            strideFor('W'),
            static_cast<int>(data.shape(layout.find('W'))),
            static_cast<int>(data.shape(layout.find('H'))),
            samples};
}

struct ImageAccessor
{
    const NVCVImageBufferStrided *images;
    int                           channels;
    bool                          planar;

    __device__ int width(int sample) const
    {
        return images[sample].planes[0].width;
    }

    __device__ int height(int sample) const
    {
        return images[sample].planes[0].height;
    }

    __device__ int64_t pixelStep() const
    {
        return planar ? 1 : channels;
    }

    __device__ uint8_t *ptr(int sample, int channel, int row, int column) const
    {
        const auto &plane = images[sample].planes[planar ? channel : 0];
        return reinterpret_cast<uint8_t *>(plane.basePtr) + static_cast<int64_t>(row) * plane.rowStride
             + static_cast<int64_t>(column) * (planar ? 1 : channels) + (planar ? 0 : channel);
    }
};

inline __device__ uint8_t Quantize(float value)
{
    return static_cast<uint8_t>(min(255, max(0, __float2int_rn(value))));
}

__device__ inline float Dot(float red, float green, float blue, float redWeight, float greenWeight, float blueWeight,
                            float bias)
{
    float result = __fmul_rn(green, greenWeight);
    result       = __fmaf_rn(red, redWeight, result);
    result       = __fmaf_rn(blue, blueWeight, result);
    return __fadd_rn(result, bias);
}

__device__ __forceinline__ void Convert(const uint8_t input0, const uint8_t input1, const uint8_t input2,
                                        uint8_t &output0, uint8_t &output1, uint8_t &output2, int direction)
{
    if (direction < 2)
    {
        float red = direction == 0 ? input0 : input2, green = input1, blue = direction == 0 ? input2 : input0;
        output0 = Quantize(Dot(red, green, blue, 0.25678823529f, 0.50412941176f, 0.09790588235f, 16.0f));
        output1 = Quantize(Dot(red, green, blue, -0.14822289945f, -0.29099278682f, 0.43921568627f, 128.0f));
        output2 = Quantize(Dot(red, green, blue, 0.43921568627f, -0.36778831435f, -0.07142737192f, 128.0f));
    }
    else if (direction < 4)
    {
        float   luma = __fmul_rn(__fsub_rn(input0, 16.0f), 255.0f / 219.0f);
        float   cb = __fsub_rn(input1, 128.0f), cr = __fsub_rn(input2, 128.0f);
        uint8_t red  = Quantize(__fmaf_rn(1.5960267848f, cr, luma));
        output1      = Quantize(__fmaf_rn(-0.81296764538f, cr, __fmaf_rn(-0.39176228842f, cb, luma)));
        uint8_t blue = Quantize(__fmaf_rn(2.0172321417f, cb, luma));
        output0      = direction == 2 ? red : blue;
        output2      = direction == 2 ? blue : red;
    }
    else if (direction == 4)
    {
        output0 = Quantize(__fmaf_rn(input0, 219.0f / 255.0f, 16.0f));
        output1 = output2 = 128;
    }
    else
        output0 = Quantize(__fmul_rn(__fsub_rn(input0, 16.0f), 255.0f / 219.0f));
}

template<int Direction, int PixelsPerThread, class Input, class Output>
__global__ void Kernel(Input input, Output output)
{
    uint32_t firstColumn = blockIdx.x * blockDim.x * PixelsPerThread + threadIdx.x;
    int      sample = blockIdx.z, width = input.width(sample), height = input.height(sample);
    if (firstColumn >= static_cast<uint32_t>(width))
        return;
    int64_t inputStep = input.pixelStep(), outputStep = output.pixelStep();
    for (int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y; row < height;
         row += static_cast<int64_t>(gridDim.y) * blockDim.y)
    {
        auto sourceRow0      = input.ptr(sample, 0, row, 0);
        auto sourceRow1      = Direction < 4 ? input.ptr(sample, 1, row, 0) : nullptr;
        auto sourceRow2      = Direction < 4 ? input.ptr(sample, 2, row, 0) : nullptr;
        auto destinationRow0 = output.ptr(sample, 0, row, 0);
        auto destinationRow1 = Direction != 5 ? output.ptr(sample, 1, row, 0) : nullptr;
        auto destinationRow2 = Direction != 5 ? output.ptr(sample, 2, row, 0) : nullptr;
#pragma unroll
        for (int pixel = 0; pixel < PixelsPerThread; ++pixel)
        {
            uint32_t column = firstColumn + pixel * blockDim.x;
            if (column >= static_cast<uint32_t>(width))
                break;
            int64_t sourceOffset = column * inputStep, destinationOffset = column * outputStep;
            uint8_t source0      = sourceRow0[sourceOffset];
            uint8_t source1      = Direction < 4 ? sourceRow1[sourceOffset] : 0;
            uint8_t source2      = Direction < 4 ? sourceRow2[sourceOffset] : 0;
            uint8_t destination0 = 0, destination1 = 0, destination2 = 0;
            Convert(source0, source1, source2, destination0, destination1, destination2, Direction);
            destinationRow0[destinationOffset] = destination0;
            if constexpr (Direction != 5)
            {
                destinationRow1[destinationOffset] = destination1;
                destinationRow2[destinationOffset] = destination2;
            }
        }
    }
}

template<int PixelsPerThread, class Input, class Output>
inline void LaunchKernel(cudaStream_t stream, Input input, Output output, int direction, int width, int height,
                         int samples)
{
    dim3        block(32, 4), grid((static_cast<uint32_t>(width) + 32 * PixelsPerThread - 1) / (32 * PixelsPerThread),
                                   std::min((static_cast<uint32_t>(height) + 3) / 4, 65535u), samples);
    const void *kernels[]   = {reinterpret_cast<const void *>(Kernel<0, PixelsPerThread, Input, Output>),
                               reinterpret_cast<const void *>(Kernel<1, PixelsPerThread, Input, Output>),
                               reinterpret_cast<const void *>(Kernel<2, PixelsPerThread, Input, Output>),
                               reinterpret_cast<const void *>(Kernel<3, PixelsPerThread, Input, Output>),
                               reinterpret_cast<const void *>(Kernel<4, PixelsPerThread, Input, Output>),
                               reinterpret_cast<const void *>(Kernel<5, PixelsPerThread, Input, Output>)};
    void       *arguments[] = {&input, &output};
    cudaLaunchKernel(kernels[direction], grid, block, arguments, 0, stream);
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<class Input, class Output>
inline void Launch(cudaStream_t stream, Input input, Output output, int direction, int width, int height, int samples)
{
    if (static_cast<int64_t>(width) * height <= 65536 / samples)
        LaunchKernel<1>(stream, input, output, direction, width, height, samples);
    else
        LaunchKernel<4>(stream, input, output, direction, width, height, samples);
}

inline void Submit(cudaStream_t stream, const nvcv::Tensor &input, const nvcv::Tensor &output,
                   NVCVColorConversionCode code)
{
    auto inputData  = input.exportData<nvcv::TensorDataStridedCuda>();
    auto outputData = output.exportData<nvcv::TensorDataStridedCuda>();
    Require(inputData && outputData, "BT.601 conversion requires CUDA pitch-linear tensors");
    Require(inputData->layout() == outputData->layout(), "BT.601 conversion tensor layouts must match");
    int                      direction = code - NVCV_COLOR_RGB2YCbCr_BT601_LIMITED;
    std::vector<StorageSpan> spans;
    auto                     source      = MakeTensorAccessor(*inputData, direction == 4 ? 1 : 3, spans, false);
    auto                     destination = MakeTensorAccessor(*outputData, direction == 5 ? 1 : 3, spans, true);
    Require(source.rows == destination.rows && source.columns == destination.columns
                && source.samples == destination.samples,
            "BT.601 conversion tensor spatial dimensions and batch sizes must match");
    CheckOverlap(std::move(spans));
    Launch(stream, source, destination, direction, source.columns, source.rows, source.samples);
}

inline bool ValidFormat(nvcv::ImageFormat format, int direction, bool output)
{
    if ((!output && direction == 4) || (output && direction == 5))
        return format == nvcv::FMT_Y8_ER;
    if ((!output && direction == 0) || (output && direction == 2))
        return format == nvcv::FMT_RGB8 || format == nvcv::FMT_RGB8p;
    if ((!output && direction == 1) || (output && direction == 3))
        return format == nvcv::FMT_BGR8 || format == nvcv::FMT_BGR8p;
    return format == nvcv::FMT_YUV8 || format == nvcv::FMT_YUV8p;
}

inline void AddImageSpans(const nvcv::Image &image, std::vector<StorageSpan> &spans, bool writable)
{
    auto data = image.exportData<nvcv::ImageDataStridedCuda>();
    Require(data != nullptr, "BT.601 conversion requires CUDA pitch-linear images");
    Require(data->numPlanes() == image.format().numPlanes(), "BT.601 conversion image plane count must match format");
    int channels = image.format().numPlanes() == 1 ? image.format().numChannels() : 1;
    for (int planeIndex = 0; planeIndex < data->numPlanes(); ++planeIndex)
    {
        const auto &plane = data->plane(planeIndex);
        Require(plane.width == image.size().w && plane.height == image.size().h && plane.width > 0 && plane.height > 0
                    && plane.rowStride >= static_cast<int64_t>(plane.width) * channels,
                "BT.601 conversion requires full-resolution positive padded image strides");
        uint64_t extent
            = static_cast<uint64_t>(plane.height - 1) * plane.rowStride + static_cast<uint64_t>(plane.width) * channels;
        spans.push_back(MakeSpan(plane.basePtr, extent, writable));
    }
}

inline void Submit(cudaStream_t stream, const nvcv::ImageBatchVarShape &input, const nvcv::ImageBatchVarShape &output,
                   NVCVColorConversionCode code)
{
    Require(input.numImages() == output.numImages() && input.numImages() > 0 && input.numImages() <= 65535,
            "BT.601 conversion requires matching nonempty batches of at most 65535 images");
    int  direction   = code - NVCV_COLOR_RGB2YCbCr_BT601_LIMITED;
    auto inputFormat = input.uniqueFormat(), outputFormat = output.uniqueFormat();
    Require(ValidFormat(inputFormat, direction, false) && ValidFormat(outputFormat, direction, true),
            "Unsupported BT.601 conversion image format, range or channel order");
    bool planarInput = inputFormat.numPlanes() > 1, planarOutput = outputFormat.numPlanes() > 1;
    Require(direction >= 4 || planarInput == planarOutput, "BT.601 conversion image plane organizations must match");
    std::vector<StorageSpan> spans;
    for (int sample = 0; sample < input.numImages(); ++sample)
    {
        auto source = input[sample], destination = output[sample];
        Require(source.size() == destination.size(), "BT.601 conversion paired image sizes must match");
        AddImageSpans(source, spans, false);
        AddImageSpans(destination, spans, true);
    }
    CheckOverlap(std::move(spans));
    auto inputData  = input.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(stream);
    auto outputData = output.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(stream);
    Require(inputData && outputData, "BT.601 conversion requires CUDA pitch-linear image batches");
    ImageAccessor source{inputData->imageList(), inputFormat.numChannels(), planarInput};
    ImageAccessor destination{outputData->imageList(), outputFormat.numChannels(), planarOutput};
    Launch(stream, source, destination, direction, inputData->maxSize().w, inputData->maxSize().h, input.numImages());
}

} // namespace cvcuda::priv::bt601limited

#endif

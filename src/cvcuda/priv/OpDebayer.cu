/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Nvtx.hpp"
#include "OpDebayer.hpp"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/util/CheckError.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

static void Require(bool condition, const char *message)
{
    if (!condition)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "%s", message);
}

static void ValidatePatterns(const int32_t *positions, int count, int samples)
{
    Require(positions != nullptr && (count == 1 || (samples > 0 && count == samples)),
            "bluePositions must contain one pair or one pair per image");
    for (int index = 0; index < count; ++index)
        Require((positions[2 * static_cast<size_t>(index)] == 0 || positions[2 * static_cast<size_t>(index)] == 1)
                    && (positions[2 * static_cast<size_t>(index) + 1] == 0
                        || positions[2 * static_cast<size_t>(index) + 1] == 1),
                "Blue row and column must each be 0 or 1");
}

static void ValidateSize(int64_t rows, int64_t columns)
{
    Require(rows > 0 && columns > 0 && rows % 2 == 0 && columns % 2 == 0 && rows <= std::numeric_limits<int>::max() - 2
                && columns <= std::numeric_limits<int>::max() - 2,
            "Image height and width must be positive even values within int32 range");
}

using AddressRange = std::pair<uintptr_t, uintptr_t>;

static AddressRange Range(const void *base, uint64_t size)
{
    const auto start = reinterpret_cast<uintptr_t>(base);
    Require(base != nullptr && size <= std::numeric_limits<int64_t>::max()
                && start <= std::numeric_limits<uintptr_t>::max() - size,
            "Invalid storage address or span");
    return {start, start + size};
}

static void ValidateDisjoint(std::vector<AddressRange> inputs, std::vector<AddressRange> outputs)
{
    std::sort(inputs.begin(), inputs.end());
    std::sort(outputs.begin(), outputs.end());
    for (size_t index = 1; index < outputs.size(); ++index)
        Require(outputs[index - 1].second <= outputs[index].first, "Output storage must not overlap");
    size_t output = 0;
    for (const auto &input : inputs)
    {
        while (output < outputs.size() && outputs[output].second <= input.first) ++output;
        Require(output == outputs.size() || outputs[output].first >= input.second,
                "Input and output storage must not overlap");
    }
}

static AddressRange ValidateTensorStorage(const nvcv::TensorDataStridedCuda &data)
{
    uint64_t   span      = data.dtype().strideBytes();
    const auto alignment = span;
    for (int dimension = data.rank() - 1; dimension >= 0; --dimension)
    {
        Require(data.shape(dimension) > 0 && data.stride(dimension) >= 0 && data.stride(dimension) % alignment == 0,
                "Tensor dimensions must be positive with scalar-aligned nonnegative strides");
        if (data.shape(dimension) > 1)
        {
            const auto stride = static_cast<uint64_t>(data.stride(dimension));
            const auto steps  = static_cast<uint64_t>(data.shape(dimension) - 1);
            Require(stride >= span && stride <= (std::numeric_limits<int64_t>::max() - span) / steps,
                    "Tensor strides overlap or overflow");
            span += stride * steps;
        }
    }
    Require(reinterpret_cast<uintptr_t>(data.basePtr()) % alignment == 0, "Tensor base must be scalar-aligned");
    return Range(data.basePtr(), span);
}

struct TensorView
{
    unsigned char *base;
    int64_t        sampleStride;
    int64_t        rowStride;
    int64_t        columnStride;
    int64_t        channelStride;

    template<typename Value>
    __device__ Value *ptr(int sample, int row, int column, int channel = 0) const
    {
        return reinterpret_cast<Value *>(base + sample * sampleStride + row * rowStride + column * columnStride
                                         + channel * channelStride);
    }
};

__device__ inline int Reflect(int coordinate, int extent)
{
    while (coordinate < 0 || coordinate >= extent)
        coordinate = coordinate < 0 ? -coordinate : extent - 2 - (coordinate - extent);
    return coordinate;
}

template<typename Value, bool ReflectBorder = true, typename Source>
__device__ int Read(const Source &source, int sample, int row, int column, int rows, int columns)
{
    if constexpr (ReflectBorder)
        return *source.template ptr<const Value>(sample, Reflect(row, rows), Reflect(column, columns));
    else
        return *source.template ptr<const Value>(sample, row, column);
}

template<typename Value, bool ReflectBorder = true, typename Source>
__device__ int3 Reconstruct(const Source &source, int sample, int row, int column, int rows, int columns, int blueRow,
                            int blueColumn)
{
    if constexpr (ReflectBorder)
        if (row >= 2 && row < rows - 2 && column >= 2 && column < columns - 2)
            return Reconstruct<Value, false>(source, sample, row, column, rows, columns, blueRow, blueColumn);
    const int  center    = Read<Value, ReflectBorder>(source, sample, row, column, rows, columns);
    const int  left      = Read<Value, ReflectBorder>(source, sample, row, column - 1, rows, columns);
    const int  right     = Read<Value, ReflectBorder>(source, sample, row, column + 1, rows, columns);
    const int  above     = Read<Value, ReflectBorder>(source, sample, row - 1, column, rows, columns);
    const int  below     = Read<Value, ReflectBorder>(source, sample, row + 1, column, rows, columns);
    const bool redRow    = (row & 1) == blueRow;
    const bool redColumn = (column & 1) == blueColumn;
    if (redRow != redColumn)
        return {redRow ? (left + right) / 2 : (above + below) / 2, center,
                redRow ? (above + below) / 2 : (left + right) / 2};

    const int northwest  = Read<Value, ReflectBorder>(source, sample, row - 1, column - 1, rows, columns);
    const int northeast  = Read<Value, ReflectBorder>(source, sample, row - 1, column + 1, rows, columns);
    const int southwest  = Read<Value, ReflectBorder>(source, sample, row + 1, column - 1, rows, columns);
    const int southeast  = Read<Value, ReflectBorder>(source, sample, row + 1, column + 1, rows, columns);
    const int diagonal   = (row & 1) ? ((northwest + northeast) / 2 + (southwest + southeast) / 2) / 2
                                     : ((northwest + southwest) / 2 + (northeast + southeast) / 2) / 2;
    const int horizontal = (Read<Value, ReflectBorder>(source, sample, row, column - 2, rows, columns)
                            + Read<Value, ReflectBorder>(source, sample, row, column + 2, rows, columns))
                         / 2;
    const int vertical = (Read<Value, ReflectBorder>(source, sample, row - 2, column, rows, columns)
                          + Read<Value, ReflectBorder>(source, sample, row + 2, column, rows, columns))
                       / 2;
    const auto differenceX = static_cast<Value>(horizontal - center);
    const auto differenceY = static_cast<Value>(vertical - center);
    const int  green       = differenceX < differenceY ? (left + right) / 2
                           : differenceY < differenceX ? (above + below) / 2
                                                       : ((left + right) / 2 + (above + below) / 2) / 2;
    return redRow ? int3{center, green, diagonal} : int3{diagonal, green, center};
}

template<typename Value>
__global__ void TensorKernel(TensorView source, TensorView destination, int rows, int columns, int samples,
                             int firstSample, int blueRow, int blueColumn)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns)
        return;
    for (int64_t rowIndex = blockIdx.y * blockDim.y + threadIdx.y; rowIndex < rows; rowIndex += blockDim.y * gridDim.y)
        for (int64_t sample = blockIdx.z; sample < samples; sample += gridDim.z)
        {
            const int  row   = rowIndex;
            const int  index = sample + firstSample;
            const auto rgb   = Reconstruct<Value>(source, index, row, column, rows, columns, blueRow, blueColumn);
            *destination.ptr<Value>(index, row, column, 0) = rgb.x;
            *destination.ptr<Value>(index, row, column, 1) = rgb.y;
            *destination.ptr<Value>(index, row, column, 2) = rgb.z;
        }
}

template<typename Value>
struct BatchSource
{
    nvcv::cuda::ImageBatchVarShapeWrap<const Value> images;

    template<typename Element>
    const __device__ Element *ptr(int sample, int row, int column) const
    {
        const auto plane = images.plane(sample);
        return reinterpret_cast<const Element *>(plane.basePtr + static_cast<int64_t>(row) * plane.rowStride) + column;
    }
};

template<typename Value>
__device__ Value *BatchPointer(const nvcv::cuda::ImageBatchVarShapeWrap<Value> &images, int sample, int planeIndex,
                               int row, int64_t column)
{
    const auto plane = images.plane(sample, planeIndex);
    return reinterpret_cast<Value *>(plane.basePtr + static_cast<int64_t>(row) * plane.rowStride) + column;
}

template<typename Value>
__global__ void BatchKernel(BatchSource<Value> source, nvcv::cuda::ImageBatchVarShapeWrap<Value> destination,
                            int samples, int firstSample, bool planar, int blueRow, int blueColumn)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    for (int64_t sample = blockIdx.z; sample < samples; sample += gridDim.z)
    {
        const int index   = sample + firstSample;
        const int rows    = source.images.height(index);
        const int columns = source.images.width(index);
        if (column >= columns)
            continue;
        for (int64_t rowIndex = blockIdx.y * blockDim.y + threadIdx.y; rowIndex < rows;
             rowIndex += blockDim.y * gridDim.y)
        {
            const int     row    = rowIndex;
            const auto    rgb    = Reconstruct<Value>(source, index, row, column, rows, columns, blueRow, blueColumn);
            const int64_t offset = planar ? column : 3 * static_cast<int64_t>(column);
            *BatchPointer(destination, index, 0, row, offset)                                 = rgb.x;
            *BatchPointer(destination, index, planar ? 1 : 0, row, offset + (planar ? 0 : 1)) = rgb.y;
            *BatchPointer(destination, index, planar ? 2 : 0, row, offset + (planar ? 0 : 2)) = rgb.z;
        }
    }
}

static TensorView View(const nvcv::TensorDataStridedCuda &data, const nvcv::TensorDataAccessStridedImagePlanar &access)
{
    return {reinterpret_cast<unsigned char *>(data.basePtr()), access.sampleStride(), access.rowStride(),
            access.colStride(), access.chStride()};
}

template<typename Value>
void LaunchTensor(cudaStream_t stream, const nvcv::TensorDataStridedCuda &input,
                  const nvcv::TensorDataStridedCuda              &output,
                  const nvcv::TensorDataAccessStridedImagePlanar &inputAccess,
                  const nvcv::TensorDataAccessStridedImagePlanar &outputAccess, const int32_t *positions, int count)
{
    const int  samples = inputAccess.numSamples();
    const dim3 block(32, 8);
    const dim3 grid((inputAccess.numCols() - 1) / 32 + 1, std::min((inputAccess.numRows() - 1) / 8 + 1, 65535),
                    std::min(count == 1 ? samples : 1, 65535));
    for (int index = 0; index < count; ++index)
        TensorKernel<Value><<<grid, block, 0, stream>>>(
            View(input, inputAccess), View(output, outputAccess), inputAccess.numRows(), inputAccess.numCols(),
            count == 1 ? samples : 1, count == 1 ? 0 : index, positions[2 * static_cast<size_t>(index)],
            positions[2 * static_cast<size_t>(index) + 1]);
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename Value>
void LaunchBatch(cudaStream_t stream, const nvcv::ImageBatchVarShapeDataStridedCuda &input,
                 const nvcv::ImageBatchVarShapeDataStridedCuda &output, const int32_t *positions, int count)
{
    const auto size = input.maxSize();
    const dim3 block(32, 8);
    const dim3 grid((size.w - 1) / 32 + 1, std::min((size.h - 1) / 8 + 1, 65535),
                    std::min(count == 1 ? input.numImages() : 1, 65535));
    const bool planar = output.uniqueFormat().numPlanes() == 3;
    for (int index = 0; index < count; ++index)
        BatchKernel<Value><<<grid, block, 0, stream>>>(
            {nvcv::cuda::ImageBatchVarShapeWrap<const Value>(input)}, nvcv::cuda::ImageBatchVarShapeWrap<Value>(output),
            count == 1 ? input.numImages() : 1, count == 1 ? 0 : index, planar,
            positions[2 * static_cast<size_t>(index)], positions[2 * static_cast<size_t>(index) + 1]);
    NVCV_CHECK_THROW(cudaGetLastError());
}

static bool ImageLayout(nvcv::TensorLayout layout)
{
    return layout == nvcv::TENSOR_HWC || layout == nvcv::TENSOR_NHWC || layout == nvcv::TENSOR_CHW
        || layout == nvcv::TENSOR_NCHW;
}

static void AddImageRanges(const nvcv::Image &image, std::vector<AddressRange> &ranges)
{
    const auto data = image.exportData<nvcv::ImageDataStridedCuda>();
    Require(data != nullptr, "Images must be CUDA-accessible and pitch-linear");
    for (int plane = 0; plane < data->numPlanes(); ++plane)
    {
        const auto &buffer      = data->plane(plane);
        const auto  size        = image.format().planeSize(image.size(), plane);
        const auto  scalarBytes = image.format().planeDataType(plane).channelType(0).strideBytes();
        Require(buffer.width == size.w && buffer.height == size.h && buffer.rowStride > 0
                    && buffer.rowStride >= static_cast<int64_t>(size.w) * image.format().planePixelStrideBytes(plane)
                    && buffer.rowStride % scalarBytes == 0
                    && reinterpret_cast<uintptr_t>(buffer.basePtr) % scalarBytes == 0,
                "Image planes require matching extents and scalar-aligned, nonoverlapping rows");
        ranges.push_back(Range(buffer.basePtr, static_cast<uint64_t>(buffer.rowStride) * buffer.height));
    }
}

} // namespace

namespace cvcuda::priv {

void Debayer::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                         const int32_t *bluePositions, int32_t numPatterns) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Debayer::operator()[Tensor]");
    const auto input  = in.exportData<nvcv::TensorDataStridedCuda>();
    const auto output = out.exportData<nvcv::TensorDataStridedCuda>();
    Require(input && output, "Tensors must be CUDA-accessible and pitch-linear");
    Require(ImageLayout(input->layout()) && ImageLayout(output->layout()) && input->rank() == output->rank(),
            "Tensor layouts must be HWC, NHWC, CHW or NCHW with matching rank");
    Require((input->dtype() == nvcv::TYPE_U8 || input->dtype() == nvcv::TYPE_U16) && input->dtype() == output->dtype(),
            "Input and output must have matching scalar U8 or U16 dtype");
    for (int axis = 0; axis < input->rank(); ++axis)
        Require(input->shape(axis) > 0 && input->shape(axis) <= std::numeric_limits<int>::max() - 2,
                "Input dimensions must be positive and fit int32 indexing");
    const auto inputAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*input);
    const auto outputAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*output);
    Require(inputAccess && outputAccess, "Tensors must have image-compatible strides");
    Require(inputAccess->numChannels() == 1 && outputAccess->numChannels() == 3,
            "Input must have one channel and output must have three RGB channels");
    Require(inputAccess->numSamples() == outputAccess->numSamples() && inputAccess->numRows() == outputAccess->numRows()
                && inputAccess->numCols() == outputAccess->numCols(),
            "Image dimensions and sample counts must match");
    ValidateSize(inputAccess->numRows(), inputAccess->numCols());
    ValidatePatterns(bluePositions, numPatterns, inputAccess->numSamples());
    const auto inputRange  = ValidateTensorStorage(*input);
    const auto outputRange = ValidateTensorStorage(*output);
    Require(inputRange.second <= outputRange.first || outputRange.second <= inputRange.first,
            "Input and output storage must not overlap");
    if (input->dtype() == nvcv::TYPE_U8)
        LaunchTensor<uint8_t>(stream, *input, *output, *inputAccess, *outputAccess, bluePositions, numPatterns);
    else
        LaunchTensor<uint16_t>(stream, *input, *output, *inputAccess, *outputAccess, bluePositions, numPatterns);
}

void Debayer::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                         const int32_t *bluePositions, int32_t numPatterns) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Debayer::operator()[VarShape]");
    Require(in.numImages() == out.numImages(), "Batch lengths must match");
    ValidatePatterns(bluePositions, numPatterns, in.numImages());
    if (in.numImages() == 0)
        return;
    const auto input  = in.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(stream);
    const auto output = out.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(stream);
    Require(input && output && input->uniqueFormat() && output->uniqueFormat(),
            "Batches require unique pitch-linear formats");
    const auto             sourceFormat      = input->uniqueFormat();
    const auto             destinationFormat = output->uniqueFormat();
    const auto             dtype             = sourceFormat.planeDataType(0);
    nvcv::ExtraChannelInfo sourceExtra{};
    nvcv::ExtraChannelInfo destinationExtra{};
    sourceFormat.extraChannelInfo(&sourceExtra);
    destinationFormat.extraChannelInfo(&destinationExtra);
    Require(sourceFormat.numPlanes() == 1 && sourceFormat.numChannels() == 1 && sourceExtra.numChannels == 0
                && (dtype == nvcv::TYPE_U8 || dtype == nvcv::TYPE_U16),
            "Input images must be single-channel U8 or U16");
    Require(destinationFormat.numChannels() == 3 && destinationExtra.numChannels == 0
                && (destinationFormat.swizzle() == nvcv::Swizzle::S_XYZ0
                    || destinationFormat.swizzle() == nvcv::Swizzle::S_XYZ1)
                && destinationFormat.colorModel() == nvcv::ColorModel::RGB
                && (destinationFormat.numPlanes() == 1 || destinationFormat.numPlanes() == 3),
            "Output must be packed or planar RGB");
    const auto expected
        = destinationFormat.numPlanes() == 1 ? (dtype == nvcv::TYPE_U8 ? nvcv::TYPE_3U8 : nvcv::TYPE_3U16) : dtype;
    for (int plane = 0; plane < destinationFormat.numPlanes(); ++plane)
        Require(destinationFormat.planeDataType(plane) == expected, "Output channel dtype must match input");
    std::vector<AddressRange> inputRanges;
    std::vector<AddressRange> outputRanges;
    auto                      destination = out.begin();
    for (const auto &source : in)
    {
        const auto target = *destination++;
        ValidateSize(source.size().h, source.size().w);
        Require(source.size() == target.size(), "Corresponding image sizes must match");
        AddImageRanges(source, inputRanges);
        AddImageRanges(target, outputRanges);
    }
    ValidateDisjoint(std::move(inputRanges), std::move(outputRanges));
    if (dtype == nvcv::TYPE_U8)
        LaunchBatch<uint8_t>(stream, *input, *output, bluePositions, numPatterns);
    else
        LaunchBatch<uint16_t>(stream, *input, *output, bluePositions, numPatterns);
}

} // namespace cvcuda::priv

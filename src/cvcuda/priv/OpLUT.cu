/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Nvtx.hpp"
#include "OpLUT.hpp"
#include "TensorAccessValidation.hpp"

#include "ElementStreamCommon.cuh"
#include "LookupTableCommon.cuh"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <cvcuda/cuda_tools/TensorWrap.hpp>
#include <nvcv/util/CheckError.hpp>
#include <nvcv/util/Math.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace cuda = nvcv::cuda;

namespace cvcuda::priv {
namespace {

struct ByteRange
{
    uintptr_t begin;
    uintptr_t end;
    size_t    index;
};

static ByteRange MakeRange(const void *base, uint64_t bytes, size_t index = 0)
{
    const uintptr_t begin = reinterpret_cast<uintptr_t>(base);
    if (begin == 0 || bytes == 0 || bytes > std::numeric_limits<uintptr_t>::max() - begin)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid image or table storage extent");
    }
    return {begin, begin + bytes, index};
}

static bool Overlaps(ByteRange lhs, ByteRange rhs)
{
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

static ByteRange TensorRange(const nvcv::TensorDataStridedCuda &data)
{
    uint64_t bytes = data.dtype().strideBytes();
    for (int axis = data.rank() - 1; axis >= 0; --axis)
    {
        const int64_t count = data.shape(axis), stride = data.stride(axis);
        if (count <= 0 || stride < 0 || (count > 1 && static_cast<uint64_t>(stride) < bytes)
            || (count > 1
                && static_cast<uint64_t>(stride) > (std::numeric_limits<uint64_t>::max() - bytes) / (count - 1)))
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Invalid or overlapping tensor strides");
        }
        bytes += static_cast<uint64_t>(count - 1) * stride;
    }
    return MakeRange(data.basePtr(), bytes);
}

struct DeviceTable
{
    const unsigned char *data;
    bool                 shared;

    __device__ int operator[](int2 coord) const
    {
        return data[shared ? (coord.x & 255) : coord.x];
    }
};

__device__ unsigned int MapPlanarC2Word(unsigned int value, const unsigned char *table);

// Keep table entries byte-sized while grouping the planar image transfers.
__device__ unsigned int MapPlanarC2Word(unsigned int value, const unsigned char *table)
{
    return static_cast<unsigned int>(table[value & 255]) | (static_cast<unsigned int>(table[(value >> 8) & 255]) << 8)
         | (static_cast<unsigned int>(table[(value >> 16) & 255]) << 16)
         | (static_cast<unsigned int>(table[value >> 24]) << 24);
}

__device__ __forceinline__ void PackedPlanarLookupRow(const unsigned char *srcRow, unsigned char *dstRow,
                                                      unsigned int width, unsigned int x, const unsigned char *table)
{
    const bool aligned = ((reinterpret_cast<uintptr_t>(srcRow) | reinterpret_cast<uintptr_t>(dstRow)) & 15u) == 0;
#pragma unroll
    for (int group = 0; group < 2; ++group)
    {
        const unsigned int start = x + group * blockDim.x * 16u;
        if (start >= width)
            continue;
        if (aligned && width - start >= 16)
        {
            uint4 values                               = *reinterpret_cast<const uint4 *>(srcRow + start);
            values.x                                   = MapPlanarC2Word(values.x, table);
            values.y                                   = MapPlanarC2Word(values.y, table);
            values.z                                   = MapPlanarC2Word(values.z, table);
            values.w                                   = MapPlanarC2Word(values.w, table);
            *reinterpret_cast<uint4 *>(dstRow + start) = values;
        }
        else
        {
#pragma unroll
            for (unsigned int byte = 0; byte < 16; ++byte)
                if (start + byte < width)
                    dstRow[start + byte] = table[srcRow[start + byte]];
        }
    }
}

template<int Channels>
__device__ __forceinline__ void PackedLookupBody(cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                                 cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table)
{
    const int                image = blockIdx.z / Channels;
    const int                plane = blockIdx.z % Channels;
    __shared__ unsigned char cachedTable[256];
    const int                local = threadIdx.y * blockDim.x + threadIdx.x;
    cachedTable[local]             = table.data[(table.shared ? 0 : plane * 256) + local];
    __syncthreads();

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= src.height(image))
        return;
    const unsigned int   width  = src.width(image);
    const unsigned int   x      = blockIdx.x * blockDim.x * 32u + threadIdx.x * 16u;
    const unsigned char *srcRow = src.ptr(image, plane, y, 0);
    unsigned char       *dstRow = dst.ptr(image, plane, y, 0);
    PackedPlanarLookupRow(srcRow, dstRow, width, x, cachedTable);
}

__global__ void PlanarC2PackedKernel(cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                     cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table)
{
    PackedLookupBody<2>(src, dst, table);
}

__global__ void SingleChannelPackedKernel(cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                          cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table)
{
    PackedLookupBody<1>(src, dst, table);
}

static bool TrySingleChannelPacked(cudaStream_t stream, cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                   cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table, int batch,
                                   nvcv::Size2D size)
{
    if (size.h > 65535 * 8)
        return false;
    const dim3 block(32, 8);
    const dim3 grid(nvcv::util::DivUp<int64_t>(size.w, 32 * 32), nvcv::util::DivUp<int64_t>(size.h, block.y), batch);
    SingleChannelPackedKernel<<<grid, block, 0, stream>>>(src, dst, table);
    NVCV_CHECK_THROW(cudaGetLastError());
    return true;
}

static bool TryPlanarC2Packed(cudaStream_t stream, cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                              cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table, int batch,
                              int channels, nvcv::Size2D size)
{
    if (channels != 2 || batch > 65535 / 2 || size.h > 65535 * 8)
        return false;
    const dim3 block(32, 8);
    const dim3 grid(nvcv::util::DivUp<int64_t>(size.w, 32 * 32), nvcv::util::DivUp<int64_t>(size.h, block.y),
                    batch * 2);
    PlanarC2PackedKernel<<<grid, block, 0, stream>>>(src, dst, table);
    NVCV_CHECK_THROW(cudaGetLastError());
    return true;
}

static DeviceTable ValidateTable(const nvcv::TensorDataStridedCuda &data, int channels)
{
    if (data.dtype() != nvcv::TYPE_U8 || data.rank() != 1 || data.stride(0) != 1
        || (data.shape(0) != 256 && data.shape(0) != 256 * channels))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Table must be a contiguous rank-one U8 tensor with 256 or 256*C elements");
    }
    return {reinterpret_cast<const unsigned char *>(data.basePtr()), data.shape(0) == 256};
}

static void ValidateExtent(int batch, nvcv::Size2D size, int channels)
{
    if (batch < 1 || batch > 65535 || channels < 1 || channels > 4 || size.w < 1 || size.h < 1 || size.h > 65535 * 32)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Images require a nonempty batch up to 65535, positive sizes, and 1-4 channels");
    }
}

template<int Tables, bool Planar>
struct UserTable
{
    static constexpr int kTables = Tables;
    using Param                  = DeviceTable;

    static __device__ unsigned char Entry(Param param, int, int plane, int channel, int value)
    {
        return param.data[(param.shared ? 0 : (Planar ? plane : channel) * 256) + value];
    }
};

__global__ void PlanarC4AllPlanesPackedKernel(cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                              cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table)
{
    using Carrier = elem_stream::LutCarrier<UserTable<4, false>>;
    __shared__ unsigned char cachedTable[Carrier::kSharedBytes];
    const int                image = blockIdx.z;
    const auto               state = Carrier::MakeState(table, image, 0, cachedTable);
    __syncthreads();

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= src.height(image))
        return;
    const unsigned int width = src.width(image);
    const unsigned int x     = blockIdx.x * blockDim.x * 32u + threadIdx.x * 16u;
    if (x >= width)
        return;

        // Keep each plane's row pointers live only while processing that plane.
#pragma unroll 1
    for (int plane = 0; plane < 4; ++plane)
    {
        const unsigned char *planeTable = state.lut + plane * 256;
        const unsigned char *srcRow     = src.ptr(image, plane, y, 0);
        unsigned char       *dstRow     = dst.ptr(image, plane, y, 0);
        PackedPlanarLookupRow(srcRow, dstRow, width, x, planeTable);
    }
}

static bool TryPlanarC4AllPlanesPacked(cudaStream_t stream, cuda::ImageBatchVarShapeWrap<const unsigned char> src,
                                       cuda::ImageBatchVarShapeWrap<unsigned char> dst, DeviceTable table, int batch,
                                       int channels, nvcv::Size2D size)
{
    if (channels != 4 || size.h > 65535 * 8)
        return false;
    const dim3 block(32, 8);
    const dim3 grid(nvcv::util::DivUp<int64_t>(size.w, 32 * 32), nvcv::util::DivUp<int64_t>(size.h, block.y), batch);
    PlanarC4AllPlanesPackedKernel<<<grid, block, 0, stream>>>(src, dst, table);
    NVCV_CHECK_THROW(cudaGetLastError());
    return true;
}

__global__ void InterleavedC4PackedKernel(cuda::ImageBatchVarShapeWrapNHWC<const unsigned char> src,
                                          cuda::ImageBatchVarShapeWrapNHWC<unsigned char> dst, DeviceTable table)
{
    using Carrier = elem_stream::LutCarrier<UserTable<4, false>>;
    __shared__ unsigned char cachedTable[Carrier::kSharedBytes];
    const int                image = blockIdx.z;
    const auto               state = Carrier::MakeState(table, image, 0, cachedTable);
    __syncthreads();

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= src.height(image))
        return;
    const unsigned int   bytes  = static_cast<unsigned int>(src.width(image)) * 4u;
    const unsigned int   x      = blockIdx.x * blockDim.x * 32u + threadIdx.x * 16u;
    const unsigned char *srcRow = src.ptr(image, y, 0, 0);
    unsigned char       *dstRow = dst.ptr(image, y, 0, 0);
    const bool aligned = ((reinterpret_cast<uintptr_t>(srcRow) | reinterpret_cast<uintptr_t>(dstRow)) & 15u) == 0;
#pragma unroll
    for (int group = 0; group < 2; ++group)
    {
        const unsigned int start = x + group * blockDim.x * 16u;
        if (start >= bytes)
            continue;
        if (aligned && bytes - start >= 16)
        {
            const auto value = *reinterpret_cast<const Carrier::type *>(srcRow + start);
            *reinterpret_cast<Carrier::type *>(dstRow + start) = Carrier::Apply(value, table, state);
        }
        else
        {
            // Carrier starts are multiples of 16, preserving the four channel table phase.
            Carrier::Tail(srcRow + start, dstRow + start, min(16u, bytes - start), table, state);
        }
    }
}

static bool TryInterleavedC4Packed(cudaStream_t stream, cuda::ImageBatchVarShapeWrapNHWC<const unsigned char> src,
                                   cuda::ImageBatchVarShapeWrapNHWC<unsigned char> dst, DeviceTable table, int batch,
                                   nvcv::Size2D size)
{
    if (table.shared || size.h > 65535 * 8 || size.w > std::numeric_limits<int32_t>::max() / 4)
        return false;
    const dim3 block(32, 8);
    const dim3 grid(nvcv::util::DivUp<int64_t>(static_cast<int64_t>(size.w) * 4, 32 * 32),
                    nvcv::util::DivUp<int64_t>(size.h, block.y), batch);
    InterleavedC4PackedKernel<<<grid, block, 0, stream>>>(src, dst, table);
    NVCV_CHECK_THROW(cudaGetLastError());
    return true;
}

template<bool ReadOnly, int MinBlocks, bool PerChannel = false>
struct UserTableGroup
{
    using Param                          = DeviceTable;
    static constexpr int kMinBlocksPerMP = MinBlocks;

    static __device__ unsigned char Lookup(const unsigned char *entry)
    {
        if constexpr (ReadOnly)
            return __ldg(entry);
        else
            return *entry;
    }

    static __device__ void Channels(unsigned char red, unsigned char green, unsigned char blue, Param table,
                                    unsigned char &outRed, unsigned char &outGreen, unsigned char &outBlue)
    {
#if __CUDA_ARCH__ == 870
        constexpr bool constantOffsets = false;
#else
        constexpr bool constantOffsets = PerChannel;
#endif
        outRed   = Lookup(table.data + red);
        outGreen = Lookup(table.data + (constantOffsets || !table.shared ? 256 : 0) + green);
        outBlue  = Lookup(table.data + (constantOffsets || !table.shared ? 512 : 0) + blue);
    }
};

template<typename T, bool Planar, class Wrapper>
struct LUTVarShapeImageAccessor : VarShapeImageAccessor<T, Planar, Wrapper>
{
    static constexpr bool kPrepareRow = true;

    struct Row
    {
        int     imgWidth;
        int     imgHeight;
        int     channels;
        T      *row0;
        Wrapper wrap;
        int     batch;
        int     imageRow;

        inline __device__ int width(int) const
        {
            return imgWidth;
        }

        inline __device__ int height(int) const
        {
            return imgHeight;
        }

        inline __device__ T &at(int, int, int column, int channel) const
        {
            if constexpr (Planar)
            {
                return *wrap.ptr(batch, channel, imageRow, column);
            }
            else
            {
                return row0[column * channels + channel];
            }
        }
    };

    inline __device__ Row row(int batch, int imageRow, int channels) const
    {
        if constexpr (Planar)
        {
            return {this->width(batch), this->height(batch), channels, nullptr, this->wrap, batch, imageRow};
        }
        else
        {
            return {this->width(batch),
                    this->height(batch),
                    channels,
                    this->wrap.ptr(batch, imageRow, 0, 0),
                    this->wrap,
                    batch,
                    imageRow};
        }
    }
};

template<class Src, class Dst>
void LaunchLookup(cudaStream_t stream, const Src &src, const Dst &dst, DeviceTable table, int batch, int channels,
                  nvcv::Size2D size)
{
    const dim3 block(32, channels > 2 || size.h > 65535 * 8 * channels ? 32 : 8 * channels);
    const dim3 grid(nvcv::util::DivUp<int64_t>(size.w, 32 * 8), nvcv::util::DivUp<int64_t>(size.h, block.y), batch);
    HistogramEqLookupKernel<8, unsigned char>
        <<<grid, block, 256 * channels * sizeof(int), stream>>>(src, dst, table, channels);
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<bool Planar, int Tables>
bool TryStream(cudaStream_t stream, const nvcv::TensorDataStridedCuda &src, const nvcv::TensorDataStridedCuda &dst,
               const nvcv::TensorDataAccessStridedImagePlanar &srcAccess,
               const nvcv::TensorDataAccessStridedImagePlanar &dstAccess, DeviceTable table)
{
    using Carrier = elem_stream::LutCarrier<UserTable<Tables, Planar>>;
    return elem_stream::TryRunBytes<2, Carrier>(stream, src, dst, srcAccess, dstAccess,
                                                Planar ? 1 : srcAccess.numChannels(),
                                                Planar ? 1 : dstAccess.numChannels(), Planar, table);
}

template<bool Planar>
void RunTensor(cudaStream_t stream, const nvcv::TensorDataStridedCuda &src, const nvcv::TensorDataStridedCuda &dst,
               const nvcv::TensorDataAccessStridedImagePlanar &srcAccess,
               const nvcv::TensorDataAccessStridedImagePlanar &dstAccess, DeviceTable table, bool inplace,
               bool groupAddressable)
{
    const int channels = srcAccess.numChannels();
    if constexpr (!Planar)
    {
        if (!inplace && channels == 3 && !table.shared && groupAddressable
            && elem_stream::TryRunPixelGroup<8, unsigned char, Planar, UserTableGroup<true, 8, true>>(
                stream, src, dst, srcAccess, dstAccess, table))
        {
            return;
        }
    }
    if (!inplace)
    {
        bool launched;
        if constexpr (Planar)
        {
            launched = TryStream<Planar, 1>(stream, src, dst, srcAccess, dstAccess, table);
        }
        else
        {
            if (table.shared || channels == 1)
                launched = TryStream<Planar, 1>(stream, src, dst, srcAccess, dstAccess, table);
            else if (channels == 2)
                launched = TryStream<Planar, 2>(stream, src, dst, srcAccess, dstAccess, table);
            else if (channels == 3)
                launched = TryStream<Planar, 3>(stream, src, dst, srcAccess, dstAccess, table);
            else
                launched = TryStream<Planar, 4>(stream, src, dst, srcAccess, dstAccess, table);
        }
        if (launched)
            return;
    }
    const int width = srcAccess.numCols(), height = srcAccess.numRows();
    if constexpr (Planar)
    {
        auto srcWrap = cuda::CreateTensorWrapNCHW<const unsigned char, int64_t>(src);
        auto dstWrap = cuda::CreateTensorWrapNCHW<unsigned char, int64_t>(dst);
        LaunchLookup(stream, TensorImageAccessor<const unsigned char, true, decltype(srcWrap)>{srcWrap, width, height},
                     TensorImageAccessor<unsigned char, true, decltype(dstWrap)>{dstWrap, width, height}, table,
                     srcAccess.numSamples(), channels, {width, height});
    }
    else
    {
        auto srcWrap = cuda::CreateTensorWrapNHWC<const unsigned char, int64_t>(src);
        auto dstWrap = cuda::CreateTensorWrapNHWC<unsigned char, int64_t>(dst);
        LaunchLookup(stream, TensorImageAccessor<const unsigned char, false, decltype(srcWrap)>{srcWrap, width, height},
                     TensorImageAccessor<unsigned char, false, decltype(dstWrap)>{dstWrap, width, height}, table,
                     srcAccess.numSamples(), channels, {width, height});
    }
}

static elem_stream::GroupBatchInfo ValidateBatchStorage(const nvcv::ImageBatchVarShape &src,
                                                        const nvcv::ImageBatchVarShape &dst, ByteRange tableRange)
{
    elem_stream::GroupBatchInfo groupInfo;
    const int                   batch = src.numImages();
    ImageHandleBatch            srcHandles(src.handle(), batch), dstHandles(dst.handle(), batch);
    std::vector<ByteRange>      srcRanges, dstRanges;
    std::vector<bool>           identical(batch, true);
    srcRanges.reserve(batch * src.uniqueFormat().numPlanes());
    dstRanges.reserve(batch * dst.uniqueFormat().numPlanes());
    for (int sample = 0; sample < batch; ++sample)
    {
        const auto srcData = srcHandles.exportData(sample).cast<nvcv::ImageDataStridedCuda>();
        const auto dstData = dstHandles.exportData(sample).cast<nvcv::ImageDataStridedCuda>();
        if (!srcData || !dstData || srcData->size() != dstData->size()
            || srcData->numPlanes() != srcData->format().numPlanes()
            || dstData->numPlanes() != dstData->format().numPlanes())
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                  "Input/output images require matching sizes and CUDA pitch-linear storage");
        }
        for (int plane = 0; plane < srcData->numPlanes(); ++plane)
        {
            const auto    &srcPlane = srcData->plane(plane), &dstPlane = dstData->plane(plane);
            const uint64_t rowBytes
                = static_cast<uint64_t>(srcPlane.width) * srcData->format().planeDataType(plane).strideBytes();
            if (srcPlane.width != srcData->size().w || srcPlane.height != srcData->size().h
                || dstPlane.width != srcPlane.width || dstPlane.height != srcPlane.height
                || srcPlane.rowStride < static_cast<int64_t>(rowBytes)
                || dstPlane.rowStride < static_cast<int64_t>(rowBytes))
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Image rows must not overlap");
            }
            const size_t index    = sample * 4 + plane;
            const auto   srcRange = MakeRange(
                  srcPlane.basePtr, static_cast<uint64_t>(srcPlane.height - 1) * srcPlane.rowStride + rowBytes, index);
            const auto dstRange = MakeRange(
                dstPlane.basePtr, static_cast<uint64_t>(dstPlane.height - 1) * dstPlane.rowStride + rowBytes, index);
            if (srcRange.end - srcRange.begin - 1 > std::numeric_limits<int32_t>::max()
                || dstRange.end - dstRange.begin - 1 > std::numeric_limits<int32_t>::max())
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Variable-shape image plane exceeds signed 32-bit addressing");
            }
            srcRanges.push_back(srcRange);
            dstRanges.push_back(dstRange);
            groupInfo.dense = groupInfo.dense && srcPlane.rowStride == static_cast<int64_t>(rowBytes)
                           && dstPlane.rowStride == static_cast<int64_t>(rowBytes);
            groupInfo.ptrOr
                |= reinterpret_cast<uintptr_t>(srcPlane.basePtr) | reinterpret_cast<uintptr_t>(dstPlane.basePtr);
            groupInfo.maxPixels = std::max(groupInfo.maxPixels, static_cast<int64_t>(srcPlane.width) * srcPlane.height);
            identical[sample]
                = identical[sample] && srcPlane.basePtr == dstPlane.basePtr && srcPlane.rowStride == dstPlane.rowStride;
        }
    }
    const auto order = [](ByteRange lhs, ByteRange rhs)
    {
        return lhs.begin < rhs.begin;
    };
    std::sort(srcRanges.begin(), srcRanges.end(), order);
    std::sort(dstRanges.begin(), dstRanges.end(), order);
    size_t first = 0;
    for (size_t index = 0; index < dstRanges.size(); ++index)
    {
        const ByteRange output = dstRanges[index];
        if (Overlaps(output, tableRange) || (index > 0 && Overlaps(output, dstRanges[index - 1])))
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Outputs and table must not overlap");
        }
        while (first < srcRanges.size() && srcRanges[first].end <= output.begin) ++first;
        for (size_t input = first; input < srcRanges.size() && srcRanges[input].begin < output.end; ++input)
        {
            if (Overlaps(output, srcRanges[input])
                && !(srcRanges[input].index == output.index && identical[output.index / 4]))
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Input/output overlap must be exact and image-wise");
            }
        }
    }
    return groupInfo;
}

} // namespace

void LUT::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                     const nvcv::Tensor &table) const
{
    CVCUDA_NVTX_RANGE("cvcuda::LUT::operator()[Tensor]");
    const auto srcData = RequireCudaTensor(in, "Input"), dstData = RequireCudaTensor(out, "Output");
    const auto tableData = RequireCudaTensor(table, "Table");
    RequireSameLayout(*srcData, *dstData);
    RequireSameDtype(*srcData, *dstData);
    const auto layout = srcData->layout();
    const bool planar = layout == nvcv::TENSOR_CHW || layout == nvcv::TENSOR_NCHW;
    if ((!planar && layout != nvcv::TENSOR_HWC && layout != nvcv::TENSOR_NHWC) || srcData->dtype() != nvcv::TYPE_U8)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Images require U8 and (N)HWC or (N)CHW layout");
    }
    const auto  srcOptional = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    const auto  dstOptional = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    const auto &srcAccess   = RequireImageAccess(srcOptional, "Input"),
               &dstAccess   = RequireImageAccess(dstOptional, "Output");
    RequireSameImageShape(srcAccess, dstAccess);
    const int channels = srcAccess.numChannels();
    ValidateExtent(srcAccess.numSamples(), {srcAccess.numCols(), srcAccess.numRows()}, channels);
    if (srcAccess.colStride() != (planar ? 1 : channels) || dstAccess.colStride() != (planar ? 1 : channels)
        || (!planar && (srcAccess.chStride() != 1 || dstAccess.chStride() != 1)))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Image pixels must have packed channels and columns");
    }
    const DeviceTable mapping = ValidateTable(*tableData, channels);
    const auto srcRange = TensorRange(*srcData), dstRange = TensorRange(*dstData), tableRange = TensorRange(*tableData);
    bool       inplace = srcData->basePtr() == dstData->basePtr();
    for (int axis = 0; axis < srcData->rank(); ++axis)
        inplace = inplace && srcData->stride(axis) == dstData->stride(axis);
    if (Overlaps(dstRange, tableRange) || (Overlaps(srcRange, dstRange) && !inplace))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Table/output must be disjoint and image overlap must be exact");
    }
    if (planar)
        RunTensor<true>(stream, *srcData, *dstData, srcAccess, dstAccess, mapping, inplace, false);
    else
    {
        constexpr int64_t maxOffset        = std::numeric_limits<int32_t>::max();
        const bool        groupAddressable = srcRange.end - srcRange.begin <= maxOffset
                                   && dstRange.end - dstRange.begin <= maxOffset
                                   && srcAccess.sampleStride() <= maxOffset && dstAccess.sampleStride() <= maxOffset
                                   && srcAccess.rowStride() <= maxOffset && dstAccess.rowStride() <= maxOffset;
        RunTensor<false>(stream, *srcData, *dstData, srcAccess, dstAccess, mapping, inplace, groupAddressable);
    }
}

void LUT::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                     const nvcv::Tensor &table) const
{
    CVCUDA_NVTX_RANGE("cvcuda::LUT::operator()[VarShape]");
    const auto srcData = RequireCudaVarShape(in, stream, "Input"), dstData = RequireCudaVarShape(out, stream, "Output");
    const auto tableData = RequireCudaTensor(table, "Table");
    RequireUniqueFormat(*srcData, "input");
    RequireUniqueFormat(*dstData, "output");
    RequireSameFormat(*srcData, *dstData);
    RequireSameNumImages(*srcData, *dstData);
    const auto format   = srcData->uniqueFormat();
    const int  channels = format.numChannels();
    const bool planar   = format.numPlanes() > 1;
    ValidateExtent(srcData->numImages(), srcData->maxSize(), channels);
    if (format.dataKind() != nvcv::DataKind::UNSIGNED || (planar && format.numPlanes() != channels))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Unsupported image format");
    }
    for (int plane = 0; plane < format.numPlanes(); ++plane)
    {
        const auto dtype = format.planeDataType(plane);
        if (dtype.numChannels() != (planar ? 1 : channels) || dtype.strideBytes() != (planar ? 1 : channels))
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Images require packed U8 channels");
        }
        for (int channel = 0; channel < dtype.numChannels(); ++channel)
        {
            if (dtype.bitsPerChannel()[channel] != 8)
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Images require U8 channels");
        }
    }
    const DeviceTable mapping   = ValidateTable(*tableData, channels);
    const auto        groupInfo = ValidateBatchStorage(in, out, TensorRange(*tableData));
    if (channels == 3)
    {
        const bool launched
            = planar ? elem_stream::TryRunPixelGroupVarShape<8, unsigned char, true, UserTableGroup<false, 8>>(
                  stream, *srcData, *dstData, groupInfo, mapping)
                     : elem_stream::TryRunPixelGroupVarShape<16, unsigned char, false, UserTableGroup<false, 1>>(
                         stream, *srcData, *dstData, groupInfo, mapping);
        if (launched)
            return;
    }
    if (planar)
    {
        cuda::ImageBatchVarShapeWrap<const unsigned char> src(*srcData);
        cuda::ImageBatchVarShapeWrap<unsigned char>       dst(*dstData);
        if (TryPlanarC2Packed(stream, src, dst, mapping, srcData->numImages(), channels, srcData->maxSize()))
            return;
        if (TryPlanarC4AllPlanesPacked(stream, src, dst, mapping, srcData->numImages(), channels, srcData->maxSize()))
            return;
        LaunchLookup(stream, LUTVarShapeImageAccessor<const unsigned char, true, decltype(src)>{{src}},
                     LUTVarShapeImageAccessor<unsigned char, true, decltype(dst)>{{dst}}, mapping, srcData->numImages(),
                     channels, srcData->maxSize());
    }
    else
    {
        if (channels == 1)
        {
            cuda::ImageBatchVarShapeWrap<const unsigned char> src(*srcData);
            cuda::ImageBatchVarShapeWrap<unsigned char>       dst(*dstData);
            if (TrySingleChannelPacked(stream, src, dst, mapping, srcData->numImages(), srcData->maxSize()))
                return;
        }
        cuda::ImageBatchVarShapeWrapNHWC<const unsigned char> src(*srcData, channels);
        cuda::ImageBatchVarShapeWrapNHWC<unsigned char>       dst(*dstData, channels);
        if (channels == 4
            && TryInterleavedC4Packed(stream, src, dst, mapping, srcData->numImages(), srcData->maxSize()))
            return;
        LaunchLookup(stream, LUTVarShapeImageAccessor<const unsigned char, false, decltype(src)>{{src}},
                     LUTVarShapeImageAccessor<unsigned char, false, decltype(dst)>{{dst}}, mapping,
                     srcData->numImages(), channels, srcData->maxSize());
    }
}

} // namespace cvcuda::priv

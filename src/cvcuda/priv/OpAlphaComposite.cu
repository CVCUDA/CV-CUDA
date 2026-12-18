/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Nvtx.hpp"
#include "OpAlphaComposite.hpp"
#include "PillowResizePolicy.hpp"
#include "TensorAccessValidation.hpp"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <cvcuda/cuda_tools/TensorWrap.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/util/CheckError.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace cuda = nvcv::cuda;

namespace {

using TensorWrap           = cuda::TensorWrap<uint8_t, -1, -1, -1, -1>;
using ConstTensorWrap      = cuda::TensorWrap<const uint8_t, -1, -1, -1, -1>;
constexpr int kBlockHeight = 8;

inline void Require(bool condition, const char *message)
{
    if (!condition)
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, message);
}

struct Span
{
    uintptr_t begin;
    uintptr_t end;
    bool      write;
};

inline void AddSpan(std::vector<Span> &spans, const void *base, uint64_t size, bool write)
{
    const auto begin = reinterpret_cast<uintptr_t>(base);
    Require(begin != 0 && size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                && size <= std::numeric_limits<uintptr_t>::max() - begin,
            "Invalid AlphaComposite storage span");
    spans.push_back({begin, begin + size, write});
}

inline void CheckOverlap(std::vector<Span> &spans)
{
    std::sort(spans.begin(), spans.end(), [](const Span &left, const Span &right) { return left.begin < right.begin; });
    uintptr_t readEnd  = 0;
    uintptr_t writeEnd = 0;
    for (const auto &span : spans)
    {
        Require(span.begin >= writeEnd && (!span.write || span.begin >= readEnd),
                "AlphaComposite writable storage must not overlap");
        if (span.write)
            writeEnd = std::max(writeEnd, span.end);
        else
            readEnd = std::max(readEnd, span.end);
    }
}

inline void AddTensorSpan(std::vector<Span> &spans, const nvcv::TensorDataStridedCuda &data, bool write)
{
    uint64_t size = 1;
    for (int axis = data.rank() - 1; axis >= 0; --axis)
    {
        const auto extent = data.shape(axis);
        const auto stride = data.stride(axis);
        Require(extent > 0 && extent <= std::numeric_limits<int>::max(),
                "AlphaComposite dimensions must fit positive int32");
        if (extent == 1)
            continue;
        Require(stride > 0 && static_cast<uint64_t>(stride) >= size
                    && static_cast<uint64_t>(extent - 1)
                           <= (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - size) / stride,
                "AlphaComposite tensor strides must address disjoint elements");
        size += static_cast<uint64_t>(extent - 1) * stride;
    }
    AddSpan(spans, data.basePtr(), size, write);
}

template<class Value>
__device__ Value *Pixel(const cuda::TensorWrap<Value, -1, -1, -1, -1> &data, int sample, int row, int col, int channel,
                        int, bool)
{
    return data.ptr(sample, row, col, channel);
}

template<class Value>
__device__ Value *Pixel(const cuda::ImageBatchVarShapeWrap<Value> &data, int sample, int row, int col, int channel,
                        int channels, bool planar)
{
    const int     plane  = planar ? channel : 0;
    const int64_t offset = static_cast<int64_t>(row) * data.rowStride(sample, plane)
                         + (planar ? col : static_cast<int64_t>(col) * channels + channel);
    return data.ptr(sample, plane, 0, 0) + offset;
}

inline __device__ uint32_t ShiftDivide255(uint32_t value)
{
    return ((value >> 8) + value) >> 8;
}

template<class SrcWrap, class DstWrap>
__global__ void AlphaCompositeKernel(SrcWrap background, SrcWrap foreground, DstWrap dst, int channels, int width,
                                     int height, bool planar)
{
    const int col    = blockIdx.x * blockDim.x + threadIdx.x;
    const int row    = blockIdx.y * blockDim.y + threadIdx.y;
    const int sample = blockIdx.z;
    if constexpr (!std::is_same_v<SrcWrap, ConstTensorWrap>)
    {
        width  = dst.width(sample);
        height = dst.height(sample);
    }
    if (col >= width || row >= height)
        return;
    const uint32_t fgAlpha = *Pixel(foreground, sample, row, col, channels - 1, channels, planar);
    if (fgAlpha == 0)
    {
#pragma unroll
        for (int channel = 0; channel < 4; ++channel)
        {
            if (channel < channels)
                *Pixel(dst, sample, row, col, channel, channels, planar)
                    = *Pixel(background, sample, row, col, channel, channels, planar);
        }
        return;
    }
    const uint32_t bgAlpha  = *Pixel(background, sample, row, col, channels - 1, channels, planar);
    const uint32_t alpha255 = fgAlpha * 255 + bgAlpha * (255 - fgAlpha);
    const uint32_t fgWeight = fgAlpha * 255 * 255 * 128 / alpha255;
    const uint32_t bgWeight = 255 * 128 - fgWeight;
#pragma unroll
    for (int channel = 0; channel < 3; ++channel)
    {
        if (channel < channels - 1)
        {
            const uint32_t value = *Pixel(foreground, sample, row, col, channel, channels, planar) * fgWeight
                                 + *Pixel(background, sample, row, col, channel, channels, planar) * bgWeight;
            *Pixel(dst, sample, row, col, channel, channels, planar) = ShiftDivide255(value + 128 * 128) >> 7;
        }
    }
    *Pixel(dst, sample, row, col, channels - 1, channels, planar) = ShiftDivide255(alpha255 + 128);
}

inline void ValidateFormat(nvcv::ImageFormat format)
{
    const int            channels = format.numChannels();
    const int            planes   = format.numPlanes();
    const auto           swizzle  = format.swizzle();
    NVCVExtraChannelInfo extra{};
    format.extraChannelInfo(&extra);
    Require(format.colorModel() == nvcv::ColorModel::RGB && format.alphaType() == nvcv::AlphaType::UNASSOCIATED
                && extra.numChannels == 0
                && ((channels == 4 && (swizzle == nvcv::Swizzle::S_XYZW || swizzle == nvcv::Swizzle::S_ZYXW))
                    || (channels == 2 && swizzle == nvcv::Swizzle::S_XXXY))
                && (planes == 1 || planes == channels),
            "AlphaComposite requires unassociated U8 LA, RGBA or BGRA images");
    for (int plane = 0; plane < planes; ++plane)
    {
        const auto type          = format.planeDataType(plane);
        const int  planeChannels = planes == 1 ? channels : 1;
        Require(type.numChannels() == planeChannels && format.planePixelStrideBytes(plane) == planeChannels,
                "AlphaComposite requires packed U8 planes");
        for (int channel = 0; channel < planeChannels; ++channel)
            Require(type.channelType(channel) == nvcv::TYPE_U8, "AlphaComposite requires U8 in every channel");
    }
}

inline void AddImageSpans(std::vector<Span> &spans, const nvcv::Image &image, bool write)
{
    const auto data = image.exportData<nvcv::ImageDataStridedCuda>();
    Require(static_cast<bool>(data), "AlphaComposite images must be CUDA pitch-linear");
    const auto format        = image.format();
    const int  planeChannels = format.numPlanes() == 1 ? format.numChannels() : 1;
    for (int plane = 0; plane < format.numPlanes(); ++plane)
    {
        const auto    &buffer   = data->plane(plane);
        const uint64_t rowBytes = static_cast<uint64_t>(image.size().w) * planeChannels;
        Require(buffer.width == image.size().w && buffer.height == image.size().h && buffer.rowStride > 0
                    && static_cast<uint64_t>(buffer.rowStride) >= rowBytes,
                "AlphaComposite requires full-resolution planes with positive row strides");
        cvcuda::priv::PillowStorageRange range;
        Require(cvcuda::priv::PillowPlaneStorageRange(reinterpret_cast<uintptr_t>(buffer.basePtr), buffer.height,
                                                      buffer.rowStride, rowBytes, range),
                "Invalid AlphaComposite plane span");
        AddSpan(spans, buffer.basePtr, range.end - range.begin, write);
    }
}

} // namespace

namespace cvcuda::priv {

void AlphaComposite::operator()(cudaStream_t stream, const nvcv::Tensor &background, const nvcv::Tensor &foreground,
                                const nvcv::Tensor &out) const
{
    CVCUDA_NVTX_RANGE("cvcuda::AlphaComposite");
    const auto bg     = RequireCudaTensor(background, "background");
    const auto fg     = RequireCudaTensor(foreground, "foreground");
    const auto dst    = RequireCudaTensor(out, "output");
    const auto layout = bg->layout();
    Require(layout == nvcv::TENSOR_HWC || layout == nvcv::TENSOR_NHWC || layout == nvcv::TENSOR_CHW
                || layout == nvcv::TENSOR_NCHW,
            "Unsupported AlphaComposite tensor layout");
    Require(bg->dtype() == nvcv::TYPE_U8 && fg->dtype() == bg->dtype() && dst->dtype() == bg->dtype()
                && fg->layout() == layout && dst->layout() == layout && fg->shape() == bg->shape()
                && dst->shape() == bg->shape(),
            "AlphaComposite requires identical U8 tensor shapes and layouts");
    const auto bgAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*bg);
    const auto fgAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*fg);
    const auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dst);
    Require(bgAccess && fgAccess && dstAccess, "Invalid AlphaComposite image tensor");
    const int channels = bgAccess->numChannels();
    Require((channels == 2 || channels == 4) && bgAccess->numSamples() <= 65535,
            "AlphaComposite requires LA/RGBA tensors with at most 65535 samples");
    Require(bgAccess->numRows() <= 65535 * kBlockHeight, "AlphaComposite image height must not exceed 524280");
    std::vector<Span> spans;
    AddTensorSpan(spans, *bg, false);
    AddTensorSpan(spans, *fg, false);
    AddTensorSpan(spans, *dst, true);
    CheckOverlap(spans);
    ConstTensorWrap bgWrap{bg->basePtr(), bgAccess->sampleStride(), bgAccess->rowStride(), bgAccess->colStride(),
                           bgAccess->chStride()};
    ConstTensorWrap fgWrap{fg->basePtr(), fgAccess->sampleStride(), fgAccess->rowStride(), fgAccess->colStride(),
                           fgAccess->chStride()};
    TensorWrap      dstWrap{dst->basePtr(), dstAccess->sampleStride(), dstAccess->rowStride(), dstAccess->colStride(),
                       dstAccess->chStride()};
    const dim3      block{32, kBlockHeight};
    const dim3      grid{static_cast<unsigned>((bgAccess->numCols() - 1) / 32 + 1),
                    static_cast<unsigned>((bgAccess->numRows() - 1) / kBlockHeight + 1),
                    static_cast<unsigned>(bgAccess->numSamples())};
    AlphaCompositeKernel<<<grid, block, 0, stream>>>(bgWrap, fgWrap, dstWrap, channels, bgAccess->numCols(),
                                                     bgAccess->numRows(), false);
    NVCV_CHECK_THROW(cudaGetLastError());
}

void AlphaComposite::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                                const nvcv::ImageBatchVarShape &foreground, const nvcv::ImageBatchVarShape &out) const
{
    CVCUDA_NVTX_RANGE("cvcuda::AlphaComposite");
    const int count = background.numImages();
    Require(count == foreground.numImages() && count == out.numImages() && count <= 65535,
            "AlphaComposite batch counts must match and fit grid.z");
    if (count == 0)
        return;
    const auto format = background.uniqueFormat();
    Require(format && foreground.uniqueFormat() == format && out.uniqueFormat() == format,
            "AlphaComposite requires identical uniform image formats");
    ValidateFormat(format);
    const auto size = background.maxSize();
    Require(size.h <= 65535 * kBlockHeight, "AlphaComposite image height must not exceed 524280");
    std::vector<Span> spans;
    for (int sample = 0; sample < count; ++sample)
    {
        Require(
            background[sample].size() == foreground[sample].size() && background[sample].size() == out[sample].size(),
            "AlphaComposite image sizes must match");
        AddImageSpans(spans, background[sample], false);
        AddImageSpans(spans, foreground[sample], false);
        AddImageSpans(spans, out[sample], true);
    }
    CheckOverlap(spans);
    const auto                                  bg  = RequireCudaVarShape(background, stream, "background");
    const auto                                  fg  = RequireCudaVarShape(foreground, stream, "foreground");
    const auto                                  dst = RequireCudaVarShape(out, stream, "output");
    cuda::ImageBatchVarShapeWrap<const uint8_t> bgWrap{*bg};
    cuda::ImageBatchVarShapeWrap<const uint8_t> fgWrap{*fg};
    cuda::ImageBatchVarShapeWrap<uint8_t>       dstWrap{*dst};
    const dim3                                  block{32, kBlockHeight};
    const dim3                                  grid{static_cast<unsigned>((size.w - 1) / 32 + 1),
                    static_cast<unsigned>((size.h - 1) / kBlockHeight + 1), static_cast<unsigned>(count)};
    AlphaCompositeKernel<<<grid, block, 0, stream>>>(bgWrap, fgWrap, dstWrap, format.numChannels(), size.w, size.h,
                                                     format.numPlanes() > 1);
    NVCV_CHECK_THROW(cudaGetLastError());
}

} // namespace cvcuda::priv

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Nvtx.hpp"
#include "OpPaste.hpp"
#include "TensorAccessValidation.hpp"

#include <cvcuda/cuda_tools/ImageBatchVarShapeWrap.hpp>
#include <cvcuda/cuda_tools/TensorWrap.hpp>
#include <nvcv/util/CheckError.hpp>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

namespace cuda = nvcv::cuda;

namespace {

using ConstTensorWrap      = cuda::TensorWrap<const uint8_t, -1, -1, -1, -1>;
using TensorWrap           = cuda::TensorWrap<uint8_t, -1, -1, -1, -1>;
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
    Require(begin && size <= std::numeric_limits<uintptr_t>::max() - begin, "Paste storage range overflows");
    spans.push_back({begin, begin + size, write});
}

inline void CheckOverlap(std::vector<Span> &spans)
{
    std::sort(spans.begin(), spans.end(), [](const Span &left, const Span &right) { return left.begin < right.begin; });
    uintptr_t readEnd = 0, writeEnd = 0;
    for (const auto &span : spans)
    {
        Require(span.begin >= writeEnd && (!span.write || span.begin >= readEnd),
                "Paste output must not overlap source, mask, other output or a nonidentical background");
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
        const auto extent = data.shape(axis), stride = data.stride(axis);
        Require(extent > 0 && extent <= std::numeric_limits<int>::max(), "Paste dimensions must fit positive int32");
        if (extent == 1)
            continue;
        Require(stride > 0 && static_cast<uint64_t>(stride) >= size
                    && static_cast<uint64_t>(extent - 1)
                           <= (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - size) / stride,
                "Paste tensor strides must address disjoint elements without overflow");
        size += static_cast<uint64_t>(extent - 1) * stride;
    }
    AddSpan(spans, data.basePtr(), size, write);
}

inline bool Identical(const nvcv::TensorDataStridedCuda &left, const nvcv::TensorDataStridedCuda &right)
{
    if (left.basePtr() != right.basePtr())
        return false;
    for (int axis = 0; axis < left.rank(); ++axis)
        if (left.stride(axis) != right.stride(axis))
            return false;
    return true;
}

inline void ValidateBoxes(const NVCVRectI *boxes, int count, int samples)
{
    Require(count >= 0 && ((count == 0 && !boxes) || (boxes && (count == 1 || count == samples))),
            "Paste box count must be 0, 1 or the batch size, with a matching host pointer");
    for (int index = 0; index < count; ++index)
    {
        const auto   &box    = boxes[index];
        const int64_t right  = static_cast<int64_t>(box.x) + box.width;
        const int64_t bottom = static_cast<int64_t>(box.y) + box.height;
        Require(box.width >= 0 && box.height >= 0 && right <= std::numeric_limits<int>::max()
                    && bottom <= std::numeric_limits<int>::max(),
                "Paste rectangle sizes/endpoints are invalid");
    }
}

inline NVCVRectI GetBox(const NVCVRectI *boxes, int count, int sample, nvcv::Size2D background, nvcv::Size2D source,
                        bool hasSource)
{
    if (count)
        return boxes[count == 1 ? 0 : sample];
    const auto size = hasSource ? source : background;
    return {0, 0, size.w, size.h};
}

inline void ValidateSizes(NVCVRectI box, nvcv::Size2D background, nvcv::Size2D source, nvcv::Size2D mask,
                          nvcv::Size2D out, bool hasSource, bool hasMask)
{
    Require(background == out && background.h <= 65535 * kBlockHeight, "Paste output size/height is invalid");
    Require(!hasSource || (source.w == box.width && source.h == box.height),
            "Paste image rectangle must match source size");
    Require(!hasMask || (mask.w == box.width && mask.h == box.height), "Paste mask must match rectangle size");
}

inline ConstTensorWrap Wrap(const nvcv::TensorDataStridedCuda &data)
{
    const auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(data);
    cvcuda::priv::RequireImageAccess(access, "Paste input");
    return ConstTensorWrap{data.basePtr(), access->sampleStride(), access->rowStride(), access->colStride(),
                           access->chStride()};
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

template<int Channels, class SrcWrap, class DstWrap>
__global__ void PasteKernel(SrcWrap background, SrcWrap source, SrcWrap mask, DstWrap out, NVCVRectI box, int width,
                            int height, int channels, int maskChannels, bool planar, bool maskPlanar, bool hasSource,
                            bool hasMask, bool defaultBox, uchar4 color, int firstSample)
{
    constexpr int  pixelGroups = Channels == 1 ? 2 : 1;
    const unsigned firstCol    = blockIdx.x * blockDim.x * pixelGroups + threadIdx.x;
    const int      row         = blockIdx.y * blockDim.y + threadIdx.y;
    const int      sample      = firstSample + blockIdx.z;
    if constexpr (!std::is_same_v<SrcWrap, ConstTensorWrap>)
    {
        width  = out.width(sample);
        height = out.height(sample);
        if (defaultBox)
            box = {0, 0, hasSource ? source.width(sample) : width, hasSource ? source.height(sample) : height};
    }
    if (row >= height)
        return;
#pragma unroll
    for (int group = 0; group < pixelGroups; ++group)
    {
        const unsigned groupCol = firstCol + group * blockDim.x;
        if (groupCol >= static_cast<unsigned>(width))
            break;
        const int      col       = static_cast<int>(groupCol);
        const uint32_t sourceCol = static_cast<uint32_t>(col) - static_cast<uint32_t>(box.x);
        const uint32_t sourceRow = static_cast<uint32_t>(row) - static_cast<uint32_t>(box.y);
        const bool     inside
            = sourceCol < static_cast<uint32_t>(box.width) && sourceRow < static_cast<uint32_t>(box.height);
        const uint32_t coverage
            = inside ? (hasMask ? *Pixel(mask, sample, sourceRow, sourceCol, maskChannels - 1, maskChannels, maskPlanar)
                                : 255)
                     : 0;
        const uint8_t fill[4] = {color.x, color.y, color.z, color.w};
        if constexpr (Channels != 0)
            channels = Channels;
#pragma unroll
        for (int channel = 0; channel < 4; ++channel)
        {
            if (channel < channels)
            {
                const uint32_t bg    = *Pixel(background, sample, row, col, channel, channels, planar);
                uint32_t       value = bg;
                if (coverage)
                {
                    const uint32_t src     = hasSource
                                               ? *Pixel(source, sample, sourceRow, sourceCol, channel, channels, planar)
                                               : fill[channel];
                    const uint32_t rounded = bg * (255 - coverage) + src * coverage + 128;
                    if constexpr (Channels != 0 && std::is_same_v<SrcWrap, ConstTensorWrap>)
                        value = hasMask ? (rounded + (rounded >> 8)) >> 8 : src;
                    else
                        value = (rounded + (rounded >> 8)) >> 8;
                }
                *Pixel(out, sample, row, col, channel, channels, planar) = value;
            }
        }
    }
}

template<class SrcWrap, class DstWrap>
void Launch(cudaStream_t stream, SrcWrap background, SrcWrap source, SrcWrap mask, DstWrap out, const NVCVRectI *boxes,
            int boxCount, NVCVRectI defaultRect, nvcv::Size2D size, int samples, int channels, int maskChannels,
            bool planar, bool maskPlanar, bool hasSource, bool hasMask, uchar4 color)
{
    const dim3 block{32, kBlockHeight};
    const int  pixelGroups = std::is_same_v<SrcWrap, ConstTensorWrap> && channels == 1 && !hasMask ? 2 : 1;
    const bool perSample   = boxCount > 1;
    for (int index = 0; index < (perSample ? samples : 1); ++index)
    {
        const auto box = boxCount ? boxes[perSample ? index : 0] : defaultRect;
        const dim3 grid{static_cast<unsigned>((size.w - 1) / (32 * pixelGroups) + 1),
                        static_cast<unsigned>((size.h - 1) / kBlockHeight + 1),
                        static_cast<unsigned>(perSample ? 1 : samples)};
        const auto launch = [&](auto channelCount)
        {
            PasteKernel<decltype(channelCount)::value>
                <<<grid, block, 0, stream>>>(background, source, mask, out, box, size.w, size.h, channels, maskChannels,
                                             planar, maskPlanar, hasSource, hasMask, boxCount == 0, color, index);
        };
        if constexpr (std::is_same_v<SrcWrap, ConstTensorWrap>)
        {
            if (pixelGroups == 2)
            {
                launch(std::integral_constant<int, 1>{});
                NVCV_CHECK_THROW(cudaGetLastError());
                continue;
            }
        }
        switch (channels)
        {
        case 3:
            launch(std::integral_constant<int, 3>{});
            break;
        case 4:
            launch(std::integral_constant<int, 4>{});
            break;
        default:
            launch(std::integral_constant<int, 0>{});
            break;
        }
        NVCV_CHECK_THROW(cudaGetLastError());
    }
}

inline void ValidateFormat(nvcv::ImageFormat format, bool mask)
{
    const int            channels = format.numChannels(), planes = format.numPlanes();
    const auto           swizzle = format.swizzle();
    NVCVExtraChannelInfo extra{};
    format.extraChannelInfo(&extra);
    const bool gray
        = channels == 1
       && (format.colorModel() == nvcv::ColorModel::UNDEFINED || format.colorModel() == nvcv::ColorModel::RGB);
    const bool la  = channels == 2 && swizzle == nvcv::Swizzle::S_XXXY;
    const bool rgb = channels == 3
                  && (swizzle == nvcv::Swizzle::S_XYZ1 || swizzle == nvcv::Swizzle::S_ZYX1
                      || swizzle == nvcv::Swizzle::S_XYZ0 || swizzle == nvcv::Swizzle::S_ZYX0);
    const bool rgba = channels == 4 && (swizzle == nvcv::Swizzle::S_XYZW || swizzle == nvcv::Swizzle::S_ZYXW);
    Require(extra.numChannels == 0 && (planes == 1 || planes == channels)
                && (gray || (format.colorModel() == nvcv::ColorModel::RGB && (la || rgba || (!mask && rgb))))
                && (!(la || rgba) || format.alphaType() == nvcv::AlphaType::UNASSOCIATED),
            "Paste requires U8 L, LA, RGB/BGR or straight RGBA/BGRA formats; masks require L/LA/RGBA");
    for (int plane = 0; plane < planes; ++plane)
    {
        const auto type          = format.planeDataType(plane);
        const int  planeChannels = planes == 1 ? channels : 1;
        Require(type.numChannels() == planeChannels && format.planePixelStrideBytes(plane) == planeChannels,
                "Paste planes must contain packed U8 samples");
        for (int channel = 0; channel < planeChannels; ++channel)
            Require(type.channelType(channel) == nvcv::TYPE_U8, "Paste only supports U8");
    }
}

inline bool Identical(const nvcv::ImageDataStridedCuda &left, const nvcv::ImageDataStridedCuda &right)
{
    for (int plane = 0; plane < left.numPlanes(); ++plane)
        if (left.plane(plane).basePtr != right.plane(plane).basePtr
            || left.plane(plane).rowStride != right.plane(plane).rowStride)
            return false;
    return true;
}

inline void AddImageSpans(std::vector<Span> &spans, const nvcv::Image &image, bool write)
{
    const auto data = image.exportData<nvcv::ImageDataStridedCuda>();
    Require(static_cast<bool>(data), "Paste images must be CUDA pitch-linear");
    Require(data->numPlanes() == image.format().numPlanes(), "Paste image planes must match their format");
    for (int plane = 0; plane < data->numPlanes(); ++plane)
    {
        const auto   &buffer   = data->plane(plane);
        const int64_t rowBytes = static_cast<int64_t>(buffer.width) * image.format().planePixelStrideBytes(plane);
        Require(buffer.width == image.size().w && buffer.height == image.size().h && buffer.rowStride >= rowBytes
                    && buffer.height > 0 && buffer.width > 0
                    && static_cast<uint64_t>(buffer.height - 1) <= static_cast<uint64_t>(
                           (std::numeric_limits<int64_t>::max() - rowBytes) / buffer.rowStride),
                "Paste image plane dimensions/strides are invalid");
        AddSpan(spans, buffer.basePtr, (buffer.height - 1) * buffer.rowStride + rowBytes, write);
    }
}

} // namespace

namespace cvcuda::priv {

void Paste::operator()(cudaStream_t stream, const nvcv::Tensor &background, const nvcv::Tensor &source,
                       const nvcv::Tensor &mask, const nvcv::Tensor &out, const NVCVRectI *boxes, int32_t boxCount,
                       uchar4 color) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Paste");
    const auto bg     = RequireCudaTensor(background, "background");
    const auto dst    = RequireCudaTensor(out, "output");
    const auto layout = bg->layout();
    Require((layout == nvcv::TENSOR_HWC || layout == nvcv::TENSOR_NHWC || layout == nvcv::TENSOR_CHW
             || layout == nvcv::TENSOR_NCHW)
                && bg->dtype() == nvcv::TYPE_U8 && dst->dtype() == bg->dtype() && dst->layout() == layout
                && dst->shape() == bg->shape(),
            "Paste needs matching U8 canvases/layouts");
    const auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*bg);
    RequireImageAccess(access, "background");
    const int channels = access->numChannels(), samples = access->numSamples();
    Require(channels >= 1 && channels <= 4 && samples >= 1 && samples <= 65535, "Paste channels/batch size invalid");
    ValidateBoxes(boxes, boxCount, samples);
    std::vector<Span> spans;
    const bool        alias = Identical(*bg, *dst);
    if (!alias)
        AddTensorSpan(spans, *bg, false);
    AddTensorSpan(spans, *dst, true);
    ConstTensorWrap srcWrap{}, maskWrap{};
    nvcv::Size2D    srcSize{}, maskSize{};
    int             maskChannels = 0;
    for (int operand = 0; operand < 2; ++operand)
    {
        const auto &tensor = operand == 0 ? source : mask;
        if (!tensor.handle())
            continue;
        const auto data  = RequireCudaTensor(tensor, operand == 0 ? "source" : "mask");
        const auto input = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
        RequireImageAccess(input, "Paste operand");
        Require(data->dtype() == bg->dtype() && data->layout() == layout && input->numSamples() == samples,
                "Paste source/mask dtype, layout and batch count must match background");
        AddTensorSpan(spans, *data, false);
        if (operand == 0)
        {
            Require(input->numChannels() == channels, "Paste source channels must match background");
            srcWrap = Wrap(*data);
            srcSize = nvcv::Size2D{static_cast<int>(input->numCols()), static_cast<int>(input->numRows())};
        }
        else
        {
            maskChannels = input->numChannels();
            Require(maskChannels == 1 || maskChannels == 2 || maskChannels == 4,
                    "Paste mask channels must be 1, 2 or 4");
            maskWrap = Wrap(*data);
            maskSize = nvcv::Size2D{static_cast<int>(input->numCols()), static_cast<int>(input->numRows())};
        }
    }
    const nvcv::Size2D size{static_cast<int>(access->numCols()), static_cast<int>(access->numRows())};
    for (int sample = 0; sample < samples; ++sample)
        ValidateSizes(GetBox(boxes, boxCount, sample, size, srcSize, source.handle()), size, srcSize, maskSize, size,
                      source.handle(), mask.handle());
    CheckOverlap(spans);
    const auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dst);
    TensorWrap dstWrap{dst->basePtr(), dstAccess->sampleStride(), dstAccess->rowStride(), dstAccess->colStride(),
                       dstAccess->chStride()};
    Launch(stream, Wrap(*bg), srcWrap, maskWrap, dstWrap, boxes, boxCount,
           GetBox(nullptr, 0, 0, size, srcSize, source.handle()), size, samples, channels, maskChannels, false, false,
           source.handle(), mask.handle(), color);
}

void Paste::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                       const nvcv::ImageBatchVarShape &source, const nvcv::ImageBatchVarShape &mask,
                       const nvcv::ImageBatchVarShape &out, const NVCVRectI *boxes, int32_t boxCount,
                       uchar4 color) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Paste");
    const int samples = background.numImages();
    Require(samples <= 65535 && out.numImages() == samples && (!source.handle() || source.numImages() == samples)
                && (!mask.handle() || mask.numImages() == samples),
            "Paste image batch counts must match");
    ValidateBoxes(boxes, boxCount, samples);
    if (!samples)
        return;
    const auto format = background.uniqueFormat();
    Require(format && out.uniqueFormat() == format && (!source.handle() || source.uniqueFormat() == format),
            "Paste requires matching uniform background/source/output formats");
    ValidateFormat(format, false);
    const auto maskFormat = mask.handle() ? mask.uniqueFormat() : nvcv::FMT_NONE;
    if (mask.handle())
        ValidateFormat(maskFormat, true);
    std::vector<Span> spans;
    for (int sample = 0; sample < samples; ++sample)
    {
        const auto bg = background[sample], dst = out[sample];
        const auto bgData  = bg.exportData<nvcv::ImageDataStridedCuda>();
        const auto dstData = dst.exportData<nvcv::ImageDataStridedCuda>();
        Require(bgData && dstData, "Paste images must be CUDA pitch-linear");
        Require(bgData->numPlanes() == format.numPlanes() && dstData->numPlanes() == format.numPlanes(),
                "Paste canvas planes must match their format");
        const nvcv::Size2D srcSize  = source.handle() ? source[sample].size() : nvcv::Size2D{};
        const nvcv::Size2D maskSize = mask.handle() ? mask[sample].size() : nvcv::Size2D{};
        ValidateSizes(GetBox(boxes, boxCount, sample, bg.size(), srcSize, source.handle()), bg.size(), srcSize,
                      maskSize, dst.size(), source.handle(), mask.handle());
        if (!Identical(*bgData, *dstData))
            AddImageSpans(spans, bg, false);
        AddImageSpans(spans, dst, true);
        if (source.handle())
            AddImageSpans(spans, source[sample], false);
        if (mask.handle())
            AddImageSpans(spans, mask[sample], false);
    }
    CheckOverlap(spans);
    const auto                                  bg  = RequireCudaVarShape(background, stream, "background");
    const auto                                  dst = RequireCudaVarShape(out, stream, "output");
    cuda::ImageBatchVarShapeWrap<const uint8_t> srcWrap{}, maskWrap{};
    if (source.handle())
        srcWrap = cuda::ImageBatchVarShapeWrap<const uint8_t>{*RequireCudaVarShape(source, stream, "source")};
    if (mask.handle())
        maskWrap = cuda::ImageBatchVarShapeWrap<const uint8_t>{*RequireCudaVarShape(mask, stream, "mask")};
    Launch(stream, cuda::ImageBatchVarShapeWrap<const uint8_t>{*bg}, srcWrap, maskWrap,
           cuda::ImageBatchVarShapeWrap<uint8_t>{*dst}, boxes, boxCount, {}, background.maxSize(), samples,
           format.numChannels(), mask.handle() ? maskFormat.numChannels() : 0, format.numPlanes() > 1,
           mask.handle() && maskFormat.numPlanes() > 1, source.handle(), mask.handle(), color);
}

} // namespace cvcuda::priv

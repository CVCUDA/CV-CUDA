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

#include "Image.hpp"

#include "../NvtxRange.hpp"
#include "BufferAllocator.hpp"
#include "Cache.hpp"
#include "CastUtils.hpp"
#include "DataType.hpp"
#include "ImageFormat.hpp"
#include "Stream.hpp"

#include <common/Assert.hpp>
#include <common/Binding.hpp>
#include <common/CheckError.hpp>
#include <common/PyUtil.hpp>
#include <common/String.hpp>
#include <dlpack/dlpack.h>
#include <nvcv/TensorLayout.hpp>
#include <nvcv/TensorShapeInfo.hpp>

#include <array>
#include <stdexcept>

namespace nvcvpy::priv {

bool Image::Key::doIsCompatible(const IKey &ithat) const
{
    auto &that = static_cast<const Key &>(ithat);

    // Wrapper key's all compare equal, are they can't be used
    // and whenever we query the cache for wrappers, we really
    // want to get them all (as long as they aren't being used).
    if (m_isWrapper && that.m_isWrapper)
    {
        return true;
    }
    else if (m_isWrapper || that.m_isWrapper) // xor
    {
        return false;
    }
    else
    {
        return m_format == that.m_format;
    }
}

size_t Image::Key::doGetHash() const
{
    if (m_isWrapper)
    {
        return 0; // all wrappers are equal wrt. the cache
    }
    else
    {
        using util::ComputeHash;
        return ComputeHash(m_format);
    }
}

Image::Key::Key(const nvcv::Image::Requirements &reqs)
    : m_format(reqs.format)
    , m_numPlanes(m_format.numPlanes())
    , m_isWrapper(false)
{
    setDescriptor(reqs);
}

bool Image::Key::matchesDescriptor(const Key &requested) const noexcept
{
    return m_size == requested.m_size
        && std::equal(m_rowStrides.begin(), m_rowStrides.begin() + m_numPlanes, requested.m_rowStrides.begin());
}

void Image::Key::setDescriptor(const nvcv::Image::Requirements &reqs) noexcept
{
    m_size       = {reqs.width, reqs.height};
    m_alignBytes = reqs.alignBytes;
    std::copy_n(reqs.planeRowStride, m_numPlanes, m_rowStrides.begin());
}

namespace {

class ImageError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct BufferImageInfo
{
    int            numPlanes;
    nvcv::Size2D   size;
    int            numChannels;
    bool           isChannelLast;
    int64_t        planeStride;
    int64_t        rowStride;
    nvcv::DataType dtype;
    NVCVByte      *data;
};

struct BufferTensorInfo
{
    std::array<ssize_t, 4> shape;
    std::array<ssize_t, 4> strides;
    nvcv::TensorLayout     layout;
};

nvcv::TensorLayout SelectBufferLayout(const nvcv::ImageFormat &fmt, size_t plane, ssize_t channels)
{
    if (fmt != nvcv::FMT_NONE)
    {
        return fmt.planeNumChannels(static_cast<int>(plane)) == channels ? nvcv::TENSOR_NHWC : nvcv::TENSOR_NCHW;
    }

    return channels <= 4 ? nvcv::TENSOR_NHWC : nvcv::TENSOR_NCHW;
}

BufferTensorInfo MakeBufferTensorInfo(const DLTensor &tensor, const nvcv::ImageFormat &fmt, size_t plane,
                                      int elemStrideBytes)
{
    BufferTensorInfo info{};

    switch (tensor.ndim)
    {
    case 1:
        info.layout     = nvcv::TENSOR_NCHW;
        info.shape      = {1, 1, 1, tensor.shape[0]};
        info.strides[0] = tensor.strides[0] * elemStrideBytes;
        info.strides[1] = info.strides[0];
        info.strides[2] = info.strides[0];
        info.strides[3] = info.strides[0];
        break;

    case 2:
        info.layout     = nvcv::TENSOR_NCHW;
        info.shape      = {1, 1, tensor.shape[0], tensor.shape[1]};
        info.strides[0] = tensor.shape[0] * tensor.strides[0] * elemStrideBytes;
        info.strides[1] = info.strides[0];
        info.strides[2] = tensor.strides[0] * elemStrideBytes;
        info.strides[3] = tensor.strides[1] * elemStrideBytes;
        break;

    case 3:
    case 4:
        info.shape[0] = tensor.ndim == 3 ? 1 : tensor.shape[tensor.ndim - 4];
        info.shape[1] = tensor.shape[tensor.ndim - 3];
        info.shape[2] = tensor.shape[tensor.ndim - 2];
        info.shape[3] = tensor.shape[tensor.ndim - 1];
        info.layout   = SelectBufferLayout(fmt, plane, info.shape[3]);

        info.strides[1] = tensor.strides[tensor.ndim - 3] * elemStrideBytes;
        info.strides[2] = tensor.strides[tensor.ndim - 2] * elemStrideBytes;
        info.strides[3] = tensor.strides[tensor.ndim - 1] * elemStrideBytes;
        info.strides[0] = tensor.ndim == 3 ? info.shape[1] * info.strides[1] : tensor.strides[tensor.ndim - 4];
        break;

    default:
        throw std::invalid_argument(
            util::ConcatString("Number of buffer dimensions must be between 1 and 4, not ", tensor.ndim));
    }

    return info;
}

void ValidateBufferStrides(const BufferTensorInfo &bufferInfo, int elemStrideBytes,
                           const nvcv::TensorShapeInfoImagePlanar &infoShape)
{
    const auto &strides = bufferInfo.strides;
    if (strides[0] <= 0 || strides[1] <= 0 || strides[2] <= 0)
    {
        throw std::invalid_argument("Buffer strides must be all >= 1");
    }

    const auto &infoLayout = infoShape.infoLayout();

    if (strides[3] != elemStrideBytes)
    {
        throw std::invalid_argument(
            util::ConcatString("Fastest changing dimension must be packed, i.e., have stride equal to ",
                               elemStrideBytes, " byte(s), not ", strides[3]));
    }

    ssize_t packedRowStride = static_cast<ssize_t>(elemStrideBytes) * infoShape.numCols();
    if (ssize_t rowStride = strides[infoLayout.idxHeight()];
        !infoLayout.isChannelLast() && rowStride != packedRowStride)
    {
        throw std::invalid_argument(util::ConcatString("Image row must packed, i.e., have stride equal to ",
                                                       packedRowStride, " byte(s), not ", rowStride));
    }
}

BufferImageInfo MakeBufferImageInfo(const DLTensor &tensor, const nvcv::ImageFormat &fmt, size_t plane)
{
    int  elemStrideBytes = (tensor.dtype.bits * tensor.dtype.lanes + 7) / 8;
    auto tensorInfo      = MakeBufferTensorInfo(tensor, fmt, plane, elemStrideBytes);

    auto infoShape = nvcv::TensorShapeInfoImagePlanar::Create(
        nvcv::TensorShape(tensorInfo.shape.data(), tensorInfo.shape.size(), tensorInfo.layout));
    NVCV_ASSERT(infoShape);

    ValidateBufferStrides(tensorInfo, elemStrideBytes, *infoShape);

    const auto &infoLayout = infoShape->infoLayout();

    BufferImageInfo bufferInfo;
    bufferInfo.isChannelLast = infoLayout.isChannelLast();
    bufferInfo.numPlanes
        = bufferInfo.isChannelLast ? static_cast<int>(infoShape->numSamples()) : infoShape->numChannels();
    bufferInfo.numChannels = infoShape->numChannels();
    bufferInfo.size        = infoShape->size();
    bufferInfo.planeStride
        = tensorInfo.strides[bufferInfo.isChannelLast ? infoLayout.idxSample() : infoLayout.idxChannel()];
    bufferInfo.rowStride = tensorInfo.strides[infoLayout.idxHeight()];
    bufferInfo.dtype     = ToNVCVDataType(tensor.dtype);
    bufferInfo.data      = static_cast<NVCVByte *>(tensor.data);
    return bufferInfo;
}

std::vector<BufferImageInfo> ExtractBufferImageInfo(const std::vector<DLPackTensor> &tensorList,
                                                    const nvcv::ImageFormat         &fmt)
{
    std::vector<BufferImageInfo> bufferInfoList;
    int                          curChannel = 0;

    for (size_t p = 0; p < tensorList.size(); ++p)
    {
        const DLTensor &tensor  = *tensorList[p];
        auto            bufInfo = MakeBufferImageInfo(tensor, fmt, p);

        curChannel += bufInfo.numPlanes * bufInfo.numChannels;
        if (curChannel > 4)
        {
            throw std::invalid_argument("Number of channels specified in a buffers must be <= 4");
        }

        NVCV_ASSERT(bufInfo.numPlanes <= 4);
        NVCV_ASSERT(bufInfo.numChannels <= 4);
        bufferInfoList.push_back(bufInfo);
    }

    return bufferInfoList;
}

nvcv::DataType MakePackedType(nvcv::DataType dtype, int numChannels)
{
    if (dtype.numChannels() == numChannels)
    {
        return dtype;
    }
    else
    {
        NVCV_ASSERT(2 <= numChannels && numChannels <= 4);

        nvcv::PackingParams pp = GetParams(dtype.packing());

        switch (numChannels)
        {
        case 2:
            pp.swizzle = nvcv::Swizzle::S_XY00;
            break;
        case 3:
            pp.swizzle = nvcv::Swizzle::S_XYZ0;
            break;
        case 4:
            pp.swizzle = nvcv::Swizzle::S_XYZW;
            break;
        default:
            break;
        }
        pp.byteOrder = nvcv::ByteOrder::MSB;
        for (int i = 1; i < numChannels; ++i)
        {
            pp.bits[i] = pp.bits[0];
        }

        nvcv::Packing newPacking = MakePacking(pp);
        return nvcv::DataType{dtype.dataKind(), newPacking};
    }
}

nvcv::ImageFormat InferImageFormat(const std::vector<nvcv::DataType> &planePixTypes)
{
    if (planePixTypes.empty())
    {
        return nvcv::FMT_NONE;
    }

    static_assert(NVCV_PACKING_0 == 0, "Invalid 0 packing value");
    NVCV_ASSERT(planePixTypes.size() <= 4);

    std::array<nvcv::Packing, 4> packing = {nvcv::Packing::NONE};

    int numChannels = 0;

    for (size_t p = 0; p < planePixTypes.size(); ++p)
    {
        packing[p] = planePixTypes[p].packing();
        numChannels += planePixTypes[p].numChannels();

        if (planePixTypes[p].dataKind() != planePixTypes[0].dataKind())
        {
            throw std::invalid_argument("Planes must all have the same data type");
        }
    }

    nvcv::DataKind dataKind = planePixTypes[0].dataKind();

    auto numPlanes = static_cast<int>(planePixTypes.size());

    // Planar or packed?
    if (numPlanes == 1 || numChannels == numPlanes)
    {
        static const std::array<nvcv::ImageFormat, 4> baseFormatList
            = {nvcv::FMT_U8, nvcv::FMT_2F32, nvcv::FMT_RGB8, nvcv::FMT_RGBA8};

        // Validate array index to prevent buffer overrun
        if (numChannels < 1 || numChannels > 4)
        {
            throw std::invalid_argument(
                util::ConcatString("Invalid number of channels ", numChannels, ", must be between 1 and 4"));
        }

        nvcv::ImageFormat baseFormat = baseFormatList[numChannels - 1];

        nvcv::ColorModel model = baseFormat.colorModel();
        switch (model)
        {
        case nvcv::ColorModel::YCbCr:
            return nvcv::ImageFormat(baseFormat.colorSpec(), baseFormat.chromaSubsampling(), baseFormat.memLayout(),
                                     dataKind, baseFormat.swizzle(), packing[0], packing[1], packing[2], packing[3]);

        case nvcv::ColorModel::UNDEFINED:
            return nvcv::ImageFormat(baseFormat.memLayout(), dataKind, baseFormat.swizzle(), packing[0], packing[1],
                                     packing[2], packing[3]);
        case nvcv::ColorModel::RAW:
            return nvcv::ImageFormat(baseFormat.rawPattern(), baseFormat.memLayout(), dataKind, baseFormat.swizzle(),
                                     packing[0], packing[1], packing[2], packing[3]);
        default:
            return nvcv::ImageFormat(model, baseFormat.colorSpec(), baseFormat.memLayout(), dataKind,
                                     baseFormat.swizzle(), packing[0], packing[1], packing[2], packing[3]);
        }
    }
    // semi-planar, NV12-like?
    // REVISIT: this test is too fragile, must improve
    else if (numPlanes == 2 && numChannels == 3)
    {
        return nvcv::FMT_NV12_ER.dataKind(dataKind).swizzleAndPacking(nvcv::Swizzle::S_XYZ0, packing[0], packing[1],
                                                                      packing[2], packing[3]);
    }
    // Or else, we'll consider it as representing a non-color format
    else
    {
        // clang-format off
        nvcv::Swizzle sw = MakeSwizzle(numChannels >= 1 ? nvcv::Channel::X : nvcv::Channel::NONE,
                                     numChannels >= 2 ? nvcv::Channel::Y : nvcv::Channel::NONE,
                                     numChannels >= 3 ? nvcv::Channel::Z : nvcv::Channel::NONE,
                                     numChannels >= 4 ? nvcv::Channel::W : nvcv::Channel::NONE);
        // clang-format on

        return nvcv::FMT_U8.dataKind(dataKind).swizzleAndPacking(sw, packing[0], packing[1], packing[2], packing[3]);
    }
}

void FillNVCVImageBufferStrided(NVCVImageData &imgData, const std::vector<DLPackTensor> &infos, nvcv::ImageFormat fmt)
{
    // If user passes an image format, we must check if the given buffers are consistent with it.
    // Otherwise, we need to infer the image format from the given buffers.

    // Here's the plan:
    // 1. Loop through all buffers and infer its dimensions, number of channels and data type.
    //    In case of ambiguity in inferring data type for a buffer,
    //    - If available, use given image format for disambiguation
    //    - Otherwise, if number of channels in last dimension is <= 4, treat it as packed, or else it's planar
    // 2. Validate the data collected to see if it represents a real image format
    // 3. If available, compare the given image format with the inferred one, they're data layout must be the same.

    // Let the games begin.

    NVCVImageBufferStrided &dataStrided = imgData.buffer.strided;

    dataStrided = {}; // start anew

    std::vector<BufferImageInfo> bufferInfoList = ExtractBufferImageInfo(infos, fmt);
    std::vector<nvcv::DataType>  planeDataTypes;

    int curPlane = 0;
    for (const BufferImageInfo &b : bufferInfoList)
    {
        for (int p = 0; p < b.numPlanes; ++p, ++curPlane)
        {
            NVCV_ASSERT(curPlane <= 4);

            dataStrided.planes[curPlane].width     = b.size.w;
            dataStrided.planes[curPlane].height    = b.size.h;
            dataStrided.planes[curPlane].rowStride = static_cast<int32_t>(b.rowStride);
            dataStrided.planes[curPlane].basePtr   = b.data + b.planeStride * p;

            planeDataTypes.push_back(MakePackedType(b.dtype, b.isChannelLast ? b.numChannels : 1));
        }
    }
    dataStrided.numPlanes = curPlane;

    if (dataStrided.numPlanes == 0)
    {
        throw std::invalid_argument("Number of planes must be >= 1");
    }

    nvcv::ImageFormat inferredFormat = InferImageFormat(planeDataTypes);

    nvcv::ImageFormat finalFormat;

    // User explicitely specifies the image format?
    if (fmt != nvcv::FMT_NONE)
    {
        if (!HasSameDataLayout(fmt, inferredFormat))
        {
            throw std::invalid_argument(util::ConcatString("Format inferred from buffers ", inferredFormat,
                                                           " isn't compatible with given image format ", fmt));
        }
        finalFormat = fmt;
    }
    else
    {
        finalFormat = inferredFormat;
    }
    imgData.format = static_cast<NVCVImageFormat>(finalFormat);

    nvcv::Size2D imgSize = {dataStrided.planes[0].width, dataStrided.planes[0].height};

    // Now do a final check on the expected plane sizes according to the
    // format
    for (int p = 0; p < dataStrided.numPlanes; ++p)
    {
        nvcv::Size2D goldSize = finalFormat.planeSize(imgSize, p);
        nvcv::Size2D plSize{dataStrided.planes[p].width, dataStrided.planes[p].height};

        if (plSize.w != goldSize.w || plSize.h != goldSize.h)
        {
            throw std::invalid_argument(util::ConcatString(
                "Plane ", p, "'s size ", plSize.w, "x", plSize.h, " doesn't correspond to what's expected by ",
                (fmt == nvcv::FMT_NONE ? "inferred" : "given"), " format ", finalFormat, " of image with size ",
                imgSize.w, "x", imgSize.h));
        }
    }
}

nvcv::ImageDataStridedCuda CreateNVCVImageDataCuda(const std::vector<DLPackTensor> &infos, nvcv::ImageFormat fmt)
{
    NVCVImageData imgData;
    FillNVCVImageBufferStrided(imgData, infos, fmt);

    return nvcv::ImageDataStridedCuda(nvcv::ImageFormat{imgData.format}, imgData.buffer.strided);
}

nvcv::ImageDataStridedHost CreateNVCVImageDataHost(const std::vector<DLPackTensor> &infos, nvcv::ImageFormat fmt)
{
    NVCVImageData imgData;
    FillNVCVImageBufferStrided(imgData, infos, fmt);

    return nvcv::ImageDataStridedHost(nvcv::ImageFormat{imgData.format}, imgData.buffer.strided);
}

} // namespace

Image::Image(const nvcv::Image::Requirements &reqs)
    : m_buffer{AllocateBuffer(doComputeSizeInBytes(reqs))}
    , m_impl{reqs, CreateBufferAllocator(m_buffer)}
    , m_key{reqs}
    , m_size_inbytes{doComputeSizeInBytes(reqs)}
{
    bindSubmissionState();
}

Image::Image(std::vector<std::shared_ptr<ExternalBuffer>> bufs, const nvcv::ImageDataStridedCuda &imgData)
    : m_size_inbytes{doComputeSizeInBytes(NVCVImageRequirements())}
{
    m_wrapData.emplace();

    this->setWrapData(std::move(bufs), imgData);
}

int64_t Image::doComputeSizeInBytes(const NVCVImageRequirements &reqs)
{
    int64_t size_inbytes;
    util::CheckThrow(nvcvMemRequirementsCalcTotalSizeBytes(&(reqs.mem.cudaMem), &size_inbytes));
    return size_inbytes;
}

int64_t Image::GetSizeInBytes() const
{
    // m_size_inbytes == -1 indicates failure case and value has not been computed yet
    NVCV_ASSERT(m_size_inbytes != -1 && "Image has m_size_inbytes == -1, ie m_size_inbytes has not been correctly set");
    return m_size_inbytes;
}

RetainedMemory Image::retainedMemory() const
{
    return m_wrapData ? RetainedMemory{0, 1} : Container::retainedMemory();
}

bool Image::allowsCacheReuse(bool pendingRelease) const
{
    return !pendingRelease && m_impl.refCount() == 1;
}

std::shared_ptr<Image> Image::Create(const Size2D &size, nvcv::ImageFormat fmt, int rowAlign)
{
    const auto alignment = rowAlign == 0 ? nvcv::MemAlignment{} : nvcv::MemAlignment{}.rowAddr(rowAlign);
    const auto reqs      = nvcv::Image::CalcRequirements({size.width, size.height}, fmt, alignment);
    const Key  requested{reqs};
    const auto exact = [](const CacheItem &item, const IKey &requestedKey)
    {
        const auto &image = static_cast<const Image &>(*item.cachedResource());
        const auto &key   = static_cast<const Key &>(requestedKey);
        return image.m_key.matchesDescriptor(key)
            && reinterpret_cast<uintptr_t>(image.m_buffer->data.get()) % key.alignment() == 0;
    };
    if (auto item = Cache::Instance().fetchOne(requested, exact))
        return std::static_pointer_cast<Image>(item->acquireClaimedObject());

    std::optional<int64_t> requiredBytes;
    auto                   getRequiredBytes = [&requiredBytes, &reqs]
    {
        if (!requiredBytes.has_value())
            requiredBytes = doComputeSizeInBytes(reqs);
        return *requiredBytes;
    };
    auto fits = [&reqs, &getRequiredBytes](Resource &resource, bool pending)
    {
        const auto &image = static_cast<const Image &>(resource);
        return image.allowsCacheReuse(pending) && image.m_size_inbytes >= getRequiredBytes()
            && reinterpret_cast<uintptr_t>(image.m_buffer->data.get()) % reqs.alignBytes == 0;
    };
    auto smaller = [](const CacheItem &a, const CacheItem &b)
    {
        return a.GetSizeInBytes() < b.GetSizeInBytes();
    };
    if (auto item = Cache::Instance().fetchOne(requested, {}, nullptr, fits, getRequiredBytes, smaller))
    {
        auto image    = std::static_pointer_cast<Image>(item->acquireClaimedObject());
        auto impl     = nvcv::Image(reqs, CreateBufferAllocator(image->m_buffer));
        image->m_impl = std::move(impl);
        image->m_key.setDescriptor(reqs);
        return image;
    }

    std::shared_ptr<Image> img(new Image(reqs)); // NOSONAR: constructor is private.
    Cache::Instance().add(*img);
    return img;
}

std::shared_ptr<Image> Image::Zeros(const Size2D &size, nvcv::ImageFormat fmt, int rowAlign)
{
    auto img = Image::Create(size, fmt, rowAlign);

    auto data = *img->impl().exportData<nvcv::ImageDataStridedCuda>();

    for (int p = 0; p < data.numPlanes(); ++p)
    {
        const nvcv::ImagePlaneStrided &plane = data.plane(p);

        util::CheckThrow(cudaMemset2D(plane.basePtr, plane.rowStride, 0,
                                      static_cast<size_t>(plane.width) * data.format().planePixelStrideBytes(p),
                                      plane.height));
    }

    return img;
}

std::shared_ptr<Image> Image::WrapExternalBuffer(ExternalBuffer &buffer, nvcv::ImageFormat fmt)
{
    py::object obj = py::cast(buffer.shared_from_this());
    return WrapExternalBufferVector({std::move(obj)}, fmt);
}

// Seed the Image's Resource with the producer stream of its wrapping
// ExternalBuffer so the first cvcuda op reading the image inserts the
// necessary cross-stream wait (CAI v3 `stream` field honoring).
//
// For multi-plane buffers we conservatively seed from the first buffer that
// advertises a (non-synced) stream; common-case cupy/torch interop uses a
// single buffer so this captures the full producer-stream contract.
static void SeedImageFromBuffers(Image &img, const std::vector<std::shared_ptr<ExternalBuffer>> &bufs)
{
#ifdef NB_FREE_THREADED
    SubmissionStates states;
    for (const auto &buf : bufs)
    {
        if (!buf)
            continue;
        buf->seedSubmissionState();
        for (const auto &state : buf->submissionStates())
            if (std::find(states.begin(), states.end(), state) == states.end())
                states.push_back(state);
    }
    img.setSubmissionStates(std::move(states));
    img.setReadOnly(std::any_of(bufs.begin(), bufs.end(), [](const auto &buf) { return buf && buf->readOnly(); }));
    return;
#endif
    for (const auto &buf : bufs)
    {
        if (!buf || buf->producerIsSynced() || buf->producerStream() == nullptr)
        {
            continue;
        }
        int device = buf->producerDevice();
        if (device < 0)
        {
            util::CheckThrow(cudaGetDevice(&device));
        }
        img.seedLastStream(buf->producerStream(), device);
        return;
    }
}

std::vector<std::shared_ptr<Image>> Image::WrapExternalBufferMany(std::vector<std::shared_ptr<ExternalBuffer>> &buffers,
                                                                  nvcv::ImageFormat                             fmt)
{
    // This is the key of an image wrapper.
    // All image wrappers have the same key.
    Image::Key key;

    std::vector<std::shared_ptr<CacheItem>> items = Cache::Instance().fetch(key);

    std::vector<std::shared_ptr<Image>> out;
    out.reserve(buffers.size());

    for (const auto &buffer : buffers)
    {
        std::vector<std::shared_ptr<ExternalBuffer>> spBuffers;
        spBuffers.push_back(buffer);

        if (!spBuffers.back())
            throw ImageError("Input buffer doesn't provide cuda_array_interface or DLPack interfaces");

        std::vector<DLPackTensor> bufinfos;
        bufinfos.emplace_back(spBuffers[0]->dlTensor());
        nvcv::ImageDataStridedCuda imgData = CreateNVCVImageDataCuda(bufinfos, fmt);

        // None found?
        if (items.empty())
        {
            // Need to add wrappers into cache so that they don't get destroyed by
            // the cuda stream when they're last used, and python script isn't
            // holding a reference to them. If we don't do it, things might break.
            std::shared_ptr<Image> img(new Image(spBuffers, imgData)); // NOSONAR: constructor is private.
            SeedImageFromBuffers(*img, spBuffers);
            Cache::Instance().add(*img);
            out.push_back(img);
        }
        else
        {
            std::shared_ptr<Image> img = std::static_pointer_cast<Image>(items.back()->cachedObject());
            items.pop_back();
            img->setWrapData(spBuffers, imgData);
            SeedImageFromBuffers(*img, spBuffers);
            out.push_back(img);
        }
    }

    // Release any over-fetched or pre-existing not-in-use wrappers so their
    // ExternalBuffer references (and thus the wrapped GPU buffers) are freed
    // promptly.  Drop 'items' first so those shared_ptrs no longer count as
    // "in use", then run the cleanup.  Images in 'out' are still in-use and
    // will not be removed.
    items.clear();
    Cache::Instance().removeAllNotInUseMatching(key);

    return out;
}

std::shared_ptr<Image> Image::WrapExternalBufferVector(std::vector<py::object> buffers, nvcv::ImageFormat fmt)
{
    std::vector<std::shared_ptr<ExternalBuffer>> spBuffers;
    for (auto &obj : buffers)
    {
        std::shared_ptr<ExternalBuffer> buffer = cast_py_object_as<ExternalBuffer>(obj);
        if (!buffer)
            throw ImageError("Input buffer doesn't provide cuda_array_interface or DLPack interfaces");
        spBuffers.push_back(std::move(buffer));
    }

    std::vector<DLPackTensor> bufinfos;

    for (const auto &buffer : spBuffers)
    {
        bufinfos.emplace_back(buffer->dlTensor());
    }

    nvcv::ImageDataStridedCuda imgData = CreateNVCVImageDataCuda(bufinfos, fmt);

    // This is the key of an image wrapper.
    // All image wrappers have the same key.
    Image::Key key;

    std::shared_ptr<CacheItem> item = Cache::Instance().fetchOne(key);
    std::shared_ptr<Image>     img;

    // None found?
    if (!item)
    {
        // Need to add wrappers into cache so that they don't get destroyed by
        // the cuda stream when they're last used, and python script isn't
        // holding a reference to them. If we don't do it, things might break.
        img = std::shared_ptr<Image>(new Image(spBuffers, imgData)); // NOSONAR: constructor is private.
        Cache::Instance().add(*img);
    }
    else
    {
        img = std::static_pointer_cast<Image>(item->acquireClaimedObject());
        img->setWrapData(spBuffers, imgData);
    }
    SeedImageFromBuffers(*img, spBuffers);

    // Release any other not-in-use wrappers so their ExternalBuffer references
    // (and thus the wrapped GPU buffers) are freed promptly.  The current img
    // is in-use and will not be removed.
    Cache::Instance().removeAllNotInUseMatching(key);

    return img;
}

void Image::setWrapData(std::vector<std::shared_ptr<ExternalBuffer>> bufs, const nvcv::ImageDataStridedCuda &imgData)
{
    NVCV_ASSERT(m_wrapData);

    NVCV_ASSERT(bufs.size() >= 1);
    const DLDeviceType devType = bufs[0]->dlTensor().device.device_type;
    const int          devId   = bufs[0]->dlTensor().device.device_id;
    py::object         newObj;
    ExternalBuffer    *singleBuffer = bufs.size() == 1 ? bufs[0].get() : nullptr;

    if (bufs.size() == 1)
    {
        newObj = py::cast(bufs[0]);
    }
    else
    {
        for (size_t i = 1; i < bufs.size(); ++i)
        {
            if (bufs[i]->dlTensor().device.device_type != bufs[0]->dlTensor().device.device_type
                || bufs[i]->dlTensor().device.device_id != bufs[0]->dlTensor().device.device_id)
            {
                throw ImageError("All buffers must belong to the same device, but some don't.");
            }
        }

        newObj = py::cast(std::move(bufs));
    }

    nvcv::Image newImpl = nvcv::ImageWrapData(imgData);

    // Cache::fetch only returns wrappers after their prior stream work has
    // released them, so the old buffer's ordering state is safe to discard.
    resetLastStreamForRebind();
    m_wrapData->devType      = devType;
    m_wrapData->devId        = devId;
    m_wrapData->obj          = std::move(newObj);
    m_wrapData->singleBuffer = singleBuffer;

    m_impl = std::move(newImpl);
    bindSubmissionState();
}

void Image::bindSubmissionState()
{
#ifdef NB_FREE_THREADED
    SubmissionStates states;
    if (auto data = m_impl.exportData<nvcv::ImageDataStridedCuda>())
    {
        for (int plane = 0; plane < data->numPlanes(); ++plane)
        {
            auto state = AllocationSubmissionState(data->plane(plane).basePtr);
            if (std::find(states.begin(), states.end(), state) == states.end())
                states.push_back(std::move(state));
        }
        setSubmissionStates(std::move(states));
    }
#endif
}

std::shared_ptr<Image> Image::CreateHost(py::buffer buffer, nvcv::ImageFormat fmt, int rowAlign)
{
    return CreateHostVector(std::vector{buffer}, fmt, rowAlign);
}

std::shared_ptr<Image> Image::CreateHostVector(const std::vector<py::buffer> &buffers, nvcv::ImageFormat fmt,
                                               int rowAlign)
{
    std::vector<DLPackTensor> dlTensorList;

    for (const auto &buffer : buffers)
    {
        dlTensorList.emplace_back(buffer.request(), DLDevice{kDLCPU, 0});
    }

    nvcv::ImageDataStridedHost imgData = CreateNVCVImageDataHost(dlTensorList, fmt);

    // We take this opportunity to remove all wrappers from cache.
    // They aren't reusable anyway.
    Image::Key key;
    Cache::Instance().removeAllNotInUseMatching(key);

    auto       img     = Create({imgData.size().w, imgData.size().h}, imgData.format(), rowAlign);
    const auto devData = *img->m_impl.exportData<nvcv::ImageDataStridedCuda>();
    for (int p = 0; p < imgData.numPlanes(); ++p)
    {
        const auto &devPlane  = devData.plane(p);
        const auto &hostPlane = imgData.plane(p);
        util::CheckThrow(cudaMemcpy2D(devPlane.basePtr, devPlane.rowStride, hostPlane.basePtr, hostPlane.rowStride,
                                      static_cast<size_t>(hostPlane.width) * imgData.format().planePixelStrideBytes(p),
                                      hostPlane.height, cudaMemcpyHostToDevice));
    }
    return img;
}

Size2D Image::size() const
{
    nvcv::Size2D s = m_impl.size();
    return {s.w, s.h};
}

int32_t Image::width() const
{
    return m_impl.size().w;
}

int32_t Image::height() const
{
    return m_impl.size().h;
}

nvcv::ImageFormat Image::format() const
{
    return m_impl.format();
}

std::ostream &operator<<(std::ostream &out, const Image &img)
{
    std::string size_str = std::to_string(img.width()) + 'x' + std::to_string(img.height());

    return out << "<nvcv.Image " << size_str << ' ' << img.format() << '>';
}

namespace {

struct InferredBufferInfo
{
    std::vector<ssize_t> shape;
    std::vector<ssize_t> strides;
    nvcv::TensorLayout   layout;
    py::numpy_dtype      dtype;
};

void ValidateExportLayout(const std::optional<nvcv::TensorLayout> &userLayout)
{
    if (!userLayout)
    {
        return;
    }

    if (!nvcv::TensorLayoutInfoImage::Create(*userLayout))
    {
        throw ImageError("Layout can't represent the planar images needed");
    }
}

bool PlaneMatchesSingleBuffer(const nvcv::ImageDataStrided &imgData, const nvcv::ImagePlaneStrided &firstPlane, int p)
{
    const nvcv::ImagePlaneStrided &plane = imgData.plane(p);

    return plane.width == firstPlane.width && plane.height == firstPlane.height
        && plane.rowStride == firstPlane.rowStride && imgData.format().planeDataType(0).numChannels() < 2
        && imgData.format().planeDataType(0) == imgData.format().planeDataType(p);
}

bool PlaneStrideMatchesSingleBuffer(const nvcv::ImageDataStrided &imgData, int p)
{
    intptr_t goldPlaneStride = imgData.plane(1).basePtr - imgData.plane(0).basePtr;
    intptr_t curPlaneStride  = imgData.plane(p).basePtr - imgData.plane(p - 1).basePtr;
    return curPlaneStride == goldPlaneStride;
}

bool CanExportAsSingleBuffer(const nvcv::ImageDataStrided &imgData)
{
    const nvcv::ImagePlaneStrided &firstPlane = imgData.plane(0);

    for (int p = 1; p < imgData.numPlanes(); ++p)
    {
        if (!PlaneMatchesSingleBuffer(imgData, firstPlane, p))
        {
            return false;
        }

        if (p >= 2 && !PlaneStrideMatchesSingleBuffer(imgData, p))
        {
            return false;
        }
    }

    return true;
}

int PlaneNumChannelsForExport(const nvcv::ImageFormat &format, int p)
{
    switch (format.planePacking(p))
    {
    // These (YUYV, UYVY, ...) need some special treatment.
    // Although it's 3 channels in the plane, it's actually two channels per pixel.
    case nvcv::Packing::X8_Y8__X8_Z8:
    case nvcv::Packing::Y8_X8__Z8_X8:
        return 2;

    default:
        return format.planeNumChannels(p);
    }
}

InferredBufferInfo InferSingleBufferInfo(const nvcv::ImageDataStrided &imgData, int p)
{
    const nvcv::ImagePlaneStrided &plane    = imgData.plane(p);
    int                            planeBPP = imgData.format().planeDataType(p).strideBytes();

    if (imgData.format().numChannels() == 1)
    {
        NVCV_ASSERT(imgData.numPlanes() == 1);

        InferredBufferInfo info;
        info.shape   = {plane.height, plane.width};
        info.strides = {plane.rowStride, planeBPP};
        info.layout  = nvcv::TensorLayout{"HW"};
        info.dtype   = py::numpy_dtype(py::cast(imgData.format().planeDataType(p)));
        return info;
    }

    if (imgData.numPlanes() == 1)
    {
        int planeNumChannels = PlaneNumChannelsForExport(imgData.format(), p);
        NVCV_ASSERT(planeNumChannels >= 2);

        InferredBufferInfo info;
        info.shape   = {plane.height, plane.width, planeNumChannels};
        info.strides = {plane.rowStride, planeBPP, planeBPP / planeNumChannels};
        info.layout  = nvcv::TensorLayout{"HWC"};
        info.dtype   = py::numpy_dtype(py::cast(imgData.format().planeDataType(p).channelType(0)));
        return info;
    }

    NVCV_ASSERT(PlaneNumChannelsForExport(imgData.format(), p) == 1);

    intptr_t planeStride = imgData.plane(1).basePtr - imgData.plane(0).basePtr;
    NVCV_ASSERT(planeStride > 0);

    InferredBufferInfo info;
    info.shape   = {imgData.numPlanes(), plane.height, plane.width};
    info.strides = {planeStride, plane.rowStride, planeBPP};
    info.layout  = nvcv::TensorLayout{"CHW"};
    info.dtype   = py::numpy_dtype(py::cast(imgData.format().planeDataType(p)));
    return info;
}

InferredBufferInfo InferPlaneBufferInfo(const nvcv::ImageDataStrided &imgData, int p)
{
    const nvcv::ImagePlaneStrided &plane            = imgData.plane(p);
    int                            planeNumChannels = PlaneNumChannelsForExport(imgData.format(), p);
    int                            planeBPP         = imgData.format().planeDataType(p).strideBytes();

    NVCV_ASSERT(imgData.numPlanes() >= 2);

    InferredBufferInfo info;
    info.shape   = {plane.height, plane.width, planeNumChannels};
    info.strides = {static_cast<ssize_t>(plane.rowStride), static_cast<ssize_t>(planeBPP),
                    static_cast<ssize_t>(planeBPP / planeNumChannels)};
    info.layout  = nvcv::TensorLayout{"HWC"};
    info.dtype   = py::numpy_dtype(py::cast(imgData.format().planeDataType(p).channelType(0)));
    return info;
}

InferredBufferInfo InferBufferInfo(const nvcv::ImageDataStrided &imgData, int p, int numBuffers)
{
    if (numBuffers == 1)
    {
        return InferSingleBufferInfo(imgData, p);
    }

    return InferPlaneBufferInfo(imgData, p);
}

void ValidateRequiredLayoutDimensions(const InferredBufferInfo &inferred, const nvcv::TensorLayout &userLayout)
{
    for (int i = 0; i < inferred.layout.rank(); ++i)
    {
        if (inferred.shape[i] >= 2 && userLayout.find(inferred.layout[i]) < 0)
        {
            std::string message = util::ConcatString("Layout need dimension '", inferred.layout[i], "'");
            throw py::value_error(message.c_str());
        }
    }
}

InferredBufferInfo ApplyUserLayout(const InferredBufferInfo &inferred, const nvcv::TensorLayout &userLayout)
{
    InferredBufferInfo out{{}, {}, userLayout, inferred.dtype};
    int                idxLastInferDim = -1;

    ValidateRequiredLayoutDimensions(inferred, userLayout);

    for (int i = 0; i < userLayout.rank(); ++i)
    {
        int idxInferDim = inferred.layout.find(userLayout[i]);

        if (idxInferDim < 0)
        {
            out.shape.push_back(1);
            // REVISIT: must do better than this
            out.strides.push_back(0);
            continue;
        }

        // The order of channels must be the same, despite of user layout having
        // some other channels in the layout in between the channels in inferredLayout.
        if (idxLastInferDim >= idxInferDim)
        {
            throw ImageError("Layout not compatible with image to be exported");
        }

        idxLastInferDim = idxInferDim;
        out.shape.push_back(inferred.shape[idxInferDim]);
        out.strides.push_back(inferred.strides[idxInferDim]);
    }

    return out;
}

InferredBufferInfo ResolveBufferInfoLayout(const InferredBufferInfo                &inferred,
                                           const std::optional<nvcv::TensorLayout> &userLayout)
{
    if (userLayout)
    {
        return ApplyUserLayout(inferred, *userLayout);
    }

    return inferred;
}

std::vector<std::pair<py::buffer_info, nvcv::TensorLayout>> ToPyBufferInfo(const nvcv::ImageDataStrided     &imgData,
                                                                           std::optional<nvcv::TensorLayout> userLayout)
{
    if (imgData.numPlanes() < 1)
    {
        return {};
    }

    ValidateExportLayout(userLayout);

    std::vector<std::pair<py::buffer_info, nvcv::TensorLayout>> out;

    // If not using a single buffer, we'll forcibly use one buffer per plane.
    int numBuffers = CanExportAsSingleBuffer(imgData) ? 1 : imgData.numPlanes();

    for (int p = 0; p < numBuffers; ++p)
    {
        NVCV_ASSERT(numBuffers == 1 || imgData.numPlanes() == numBuffers);

        InferredBufferInfo inferred = InferBufferInfo(imgData, p, numBuffers);
        NVCV_ASSERT(static_cast<ssize_t>(inferred.shape.size()) == inferred.layout.rank());
        NVCV_ASSERT(static_cast<ssize_t>(inferred.strides.size()) == inferred.layout.rank());

        InferredBufferInfo resolved = ResolveBufferInfoLayout(inferred, userLayout);

        std::string format = py::cast<std::string>(resolved.dtype.attr("str"));
        out.emplace_back(py::buffer_info(imgData.plane(p).basePtr, resolved.dtype.itemsize(), std::move(format),
                                         static_cast<ssize_t>(resolved.shape.size()), resolved.shape, resolved.strides),
                         resolved.layout);
    }

    return out;
}

void RefreshWrappedBufferExportStream(py::object bufferObject, const Resource::ExportStreamState &exportStream)
{
    std::shared_ptr<ExternalBuffer> buffer = cast_py_object_as<ExternalBuffer>(bufferObject);
    if (!buffer)
    {
        throw ImageError("Wrapped image buffer is not an ExternalBuffer");
    }
    buffer->setExportStream(*exportStream.handle, exportStream.owner, bufferObject);
#ifdef NB_FREE_THREADED
    buffer->shareSubmissionStates(exportStream.states);
#endif
}

void RefreshWrappedImageExportStream(py::object wrappedObject, const Resource::ExportStreamState &exportStream)
{
    if (!exportStream.handle.has_value())
    {
        return;
    }

    if (py::isinstance<py::list>(wrappedObject))
    {
        for (py::handle item : py::cast<py::list>(wrappedObject))
        {
            RefreshWrappedBufferExportStream(py::reinterpret_borrow<py::object>(item), exportStream);
        }
    }
    else
    {
        RefreshWrappedBufferExportStream(std::move(wrappedObject), exportStream);
    }
}

std::vector<py::object> ToPython(const nvcv::ImageData &imgData, std::optional<nvcv::TensorLayout> userLayout,
                                 py::object owner, int device, const Resource::ExportStreamState &exportStream)
{
    std::vector<py::object> out;

    auto pitchData = imgData.cast<nvcv::ImageDataStrided>();
    if (!pitchData)
    {
        throw ImageError("Only images with pitch-linear formats can be exported");
    }

    for (const auto &[info, layout] : ToPyBufferInfo(*pitchData, userLayout))
    {
        if (pitchData->cast<nvcv::ImageDataStridedCuda>())
        {
            out.emplace_back(ExternalBuffer::Create(
                DLPackTensor{
                    info,
                    {kDLGpuDevice, device}
            },
                owner, exportStream.handle, exportStream.owner));
        }
        else if (pitchData->cast<nvcv::ImageDataStridedHost>())
        {
            // With no owner, python/nanobind will make a copy of the data
            out.emplace_back(util::MakeNumpyArray(info, owner));
        }
        else
        {
            throw ImageError("Buffer type not supported");
        }
    }

    return out;
}

} // namespace

py::object Image::cuda(std::optional<nvcv::TensorLayout> layout) const
{
    // No layout requested and we're wrapping external data?
    if (!layout && m_wrapData)
    {
        if (!IsCudaAccessible(m_wrapData->devType))
        {
            throw ImageError("Image data can't be exported, it's not cuda-accessible");
        }

#ifdef NB_FREE_THREADED
        // A single buffer already shares this image's allocation state and
        // reads its current writer when CAI or DLPack is requested.
        if (m_wrapData->singleBuffer)
            return m_wrapData->obj;
#else
        if (auto *buffer = m_wrapData->singleBuffer)
        {
            // Another image may have refreshed this shared buffer's export.
            if (!isExportStreamCurrent(buffer->exportStreamOwner()))
            {
                auto state = exportStreamState();
                if (state.handle.has_value()) // NOSONAR: retain the measured wrapped-buffer stream fast path.
                    buffer->setExportStream(*state.handle, state.owner, m_wrapData->obj);
            }
            return m_wrapData->obj;
        }
#endif
        // Preserve the pass-through object's identity, but refresh the native
        // stream state (and any existing dynamic CAI snapshot) after a cvcuda
        // writer has claimed the wrapped storage.
        RefreshWrappedImageExportStream(m_wrapData->obj, this->exportStreamState());
        return m_wrapData->obj;
    }
    else
    {
        auto imgData = m_impl.exportData<nvcv::ImageDataStridedCuda>();
        if (!imgData)
        {
            throw ImageError("Image data can't be exported, it's not cuda-accessible");
        }

        // Advertise the stream the image's data was last written on so
        // downstream consumers (cupy/torch) can sync via CAI `stream`.
        ExportStreamState exportStream = this->exportStreamState();

        const int               exportDevice = m_wrapData ? m_wrapData->devId : m_key.deviceId();
        std::vector<py::object> out
            = ToPython(*imgData, layout, py::cast(this, py::rv_policy::reference), exportDevice, exportStream);

        if (out.size() == 1)
        {
            return std::move(out[0]);
        }
        else
        {
            return py::cast(out);
        }
    }
}

py::object Image::cpu(std::optional<nvcv::TensorLayout> layout) const
{
    auto devStrided = m_impl.exportData<nvcv::ImageDataStridedCuda>();
    if (!devStrided)
    {
        throw ImageError("Only images with pitch-linear formats can be exported to CPU");
    }

    std::vector<std::pair<py::buffer_info, nvcv::TensorLayout>> vDevBufInfo = ToPyBufferInfo(*devStrided, layout);

    std::vector<py::object> out;

#ifdef NB_FREE_THREADED
    struct HostFree
    {
        void operator()(void *pointer) const
        {
            util::CheckLog(cudaFreeHost(pointer));
        }
    };

    struct Copy
    {
        void       *host;
        const void *device;
        size_t      hostPitch, devicePitch, width, height;
    };

    struct Staging
    {
        std::unique_ptr<void, HostFree> data;
        void                           *destination;
        size_t                          bytes;
    };

    std::vector<Copy>    copies;
    std::vector<Staging> staging;
#endif
    for (const auto &[devBufInfo, bufLayout] : vDevBufInfo)
    {
        std::vector<ssize_t> shape      = devBufInfo.shape;
        std::vector<ssize_t> devStrides = devBufInfo.strides;

        py::object hostData = py::module_::import_("numpy").attr("empty")(py::cast(shape), util::ToDType(devBufInfo));

        py::buffer_info      hostBufInfo(hostData);
        std::vector<ssize_t> hostStrides = hostBufInfo.strides;

        auto infoShape = nvcv::TensorShapeInfoImagePlanar::Create(
            nvcv::TensorShape(shape.data(), static_cast<int32_t>(shape.size()), bufLayout));
        NVCV_ASSERT(infoShape);

        int nplanes = infoShape->numPlanes();
        int ncols   = infoShape->numCols();
        int nrows   = infoShape->numRows();

        ssize_t colStride = devStrides[infoShape->infoLayout().idxWidth()];
        NVCV_ASSERT(colStride == hostStrides[infoShape->infoLayout().idxWidth()]); // both must be packed

        ssize_t hostRowStride;
        ssize_t devRowStride;
        if (infoShape->infoLayout().idxHeight() >= 0)
        {
            devRowStride  = devStrides[infoShape->infoLayout().idxHeight()];
            hostRowStride = hostStrides[infoShape->infoLayout().idxHeight()];
        }
        else
        {
            devRowStride  = colStride * ncols;
            hostRowStride = colStride * ncols;
        }

        ssize_t hostPlaneStride = hostRowStride * nrows;
        ssize_t devPlaneStride  = devRowStride * nrows;

#ifdef NB_FREE_THREADED
        size_t bytes  = hostPlaneStride * nplanes;
        void  *pinned = nullptr;
        util::CheckThrow(cudaHostAlloc(&pinned, bytes, cudaHostAllocPortable));
        Staging buffer{std::unique_ptr<void, HostFree>(pinned), hostBufInfo.ptr, bytes};
        staging.push_back(std::move(buffer));
#endif
        for (int p = 0; p < nplanes; ++p)
        {
#ifdef NB_FREE_THREADED
            copies.push_back({static_cast<std::byte *>(pinned) + p * hostPlaneStride,
                              static_cast<std::byte *>(devBufInfo.ptr) + p * devPlaneStride,
                              static_cast<size_t>(hostRowStride), static_cast<size_t>(devRowStride),
                              static_cast<size_t>(ncols * colStride), static_cast<size_t>(nrows)});
#else
            util::CheckThrow(cudaMemcpy2D(reinterpret_cast<std::byte *>(hostBufInfo.ptr) + p * hostPlaneStride,
                                          hostRowStride,
                                          reinterpret_cast<std::byte *>(devBufInfo.ptr) + p * devPlaneStride,
                                          devRowStride, ncols * colStride, nrows, cudaMemcpyDeviceToHost));
#endif
        }

        out.push_back(std::move(hostData));
    }

#ifdef NB_FREE_THREADED
    cudaPointerAttributes attributes{};
    util::CheckThrow(cudaPointerGetAttributes(&attributes, devStrided->plane(0).basePtr));
    int previousDevice;
    util::CheckThrow(cudaGetDevice(&previousDevice));

    struct RestoreDevice
    {
        int device;

        ~RestoreDevice()
        {
            util::CheckLog(cudaSetDevice(device));
        }
    } restore{previousDevice};

    util::CheckThrow(cudaSetDevice(attributes.device));
    auto            stream = Stream::Create();
    SubmissionLocks locks;
    locks.add(submissionStates(), LOCK_MODE_READ);
    locks.lock();
    locks.prepare(*stream, attributes.device);
    // Preserve cpu()'s legacy-stream ordering for writes made through an
    // exported view by another library, which cannot update our access history.
    cudaEvent_t defaultReady;
    util::CheckThrow(cudaEventCreateWithFlags(&defaultReady, cudaEventDisableTiming));

    struct EventCleanup
    {
        cudaEvent_t event;

        ~EventCleanup()
        {
            util::CheckLog(cudaEventDestroy(event));
        }
    } eventCleanup{defaultReady};

    util::CheckThrow(cudaEventRecord(defaultReady, nullptr));
    util::CheckThrow(cudaStreamWaitEvent(stream->handle(), defaultReady));
    cudaError_t copyStatus = cudaSuccess;
    {
        py::gil_scoped_release release;
        for (const auto &copy : copies)
        {
            copyStatus = cudaMemcpy2DAsync(copy.host, copy.hostPitch, copy.device, copy.devicePitch, copy.width,
                                           copy.height, cudaMemcpyDeviceToHost, stream->handle());
            if (copyStatus != cudaSuccess)
                break;
        }
        // Pinned destinations make enqueue nonblocking. Release the lease before
        // draining, including when a later plane fails after an earlier enqueue.
        locks.unlock();
        cudaError_t drainStatus = cudaStreamSynchronize(stream->handle());
        if (drainStatus != cudaSuccess)
        {
            // CUDA cannot prove the copies finished; retain both ends of the transfer.
            for (auto &buffer : staging) (void)buffer.data.release();
            auto *owners = new (std::nothrow)
                std::pair<std::shared_ptr<const Object>, std::shared_ptr<Stream>>(Object::shared_from_this(), stream);
            if (!owners)
                std::terminate();
            util::CheckThrow(drainStatus);
        }
        util::CheckThrow(copyStatus);
        for (const auto &buffer : staging) std::memcpy(buffer.destination, buffer.data.get(), buffer.bytes);
    }
#endif
    if (out.size() == 1)
    {
        return std::move(out[0]);
    }
    else
    {
        return py::cast(out);
    }
}

void Image::Export(py::module_ &m)
{
    using namespace py::literals;

    py::class_<Image, Container>(m, "Image", "Image", py::is_weak_referenceable())
        .def(py::new_(&Image::Create), "size"_a, "format"_a, "rowalign"_a = 0,
             "Constructor that takes a size, format and optional row align of the image")
        .def(py::new_(&Image::CreateHost), "buffer"_a, "format"_a = nvcv::FMT_NONE, "rowalign"_a = 0,
             "Constructor that takes a host buffer, format and optional row align")
        .def(py::new_(&Image::CreateHostVector), "buffer"_a, "format"_a = nvcv::FMT_NONE, "rowalign"_a = 0,
             "Constructor that takes a host buffer vector, format and optional row align")
        .def_static("zeros", &Image::Zeros, "size"_a, "format"_a, "rowalign"_a = 0,
                    "Create an image filled with zeros with a given size, format and optional row align")
        .def("__repr__", &util::ToString<Image>)
        .def("cuda", ::cvcudapy::NvtxTrace("cvcuda.Image.cuda", &Image::cuda), "layout"_a = std::nullopt,
             "The image on the CUDA device")
        .def("cpu", ::cvcudapy::NvtxTrace("cvcuda.Image.cpu", &Image::cpu), "layout"_a = std::nullopt,
             "The image on the CPU")
        .def_prop_ro("size", &Image::size, "Read-only property that returns the size of the image")
        .def_prop_ro("width", &Image::width, "Read-only property that returns the width of the image")
        .def_prop_ro("height", &Image::height, "Read-only property that returns the height of the image")
        .def_prop_ro("format", &Image::format, "Read-only property that returns the format of the image");

    // Make sure buffer lifetime is tied to image's (keep_alive)
    m.def("as_image", ::cvcudapy::NvtxTrace("cvcuda.as_image", &Image::WrapExternalBuffer), "buffer"_a,
          "format"_a = nvcv::FMT_NONE, py::keep_alive<0, 1>(),
          "Wrap an external buffer as an image and tie the buffer lifetime to the image");
    m.def("as_image", ::cvcudapy::NvtxTrace("cvcuda.as_image", &Image::WrapExternalBufferVector),
          "buffer"_a = std::vector<py::object>{}, "format"_a = nvcv::FMT_NONE, py::keep_alive<0, 1>(),
          "Wrap a vector of external buffers as an image and tie the buffer lifetime to the image");
}

} // namespace nvcvpy::priv

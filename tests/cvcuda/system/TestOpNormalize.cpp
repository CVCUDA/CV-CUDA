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

#include "Definitions.hpp"
#include "HalfTestUtils.hpp"
#include "PlanarParityUtils.hpp"

#include <common/DeviceBuffer.hpp>
#include <common/TensorDataUtils.hpp>
#include <common/ValueTests.hpp>
#include <cuda_fp16.h>
#include <cvcuda/OpNormalize.hpp>
#include <nvcv/DataType.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/TensorLayout.hpp>
#include <nvcv/TensorShape.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <tuple>
#include <type_traits>

namespace test = nvcv::test;
namespace t    = ::testing;

static int ScaledSize(int size, double scale)
{
    return static_cast<int>(size * scale);
}

struct NormalizeRefData
{
    std::vector<uint8_t>       &hDst;
    int                         dstRowStride;
    const std::vector<uint8_t> &hSrc;
    int                         srcRowStride;
    nvcv::Size2D                size;
    nvcv::ImageFormat           fmt;
    const std::vector<float>   &hBase;
    int                         baseRowStride;
    nvcv::Size2D                baseSize;
    nvcv::ImageFormat           baseFormat;
    const std::vector<float>   &hScale;
    int                         scaleRowStride;
    nvcv::Size2D                scaleSize;
    nvcv::ImageFormat           scaleFormat;
    float                       globalScale;
    float                       globalShift;
    float                       epsilon;
    uint32_t                    flags;
};

static int BroadcastIndex(int index, int size)
{
    return size == 1 ? 0 : index;
}

static float NormalizeMultiplier(const NormalizeRefData &ref, int y, int x, int channel)
{
    using FT = float;

    const int si = BroadcastIndex(y, ref.scaleSize.h);
    const int sj = BroadcastIndex(x, ref.scaleSize.w);
    const int sk = BroadcastIndex(channel, ref.scaleFormat.numChannels());

    FT scale = ref.hScale.at(si * ref.scaleRowStride + sj * ref.scaleFormat.numChannels() + sk);
    if (ref.flags & CVCUDA_NORMALIZE_SCALE_IS_STDDEV)
    {
        return FT{1} / std::sqrt(scale * scale + ref.epsilon);
    }

    return scale;
}

static uint8_t SaturateToU8(float value)
{
    if (value < 0)
    {
        return 0;
    }

    if (value > 255)
    {
        return 255;
    }

    return static_cast<uint8_t>(value);
}

static uint8_t NormalizeValue(const NormalizeRefData &ref, int y, int x, int channel)
{
    using FT = float;

    const int bi = BroadcastIndex(y, ref.baseSize.h);
    const int bj = BroadcastIndex(x, ref.baseSize.w);
    const int bk = BroadcastIndex(channel, ref.baseFormat.numChannels());

    const FT src  = ref.hSrc.at(y * ref.srcRowStride + x * ref.fmt.numChannels() + channel);
    const FT base = ref.hBase.at(bi * ref.baseRowStride + bj * ref.baseFormat.numChannels() + bk);
    const FT mul  = NormalizeMultiplier(ref, y, x, channel);

    return SaturateToU8(std::rint((src - base) * mul * ref.globalScale + ref.globalShift));
}

static void Normalize(NormalizeRefData ref)
{
    for (int i = 0; i < ref.size.h; i++)
    {
        for (int j = 0; j < ref.size.w; j++)
        {
            for (int k = 0; k < ref.fmt.numChannels(); k++)
            {
                ref.hDst.at(i * ref.dstRowStride + j * ref.fmt.numChannels() + k) = NormalizeValue(ref, i, j, k);
            }
        }
    }
}

static constexpr uint32_t normalScale   = 0;
static constexpr uint32_t scaleIsStdDev = CVCUDA_NORMALIZE_SCALE_IS_STDDEV;

// Mirrors NormalizeWorkType in OpNormalize.cu: a float gold cannot distinguish a double kernel from
// one that rounds its input through float32.
template<typename T>
using NormalizeGoldWork = std::conditional_t<std::is_same_v<T, double>, double, float>;

template<typename T>
static T ReferenceNormalizeCast(NormalizeGoldWork<T> value)
{
    if constexpr (std::is_floating_point_v<T>)
    {
        return static_cast<T>(value);
    }
    else
    {
        float rounded = std::rint(value);
        float clamped = std::min(std::max(rounded, 0.f), 255.f);
        return static_cast<T>(clamped);
    }
}

template<typename T>
static T MakePlanarInputValue(int sample, int y, int x, int channel)
{
    if constexpr (std::is_floating_point_v<T>)
    {
        return static_cast<T>(10.f + static_cast<float>(sample) * 0.25f + static_cast<float>(y) * 0.5f
                              + static_cast<float>(x) * 0.125f + static_cast<float>(channel));
    }
    else
    {
        return static_cast<T>((sample * 17 + y * 5 + x * 3 + channel * 11) % 211);
    }
}

template<typename T>
static std::vector<T> MakePlanarHostImage(int sample, int width, int height, int channels)
{
    std::vector<T> image(height * width * channels);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                image[y * width * channels + x * channels + c] = MakePlanarInputValue<T>(sample, y, x, c);
            }
        }
    }
    return image;
}

static void FillPlanarParamTensor(nvcv::Tensor &tensor, const std::vector<float> &values)
{
    auto data = tensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, data);
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    ASSERT_TRUE(access);
    ASSERT_EQ(static_cast<int>(values.size()), access->numChannels());

    for (int c = 0; c < access->numChannels(); ++c)
    {
        nvcv::Byte *p = access->sampleData(0) + c * access->chStride();
        ASSERT_EQ(cudaSuccess, cudaMemcpy(p, &values[c], sizeof(float), cudaMemcpyHostToDevice));
    }
}

// Deinterleave an HWC host image into per-channel planes and upload each plane to the device.
// planeDst(c) returns the {device pointer, row stride in bytes} for channel c's plane, so the same
// code serves both planar tensors (channel stride) and multi-plane images (per-plane base ptr).
template<typename T, typename PlaneDstFn>
static void UploadDeinterleavedPlanes(const std::vector<T> &hostImage, int width, int height, int channels,
                                      PlaneDstFn planeDst)
{
    std::vector<T> plane(static_cast<size_t>(height) * width);
    for (int c = 0; c < channels; ++c)
    {
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                plane[y * width + x] = hostImage[y * width * channels + x * channels + c];
            }
        }

        auto [ptr, rowStride] = planeDst(c);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(ptr, rowStride, plane.data(), width * sizeof(T), width * sizeof(T), height,
                                            cudaMemcpyHostToDevice));
    }
}

// Inverse of UploadDeinterleavedPlanes: download per-channel planes and interleave into HWC.
template<typename T, typename PlaneSrcFn>
static std::vector<T> DownloadInterleavedPlanes(int width, int height, int channels, PlaneSrcFn planeSrc)
{
    std::vector<T> image(static_cast<size_t>(height) * width * channels);
    std::vector<T> plane(static_cast<size_t>(height) * width);
    for (int c = 0; c < channels; ++c)
    {
        auto [ptr, rowStride] = planeSrc(c);
        EXPECT_EQ(cudaSuccess, cudaMemcpy2D(plane.data(), width * sizeof(T), ptr, rowStride, width * sizeof(T), height,
                                            cudaMemcpyDeviceToHost));
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                image[y * width * channels + x * channels + c] = plane[y * width + x];
            }
        }
    }
    return image;
}

template<typename T>
static void UploadPlanarTensorSample(nvcv::TensorDataAccessStridedImagePlanar &access, int sample,
                                     const std::vector<T> &image, int width, int height, int channels)
{
    UploadDeinterleavedPlanes<T>(
        image, width, height, channels,
        [&access, sample](int c)
        { return std::make_pair(access.sampleData(sample) + c * access.chStride(), access.rowStride()); });
}

template<typename T>
static void UploadPlanarImage(nvcv::Image &image, const std::vector<T> &hostImage)
{
    auto imgData = image.exportData<nvcv::ImageDataStridedCuda>();
    ASSERT_NE(imgData, nvcv::NullOpt);

    UploadDeinterleavedPlanes<T>(hostImage, image.size().w, image.size().h, image.format().numChannels(),
                                 [&imgData](int c)
                                 { return std::make_pair(imgData->plane(c).basePtr, imgData->plane(c).rowStride); });
}

template<typename T>
static std::vector<T> DownloadPlanarTensorSample(nvcv::TensorDataAccessStridedImagePlanar &access, int sample,
                                                 int width, int height, int channels)
{
    return DownloadInterleavedPlanes<T>(
        width, height, channels,
        [&access, sample](int c)
        { return std::make_pair(access.sampleData(sample) + c * access.chStride(), access.rowStride()); });
}

template<typename T>
static void UploadScalarTensorSample(nvcv::TensorDataAccessStridedImagePlanar &access, int sample,
                                     const std::vector<T> &values, int width, int height, int channels, bool isPlanar)
{
    if (isPlanar)
    {
        ASSERT_NO_FATAL_FAILURE(UploadPlanarTensorSample<T>(access, sample, values, width, height, channels));
        return;
    }

    const size_t rowBytes = static_cast<size_t>(width) * channels * sizeof(T);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(access.sampleData(sample), access.rowStride(), values.data(), rowBytes,
                                        rowBytes, height, cudaMemcpyHostToDevice));
}

template<typename T>
static std::vector<T> DownloadScalarTensorSample(nvcv::TensorDataAccessStridedImagePlanar &access, int sample,
                                                 int width, int height, int channels, bool isPlanar)
{
    if (isPlanar)
    {
        return DownloadPlanarTensorSample<T>(access, sample, width, height, channels);
    }

    const size_t   rowBytes = static_cast<size_t>(width) * channels * sizeof(T);
    std::vector<T> values(static_cast<size_t>(height) * width * channels);
    EXPECT_EQ(cudaSuccess, cudaMemcpy2D(values.data(), rowBytes, access.sampleData(sample), access.rowStride(),
                                        rowBytes, height, cudaMemcpyDeviceToHost));
    return values;
}

// Lanes past vals.size() stay zero: the by-value overload reads only the first `count` of them.
static float4 MakeFloat4(const std::vector<float> &vals)
{
    float4 v{0.f, 0.f, 0.f, 0.f};
    if (!vals.empty())
        v.x = vals[0];
    if (vals.size() > 1)
        v.y = vals[1];
    if (vals.size() > 2)
        v.z = vals[2];
    if (vals.size() > 3)
        v.w = vals[3];
    return v;
}

template<typename T>
static std::vector<T> DownloadPlanarImage(nvcv::Image &image)
{
    auto imgData = image.exportData<nvcv::ImageDataStridedCuda>();
    EXPECT_NE(imgData, nvcv::NullOpt);

    return DownloadInterleavedPlanes<T>(
        image.size().w, image.size().h, image.format().numChannels(),
        [&imgData](int c) { return std::make_pair(imgData->plane(c).basePtr, imgData->plane(c).rowStride); });
}

template<typename T>
static std::vector<T> MakeNormalizeGold(const std::vector<T> &src, int width, int height, int channels,
                                        const std::vector<float> &base, const std::vector<float> &scale,
                                        float globalScale, float globalShift, uint32_t flags = 0, float epsilon = 0.f)
{
    std::vector<T> gold(src.size());
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                // base and scale are F32, so the multiplier stays float whatever the element type
                // is; only the per-element chain widens for F64.
                using Work        = NormalizeGoldWork<T>;
                int         idx   = y * width * channels + x * channels + c;
                const float mul   = (flags & CVCUDA_NORMALIZE_SCALE_IS_STDDEV)
                                      ? 1.f / std::sqrt(scale[c] * scale[c] + epsilon)
                                      : scale[c];
                Work        value = (static_cast<Work>(src[idx]) - base[c]) * mul * globalScale + globalShift;
                gold[idx]         = ReferenceNormalizeCast<T>(value);
            }
        }
    }
    return gold;
}

template<typename T>
static void ExpectPlanarVectorsNear(const std::vector<T> &gold, const std::vector<T> &test)
{
    ASSERT_EQ(gold.size(), test.size());
    if constexpr (std::is_floating_point_v<T>)
    {
        for (size_t i = 0; i < gold.size(); ++i)
        {
            // 1e-4 absolute: float outputs are checked against a naive host expression, and the
            // device may contract (src - base) * mul * global_scale + shift with FMA, so the two
            // float results are not bit-identical (see the RunTensorFloatRefCase rationale).
            EXPECT_NEAR(gold[i], test[i], 1e-4f) << "at flat index " << i;
        }
    }
    else
    {
        EXPECT_EQ(gold, test);
    }
}

// Create a 1x1 planar param (base or scale) tensor of the given format, fill `channels` random
// floats in [0, hi], upload one float per channel via the tensor's channel stride, and return the
// host values for use in the reference computation.
static std::vector<float> MakeAndUploadRandomParam(nvcv::Tensor &param, nvcv::ImageFormat fmt, int channels, float hi,
                                                   std::default_random_engine &rng) // NOSONAR: test data only.
{
    param = nvcv::util::CreateTensor(1, 1, 1, fmt);

    auto data = param.exportData<nvcv::TensorDataStridedCuda>();
    EXPECT_NE(nullptr, data);
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    EXPECT_TRUE(access);

    std::vector<float>                    values(channels);
    std::uniform_real_distribution<float> udist(0.f, hi);
    std::ranges::generate(values, [&]() { return udist(rng); });

    for (int c = 0; c < channels; ++c)
    {
        nvcv::Byte *p = access->sampleData(0) + c * access->chStride();
        EXPECT_EQ(cudaSuccess, cudaMemcpy(p, &values[c], sizeof(float), cudaMemcpyHostToDevice));
    }
    return values;
}

static std::vector<float> MakeAndUploadSpatialPlanarParam(nvcv::Tensor &param, int width, int height, int channels,
                                                          float hi)
{
    param = nvcv::Tensor(
        {
            {1, channels, height, width},
            "NCHW"
    },
        nvcv::TYPE_F32);

    std::vector<float> values(static_cast<size_t>(width) * height * channels);
    const float        valueScale = hi / static_cast<float>(values.size() + 1);
    std::ranges::generate(
        values, [index = size_t{0}, valueScale]() mutable { return static_cast<float>(++index) * valueScale; });

    auto data = param.exportData<nvcv::TensorDataStridedCuda>();
    EXPECT_NE(nullptr, data);
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    EXPECT_TRUE(access);
    if (access)
        UploadPlanarTensorSample<float>(*access, 0, values, width, height, channels);
    return values;
}

// Compute the interleaved reference for one planar sample via the shared Normalize() gold and
// compare it against the operator's (re-interleaved) output. base/scale are 1x1 spatially; their
// channel layout is described by {base,scale}HelperFmt.
static void ExpectPlanarNormalizeMatchesGold(const std::vector<uint8_t> &testVec, const std::vector<uint8_t> &srcVec,
                                             int rowStride, int width, int height, nvcv::ImageFormat fmt,
                                             const std::vector<float> &baseVec, int baseRowStride,
                                             nvcv::Size2D baseSize, nvcv::ImageFormat baseHelperFmt,
                                             const std::vector<float> &scaleVec, int scaleRowStride,
                                             nvcv::Size2D scaleSize, nvcv::ImageFormat scaleHelperFmt,
                                             float globalScale, float globalShift, float epsilon, uint32_t flags)
{
    std::vector<uint8_t> goldVec(static_cast<size_t>(height) * rowStride);
    Normalize({
        goldVec,
        rowStride,
        srcVec,
        rowStride,
        {width, height},
        fmt,
        baseVec,
        baseRowStride,
        baseSize,
        baseHelperFmt,
        scaleVec,
        scaleRowStride,
        scaleSize,
        scaleHelperFmt,
        globalScale,
        globalShift,
        epsilon,
        flags
    });
    EXPECT_EQ(goldVec, testVec);
}

// Deterministic per-channel base/scale (base = c+1, scale = 0.25*(c+1)) plus the global scale/shift
// used by the fixed-value planar correctness cases.
template<typename T>
static void MakeSequentialPlanarParams(int channels, std::vector<float> &base, std::vector<float> &scale,
                                       float &globalScale, float &globalShift)
{
    base.resize(channels);
    scale.resize(channels);
    for (int c = 0; c < channels; ++c)
    {
        base[c]  = static_cast<float>(c + 1);
        scale[c] = 0.25f * static_cast<float>(c + 1);
    }
    globalScale = 1.5f;
    globalShift = std::is_floating_point_v<T> ? -0.75f : 3.f;
}

template<typename T>
static void RunPlanarTensorNormalizeCase(nvcv::ImageFormat fmt, int width, int height, int numImages)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int channels = fmt.numChannels();

    std::vector<float> base;
    std::vector<float> scale;
    float              globalScale;
    float              globalShift;
    MakeSequentialPlanarParams<T>(channels, base, scale, globalScale, globalShift);

    nvcv::Tensor imgSrc(numImages, {width, height}, fmt);
    nvcv::Tensor imgDst(numImages, {width, height}, fmt);
    nvcv::Tensor imgBase(
        {
            {1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);
    nvcv::Tensor imgScale(
        {
            {1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);

    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgBase, base));
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgScale, scale));

    auto srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<T>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i] = MakePlanarHostImage<T>(i, width, height, channels);
        ASSERT_NO_FATAL_FAILURE(UploadPlanarTensorSample(*srcAccess, i, srcVec[i], width, height, channels));
    }

    cvcuda::Normalize normalizeOp;
    EXPECT_NO_THROW(normalizeOp(stream, imgSrc, imgBase, imgScale, imgDst, globalScale, globalShift, 0.f, normalScale));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<T> test = DownloadPlanarTensorSample<T>(*dstAccess, i, width, height, channels);
        std::vector<T> gold
            = MakeNormalizeGold<T>(srcVec[i], width, height, channels, base, scale, globalScale, globalShift);
        ExpectPlanarVectorsNear(gold, test);
    }
}

template<typename T>
static void RunPlanarVarShapeNormalizeCase(nvcv::ImageFormat fmt, int width, int height, int numImages)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int channels = fmt.numChannels();

    std::vector<float> base;
    std::vector<float> scale;
    float              globalScale;
    float              globalShift;
    MakeSequentialPlanarParams<T>(channels, base, scale, globalScale, globalShift);

    std::vector<nvcv::Image>    imgSrc;
    std::vector<nvcv::Image>    imgDst;
    std::vector<std::vector<T>> srcVec(numImages);
    std::vector<nvcv::Size2D>   sizes(numImages);

    for (int i = 0; i < numImages; ++i)
    {
        sizes[i] = nvcv::Size2D{width + i * 3, height + i * 2};
        imgSrc.emplace_back(sizes[i], fmt);
        imgDst.emplace_back(sizes[i], fmt);
        srcVec[i] = MakePlanarHostImage<T>(i, sizes[i].w, sizes[i].h, channels);
        ASSERT_NO_FATAL_FAILURE(UploadPlanarImage(imgSrc[i], srcVec[i]));
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    nvcv::Tensor imgBase(
        {
            {1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);
    nvcv::Tensor imgScale(
        {
            {1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgBase, base));
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgScale, scale));

    cvcuda::Normalize normalizeOp;
    EXPECT_NO_THROW(
        normalizeOp(stream, batchSrc, imgBase, imgScale, batchDst, globalScale, globalShift, 0.f, normalScale));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<T> test = DownloadPlanarImage<T>(imgDst[i]);
        std::vector<T> gold
            = MakeNormalizeGold<T>(srcVec[i], sizes[i].w, sizes[i].h, channels, base, scale, globalScale, globalShift);
        ExpectPlanarVectorsNear(gold, test);
    }
}

// clang-format off

NVCV_TEST_SUITE_P(OpNormalize, test::ValueList<int, int, int, bool, bool, uint32_t, float, float, float>
{
    // width, height, numImages, scalarBase, scalarScale,         flags, globalScale, globalShift, epsilon,
    {     32,     33,         1,       true,        true,   normalScale,         0.f,         0.f,     0.f, },
    {     66,     55,         1,       true,        true,   normalScale,         1.f,         0.f,     0.f, },
    {    122,    212,         2,       true,        true,   normalScale,      1.234f,      43.21f,     0.f, },
    {    211,    102,         3,      false,       false,   normalScale,        1.1f,        0.1f,     0.f, },
    {     21,     12,         5,       true,        true, scaleIsStdDev,        1.2f,        0.2f,     0.f, },
    {     22,     12,         5,      false,        true, scaleIsStdDev,        1.3f,        0.3f,     0.f, },
    {     55,     23,         5,       true,       false, scaleIsStdDev,        1.2f,        0.2f,     0.f, },
    {     72,     88,         5,      false,       false, scaleIsStdDev,        1.2f,        0.2f,     0.f, },
    {     63,     32,         7,      false,        true,   normalScale,        1.3f,        0.3f,     0.f, },
    {     22,     13,         9,       true,       false,   normalScale,        1.4f,        0.4f,     0.f, },
    {     55,     33,         2,       true,       false, scaleIsStdDev,        2.1f,        1.1f,   1.23f, },
    {    444,    222,         4,       true,       false, scaleIsStdDev,        2.2f,        2.2f,   12.3f, }
});

// clang-format on

TEST_P(OpNormalize, tensor_correct_output)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int      width       = GetParamValue<0>();
    int      height      = GetParamValue<1>();
    int      numImages   = GetParamValue<2>();
    bool     scalarBase  = GetParamValue<3>();
    bool     scalarScale = GetParamValue<4>();
    uint32_t flags       = GetParamValue<5>();
    float    globalScale = GetParamValue<6>();
    float    globalShift = GetParamValue<7>();
    float    epsilon     = GetParamValue<8>();

    int baseWidth      = (scalarBase ? 1 : width);
    int scaleWidth     = (scalarScale ? 1 : width);
    int baseHeight     = (scalarBase ? 1 : height);
    int scaleHeight    = (scalarScale ? 1 : height);
    int baseNumImages  = (scalarBase ? 1 : numImages);
    int scaleNumImages = (scalarScale ? 1 : numImages);

    nvcv::ImageFormat baseFormat  = (scalarBase ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32);
    nvcv::ImageFormat scaleFormat = (scalarScale ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32);

    nvcv::ImageFormat fmt = nvcv::FMT_RGBA8;

    std::default_random_engine rng; // NOSONAR: test data only.

    // Create input tensor
    nvcv::Tensor imgSrc  = nvcv::util::CreateTensor(numImages, width, height, fmt);
    auto         srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<uint8_t>> srcVec(numImages);
    int                               srcVecRowStride = width * fmt.numChannels();
    for (int i = 0; i < numImages; ++i)
    {
        std::uniform_int_distribution<uint8_t> udist(0, 255);

        srcVec[i].resize(height * srcVecRowStride);
        std::ranges::generate(srcVec[i], [&udist, &rng]() { return udist(rng); });

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i].data(), srcVecRowStride,
                               srcVecRowStride, // vec has no padding
                               height, cudaMemcpyHostToDevice));
    }

    // Create base tensor
    nvcv::Tensor imgBase(baseNumImages, {baseWidth, baseHeight}, baseFormat);
    auto         baseData = imgBase.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, baseData);
    auto baseAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*baseData);
    ASSERT_TRUE(baseAccess);

    std::vector<std::vector<float>> baseVec(baseNumImages);
    int                             baseVecRowStride = baseWidth * baseFormat.numChannels();
    for (int i = 0; i < baseNumImages; ++i)
    {
        std::uniform_real_distribution<float> udist(0, 255.f);

        baseVec[i].resize(baseHeight * baseVecRowStride);
        std::ranges::generate(baseVec[i], [&udist, &rng]() { return udist(rng); });

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(baseAccess->sampleData(i), baseAccess->rowStride(), baseVec[i].data(),
                                            baseVecRowStride * sizeof(float),
                                            baseVecRowStride * sizeof(float), // vec has no padding
                                            baseHeight, cudaMemcpyHostToDevice));
    }

    // Create scale tensor
    nvcv::Tensor imgScale(scaleNumImages, {scaleWidth, scaleHeight}, scaleFormat);
    auto         scaleData = imgScale.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, scaleData);
    auto scaleAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*scaleData);
    ASSERT_TRUE(scaleAccess);

    std::vector<std::vector<float>> scaleVec(scaleNumImages);
    assert(scaleFormat.numPlanes() == 1);
    int scaleVecRowStride = scaleWidth * scaleFormat.numChannels();
    for (int i = 0; i < scaleNumImages; ++i)
    {
        std::uniform_real_distribution<float> udist(0, 1.f);

        scaleVec[i].resize(scaleHeight * scaleVecRowStride);
        std::ranges::generate(scaleVec[i], [&udist, &rng]() { return udist(rng); });

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(scaleAccess->sampleData(i), scaleAccess->rowStride(), scaleVec[i].data(),
                                            scaleVecRowStride * sizeof(float),
                                            scaleVecRowStride * sizeof(float), // vec has no padding
                                            scaleHeight, cudaMemcpyHostToDevice));
    }

    // Create dest tensor
    nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, fmt);

    // Generate test result
    cvcuda::Normalize normalizeOp;
    EXPECT_NO_THROW(normalizeOp(stream, imgSrc, imgBase, imgScale, imgDst, globalScale, globalShift, epsilon, flags));

    // Get test data back
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // Check result
    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);

    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    int dstVecRowStride = width * fmt.numChannels();
    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);

        std::vector<uint8_t> testVec(height * dstVecRowStride);

        // Copy output data to Host
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), dstVecRowStride, dstAccess->sampleData(i), dstAccess->rowStride(),
                               dstVecRowStride, // vec has no padding
                               height, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> goldVec(height * dstVecRowStride);

        int bi = baseNumImages == 1 ? 0 : i;
        int si = scaleNumImages == 1 ? 0 : i;

        // Generate gold result
        Normalize({
            goldVec,
            dstVecRowStride,
            srcVec[i],
            srcVecRowStride,
            {     width,      height},
            fmt,
            baseVec[bi],
            baseVecRowStride,
            { baseWidth,  baseHeight},
            baseFormat,
            scaleVec[si],
            scaleVecRowStride,
            {scaleWidth, scaleHeight},
            scaleFormat,
            globalScale,
            globalShift,
            epsilon,
            flags
        });

        EXPECT_EQ(goldVec, testVec);
    }
}

// Shared fixed parameters for the inverse-std-dev vectorized/hoisted coverage cases below.
static constexpr float kStdDevGlobalScale = 1.7f;
static constexpr float kStdDevGlobalShift = 3.5f;

// Deterministic host fills shared by the inverse-std-dev tensor and var-shape helpers. The SAME
// host data feeds both the device upload and the gold computation, preserving bit-exactness; using
// fixed index-based formulas (instead of a PRNG) keeps the values reproducible without flagging the
// cpp:S2245 security hotspot.
//   src bytes in [0,255]; base in [0,255); scale in [0.1, 2.0] (strictly positive).
static void FillDeterministicSrc(std::vector<uint8_t> &dst)
{
    for (size_t k = 0; k < dst.size(); ++k)
    {
        dst[k] = static_cast<uint8_t>((k * 37 + 11) & 0xFF);
    }
}

static void FillDeterministicBaseScale(std::vector<float> &base, std::vector<float> &scale)
{
    for (size_t k = 0; k < base.size(); ++k)
    {
        base[k] = static_cast<float>((k * 53) % 256);
    }
    for (size_t k = 0; k < scale.size(); ++k)
    {
        scale[k] = 0.1f + static_cast<float>((k * 7) % 20) * 0.1f;
    }
}

// Uploads a single-sample F32 param tensor (base or scale) from host data via a contiguous copy.
static void UploadParamTensor(const nvcv::Tensor &tensor, const std::vector<float> &host)
{
    auto data = tensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, data);
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    ASSERT_TRUE(access);
    const size_t count = host.size() / access->numSamples();
    ASSERT_EQ(host.size(), count * access->numSamples());
    for (int n = 0; n < access->numSamples(); ++n)
    {
        ASSERT_EQ(cudaSuccess, cudaMemcpy(access->sampleData(n), host.data() + n * count, count * sizeof(float),
                                          cudaMemcpyHostToDevice));
    }
}

// Builds the gold image for sample i against the shared reference Normalize() and EXPECT_EQ-compares
// it to the device result. Shared by the tensor and var-shape inverse-std-dev helpers. `flags` selects
// the inverse-std-dev or the plain-scale formula so the same helper covers both dispatch halves.
static void ExpectGoldEquals(std::vector<uint8_t> &testVec, const std::vector<uint8_t> &srcVec, int srcRowStride,
                             nvcv::Size2D size, nvcv::ImageFormat fmt, const std::vector<float> &baseVec,
                             const std::vector<float> &scaleVec, int paramRowStride, nvcv::Size2D paramSize,
                             nvcv::ImageFormat paramFmt, float epsilon,
                             uint32_t flags = CVCUDA_NORMALIZE_SCALE_IS_STDDEV)
{
    std::vector<uint8_t> goldVec(testVec.size());
    Normalize({goldVec, srcRowStride, srcVec, srcRowStride, size, fmt, baseVec, paramRowStride, paramSize, paramFmt,
               scaleVec, paramRowStride, paramSize, paramFmt, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags});

    EXPECT_EQ(goldVec, testVec);
}

// Inverse-std-dev base/scale broadcast modes exercised by the consolidated tensor/var-shape helpers:
//   Scalar     -> 1 x 1 x 1 x 1 F32 param, broadcast over every sample/pixel/channel
//   PerPixel   -> N x H x W x 1 F32 param, one base/scale per src pixel (single-channel src)
//   PerChannel -> 1 x 1 x 1 x C param (RGBf32/RGBAf32), broadcast over the spatial extent
enum class ParamMode
{
    Scalar,
    PerPixel,
    PerChannel,
    PerSample
};

// The F32 param image-format that pairs with a given mode and channel count.
static nvcv::ImageFormat ParamFormatFor(ParamMode mode, int channels)
{
    if (mode == ParamMode::PerChannel)
    {
        return channels == 3 ? nvcv::FMT_RGBf32 : nvcv::FMT_RGBAf32;
    }
    return nvcv::FMT_F32;
}

// Builds, fills (deterministically) and uploads the base/scale param tensors for a given mode. The
// per-sample host data is returned in baseVec/scaleVec so the gold can reuse the exact same values:
//   Scalar/PerChannel -> one host vector (index 0); PerPixel -> one host vector per sample.
// paramW/paramH/paramRowStride report the per-sample param geometry the gold loop needs.
static void MakeStdDevParam(ParamMode mode, nvcv::ImageFormat paramFmt, int channels, int width, int height,
                            int numImages, nvcv::Tensor &imgBase, nvcv::Tensor &imgScale,
                            std::vector<std::vector<float>> &baseVec, std::vector<std::vector<float>> &scaleVec,
                            int &paramW, int &paramH, int &paramRowStride)
{
    if (mode == ParamMode::PerChannel)
    {
        imgBase = nvcv::Tensor(
            {
                {1, 1, 1, channels},
                nvcv::TENSOR_NHWC
        },
            paramFmt.planeDataType(0));
        imgScale = nvcv::Tensor(
            {
                {1, 1, 1, channels},
                nvcv::TENSOR_NHWC
        },
            paramFmt.planeDataType(0));
        baseVec.assign(1, std::vector<float>(channels));
        scaleVec.assign(1, std::vector<float>(channels));
        FillDeterministicBaseScale(baseVec[0], scaleVec[0]);
        UploadParamTensor(imgBase, baseVec[0]);
        UploadParamTensor(imgScale, scaleVec[0]);
        paramW = paramH = paramRowStride = 1; // unused by the PerChannel gold (paramRowStride==channels passed there)
        return;
    }

    const int paramN = (mode == ParamMode::PerPixel || mode == ParamMode::PerSample) ? numImages : 1;
    paramW           = (mode == ParamMode::PerPixel) ? width : 1;
    paramH           = (mode == ParamMode::PerPixel) ? height : 1;
    paramRowStride   = paramW;

    imgBase  = nvcv::Tensor(paramN, {paramW, paramH}, paramFmt);
    imgScale = nvcv::Tensor(paramN, {paramW, paramH}, paramFmt);
    baseVec.assign(paramN, {});
    scaleVec.assign(paramN, {});

    auto baseData  = imgBase.exportData<nvcv::TensorDataStridedCuda>();
    auto scaleData = imgScale.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, baseData);
    ASSERT_NE(nullptr, scaleData);
    auto baseAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*baseData);
    auto scaleAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*scaleData);
    ASSERT_TRUE(baseAccess);
    ASSERT_TRUE(scaleAccess);
    for (int i = 0; i < paramN; ++i)
    {
        baseVec[i].resize(static_cast<size_t>(paramH) * paramRowStride);
        scaleVec[i].resize(static_cast<size_t>(paramH) * paramRowStride);
        FillDeterministicBaseScale(baseVec[i], scaleVec[i]);
        if (mode == ParamMode::PerSample)
        {
            baseVec[i][0] += static_cast<float>(i) * 13.f;
            scaleVec[i][0] += static_cast<float>(i) * 0.25f;
        }
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(baseAccess->sampleData(i), baseAccess->rowStride(), baseVec[i].data(),
                                            paramRowStride * sizeof(float), paramRowStride * sizeof(float), paramH,
                                            cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(scaleAccess->sampleData(i), scaleAccess->rowStride(), scaleVec[i].data(),
                                            paramRowStride * sizeof(float), paramRowStride * sizeof(float), paramH,
                                            cudaMemcpyHostToDevice));
    }
}

// Consolidated inverse-std-dev tensor coverage (channels==1 U8 with Scalar/PerPixel param, or
// interleaved RGB8/RGBA8 with PerChannel param). The SAME deterministic host data feeds both the
// device upload and the shared gold, preserving bit-exactness. Exercises the vectorized
// single-channel uchar4 kernel and the hoisted NIX-pixels-per-thread interleaved kernel across the
// vector body (W aligned) and the scalar/per-pixel tail (W unaligned), plus every broadcast branch.
static void RunTensorStdDevCase(nvcv::ImageFormat fmt, int width, int height, int numImages, ParamMode mode,
                                uint32_t flags = CVCUDA_NORMALIZE_SCALE_IS_STDDEV)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon  = (mode == ParamMode::PerChannel) ? 0.234f : 0.123f;
    const int               channels = fmt.numChannels();
    const nvcv::ImageFormat paramFmt = ParamFormatFor(mode, channels);

    nvcv::Tensor imgSrc  = nvcv::util::CreateTensor(numImages, width, height, fmt);
    auto         srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<uint8_t>> srcVec(numImages);
    const int                         srcRowStride = width * channels;
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i].resize(static_cast<size_t>(height) * srcRowStride);
        FillDeterministicSrc(srcVec[i]);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i].data(),
                                            srcRowStride, srcRowStride, height, cudaMemcpyHostToDevice));
    }

    nvcv::Tensor                    imgBase;
    nvcv::Tensor                    imgScale;
    std::vector<std::vector<float>> baseVec;
    std::vector<std::vector<float>> scaleVec;
    int                             paramW         = 1;
    int                             paramH         = 1;
    int                             paramRowStride = 1;
    MakeStdDevParam(mode, paramFmt, channels, width, height, numImages, imgBase, imgScale, baseVec, scaleVec, paramW,
                    paramH, paramRowStride);

    nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, fmt);

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    const int dstRowStride = srcRowStride;
    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<uint8_t> testVec(static_cast<size_t>(height) * dstRowStride);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testVec.data(), dstRowStride, dstAccess->sampleData(i),
                                            dstAccess->rowStride(), dstRowStride, height, cudaMemcpyDeviceToHost));

        if (mode == ParamMode::PerChannel)
        {
            ExpectGoldEquals(testVec, srcVec[i], dstRowStride, {width, height}, fmt, baseVec[0], scaleVec[0], channels,
                             {1, 1}, paramFmt, epsilon, flags);
        }
        else
        {
            const auto bi = (mode == ParamMode::PerPixel || mode == ParamMode::PerSample) ? i : 0;
            ExpectGoldEquals(testVec, srcVec[i], dstRowStride, {width, height}, fmt, baseVec[bi], scaleVec[bi],
                             paramRowStride, {paramW, paramH}, paramFmt, epsilon, flags);
        }
    }
}

TEST(OpNormalize, tensor_u8_single_channel_stddev_vectorized)
{
    RunTensorStdDevCase(nvcv::FMT_U8, 1920, 4, 2, ParamMode::Scalar);   // W%4==0, vector body, scalar base/scale
    RunTensorStdDevCase(nvcv::FMT_U8, 1920, 3, 1, ParamMode::PerPixel); // W%4==0, per-pixel base/scale
    RunTensorStdDevCase(nvcv::FMT_U8, 23, 5, 2, ParamMode::Scalar);     // W%4!=0, scalar-tail branch
    RunTensorStdDevCase(nvcv::FMT_U8, 21, 7, 1, ParamMode::PerPixel);   // W%4!=0 tail + per-pixel base/scale
}

// Plain-scale (flags == 0) twin of tensor_u8_single_channel_stddev_vectorized and
// tensor_interleaved_per_channel_stddev_hoist. The plain-scale half of the interleaved dispatch has
// no benchmark row and, before this test, no per-channel bit-exact coverage for RGB8 at all: only
// RGBA8 was covered by tensor_correct_output. Same deterministic host data and same independent
// reference, so the assertion stays bit-exact.
TEST(OpNormalize, tensor_interleaved_plain_scale_ref)
{
    for (nvcv::ImageFormat fmt : {nvcv::FMT_RGB8, nvcv::FMT_RGBA8})
    {
        RunTensorStdDevCase(fmt, 1920, 4, 2, ParamMode::PerChannel, normalScale); // wide body
        RunTensorStdDevCase(fmt, 257, 5, 1, ParamMode::PerChannel, normalScale);  // body + tail
        RunTensorStdDevCase(fmt, 13, 3, 2, ParamMode::PerChannel, normalScale);   // pure tail
    }
    RunTensorStdDevCase(nvcv::FMT_U8, 1920, 4, 2, ParamMode::Scalar, normalScale);
    RunTensorStdDevCase(nvcv::FMT_U8, 100, 5, 2, ParamMode::Scalar, normalScale);
    RunTensorStdDevCase(nvcv::FMT_U8, 21, 7, 1, ParamMode::PerPixel, normalScale);
}

TEST(OpNormalize, tensor_interleaved_per_sample_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunTensorStdDevCase(nvcv::FMT_RGB8, 256, 4, 2, ParamMode::PerSample, flags);
        RunTensorStdDevCase(nvcv::FMT_RGB8, 257, 3, 2, ParamMode::PerSample, flags);
    }
}

static void RunTensorU8SingleChannelStdDevVec4Stride(ParamMode mode)
{
    constexpr int   width        = 22;
    constexpr int   height       = 3;
    constexpr int   rowStride    = 24; // 4-byte aligned but deliberately not 16-byte aligned.
    constexpr int   sampleStride = rowStride * height;
    constexpr float epsilon      = 0.123f;

    NVCVByte *srcPtr = nullptr;
    NVCVByte *dstPtr = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&srcPtr, sampleStride));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dstPtr, sampleStride));

    auto wrapTensor = [=](NVCVByte *ptr)
    {
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = ptr;
        buffer.strides[0] = sampleStride;
        buffer.strides[1] = rowStride;
        buffer.strides[2] = 1;
        buffer.strides[3] = 1;
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
            nvcv::TensorShape{{1, height, width, 1}, "NHWC"},
            nvcv::TYPE_U8, buffer
        });
    };

    nvcv::Tensor src = wrapTensor(srcPtr);
    nvcv::Tensor dst = wrapTensor(dstPtr);

    std::vector<uint8_t> srcVec(width * height);
    FillDeterministicSrc(srcVec);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy2D(srcPtr, rowStride, srcVec.data(), width, width, height, cudaMemcpyHostToDevice));

    nvcv::Tensor                    base;
    nvcv::Tensor                    scale;
    std::vector<std::vector<float>> baseVec;
    std::vector<std::vector<float>> scaleVec;
    int                             paramW;
    int                             paramH;
    int                             paramRowStride;
    MakeStdDevParam(mode, nvcv::FMT_F32, 1, width, height, 1, base, scale, baseVec, scaleVec, paramW, paramH,
                    paramRowStride);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::Normalize op;
    EXPECT_NO_THROW(op(stream, src, base, scale, dst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon,
                       CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    std::vector<uint8_t> testVec(width * height);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy2D(testVec.data(), width, dstPtr, rowStride, width, height, cudaMemcpyDeviceToHost));
    ExpectGoldEquals(testVec, srcVec, width, {width, height}, nvcv::FMT_U8, baseVec[0], scaleVec[0], paramRowStride,
                     {paramW, paramH}, nvcv::FMT_F32, epsilon);

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
    ASSERT_EQ(cudaSuccess, cudaFree(srcPtr));
    ASSERT_EQ(cudaSuccess, cudaFree(dstPtr));
}

TEST(OpNormalize, tensor_u8_single_channel_stddev_vec4_stride)
{
    RunTensorU8SingleChannelStdDevVec4Stride(ParamMode::PerPixel);
}

TEST(OpNormalize, tensor_u8_single_channel_stddev_vec4_scalar_broadcast)
{
    RunTensorU8SingleChannelStdDevVec4Stride(ParamMode::Scalar);
}

// Bit-exact coverage for the vectorized single-channel F32 (NHWC) inverse-std-dev path. The reference
// is the device scalar kernel itself (run on the same data via the 3-channel F32 dispatch, which is
// untouched and uses the per-element normalizeInvStdDevKernel): the spec's bit-exact contract is that
// the vectorized path's output is byte-for-byte identical to the scalar kernel's, not to a host re-
// derivation (device FMA contraction differs from a naive host expression). Single-channel input is
// compared per element against one channel of a 3-channel run fed the identical per-pixel values, so
// any difference is purely the vectorization. Widths that are and are not a multiple of 16 (the float4
// ILP block) cover both the vector body and the scalar tail.
static void RunTensorF32SingleChannelStdDevCase(int width, int height, int numImages)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float epsilon  = 0.123f;
    const float baseVal  = 2.5f;
    const float scaleVal = 0.8f;

    // Deterministic per-pixel source values, shared by the single-channel (vectorized) run and the
    // 3-channel (scalar reference) run.
    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i].resize(static_cast<size_t>(height) * width);
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                srcVec[i][y * width + x] = 7.0f + static_cast<float>(i) * 1.5f + static_cast<float>(y) * 0.25f
                                         + static_cast<float>(x) * 0.5f;
            }
        }
    }

    cvcuda::Normalize op;

    // Run 1: single-channel F32 -> vectorized float4 ILP path.
    std::vector<std::vector<float>> vecOut(numImages);
    {
        nvcv::Tensor imgSrc = nvcv::util::CreateTensor(numImages, width, height, nvcv::FMT_F32);
        nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, nvcv::FMT_F32);
        auto sAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*imgSrc.exportData<nvcv::TensorDataStridedCuda>());
        auto dAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*imgDst.exportData<nvcv::TensorDataStridedCuda>());
        ASSERT_TRUE(sAcc && dAcc);
        for (int i = 0; i < numImages; ++i)
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy2D(sAcc->sampleData(i), sAcc->rowStride(), srcVec[i].data(), width * sizeof(float),
                                   width * sizeof(float), height, cudaMemcpyHostToDevice));

        nvcv::Tensor imgBase(1, {1, 1}, nvcv::FMT_F32);
        nvcv::Tensor imgScale(1, {1, 1}, nvcv::FMT_F32);
        UploadParamTensor(imgBase, {baseVal});
        UploadParamTensor(imgScale, {scaleVal});

        EXPECT_NO_THROW(op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon,
                           CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        for (int i = 0; i < numImages; ++i)
        {
            vecOut[i].resize(static_cast<size_t>(height) * width);
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy2D(vecOut[i].data(), width * sizeof(float), dAcc->sampleData(i), dAcc->rowStride(),
                                   width * sizeof(float), height, cudaMemcpyDeviceToHost));
        }
    }

    // Run 2: 3-channel F32 with the same value replicated to every channel -> scalar reference kernel.
    std::vector<std::vector<float>> refOut(numImages);
    {
        nvcv::Tensor imgSrc = nvcv::util::CreateTensor(numImages, width, height, nvcv::FMT_RGBf32);
        nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, nvcv::FMT_RGBf32);
        auto sAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*imgSrc.exportData<nvcv::TensorDataStridedCuda>());
        auto dAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*imgDst.exportData<nvcv::TensorDataStridedCuda>());
        ASSERT_TRUE(sAcc && dAcc);
        for (int i = 0; i < numImages; ++i)
        {
            std::vector<float> interleaved(static_cast<size_t>(height) * width * 3);
            for (int p = 0; p < height * width; ++p)
                interleaved[p * 3 + 0] = interleaved[p * 3 + 1] = interleaved[p * 3 + 2] = srcVec[i][p];
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(sAcc->sampleData(i), sAcc->rowStride(), interleaved.data(),
                                                width * 3 * sizeof(float), width * 3 * sizeof(float), height,
                                                cudaMemcpyHostToDevice));
        }

        // Scalar (1x1x1x1) base/scale broadcasts over the channels too, so each channel sees identical
        // base/scale -- matching the single-channel run's per-element inputs exactly.
        nvcv::Tensor imgBase(1, {1, 1}, nvcv::FMT_F32);
        nvcv::Tensor imgScale(1, {1, 1}, nvcv::FMT_F32);
        UploadParamTensor(imgBase, {baseVal});
        UploadParamTensor(imgScale, {scaleVal});

        EXPECT_NO_THROW(op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon,
                           CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        for (int i = 0; i < numImages; ++i)
        {
            std::vector<float> interleaved(static_cast<size_t>(height) * width * 3);
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy2D(interleaved.data(), width * 3 * sizeof(float), dAcc->sampleData(i),
                                   dAcc->rowStride(), width * 3 * sizeof(float), height, cudaMemcpyDeviceToHost));
            refOut[i].resize(static_cast<size_t>(height) * width);
            for (int p = 0; p < height * width; ++p) refOut[i][p] = interleaved[p * 3 + 0];
        }
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        // Byte-for-byte identical to the scalar kernel's output.
        EXPECT_EQ(0, std::memcmp(refOut[i].data(), vecOut[i].data(), refOut[i].size() * sizeof(float)));
    }
}

TEST(OpNormalize, tensor_f32_single_channel_stddev_vectorized)
{
    RunTensorF32SingleChannelStdDevCase(1920, 4, 2); // W%16==0, float4 vector body
    RunTensorF32SingleChannelStdDevCase(67, 5, 2);   // W%16!=0, vector body + scalar tail
    RunTensorF32SingleChannelStdDevCase(9, 3, 1);    // small width, mostly tail
}

TEST(OpNormalize, tensor_f32_single_channel_stddev_mixed_parameter_broadcast)
{
    // Existing single-channel stddev coverage uses scalar/scalar parameters; exercise both
    // independent x-broadcast states in the float4 vector body with complementary mixed cases.
    constexpr int width            = 64;
    constexpr int height           = 3;
    const float   epsilon          = 0.123f;
    const float   scalarBaseValue  = 2.5f;
    const float   scalarScaleValue = 0.8f;

    std::vector<float> srcVec(static_cast<size_t>(width) * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            srcVec[y * width + x] = 7.0f + static_cast<float>(y) * 0.25f + static_cast<float>(x) * 0.5f;

    std::vector<float> basePixels(srcVec.size());
    std::vector<float> scalePixels(srcVec.size());
    FillDeterministicBaseScale(basePixels, scalePixels);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::Normalize op;

    auto upload = [](const nvcv::Tensor &tensor, const std::vector<float> &values, int rowWidth, int rowHeight)
    {
        auto data = tensor.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, data);
        auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
        ASSERT_TRUE(access);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(access->sampleData(0), access->rowStride(), values.data(), rowWidth * sizeof(float),
                               rowWidth * sizeof(float), rowHeight, cudaMemcpyHostToDevice));
    };

    auto runCase = [&](bool scalarBase)
    {
        const int baseWidth   = scalarBase ? 1 : width;
        const int baseHeight  = scalarBase ? 1 : height;
        const int scaleWidth  = scalarBase ? width : 1;
        const int scaleHeight = scalarBase ? height : 1;

        nvcv::Tensor src   = nvcv::util::CreateTensor(1, width, height, nvcv::FMT_F32);
        nvcv::Tensor dst   = nvcv::util::CreateTensor(1, width, height, nvcv::FMT_F32);
        auto         base  = nvcv::Tensor(1, {baseWidth, baseHeight}, nvcv::FMT_F32);
        auto         scale = nvcv::Tensor(1, {scaleWidth, scaleHeight}, nvcv::FMT_F32);

        upload(src, srcVec, width, height);

        if (scalarBase)
        {
            upload(base, {scalarBaseValue}, 1, 1);
            upload(scale, scalePixels, width, height);
        }
        else
        {
            upload(base, basePixels, width, height);
            upload(scale, {scalarScaleValue}, 1, 1);
        }

        EXPECT_NO_THROW(op(stream, src, base, scale, dst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon,
                           CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

        auto dstAccess
            = nvcv::TensorDataAccessStridedImagePlanar::Create(*dst.exportData<nvcv::TensorDataStridedCuda>());
        ASSERT_TRUE(dstAccess);
        std::vector<float> testVec(srcVec.size());
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), width * sizeof(float), dstAccess->sampleData(0), dstAccess->rowStride(),
                               width * sizeof(float), height, cudaMemcpyDeviceToHost));

        std::vector<float> gold(srcVec.size());
        for (size_t i = 0; i < gold.size(); ++i)
        {
            const float baseValue  = scalarBase ? scalarBaseValue : basePixels[i];
            const float scaleValue = scalarBase ? scalePixels[i] : scalarScaleValue;
            const float mul        = 1.0f / std::sqrt(scaleValue * scaleValue + epsilon);
            gold[i]                = (srcVec[i] - baseValue) * mul * kStdDevGlobalScale + kStdDevGlobalShift;
        }
        ExpectPlanarVectorsNear(gold, testVec);
    };

    runCase(true);  // scalar base, per-pixel scale
    runCase(false); // per-pixel base, scalar scale
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// Single-channel F32 var-shape inverse-std-dev: drives the vectorized float4 ILP var-shape path and
// byte-compares it against the untouched scalar var-shape kernel. The reference run uses a 3-channel
// F32 var-shape batch (replicating each value to all 3 channels) with a scalar (1x1) base/scale, which
// broadcasts identically across channels -- so each channel's per-element inputs match the
// single-channel run exactly, and the 3-channel batch never takes the single-channel vec path.
// Per-image widths cover a full float4-group body (W%4==0) and a sub-group tail (W%4!=0).
static void RunVarShapeF32SingleChannelStdDevCase(const std::vector<nvcv::Size2D> &sizes)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float epsilon   = 0.123f;
    const float baseVal   = 2.5f;
    const float scaleVal  = 0.8f;
    const auto  numImages = static_cast<int>(sizes.size());

    // Deterministic per-pixel source values, shared by the single-channel (vectorized) run and the
    // 3-channel (scalar reference) run.
    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i].resize(static_cast<size_t>(sizes[i].h) * sizes[i].w);
        for (int y = 0; y < sizes[i].h; ++y)
            for (int x = 0; x < sizes[i].w; ++x)
                srcVec[i][y * sizes[i].w + x] = 7.0f + static_cast<float>(i) * 1.5f + static_cast<float>(y) * 0.25f
                                              + static_cast<float>(x) * 0.5f;
    }

    cvcuda::Normalize op;

    nvcv::Tensor imgBase(1, {1, 1}, nvcv::FMT_F32);
    nvcv::Tensor imgScale(1, {1, 1}, nvcv::FMT_F32);
    UploadParamTensor(imgBase, {baseVal});
    UploadParamTensor(imgScale, {scaleVal});

    // Run 1: single-channel F32 var-shape -> vectorized float4 ILP path.
    std::vector<std::vector<float>> vecOut(numImages);
    {
        std::vector<nvcv::Image> imgSrc;
        std::vector<nvcv::Image> imgDst;
        for (int i = 0; i < numImages; ++i)
        {
            imgSrc.emplace_back(sizes[i], nvcv::FMT_F32);
            imgDst.emplace_back(sizes[i], nvcv::FMT_F32);
            auto sData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(sData, nvcv::NullOpt);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(sData->plane(0).basePtr, sData->plane(0).rowStride, srcVec[i].data(),
                                                sizes[i].w * sizeof(float), sizes[i].w * sizeof(float), sizes[i].h,
                                                cudaMemcpyHostToDevice));
        }
        nvcv::ImageBatchVarShape batchSrc(numImages);
        nvcv::ImageBatchVarShape batchDst(numImages);
        batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
        batchDst.pushBack(imgDst.begin(), imgDst.end());

        EXPECT_NO_THROW(op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift,
                           epsilon, CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        for (int i = 0; i < numImages; ++i)
        {
            auto dData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(dData, nvcv::NullOpt);
            vecOut[i].resize(static_cast<size_t>(sizes[i].h) * sizes[i].w);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(vecOut[i].data(), sizes[i].w * sizeof(float), dData->plane(0).basePtr,
                                                dData->plane(0).rowStride, sizes[i].w * sizeof(float), sizes[i].h,
                                                cudaMemcpyDeviceToHost));
        }
    }

    // Run 2: 3-channel F32 var-shape with the same value replicated to every channel -> scalar kernel.
    std::vector<std::vector<float>> refOut(numImages);
    {
        std::vector<nvcv::Image> imgSrc;
        std::vector<nvcv::Image> imgDst;
        for (int i = 0; i < numImages; ++i)
        {
            imgSrc.emplace_back(sizes[i], nvcv::FMT_RGBf32);
            imgDst.emplace_back(sizes[i], nvcv::FMT_RGBf32);
            std::vector<float> interleaved(static_cast<size_t>(sizes[i].h) * sizes[i].w * 3);
            for (int p = 0; p < sizes[i].h * sizes[i].w; ++p)
                interleaved[p * 3 + 0] = interleaved[p * 3 + 1] = interleaved[p * 3 + 2] = srcVec[i][p];
            auto sData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(sData, nvcv::NullOpt);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(sData->plane(0).basePtr, sData->plane(0).rowStride, interleaved.data(),
                                                sizes[i].w * 3 * sizeof(float), sizes[i].w * 3 * sizeof(float),
                                                sizes[i].h, cudaMemcpyHostToDevice));
        }
        nvcv::ImageBatchVarShape batchSrc(numImages);
        nvcv::ImageBatchVarShape batchDst(numImages);
        batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
        batchDst.pushBack(imgDst.begin(), imgDst.end());

        EXPECT_NO_THROW(op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift,
                           epsilon, CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        for (int i = 0; i < numImages; ++i)
        {
            auto dData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(dData, nvcv::NullOpt);
            std::vector<float> interleaved(static_cast<size_t>(sizes[i].h) * sizes[i].w * 3);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(interleaved.data(), sizes[i].w * 3 * sizeof(float),
                                                dData->plane(0).basePtr, dData->plane(0).rowStride,
                                                sizes[i].w * 3 * sizeof(float), sizes[i].h, cudaMemcpyDeviceToHost));
            refOut[i].resize(static_cast<size_t>(sizes[i].h) * sizes[i].w);
            for (int p = 0; p < sizes[i].h * sizes[i].w; ++p) refOut[i][p] = interleaved[p * 3 + 0];
        }
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        // Byte-for-byte identical to the scalar var-shape kernel's output.
        EXPECT_EQ(0, std::memcmp(refOut[i].data(), vecOut[i].data(), refOut[i].size() * sizeof(float)));
    }
}

TEST(OpNormalize, varshape_f32_single_channel_stddev_vectorized)
{
    RunVarShapeF32SingleChannelStdDevCase({
        {1920, 4}, // W%4==0, full float4-group body
        {1923, 3}  // W%4!=0, body + scalar tail
    });
    RunVarShapeF32SingleChannelStdDevCase({
        {9, 3}, // small width, mostly tail
        {8, 5}  // exactly two float4 groups
    });
}

TEST(OpNormalize, tensor_interleaved_per_channel_stddev_hoist)
{
    RunTensorStdDevCase(nvcv::FMT_RGB8, 1920, 4, 2, ParamMode::PerChannel);  // uchar3, NIX vector body
    RunTensorStdDevCase(nvcv::FMT_RGB8, 257, 5, 1, ParamMode::PerChannel);   // uchar3, NIX tail
    RunTensorStdDevCase(nvcv::FMT_RGBA8, 1920, 4, 2, ParamMode::PerChannel); // uchar4, NIX vector body
    RunTensorStdDevCase(nvcv::FMT_RGBA8, 259, 3, 1, ParamMode::PerChannel);  // uchar4, NIX tail
}

// Consolidated inverse-std-dev var-shape coverage: single-channel U8 with Scalar param, or
// interleaved RGB8/RGBA8 with PerChannel param. Per-image widths differ so both the vectorized
// uchar4 body / hoisted NIX body and the W-unaligned tail are covered. Each image is compared
// against the shared gold bit-for-bit.
static void RunVarShapeStdDevCase(nvcv::ImageFormat fmt, const std::vector<nvcv::Size2D> &sizes, ParamMode mode)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon   = (mode == ParamMode::PerChannel) ? 0.234f : 0.123f;
    const int               channels  = fmt.numChannels();
    const nvcv::ImageFormat paramFmt  = ParamFormatFor(mode, channels);
    const auto              numImages = static_cast<int>(sizes.size());

    std::vector<nvcv::Image>          imgSrc;
    std::vector<std::vector<uint8_t>> srcVec(numImages);
    std::vector<int>                  srcRowStride(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(sizes[i], fmt);
        srcRowStride[i] = sizes[i].w * channels;

        srcVec[i].resize(static_cast<size_t>(sizes[i].h) * srcRowStride[i]);
        FillDeterministicSrc(srcVec[i]);

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i].data(),
                                            srcRowStride[i], srcRowStride[i], sizes[i].h, cudaMemcpyHostToDevice));
    }
    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    // Scalar param keeps a single host value (single-channel src); PerChannel broadcasts 1x1x1xC.
    nvcv::Tensor                    imgBase;
    nvcv::Tensor                    imgScale;
    std::vector<std::vector<float>> baseVec;
    std::vector<std::vector<float>> scaleVec;
    if (mode == ParamMode::PerChannel)
    {
        int paramW         = 1;
        int paramH         = 1;
        int paramRowStride = 1;
        MakeStdDevParam(mode, paramFmt, channels, 0, 0, numImages, imgBase, imgScale, baseVec, scaleVec, paramW, paramH,
                        paramRowStride);
    }
    else
    {
        imgBase  = nvcv::Tensor(1, {1, 1}, paramFmt);
        imgScale = nvcv::Tensor(1, {1, 1}, paramFmt);
        baseVec.assign(1, std::vector<float>(1));
        scaleVec.assign(1, std::vector<float>(1));
        FillDeterministicBaseScale(baseVec[0], scaleVec[0]);
        UploadParamTensor(imgBase, baseVec[0]);
        UploadParamTensor(imgScale, scaleVec[0]);
    }

    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i)
    {
        imgDst.emplace_back(sizes[i], fmt);
    }
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::Normalize op;
    EXPECT_NO_THROW(op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon,
                       CVCUDA_NORMALIZE_SCALE_IS_STDDEV));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    const int          paramChannels = (mode == ParamMode::PerChannel) ? channels : 0;
    const nvcv::Size2D paramSz       = {1, 1};
    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);

        auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);

        const int            dstRowStride = srcRowStride[i];
        std::vector<uint8_t> testVec(static_cast<size_t>(sizes[i].h) * dstRowStride);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), dstRowStride, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowStride, sizes[i].h, cudaMemcpyDeviceToHost));

        ExpectGoldEquals(testVec, srcVec[i], dstRowStride, {sizes[i].w, sizes[i].h}, fmt, baseVec[0], scaleVec[0],
                         paramChannels, paramSz, paramFmt, epsilon);
    }
}

TEST(OpNormalize, varshape_u8_single_channel_stddev_vectorized)
{
    RunVarShapeStdDevCase(nvcv::FMT_U8,
                          {
                              {1920, 4},
                              {1923, 3}
    },
                          ParamMode::Scalar); // vector body + W%4 tail across differing per-image widths
    RunVarShapeStdDevCase(nvcv::FMT_U8,
                          {
                              {22, 5},
                              {21, 7},
                              {20, 3}
    },
                          ParamMode::Scalar); // small tail widths
}

TEST(OpNormalize, varshape_interleaved_per_channel_stddev_hoist)
{
    RunVarShapeStdDevCase(nvcv::FMT_RGB8,
                          {
                              {1920, 4},
                              {1923, 3}
    },
                          ParamMode::PerChannel); // uchar3, NIX body + tail
    RunVarShapeStdDevCase(nvcv::FMT_RGBA8,
                          {
                              {1920, 4},
                              {1925, 3}
    },
                          ParamMode::PerChannel); // uchar4, NIX body + tail
}

// Distinct per-channel (or scalar-broadcast) base/scale for the float reference cases. PerChannel
// fills C distinct values; Scalar fills one value and replicates it across channels so the host gold
// (MakeNormalizeGold, indexed per channel) matches the operator's broadcast exactly.
static void MakeFloatRefParams(ParamMode mode, nvcv::ImageFormat paramFmt, int channels, nvcv::Tensor &imgBase,
                               nvcv::Tensor &imgScale, std::vector<float> &goldBase, std::vector<float> &goldScale)
{
    if (mode == ParamMode::PerChannel)
    {
        imgBase = nvcv::Tensor(
            {
                {1, 1, 1, channels},
                nvcv::TENSOR_NHWC
        },
            paramFmt.planeDataType(0));
        imgScale = nvcv::Tensor(
            {
                {1, 1, 1, channels},
                nvcv::TENSOR_NHWC
        },
            paramFmt.planeDataType(0));
        goldBase.resize(channels);
        goldScale.resize(channels);
        FillDeterministicBaseScale(goldBase, goldScale);
        UploadParamTensor(imgBase, goldBase);
        UploadParamTensor(imgScale, goldScale);
    }
    else
    {
        imgBase  = nvcv::Tensor(1, {1, 1}, paramFmt);
        imgScale = nvcv::Tensor(1, {1, 1}, paramFmt);
        std::vector<float> b(1);
        std::vector<float> s(1);
        FillDeterministicBaseScale(b, s);
        UploadParamTensor(imgBase, b);
        UploadParamTensor(imgScale, s);
        goldBase.assign(channels, b[0]);
        goldScale.assign(channels, s[0]);
    }
}

// Independent math-correctness backstop for the FLOAT paths (single-channel F32 and interleaved
// float3/float4). The reference is the host C++ MakeNormalizeGold(), NOT the device scalar kernel, so
// EXPECT_NEAR(1e-4) is used: device FMA contraction differs from a naive host expression bit-for-bit.
// This is the only independent reference that exercises distinct per-channel base/scale on the
// interleaved float kernels; it complements the bit-identity memcmp-vs-scalar checks (which feed every
// channel the same value). Covers Scalar and PerChannel params, plain (normalScale) and inverse-std-
// dev (scaleIsStdDev) flags, and widths that do and do not fill the float4 vector body (scalar tail).
static void RunTensorFloatRefCase(nvcv::ImageFormat fmt, int width, int height, int numImages, ParamMode mode,
                                  uint32_t flags)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon  = 0.234f;
    const int               channels = fmt.numChannels();
    const nvcv::ImageFormat paramFmt = ParamFormatFor(mode, channels);
    const int               rowElems = width * channels;

    nvcv::Tensor imgSrc  = nvcv::util::CreateTensor(numImages, width, height, fmt);
    auto         srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i] = MakePlanarHostImage<float>(i, width, height, channels);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i].data(),
                               rowElems * sizeof(float), rowElems * sizeof(float), height, cudaMemcpyHostToDevice));
    }

    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    MakeFloatRefParams(mode, paramFmt, channels, imgBase, imgScale, goldBase, goldScale);

    nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, fmt);

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<float> testVec(static_cast<size_t>(height) * rowElems);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), rowElems * sizeof(float), dstAccess->sampleData(i),
                               dstAccess->rowStride(), rowElems * sizeof(float), height, cudaMemcpyDeviceToHost));
        std::vector<float> gold = MakeNormalizeGold<float>(srcVec[i], width, height, channels, goldBase, goldScale,
                                                           kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
        ExpectPlanarVectorsNear(gold, testVec);
    }
}

// Var-shape twin of RunTensorFloatRefCase: per-image widths differ so both the float4 vector body and
// the W-unaligned tail are exercised; each image is compared against the independent host gold.
static void RunVarShapeFloatRefCase(nvcv::ImageFormat fmt, const std::vector<nvcv::Size2D> &sizes, ParamMode mode,
                                    uint32_t flags)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon   = 0.234f;
    const int               channels  = fmt.numChannels();
    const nvcv::ImageFormat paramFmt  = ParamFormatFor(mode, channels);
    const auto              numImages = static_cast<int>(sizes.size());

    std::vector<nvcv::Image>        imgSrc;
    std::vector<std::vector<float>> srcVec(numImages);
    std::vector<int>                rowElems(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(sizes[i], fmt);
        rowElems[i] = sizes[i].w * channels;
        srcVec[i]   = MakePlanarHostImage<float>(i, sizes[i].w, sizes[i].h, channels);

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i].data(),
                                            rowElems[i] * sizeof(float), rowElems[i] * sizeof(float), sizes[i].h,
                                            cudaMemcpyHostToDevice));
    }
    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    MakeFloatRefParams(mode, paramFmt, channels, imgBase, imgScale, goldBase, goldScale);

    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i) imgDst.emplace_back(sizes[i], fmt);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);
        std::vector<float> testVec(static_cast<size_t>(sizes[i].h) * rowElems[i]);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testVec.data(), rowElems[i] * sizeof(float), dstData->plane(0).basePtr,
                                            dstData->plane(0).rowStride, rowElems[i] * sizeof(float), sizes[i].h,
                                            cudaMemcpyDeviceToHost));
        std::vector<float> gold
            = MakeNormalizeGold<float>(srcVec[i], sizes[i].w, sizes[i].h, channels, goldBase, goldScale,
                                       kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
        ExpectPlanarVectorsNear(gold, testVec);
    }
}

TEST(OpNormalize, tensor_f32_single_channel_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunTensorFloatRefCase(nvcv::FMT_F32, 1920, 4, 2, ParamMode::Scalar, flags); // W%16==0, float4 ILP body
        RunTensorFloatRefCase(nvcv::FMT_F32, 21, 7, 1, ParamMode::Scalar, flags);   // W%16!=0, scalar tail
    }
}

TEST(OpNormalize, tensor_interleaved_float_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
        for (nvcv::ImageFormat fmt : {nvcv::FMT_RGBf32, nvcv::FMT_RGBAf32})
            for (ParamMode mode : {ParamMode::Scalar, ParamMode::PerChannel})
            {
                RunTensorFloatRefCase(fmt, 1920, 4, 2, mode, flags); // vector body
                RunTensorFloatRefCase(fmt, 257, 5, 1, mode, flags);  // unaligned tail
            }
}

TEST(OpNormalize, varshape_f32_single_channel_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
        RunVarShapeFloatRefCase(nvcv::FMT_F32,
                                {
                                    {1920, 4},
                                    {  21, 7}
        },
                                ParamMode::Scalar, flags);
}

TEST(OpNormalize, varshape_interleaved_float_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
        for (nvcv::ImageFormat fmt : {nvcv::FMT_RGBf32, nvcv::FMT_RGBAf32})
            for (ParamMode mode : {ParamMode::Scalar, ParamMode::PerChannel})
                RunVarShapeFloatRefCase(fmt,
                                        {
                                            {1920, 4},
                                            { 257, 3}
                },
                                        mode, flags);
}

// =============================================================================
// F16 (half) correctness. ReferenceNormalizeCast<T> / MakeNormalizeGold<T> must NOT be
// instantiated for __half: std::is_floating_point_v<__half> is false, so the gold would take the
// integer rint/clamp branch. Instead the half input is widened losslessly to float, the FP32
// reference (MakeNormalizeGold<float>) reproduces the kernel's float arithmetic, and half output
// is compared within kUlps = 1 half-ULP -- per the HalfTestUtils.hpp policy, the single
// (src - base) * mul * global_scale + shift chain rounds exactly once on the half store.
// =============================================================================

static nvcv::ImageFormat F16FormatFor(int channels)
{
    switch (channels)
    {
    case 1:
        return nvcv::FMT_F16;
    case 2:
        return nvcv::FMT_2F16;
    case 3:
        return nvcv::FMT_RGBf16;
    default:
        return nvcv::FMT_RGBAf16;
    }
}

static nvcv::ImageFormat F32FormatFor(int channels)
{
    switch (channels)
    {
    case 1:
        return nvcv::FMT_F32;
    case 2:
        return nvcv::FMT_2F32;
    case 3:
        return nvcv::FMT_RGBf32;
    default:
        return nvcv::FMT_RGBAf32;
    }
}

// Like MakeFloatRefParams, but with small positive bases (0.40 + 0.05c) and scales (0.20 + 0.03c)
// so every gold output stays bounded away from zero: the half-ULP bound is evaluated at the gold's
// magnitude, and an output crossing zero would shrink the allowed error below the float-level FMA
// reassociation noise this comparison intentionally tolerates.
static void MakeF16RefParams(ParamMode mode, int channels, nvcv::Tensor &imgBase, nvcv::Tensor &imgScale,
                             std::vector<float> &goldBase, std::vector<float> &goldScale, int numImages = 1)
{
    const int          paramN = mode == ParamMode::PerSample ? numImages : 1;
    const int          paramC = mode == ParamMode::PerChannel ? channels : 1;
    const int          count  = paramN * paramC;
    std::vector<float> baseVals(count);
    std::vector<float> scaleVals(count);
    for (int c = 0; c < count; ++c)
    {
        baseVals[c]  = 0.40f + 0.05f * static_cast<float>(c);
        scaleVals[c] = 0.20f + 0.03f * static_cast<float>(c);
    }

    // base/scale parameter tensors are always F32, independent of the F16 image dtype.
    imgBase = nvcv::Tensor(
        {
            {paramN, 1, 1, paramC},
            nvcv::TENSOR_NHWC
    },
        nvcv::TYPE_F32);
    imgScale = nvcv::Tensor(
        {
            {paramN, 1, 1, paramC},
            nvcv::TENSOR_NHWC
    },
        nvcv::TYPE_F32);
    UploadParamTensor(imgBase, baseVals);
    UploadParamTensor(imgScale, scaleVals);

    goldBase.assign(channels, baseVals[0]);
    goldScale.assign(channels, scaleVals[0]);
    if (mode == ParamMode::PerChannel || mode == ParamMode::PerSample)
    {
        goldBase  = baseVals;
        goldScale = scaleVals;
    }
}

template<typename Byte>
static void UploadHalfQuantized(Byte *devPtr, long devRowStride, std::vector<float> &values, int rowElems, int height)
{
    test::QuantizeToHalf(values);
    const std::vector<uint8_t> halfBytes = test::FloatToHalfBytes(values);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(devPtr, devRowStride, halfBytes.data(), rowElems * sizeof(__half),
                                        rowElems * sizeof(__half), height, cudaMemcpyHostToDevice));
}

template<typename Byte>
static std::vector<float> DownloadHalfAsFloat(const Byte *devPtr, long devRowStride, int rowElems, int height)
{
    std::vector<uint8_t> halfBytes(static_cast<size_t>(height) * rowElems * sizeof(__half));
    EXPECT_EQ(cudaSuccess, cudaMemcpy2D(halfBytes.data(), rowElems * sizeof(__half), devPtr, devRowStride,
                                        rowElems * sizeof(__half), height, cudaMemcpyDeviceToHost));
    return test::HalfBytesToFloat(halfBytes);
}

static void RunTensorF16RefCase(int channels, int width, int height, int numImages, ParamMode mode, uint32_t flags)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon  = 0.234f;
    const nvcv::ImageFormat fmt      = F16FormatFor(channels);
    const int               rowElems = width * channels;

    nvcv::Tensor imgSrc  = nvcv::util::CreateTensor(numImages, width, height, fmt);
    auto         srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i] = MakePlanarHostImage<float>(i, width, height, channels);
        // Round-trip through half so the gold and the operator consume identical inputs.
        UploadHalfQuantized(srcAccess->sampleData(i), srcAccess->rowStride(), srcVec[i], rowElems, height);
    }

    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    MakeF16RefParams(mode, channels, imgBase, imgScale, goldBase, goldScale, numImages);

    nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, fmt);

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        const std::vector<float> testVec
            = DownloadHalfAsFloat(dstAccess->sampleData(i), dstAccess->rowStride(), rowElems, height);
        const auto base  = mode == ParamMode::PerSample ? std::vector<float>(channels, goldBase[i]) : goldBase;
        const auto scale = mode == ParamMode::PerSample ? std::vector<float>(channels, goldScale[i]) : goldScale;
        const std::vector<float> gold = MakeNormalizeGold<float>(
            srcVec[i], width, height, channels, base, scale, kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
        test::ExpectNearHalfUlps(gold, testVec, 1.f);
    }
}

TEST(OpNormalize, tensor_f16_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunTensorF16RefCase(1, 1920, 4, 2, ParamMode::Scalar, flags);
        RunTensorF16RefCase(3, 257, 5, 1, ParamMode::PerChannel, flags);
        RunTensorF16RefCase(4, 64, 7, 2, ParamMode::PerChannel, flags);
        RunTensorF16RefCase(3, 256, 4, 2, ParamMode::PerSample, flags);
        RunTensorF16RefCase(3, 257, 3, 2, ParamMode::PerSample, flags);
    }
}

// Where base and scale come from: parameter tensors (cvcudaNormalizeSubmit) or values packed into a
// float4 (cvcudaNormalizeScalarSubmit). The two overloads are documented to agree for equal values,
// so one case body covers both.
enum class F64Params
{
    Tensors,
    ByValue
};

// The 1e-12 bound is what makes this a regression guard: a float32 round trip costs ~1e-5 here, so
// a float gold would pass whether or not the kernel truncated its input.
//
// TensorShape + TYPE_F64 rather than an ImageFormat: there is no multi-channel FMT_*F64 constant.
static void RunTensorF64Case(int channels, bool planar, int width, int height, int numImages, ParamMode mode,
                             uint32_t flags, F64Params paramSource)
{
    SCOPED_TRACE(planar ? "NCHW" : "NHWC");
    SCOPED_TRACE(paramSource == F64Params::ByValue ? "by-value params" : "param tensors");
    SCOPED_TRACE(flags == scaleIsStdDev ? "scaleIsStdDev" : "normalScale");

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float epsilon = 0.234f;

    const nvcv::TensorShape shape = planar ? nvcv::TensorShape({numImages, channels, height, width}, nvcv::TENSOR_NCHW)
                                           : nvcv::TensorShape({numImages, height, width, channels}, nvcv::TENSOR_NHWC);

    nvcv::Tensor imgSrc(shape, nvcv::TYPE_F64);
    nvcv::Tensor imgDst(shape, nvcv::TYPE_F64);

    auto srcData = imgSrc.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    // Source values are generated as float and widened, so they are exactly representable either
    // way and only the arithmetic distinguishes a double kernel from a float one.
    std::vector<std::vector<double>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        std::vector<float> fVec = MakePlanarHostImage<float>(i, width, height, channels);
        srcVec[i].assign(fVec.begin(), fVec.end());
        ASSERT_NO_FATAL_FAILURE(
            UploadScalarTensorSample<double>(*srcAccess, i, srcVec[i], width, height, channels, planar));
    }

    // goldBase/goldScale always carry one value per channel, so the gold indexes them per channel
    // whether the operator broadcasts a scalar or reads a per-channel value.
    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    std::vector<float> baseValues;
    std::vector<float> scaleValues;
    const int          paramCount = (mode == ParamMode::PerChannel) ? channels : 1;

    if (paramSource == F64Params::ByValue)
    {
        baseValues.resize(paramCount);
        scaleValues.resize(paramCount);
        FillDeterministicBaseScale(baseValues, scaleValues);
        if (mode == ParamMode::PerChannel)
        {
            goldBase  = baseValues;
            goldScale = scaleValues;
        }
        else
        {
            goldBase.assign(channels, baseValues[0]);
            goldScale.assign(channels, scaleValues[0]);
        }
    }
    else if (planar && mode == ParamMode::PerChannel)
    {
        // NCHW input requires NCHW-layout per-channel params with shape {1, C, 1, 1}: the broadcast
        // HW extent satisfies RequirePlanarParamLayout (IsPlanar == true, any channel count allowed).
        imgBase  = nvcv::Tensor(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
        imgScale = nvcv::Tensor(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
        goldBase.resize(channels);
        goldScale.resize(channels);
        FillDeterministicBaseScale(goldBase, goldScale);
        ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgBase, goldBase));
        ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(imgScale, goldScale));
    }
    else
    {
        MakeFloatRefParams(mode, ParamFormatFor(mode, channels), channels, imgBase, imgScale, goldBase, goldScale);
    }

    cvcuda::Normalize op;
    if (paramSource == F64Params::ByValue)
    {
        EXPECT_NO_THROW(op(stream, imgSrc, MakeFloat4(baseValues), MakeFloat4(scaleValues), paramCount, paramCount,
                           imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    }
    else
    {
        EXPECT_NO_THROW(
            op(stream, imgSrc, imgBase, imgScale, imgDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    }
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    auto dstData = imgDst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        // Comes back in HWC order for either layout, matching the gold's indexing.
        const std::vector<double> testVec
            = DownloadScalarTensorSample<double>(*dstAccess, i, width, height, channels, planar);

        const std::vector<double> gold
            = MakeNormalizeGold<double>(srcVec[i], width, height, channels, goldBase, goldScale, kStdDevGlobalScale,
                                        kStdDevGlobalShift, flags, epsilon);
        for (size_t j = 0; j < gold.size(); ++j)
        {
            EXPECT_NEAR(testVec[j], gold[j], 1e-12) << "at flat index " << j;
        }
    }
}

TEST(OpNormalize, tensor_f64_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        // Interleaved (planar = false), then planar.
        RunTensorF64Case(1, false, 21, 7, 1, ParamMode::Scalar, flags, F64Params::Tensors);
        RunTensorF64Case(3, false, 257, 5, 1, ParamMode::PerChannel, flags, F64Params::Tensors);
        RunTensorF64Case(4, false, 64, 7, 2, ParamMode::PerChannel, flags, F64Params::Tensors);
        RunTensorF64Case(3, true, 257, 5, 1, ParamMode::PerChannel, flags, F64Params::Tensors);
        RunTensorF64Case(4, true, 64, 7, 2, ParamMode::PerChannel, flags, F64Params::Tensors);
    }
}

// Var-shape F16 coverage, including the mixed-output columns only the var-shape dispatch supports
// (output dtype independent of input dtype, mirroring the existing U8-input -> F32-output column).
// F16 output compares within 1 half-ULP of the FP32 gold as above; F32 output from F16 input uses
// the float reference comparison (EXPECT_NEAR 1e-4 via ExpectPlanarVectorsNear): the device may
// contract the float expression with FMA, so a bit-exact host comparison is not applicable.
static void RunVarShapeF16Case(int channels, bool f16Input, bool f16Output, const std::vector<nvcv::Size2D> &sizes,
                               ParamMode mode, uint32_t flags)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon   = 0.234f;
    const nvcv::ImageFormat inFmt     = f16Input ? F16FormatFor(channels) : F32FormatFor(channels);
    const nvcv::ImageFormat outFmt    = f16Output ? F16FormatFor(channels) : F32FormatFor(channels);
    const auto              numImages = static_cast<int>(sizes.size());

    std::vector<nvcv::Image>        imgSrc;
    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(sizes[i], inFmt);
        srcVec[i] = MakePlanarHostImage<float>(i, sizes[i].w, sizes[i].h, channels);

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);
        const int rowElems = sizes[i].w * channels;
        if (f16Input)
        {
            // Round-trip through half so the gold and the operator consume identical inputs.
            UploadHalfQuantized(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i], rowElems,
                                sizes[i].h);
        }
        else
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride,
                                                srcVec[i].data(), rowElems * sizeof(float), rowElems * sizeof(float),
                                                sizes[i].h, cudaMemcpyHostToDevice));
        }
    }
    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    MakeF16RefParams(mode, channels, imgBase, imgScale, goldBase, goldScale);

    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i) imgDst.emplace_back(sizes[i], outFmt);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);

        const int                rowElems = sizes[i].w * channels;
        const std::vector<float> gold
            = MakeNormalizeGold<float>(srcVec[i], sizes[i].w, sizes[i].h, channels, goldBase, goldScale,
                                       kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
        if (f16Output)
        {
            const std::vector<float> testVec
                = DownloadHalfAsFloat(dstData->plane(0).basePtr, dstData->plane(0).rowStride, rowElems, sizes[i].h);
            test::ExpectNearHalfUlps(gold, testVec, 1.f);
        }
        else
        {
            std::vector<float> testVec(static_cast<size_t>(sizes[i].h) * rowElems);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testVec.data(), rowElems * sizeof(float), dstData->plane(0).basePtr,
                                                dstData->plane(0).rowStride, rowElems * sizeof(float), sizes[i].h,
                                                cudaMemcpyDeviceToHost));
            ExpectPlanarVectorsNear(gold, testVec);
        }
    }
}

TEST(OpNormalize, varshape_f16_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunVarShapeF16Case(1, true, true,
                           {
                               {1920, 4},
                               {  21, 7}
        },
                           ParamMode::Scalar, flags);
        RunVarShapeF16Case(2, true, true,
                           {
                               {64, 5}
        },
                           ParamMode::Scalar, flags); // exercises the half2 column
        RunVarShapeF16Case(3, true, true,
                           {
                               {257, 3},
                               { 64, 5}
        },
                           ParamMode::PerChannel, flags);
        RunVarShapeF16Case(4, true, true,
                           {
                               {64, 3}
        },
                           ParamMode::PerChannel, flags);
    }
}

TEST(OpNormalize, varshape_f16_mixed_output_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunVarShapeF16Case(3, true, false,
                           {
                               {257, 3},
                               { 64, 5}
        },
                           ParamMode::PerChannel, flags); // F16 -> F32
        RunVarShapeF16Case(3, false, true,
                           {
                               {257, 3},
                               { 64, 5}
        },
                           ParamMode::PerChannel, flags); // F32 -> F16
        RunVarShapeF16Case(1, true, false,
                           {
                               {1920, 4}
        },
                           ParamMode::Scalar, flags); // single-channel F16 -> F32
    }
}

// Var-shape F64. FMT_F64 is the only F64 image format, so such a batch is always single-channel and
// interleaved. The var-shape dispatch picks the output element type independently of the input, so
// F64 arrives on both sides; the gold's work type follows the input, matching the kernel.
static void RunVarShapeF64Case(bool f64Input, bool f64Output, const std::vector<nvcv::Size2D> &sizes, uint32_t flags)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const float             epsilon   = 0.234f;
    constexpr int           channels  = 1;
    const nvcv::ImageFormat inFmt     = f64Input ? nvcv::FMT_F64 : nvcv::FMT_F32;
    const nvcv::ImageFormat outFmt    = f64Output ? nvcv::FMT_F64 : nvcv::FMT_F32;
    const auto              numImages = static_cast<int>(sizes.size());

    // Host data is generated as float and widened only for an F64 source, so each path uploads --
    // and golds against -- exactly the values the device holds, with no narrowing round trip.
    std::vector<nvcv::Image>         imgSrc;
    std::vector<std::vector<float>>  srcVec(numImages);
    std::vector<std::vector<double>> srcWide(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(sizes[i], inFmt);
        srcVec[i] = MakePlanarHostImage<float>(i, sizes[i].w, sizes[i].h, channels);

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);
        const int    rowElems = sizes[i].w * channels;
        const size_t elemSize = f64Input ? sizeof(double) : sizeof(float);
        const void  *hostBytes;
        if (f64Input)
        {
            srcWide[i].assign(srcVec[i].begin(), srcVec[i].end());
            hostBytes = srcWide[i].data();
        }
        else
        {
            hostBytes = srcVec[i].data();
        }
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride, hostBytes, rowElems * elemSize,
                               rowElems * elemSize, sizes[i].h, cudaMemcpyHostToDevice));
    }
    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> goldBase;
    std::vector<float> goldScale;
    MakeFloatRefParams(ParamMode::Scalar, nvcv::FMT_F32, channels, imgBase, imgScale, goldBase, goldScale);

    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i) imgDst.emplace_back(sizes[i], outFmt);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::Normalize op;
    EXPECT_NO_THROW(
        op(stream, batchSrc, imgBase, imgScale, batchDst, kStdDevGlobalScale, kStdDevGlobalShift, epsilon, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(dstData, nvcv::NullOpt);

        const int    rowElems = sizes[i].w * channels;
        const size_t count    = static_cast<size_t>(sizes[i].h) * rowElems;

        std::vector<double> gold;
        if (f64Input)
        {
            gold = MakeNormalizeGold<double>(srcWide[i], sizes[i].w, sizes[i].h, channels, goldBase, goldScale,
                                             kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
        }
        else
        {
            const std::vector<float> goldF
                = MakeNormalizeGold<float>(srcVec[i], sizes[i].w, sizes[i].h, channels, goldBase, goldScale,
                                           kStdDevGlobalScale, kStdDevGlobalShift, flags, epsilon);
            gold.assign(goldF.begin(), goldF.end());
        }

        std::vector<double> testVec(count);
        if (f64Output)
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testVec.data(), rowElems * sizeof(double), dstData->plane(0).basePtr,
                                                dstData->plane(0).rowStride, rowElems * sizeof(double), sizes[i].h,
                                                cudaMemcpyDeviceToHost));
        }
        else
        {
            std::vector<float> testF(count);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testF.data(), rowElems * sizeof(float), dstData->plane(0).basePtr,
                                                dstData->plane(0).rowStride, rowElems * sizeof(float), sizes[i].h,
                                                cudaMemcpyDeviceToHost));
            testVec.assign(testF.begin(), testF.end());
        }

        // Only an all-double chain is exact to a double ULP; a float read or store carries the
        // float32 error the other float cases bound at 1e-4.
        const double tolerance = (f64Input && f64Output) ? 1e-12 : 1e-4;
        for (size_t j = 0; j < gold.size(); ++j)
        {
            EXPECT_NEAR(testVec[j], gold[j], tolerance) << "at flat index " << j;
        }
    }
}

TEST(OpNormalize, varshape_f64_ref)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        // No wide image: F64 has no vectorized launcher body, so width buys no coverage over the
        // odd widths below.
        RunVarShapeF64Case(true, true,
                           {
                               {64, 4},
                               {21, 7}
        },
                           flags); // F64 -> F64
        RunVarShapeF64Case(true, false,
                           {
                               {257, 3}
        },
                           flags); // F64 -> F32
        RunVarShapeF64Case(false, true,
                           {
                               {257, 3}
        },
                           flags); // F32 -> F64, the output type DispatchVarShapeOutType gained
    }
}

TEST_P(OpNormalize, varshape_correct_output)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int      width       = GetParamValue<0>();
    int      height      = GetParamValue<1>();
    int      numImages   = GetParamValue<2>();
    bool     scalarBase  = GetParamValue<3>();
    bool     scalarScale = GetParamValue<4>();
    uint32_t flags       = GetParamValue<5>();
    float    globalScale = GetParamValue<6>();
    float    globalShift = GetParamValue<7>();
    float    epsilon     = GetParamValue<8>();

    nvcv::ImageFormat baseFormat  = (scalarBase ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32);
    nvcv::ImageFormat scaleFormat = (scalarScale ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32);

    nvcv::ImageFormat fmt = nvcv::FMT_RGBA8;

    std::default_random_engine rng; // NOSONAR: test data only.

    // Create input varshape

    std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
    std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));

    std::vector<nvcv::Image> imgSrc;

    std::vector<std::vector<uint8_t>> srcVec(numImages);
    std::vector<int>                  srcVecRowStride(numImages);

    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, fmt);

        int srcRowStride   = imgSrc[i].size().w * fmt.numChannels();
        srcVecRowStride[i] = srcRowStride;

        std::uniform_int_distribution<uint8_t> udist(0, 255);

        srcVec[i].resize(imgSrc[i].size().h * srcRowStride);
        std::ranges::generate(srcVec[i], [&udist, &rng]() { return udist(rng); });

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i].data(), srcRowStride,
                               srcRowStride, // vec has no padding
                               imgSrc[i].size().h, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    // Create base tensor
    nvcv::Tensor imgBase(
        {
            {1, 1, 1, baseFormat.numChannels()},
            nvcv::TENSOR_NHWC
    },
        baseFormat.planeDataType(0));
    std::vector<float> baseVec(baseFormat.numChannels());
    {
        auto baseData = imgBase.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, baseData);
        auto baseAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*baseData);
        ASSERT_TRUE(baseAccess);

        std::uniform_real_distribution<float> baseDist(0, 255.f);
        std::ranges::generate(baseVec, [&baseDist, &rng]() { return baseDist(rng); });

        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(baseAccess->sampleData(0), baseAccess->rowStride(), baseVec.data(),
                                            baseVec.size() * sizeof(float),
                                            baseVec.size() * sizeof(float), // vec has no padding
                                            1, cudaMemcpyHostToDevice));
    }

    // Create scale tensor
    nvcv::Tensor imgScale(
        {
            {1, 1, 1, scaleFormat.numChannels()},
            nvcv::TENSOR_NHWC
    },
        scaleFormat.planeDataType(0));
    std::vector<float> scaleVec(scaleFormat.numChannels());
    {
        auto scaleData = imgScale.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, scaleData);
        auto scaleAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*scaleData);
        ASSERT_TRUE(scaleAccess);

        std::uniform_real_distribution<float> scaleDist(0, 1.f);
        std::ranges::generate(scaleVec, [&scaleDist, &rng]() { return scaleDist(rng); });

        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(scaleAccess->sampleData(0), scaleAccess->rowStride(), scaleVec.data(),
                                            scaleVec.size() * sizeof(float),
                                            scaleVec.size() * sizeof(float), // vec has no padding
                                            1, cudaMemcpyHostToDevice));
    }

    // Create output varshape
    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i)
    {
        imgDst.emplace_back(imgSrc[i].size(), imgSrc[i].format());
    }
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    // Generate test result
    cvcuda::Normalize normalizeOp;
    EXPECT_NO_THROW(
        normalizeOp(stream, batchSrc, imgBase, imgScale, batchDst, globalScale, globalShift, epsilon, flags));

    // Get test data back
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // Check test data against gold
    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);

        const auto srcData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        assert(srcData->numPlanes() == 1);
        int sampleWidth  = srcData->plane(0).width;
        int sampleHeight = srcData->plane(0).height;

        const auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
        assert(dstData->numPlanes() == 1);

        int dstRowStride = srcVecRowStride[i];

        std::vector<uint8_t> testVec(sampleHeight * dstRowStride);

        // Copy output data to Host
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(testVec.data(), dstRowStride, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowStride, // vec has no padding
                               sampleHeight, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> goldVec(sampleHeight * dstRowStride);

        // Generate gold result
        Normalize({
            goldVec,
            dstRowStride,
            srcVec[i],
            srcVecRowStride[i],
            {sampleWidth, sampleHeight},
            fmt,
            baseVec,
            0,
            {          1,            1},
            baseFormat,
            scaleVec,
            0,
            {          1,            1},
            scaleFormat,
            globalScale,
            globalShift,
            epsilon,
            flags
        });

        EXPECT_THAT(testVec, t::ElementsAreArray(goldVec));
    }
}

// Shared body for the planar param-sweep correctness tests. Builds random interleaved input for
// numImages samples, runs Normalize with scalar-or-per-channel base/scale, and compares each
// re-interleaved output against the shared gold. varShape selects the image-batch path; otherwise a
// single NCHW tensor with numImages samples is used.
static void RunPlanarParamSweepCase(int width, int height, int numImages, bool scalarBase, bool scalarScale,
                                    uint32_t flags, float globalScale, float globalShift, float epsilon, bool varShape,
                                    bool spatialParams = false)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const bool baseScalar  = scalarBase && !spatialParams;
    const bool scaleScalar = scalarScale && !spatialParams;

    nvcv::ImageFormat fmt            = nvcv::FMT_RGBA8p;
    nvcv::ImageFormat baseFormat     = (baseScalar ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32p);
    nvcv::ImageFormat scaleFormat    = (scaleScalar ? nvcv::FMT_F32 : nvcv::FMT_RGBAf32p);
    nvcv::ImageFormat baseHelperFmt  = (baseScalar ? nvcv::ImageFormat{NVCV_IMAGE_FORMAT_F32} : nvcv::FMT_RGBAf32);
    nvcv::ImageFormat scaleHelperFmt = (scaleScalar ? nvcv::ImageFormat{NVCV_IMAGE_FORMAT_F32} : nvcv::FMT_RGBAf32);
    const int         numChannels    = fmt.numChannels();
    const int         baseChannels   = baseFormat.numChannels();
    const int         scaleChannels  = scaleFormat.numChannels();

    std::default_random_engine rng; // NOSONAR: test data only.

    std::vector<std::vector<uint8_t>> srcVec(numImages);
    std::vector<int>                  rowStride(numImages);
    std::vector<int>                  sampleW(numImages);
    std::vector<int>                  sampleH(numImages);

    // Source/destination containers; only the variant selected by varShape is populated.
    nvcv::Tensor             tensorSrc;
    nvcv::Tensor             tensorDst;
    std::vector<nvcv::Image> imgSrc;
    std::vector<nvcv::Image> imgDst;
    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);

    auto fillSrc = [&](int i, int w, int h)
    {
        sampleW[i]   = w;
        sampleH[i]   = h;
        rowStride[i] = w * numChannels;
        srcVec[i].resize(static_cast<size_t>(h) * rowStride[i]);
        std::uniform_int_distribution<uint8_t> udist(0, 255);
        std::ranges::generate(srcVec[i], [&]() { return udist(rng); });
    };

    if (varShape)
    {
        std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
        std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));
        for (int i = 0; i < numImages; ++i)
        {
            nvcv::Size2D size{udistWidth(rng), udistHeight(rng)};
            imgSrc.emplace_back(size, fmt);
            imgDst.emplace_back(size, fmt);
            fillSrc(i, size.w, size.h);
            ASSERT_NO_FATAL_FAILURE(UploadPlanarImage(imgSrc[i], srcVec[i]));
        }
        batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
        batchDst.pushBack(imgDst.begin(), imgDst.end());
    }
    else
    {
        tensorSrc = nvcv::util::CreateTensor(numImages, width, height, fmt);
        tensorDst = nvcv::util::CreateTensor(numImages, width, height, fmt);

        auto srcData = tensorSrc.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, srcData);
        auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
        ASSERT_TRUE(srcAccess);
        ASSERT_TRUE(srcData->layout() == nvcv::TENSOR_NCHW || srcData->layout() == nvcv::TENSOR_CHW);

        for (int i = 0; i < numImages; ++i)
        {
            fillSrc(i, width, height);
            ASSERT_NO_FATAL_FAILURE(UploadPlanarTensorSample(*srcAccess, i, srcVec[i], width, height, numChannels));
        }
    }

    // base/scale: scalar [1,1,1,1] or per-channel [1,C,1,1]; broadcasting is handled in the kernel.
    nvcv::Tensor       imgBase;
    nvcv::Tensor       imgScale;
    std::vector<float> baseVec;
    std::vector<float> scaleVec;
    if (spatialParams)
    {
        ASSERT_FALSE(varShape);
        baseVec  = MakeAndUploadSpatialPlanarParam(imgBase, width, height, numChannels, 255.f);
        scaleVec = MakeAndUploadSpatialPlanarParam(imgScale, width, height, numChannels, 1.f);
    }
    else
    {
        baseVec  = MakeAndUploadRandomParam(imgBase, baseFormat, baseChannels, 255.f, rng);
        scaleVec = MakeAndUploadRandomParam(imgScale, scaleFormat, scaleChannels, 1.f, rng);
    }

    cvcuda::Normalize normalizeOp;
    if (varShape)
    {
        EXPECT_NO_THROW(
            normalizeOp(stream, batchSrc, imgBase, imgScale, batchDst, globalScale, globalShift, epsilon, flags));
    }
    else
    {
        EXPECT_NO_THROW(
            normalizeOp(stream, tensorSrc, imgBase, imgScale, tensorDst, globalScale, globalShift, epsilon, flags));
    }

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // For the tensor path, hold the output data/access alive for the compare loop.
    nvcv::Optional<nvcv::TensorDataStridedCuda>              dstData;
    nvcv::Optional<nvcv::TensorDataAccessStridedImagePlanar> dstAccess;
    if (!varShape)
    {
        dstData = tensorDst.exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_TRUE(dstData);
        dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
        ASSERT_TRUE(dstAccess);
    }

    // Param geometry is identical for every sample, so compute it once outside the compare loop.
    const nvcv::Size2D baseSize       = spatialParams ? nvcv::Size2D{width, height} : nvcv::Size2D{1, 1};
    const nvcv::Size2D scaleSize      = spatialParams ? nvcv::Size2D{width, height} : nvcv::Size2D{1, 1};
    const int          baseRowStride  = spatialParams ? width * numChannels : baseChannels;
    const int          scaleRowStride = spatialParams ? width * numChannels : scaleChannels;

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<uint8_t> testVec
            = varShape ? DownloadPlanarImage<uint8_t>(imgDst[i])
                       : DownloadPlanarTensorSample<uint8_t>(*dstAccess, i, sampleW[i], sampleH[i], numChannels);
        ASSERT_NO_FATAL_FAILURE(
            ExpectPlanarNormalizeMatchesGold(testVec, srcVec[i], rowStride[i], sampleW[i], sampleH[i], fmt, baseVec,
                                             baseRowStride, baseSize, baseHelperFmt, scaleVec, scaleRowStride,
                                             scaleSize, scaleHelperFmt, globalScale, globalShift, epsilon, flags));
    }
}

TEST_P(OpNormalize, tensor_planar_correct_output)
{
    ASSERT_NO_FATAL_FAILURE(RunPlanarParamSweepCase(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(),
                                                    GetParamValue<3>(), GetParamValue<4>(), GetParamValue<5>(),
                                                    GetParamValue<6>(), GetParamValue<7>(), GetParamValue<8>(),
                                                    /*varShape=*/false));
}

TEST_P(OpNormalize, varshape_planar_correct_output)
{
    ASSERT_NO_FATAL_FAILURE(RunPlanarParamSweepCase(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(),
                                                    GetParamValue<3>(), GetParamValue<4>(), GetParamValue<5>(),
                                                    GetParamValue<6>(), GetParamValue<7>(), GetParamValue<8>(),
                                                    /*varShape=*/true));
}

TEST(OpNormalize, tensor_planar_spatial_params_vec4_correct_output)
{
    RunPlanarParamSweepCase(65, 3, 1, false, false, normalScale, 1.25f, 0.5f, 0.f,
                            /*varShape=*/false, /*spatialParams=*/true);
}

TEST(OpNormalize, tensor_planar_rgb8_three_channel_correct_output)
{
    RunPlanarTensorNormalizeCase<uint8_t>(nvcv::FMT_RGB8p, 13, 11, 2);
}

TEST(OpNormalize, varshape_planar_rgb8_three_channel_correct_output)
{
    RunPlanarVarShapeNormalizeCase<uint8_t>(nvcv::FMT_RGB8p, 13, 11, 2);
}

TEST(OpNormalize, tensor_planar_f32_correct_output)
{
    RunPlanarTensorNormalizeCase<float>(nvcv::FMT_RGBAf32p, 9, 7, 2);
}

TEST(OpNormalize, tensor_planar_f32_scalar_kernel_strided)
{
    constexpr int    numImages    = 1;
    constexpr int    channels     = 3;
    constexpr int    height       = 3;
    constexpr int    width        = 5;
    constexpr size_t rowStride    = (width + 1) * sizeof(float);
    constexpr size_t chStride     = rowStride * height;
    constexpr size_t sampleStride = chStride * channels;
    constexpr size_t totalBytes   = sampleStride * numImages;

    // A one-float row pad leaves every stride 4-byte aligned but not 16-byte aligned, selecting
    // normalizePlanarKernel<float> instead of the usual vector kernel.
    const nvcv::TensorShape shape({numImages, channels, height, width}, nvcv::TENSOR_NCHW);
    auto                    wrapTensor = [&shape](NVCVByte *allocation)
    {
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = allocation;
        buffer.strides[0] = sampleStride;
        buffer.strides[1] = chStride;
        buffer.strides[2] = rowStride;
        buffer.strides[3] = sizeof(float);
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_F32, buffer},
                                    nvcv::TensorDataCleanupCallback{[allocation](const nvcv::TensorData &)
                                                                    {
                                                                        EXPECT_EQ(cudaSuccess, cudaFree(allocation));
                                                                    }});
    };

    NVCVByte *srcAllocation{};
    NVCVByte *dstAllocation{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&srcAllocation, totalBytes));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dstAllocation, totalBytes));

    nvcv::Tensor src = wrapTensor(srcAllocation);
    nvcv::Tensor dst = wrapTensor(dstAllocation);

    const auto srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    const auto dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    ASSERT_NE(nullptr, dstData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(srcAccess);
    ASSERT_TRUE(dstAccess);
    ASSERT_EQ(8, srcAccess->rowStride() % 16);
    ASSERT_EQ(8, srcAccess->chStride() % 16);
    ASSERT_EQ(8, srcAccess->sampleStride() % 16);

    const auto               srcValues = MakePlanarHostImage<float>(0, width, height, channels);
    const std::vector<float> baseValues{2.f, 3.f, 4.f};
    const std::vector<float> scaleValues{0.5f, 0.75f, 1.f};
    UploadPlanarTensorSample<float>(*srcAccess, 0, srcValues, width, height, channels);

    nvcv::Tensor base(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    nvcv::Tensor scale(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    FillPlanarParamTensor(base, baseValues);
    FillPlanarParamTensor(scale, scaleValues);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::Normalize op;
    EXPECT_NO_THROW(op(stream, src, base, scale, dst, 1.25f, -3.f, 0.f, normalScale));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    const auto dstValues = DownloadPlanarTensorSample<float>(*dstAccess, 0, width, height, channels);
    const auto goldValues
        = MakeNormalizeGold<float>(srcValues, width, height, channels, baseValues, scaleValues, 1.25f, -3.f);
    ExpectPlanarVectorsNear(goldValues, dstValues);
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalize, tensor_planar_f32_scalar_kernel_spatial_stddev)
{
    constexpr int    numImages    = 1;
    constexpr int    channels     = 3;
    constexpr int    height       = 3;
    constexpr int    width        = 5;
    constexpr size_t rowStride    = static_cast<size_t>(width + 1) * sizeof(float);
    constexpr size_t chStride     = rowStride * height;
    constexpr size_t sampleStride = chStride * channels;
    constexpr size_t totalBytes   = sampleStride * numImages;
    constexpr float  epsilon      = 0.234f;
    constexpr float  globalScale  = 1.25f;
    constexpr float  globalShift  = -3.f;

    // The one-float row pad keeps all strides 4-byte aligned but not 16-byte aligned, while the
    // spatial parameter tensors make every planar broadcast axis observable in the scalar kernel.
    const nvcv::TensorShape shape({numImages, channels, height, width}, nvcv::TENSOR_NCHW);
    auto                    wrapTensor = [&shape](NVCVByte *allocation)
    {
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = allocation;
        buffer.strides[0] = sampleStride;
        buffer.strides[1] = chStride;
        buffer.strides[2] = rowStride;
        buffer.strides[3] = sizeof(float);
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_F32, buffer},
                                    nvcv::TensorDataCleanupCallback{[allocation](const nvcv::TensorData &)
                                                                    {
                                                                        EXPECT_EQ(cudaSuccess, cudaFree(allocation));
                                                                    }});
    };

    NVCVByte *srcAllocation{};
    NVCVByte *dstAllocation{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&srcAllocation, totalBytes));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&dstAllocation, totalBytes));

    nvcv::Tensor src = wrapTensor(srcAllocation);
    nvcv::Tensor dst = wrapTensor(dstAllocation);

    auto srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    auto dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    ASSERT_NE(nullptr, dstData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(srcAccess);
    ASSERT_TRUE(dstAccess);
    ASSERT_EQ(8, srcAccess->rowStride() % 16);
    ASSERT_EQ(8, srcAccess->chStride() % 16);
    ASSERT_EQ(8, srcAccess->sampleStride() % 16);

    const auto srcValues = MakePlanarHostImage<float>(0, width, height, channels);
    ASSERT_NO_FATAL_FAILURE(UploadPlanarTensorSample<float>(*srcAccess, 0, srcValues, width, height, channels));

    nvcv::Tensor base;
    nvcv::Tensor scale;
    const auto   baseValues  = MakeAndUploadSpatialPlanarParam(base, width, height, channels, 3.f);
    const auto   scaleValues = MakeAndUploadSpatialPlanarParam(scale, width, height, channels, 1.f);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::Normalize op;
    EXPECT_NO_THROW(op(stream, src, base, scale, dst, globalScale, globalShift, epsilon, scaleIsStdDev));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    const auto         dstValues = DownloadPlanarTensorSample<float>(*dstAccess, 0, width, height, channels);
    std::vector<float> gold(srcValues.size());
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                const auto  idx = static_cast<size_t>((y * width + x) * channels + c);
                const float mul = 1.f / std::sqrt(scaleValues[idx] * scaleValues[idx] + epsilon);
                gold[idx]       = (srcValues[idx] - baseValues[idx]) * mul * globalScale + globalShift;
            }
        }
    }
    ExpectPlanarVectorsNear(gold, dstValues);
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalize, varshape_planar_f32_correct_output)
{
    RunPlanarVarShapeNormalizeCase<float>(nvcv::FMT_RGBAf32p, 9, 7, 2);
}

TEST(OpNormalize, tensor_planar_s16_correct_output)
{
    const nvcv::ImageFormat fmt{nvcv::ColorModel::RGB,  nvcv::CSPEC_UNDEFINED, nvcv::MemLayout::PITCH_LINEAR,
                                nvcv::DataKind::SIGNED, nvcv::Swizzle::S_XYZ0, nvcv::Packing::X16,
                                nvcv::Packing::X16,     nvcv::Packing::X16};
    RunPlanarTensorNormalizeCase<int16_t>(fmt, 13, 11, 2);
}

enum class HalfPlanarParams
{
    Scalar,
    Channel,
    Sample,
    RowBase,
    ColumnBase
};
enum class HalfPlanarStorage
{
    Aligned,
    Offset,
    SourceOffset,
    DestinationOffset,
    Pitched
};

struct HalfPlanarCase
{
    int                channels;
    int                width;
    nvcv::TensorLayout layout;
    bool               varShape;
    bool               byValue;
    HalfPlanarParams   params;
    HalfPlanarStorage  storage;
    uint32_t           flags;
    float              epsilon;
};

static std::array<std::array<int64_t, 4>, 2> MakeHalfPlanarParamShapes(const HalfPlanarCase &config, int samples,
                                                                       int height)
{
    std::array<std::array<int64_t, 4>, 2> paramShapes{
        {{1, 1, 1, 1}, {1, 1, 1, 1}}
    };
    if (config.params == HalfPlanarParams::Channel || config.params == HalfPlanarParams::Sample)
        for (auto &paramShape : paramShapes)
            paramShape = {config.params == HalfPlanarParams::Sample ? samples : 1, config.channels, 1, 1};
    if (config.params == HalfPlanarParams::RowBase || config.params == HalfPlanarParams::ColumnBase)
    {
        paramShapes[0] = {samples, config.channels, height, 1};
        paramShapes[1] = {1, 1, 1, config.width};
        if (config.params == HalfPlanarParams::ColumnBase)
            std::swap(paramShapes[0], paramShapes[1]);
    }
    return paramShapes;
}

static float HalfPlanarParamValue(const HalfPlanarCase &config, const std::array<int64_t, 4> &extent, int side,
                                  int sample, int channel, int row, int column)
{
    const int64_t ordinal
        = (((sample % extent[0]) * extent[1] + channel % extent[1]) * extent[2] + row % extent[2]) * extent[3]
        + column % extent[3];
    if (side == 0)
        return static_cast<float>((ordinal * 7) % 15 - 7) * 0x1p-10f;
    if (config.epsilon != 0.f)
        return 3.f;
    return std::ldexp(config.flags == normalScale && ordinal % 2 ? -1.f : 1.f, ordinal % 4 - 2);
}

static void FillHalfPlanarParams(const HalfPlanarCase &config, const std::array<std::array<int64_t, 4>, 2> &paramShapes,
                                 std::array<nvcv::Tensor, 2> &params)
{
    for (int side = 0; side < 2; ++side)
    {
        const auto &extent = paramShapes[side];
        params[side] = nvcv::Tensor(nvcv::TensorShape({extent[0], extent[1], extent[2], extent[3]}, nvcv::TENSOR_NCHW),
                                    nvcv::TYPE_F32);
        const auto data = params[side].exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, data);
        auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
        ASSERT_TRUE(access);
        for (int sample = 0; sample < extent[0]; ++sample)
        {
            std::vector<float> values(extent[1] * extent[2] * extent[3]);
            for (size_t index = 0; index < values.size(); ++index)
            {
                const auto channel = static_cast<int>(index % extent[1]);
                const auto column  = static_cast<int>((index / extent[1]) % extent[3]);
                const auto row     = static_cast<int>(index / (extent[1] * extent[3]));
                values[index]      = HalfPlanarParamValue(config, extent, side, sample, channel, row, column);
            }
            ASSERT_NO_FATAL_FAILURE(
                UploadPlanarTensorSample<float>(*access, sample, values, extent[3], extent[2], extent[1]));
        }
    }
}

static void FillHalfPlanarGold(const HalfPlanarCase &config, int samples, int height,
                               const std::array<std::array<int64_t, 4>, 2> &paramShapes,
                               const std::array<int, 2> &offsets, const std::array<std::array<int64_t, 4>, 2> &strides,
                               std::array<std::vector<uint8_t>, 2> &bytes)
{
    const int channels = config.channels;
    const int width    = config.width;
    for (int sample = 0; sample < samples; ++sample)
    {
        const int sampleHeight = height - static_cast<int>(config.varShape && sample != 0);
        const int sampleWidth  = width - static_cast<int>(config.varShape && sample != 0 && width > 1);
        for (int pixel = 0; pixel < channels * sampleHeight * sampleWidth; ++pixel)
        {
            const int   channel = pixel / (sampleHeight * sampleWidth);
            const int   row     = (pixel / sampleWidth) % sampleHeight;
            const int   column  = pixel % sampleWidth;
            const int   ordinal = ((sample * channels + channel) * height + row) * width + column;
            const float input   = static_cast<float>((ordinal * 17) % 257 - 128) * 0.125f;
            const float base    = HalfPlanarParamValue(config, paramShapes[0], 0, sample, channel, row, column);
            const float scale   = HalfPlanarParamValue(config, paramShapes[1], 1, sample, channel, row, column);
            const float multiplier
                = config.flags == normalScale ? scale : 1.f / std::sqrt(scale * scale + config.epsilon);
            volatile float delta    = input - base;
            volatile float product  = delta * multiplier;
            volatile float scaled   = product * 1.5f;
            const __half   source   = __float2half_rn(input);
            const __half   expected = __float2half_rn(std::fma(product, 1.5f, 0.25f));
            const __half   unfused  = __float2half_rn(scaled + 0.25f);
            ASSERT_EQ(0, std::memcmp(&expected, &unfused, sizeof(expected)));
            for (int side = 0; side < 2; ++side)
            {
                const size_t index = offsets[side] + sample * strides[side][0] + channel * strides[side][1]
                                   + row * strides[side][2] + column * 2;
                std::memcpy(bytes[side].data() + index, side == 0 ? &source : &expected, sizeof(__half));
            }
        }
    }
}

static void RunHalfPlanarVarShape(const HalfPlanarCase &config, int samples, int height,
                                  const std::array<nvcv::Tensor, 2>                        &params,
                                  const std::array<nvcv::TensorDataStridedCuda::Buffer, 2> &buffers,
                                  const std::array<std::array<int64_t, 4>, 2> &strides, cvcuda::Normalize &op)
{
    const auto                              format = config.channels == 3 ? nvcv::FMT_RGBf16p : nvcv::FMT_RGBAf16p;
    std::array<nvcv::ImageBatchVarShape, 2> batches{nvcv::ImageBatchVarShape(samples),
                                                    nvcv::ImageBatchVarShape(samples)};
    for (int side = 0; side < 2; ++side)
        for (int sample = 0; sample < samples; ++sample)
        {
            nvcv::ImageDataStridedCuda::Buffer buffer{};
            buffer.numPlanes = config.channels;
            for (int channel = 0; channel < config.channels; ++channel)
            {
                buffer.planes[channel].width     = config.width - static_cast<int>(sample != 0 && config.width > 1);
                buffer.planes[channel].height    = height - static_cast<int>(sample != 0);
                buffer.planes[channel].rowStride = static_cast<int32_t>(strides[side][2]);
                buffer.planes[channel].basePtr
                    = buffers[side].basePtr + sample * strides[side][0] + channel * strides[side][1];
            }
            batches[side].pushBack(nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{format, buffer}));
        }
    ASSERT_NO_THROW(op(0, batches[0], params[0], params[1], batches[1], 1.5f, 0.25f, config.epsilon, config.flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(0));
}

static void RunPlanarHalfExactCase(const HalfPlanarCase &config)
{
    const int                samples  = config.layout == nvcv::TENSOR_CHW ? 1 : 2;
    const int                height   = 5;
    const int                channels = config.channels;
    const int                width    = config.width;
    const std::array<int, 2> offsets{
        config.storage == HalfPlanarStorage::Offset || config.storage == HalfPlanarStorage::SourceOffset ? 2 : 0,
        config.storage == HalfPlanarStorage::Offset || config.storage == HalfPlanarStorage::DestinationOffset ? 2 : 0};
    std::array<nvcv::Tensor, 2>                        owners;
    std::array<nvcv::Tensor, 2>                        images;
    std::array<nvcv::Tensor, 2>                        params;
    std::array<nvcv::TensorDataStridedCuda::Buffer, 2> buffers{};
    std::array<std::vector<uint8_t>, 2>                bytes;
    std::array<std::array<int64_t, 4>, 2>              strides{};
    const auto                                         shape = config.layout == nvcv::TENSOR_CHW
                                                                 ? nvcv::TensorShape({channels, height, width}, nvcv::TENSOR_CHW)
                                                                 : nvcv::TensorShape({samples, channels, height, width}, nvcv::TENSOR_NCHW);
    for (int side = 0; side < 2; ++side)
    {
        const int64_t row
            = ((width * 2 + 7) / 8) * 8 + 8 * (side + 1) + (config.storage == HalfPlanarStorage::Pitched ? 2 : 0);
        const int64_t plane  = row * height + 8;
        const int64_t sample = plane * channels + 8;
        strides[side]        = {sample, plane, row, 2};
        bytes[side].assign(offsets[side] + sample * samples + 16, 0xA5);
        owners[side] = nvcv::Tensor(nvcv::TensorShape({static_cast<int64_t>(bytes[side].size())}, "W"), nvcv::TYPE_U8);
        const auto data = owners[side].exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_NE(nullptr, data);
        buffers[side].basePtr = reinterpret_cast<NVCVByte *>(data->basePtr()) + offsets[side];
        for (int axis = 0; axis < shape.rank(); ++axis)
            buffers[side].strides[axis] = strides[side][axis + static_cast<int>(shape.rank() == 3)];
        images[side] = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_F16, buffers[side]});
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(data->basePtr(), bytes[side].data(), bytes[side].size(), cudaMemcpyHostToDevice));
    }
    const auto paramShapes = MakeHalfPlanarParamShapes(config, samples, height);
    ASSERT_NO_FATAL_FAILURE(FillHalfPlanarParams(config, paramShapes, params));
    ASSERT_NO_FATAL_FAILURE(FillHalfPlanarGold(config, samples, height, paramShapes, offsets, strides, bytes));
    const auto sourceData = owners[0].exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_EQ(cudaSuccess, cudaMemcpy(sourceData->basePtr(), bytes[0].data(), bytes[0].size(), cudaMemcpyHostToDevice));
    cvcuda::Normalize op;
    if (config.varShape)
        ASSERT_NO_FATAL_FAILURE(RunHalfPlanarVarShape(config, samples, height, params, buffers, strides, op));
    else if (config.byValue)
    {
        std::vector<float> base(paramShapes[0][1]);
        std::vector<float> scale(paramShapes[1][1]);
        for (size_t channel = 0; channel < base.size(); ++channel)
            base[channel] = HalfPlanarParamValue(config, paramShapes[0], 0, 0, static_cast<int>(channel), 0, 0);
        for (size_t channel = 0; channel < scale.size(); ++channel)
            scale[channel] = HalfPlanarParamValue(config, paramShapes[1], 1, 0, static_cast<int>(channel), 0, 0);
        ASSERT_NO_THROW(op(0, images[0], MakeFloat4(base), MakeFloat4(scale), base.size(), scale.size(), images[1],
                           1.5f, 0.25f, config.epsilon, config.flags));
    }
    else
        ASSERT_NO_THROW(op(0, images[0], params[0], params[1], images[1], 1.5f, 0.25f, config.epsilon, config.flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(0));
    for (int side = 0; side < 2; ++side)
    {
        const auto           data = owners[side].exportData<nvcv::TensorDataStridedCuda>();
        std::vector<uint8_t> actual(bytes[side].size());
        ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), data->basePtr(), actual.size(), cudaMemcpyDeviceToHost));
        EXPECT_EQ(bytes[side], actual) << "source/output allocation " << side;
    }
}

TEST(OpNormalize, planar_f16_independent_exact)
{
    using Params  = HalfPlanarParams;
    using Storage = HalfPlanarStorage;
    const std::array<HalfPlanarCase, 31> cases{
        {
         {1, 1, nvcv::TENSOR_NCHW, false, false, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         {1, 131, nvcv::TENSOR_NCHW, false, false, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         {1, 4, nvcv::TENSOR_NCHW, false, false, Params::Scalar, Storage::Aligned, normalScale, 0.f},
         {3, 129, nvcv::TENSOR_NCHW, false, false, Params::Sample, Storage::Aligned, scaleIsStdDev, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, false, Params::Channel, Storage::Aligned, normalScale, 0.f},
         {3, 130, nvcv::TENSOR_NCHW, false, false, Params::RowBase, Storage::Aligned, scaleIsStdDev, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, false, Params::ColumnBase, Storage::Aligned, normalScale, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, false, Params::ColumnBase, Storage::Aligned, scaleIsStdDev, 0.f},
         {4, 129, nvcv::TENSOR_CHW, false, false, Params::Channel, Storage::Offset, scaleIsStdDev, 0.f},
         {3, 130, nvcv::TENSOR_CHW, false, false, Params::Channel, Storage::Pitched, normalScale, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, true, Params::Channel, Storage::Aligned, normalScale, 0.f},
         {4, 130, nvcv::TENSOR_NCHW, false, true, Params::Channel, Storage::Pitched, scaleIsStdDev, 0.f},
         {1, 1, nvcv::TENSOR_CHW, false, true, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         {1, 131, nvcv::TENSOR_CHW, false, true, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         {1, 131, nvcv::TENSOR_NCHW, false, true, Params::Scalar, Storage::Aligned, normalScale, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, true, Params::Channel, Storage::Aligned, scaleIsStdDev, 7.f},
         {4, 131, nvcv::TENSOR_CHW, false, true, Params::Channel, Storage::Aligned, normalScale, 0.f},
         {3, 259, nvcv::TENSOR_NCHW, false, false, Params::Sample, Storage::Aligned, scaleIsStdDev, 7.f},
         {3, 259, nvcv::TENSOR_NCHW, false, false, Params::ColumnBase, Storage::Aligned, normalScale, 0.f},
         {3, 259, nvcv::TENSOR_CHW, false, true, Params::Channel, Storage::Aligned, normalScale, 0.f},
         {4, 131, nvcv::TENSOR_CHW, false, false, Params::Channel, Storage::Aligned, scaleIsStdDev, 7.f},
         {4, 131, nvcv::TENSOR_CHW, false, true, Params::Channel, Storage::Aligned, scaleIsStdDev, 7.f},
         {3, 131, nvcv::TENSOR_NCHW, false, false, Params::Channel, Storage::SourceOffset, scaleIsStdDev, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, false, false, Params::Channel, Storage::DestinationOffset, scaleIsStdDev, 0.f},
         {3, 130, nvcv::TENSOR_CHW, false, false, Params::Channel, Storage::Pitched, scaleIsStdDev, 0.f},
         {3, 131, nvcv::TENSOR_NCHW, true, false, Params::Channel, Storage::Aligned, scaleIsStdDev, 0.f},
         {4, 129, nvcv::TENSOR_NCHW, true, false, Params::Scalar, Storage::Offset, normalScale, 0.f},
         {3, 130, nvcv::TENSOR_NCHW, true, false, Params::Channel, Storage::Pitched, scaleIsStdDev, 0.f},
         {4, 1, nvcv::TENSOR_NCHW, true, false, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         {4, 131, nvcv::TENSOR_NCHW, true, false, Params::Scalar, Storage::Aligned, normalScale, 0.f},
         {4, 131, nvcv::TENSOR_NCHW, true, false, Params::Scalar, Storage::Aligned, scaleIsStdDev, 7.f},
         }
    };
    for (size_t index = 0; index < std::size(cases); ++index)
    {
        SCOPED_TRACE(index);
        ASSERT_NO_FATAL_FAILURE(RunPlanarHalfExactCase(cases[index]));
    }
}

TEST(OpNormalize, tensor_planar_f16_c4_normal_scale_independent_exact)
{
    ASSERT_NO_FATAL_FAILURE(RunPlanarHalfExactCase({4, 131, nvcv::TENSOR_CHW, false, false, HalfPlanarParams::Channel,
                                                    HalfPlanarStorage::Aligned, normalScale, 0.f}));
}

TEST(OpNormalize, tensor_planar_s8_preserves_signed_values)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    constexpr int           width    = 8;
    constexpr int           height   = 1;
    constexpr int           channels = 3;
    const nvcv::TensorShape shape({1, channels, height, width}, nvcv::TENSOR_NCHW);
    nvcv::Tensor            src(shape, nvcv::TYPE_S8);
    nvcv::Tensor            dst(shape, nvcv::TYPE_S8);
    nvcv::Tensor            base(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    nvcv::Tensor            scale(nvcv::TensorShape({1, channels, 1, 1}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);

    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(base, {0.f, 0.f, 0.f}));
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(scale, {1.f, 1.f, 1.f}));

    const std::vector<int8_t> input{-128, -127, -126, -96, -95, -94, -64, -63, -62, -1,  0,   1,
                                    0,    1,    2,    31,  32,  33,  63,  64,  65,  125, 126, 127};
    auto                      srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);
    ASSERT_EQ(0, srcAccess->rowStride() % 4);
    ASSERT_EQ(0, srcAccess->chStride() % 4);
    ASSERT_EQ(0, srcAccess->sampleStride() % 4);
    ASSERT_NO_FATAL_FAILURE(UploadPlanarTensorSample(*srcAccess, 0, input, width, height, channels));

    cvcuda::Normalize op;
    EXPECT_NO_THROW(op(stream, src, base, scale, dst, 1.f, 0.f, 0.f, normalScale));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    auto dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dstData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(dstAccess);
    EXPECT_EQ(input, DownloadPlanarTensorSample<int8_t>(*dstAccess, 0, width, height, channels));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// -------------------------------------------------------------------------------------------------
// Tensor-free (by-value list / float4 base & scale) path.
//
// The by-value overload must produce output byte-identical to the tensor-based overload fed the same
// base/scale values -- the tensor path is the oracle (no external reference needed). The explicit cases
// below cover every dtype and each independent layout, channel, flag, parameter-mode, and global-profile
// value without multiplying unrelated axes.
// -------------------------------------------------------------------------------------------------

static bool IsScalarPlanarLayout(nvcv::TensorLayout layout)
{
    return layout == nvcv::TENSOR_NCHW || layout == nvcv::TENSOR_CHW;
}

static nvcv::TensorShape MakeScalarTensorShape(nvcv::TensorLayout layout, int numImages, int channels, int height,
                                               int width)
{
    if (layout == nvcv::TENSOR_NHWC)
    {
        return nvcv::TensorShape({numImages, height, width, channels}, layout);
    }
    if (layout == nvcv::TENSOR_NCHW)
    {
        return nvcv::TensorShape({numImages, channels, height, width}, layout);
    }
    return nvcv::TensorShape({channels, height, width}, layout);
}

static std::vector<float> MakeScalarParamValues(int count, float initialValue, float increment)
{
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i)
    {
        values[i] = initialValue + increment * static_cast<float>(i);
    }
    return values;
}

static void UploadScalarParamTensor(nvcv::Tensor &tensor, const std::vector<float> &values, bool isPlanar)
{
    if (isPlanar)
    {
        ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(tensor, values));
        return;
    }
    ASSERT_NO_FATAL_FAILURE(UploadParamTensor(tensor, values));
}

// F16 samples travel as raw uint16_t bit patterns: the case asserts bit identity between the
// tensor-parameter and by-value paths, and 16-bit storage avoids host __half arithmetic and gtest
// printing/comparison of __half. The values are the float host image quantized to half, so the
// kernels see representative (non-denormal) data instead of reinterpreted integer patterns.
static std::vector<uint16_t> MakePlanarHostImageF16Bits(int sample, int width, int height, int channels)
{
    const std::vector<float>   values = MakePlanarHostImage<float>(sample, width, height, channels);
    const std::vector<uint8_t> bytes  = test::FloatToHalfBytes(values);
    std::vector<uint16_t>      bits(values.size());
    std::memcpy(bits.data(), bytes.data(), bytes.size());
    return bits;
}

template<typename T>
static void RunScalarBitIdentityCase(nvcv::DataType dtype, nvcv::TensorLayout layout, int channels, uint32_t flags,
                                     bool scalarBase, bool scalarScale, float gscale, float gshift, float eps,
                                     std::vector<T> (*makeImage)(int, int, int, int) = MakePlanarHostImage<T>)
{
    const bool isPlanar  = IsScalarPlanarLayout(layout);
    const int  numImages = layout == nvcv::TENSOR_CHW ? 1 : 2;
    const int  width     = 13;
    const int  height    = 9;
    SCOPED_TRACE(testing::Message() << "layout=" << layout << " C=" << channels << " flags=" << flags
                                    << " scalarBase=" << scalarBase << " scalarScale=" << scalarScale
                                    << " gscale=" << gscale << " gshift=" << gshift << " eps=" << eps);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const auto   shape = MakeScalarTensorShape(layout, numImages, channels, height, width);
    nvcv::Tensor src(shape, dtype);
    nvcv::Tensor dstRef(shape, dtype);
    nvcv::Tensor dstNew(shape, dtype);

    auto srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, srcData);
    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    ASSERT_TRUE(srcAccess);

    std::vector<std::vector<T>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i] = makeImage(i, width, height, channels);
        ASSERT_NO_FATAL_FAILURE(
            UploadScalarTensorSample<T>(*srcAccess, i, srcVec[i], width, height, channels, isPlanar));
    }

    const int baseCount  = scalarBase ? 1 : channels;
    const int scaleCount = scalarScale ? 1 : channels;
    auto      baseVals   = MakeScalarParamValues(baseCount, 0.40f, 0.05f);
    auto      scaleVals  = MakeScalarParamValues(scaleCount, 0.20f, 0.03f);

    const auto   paramLayout = isPlanar ? nvcv::TENSOR_NCHW : nvcv::TENSOR_NHWC;
    const auto   baseShape   = isPlanar ? nvcv::TensorShape({1, baseCount, 1, 1}, paramLayout)
                                        : nvcv::TensorShape({1, 1, 1, baseCount}, paramLayout);
    const auto   scaleShape  = isPlanar ? nvcv::TensorShape({1, scaleCount, 1, 1}, paramLayout)
                                        : nvcv::TensorShape({1, 1, 1, scaleCount}, paramLayout);
    nvcv::Tensor baseT(baseShape, nvcv::TYPE_F32);
    nvcv::Tensor scaleT(scaleShape, nvcv::TYPE_F32);
    ASSERT_NO_FATAL_FAILURE(UploadScalarParamTensor(baseT, baseVals, isPlanar));
    ASSERT_NO_FATAL_FAILURE(UploadScalarParamTensor(scaleT, scaleVals, isPlanar));

    cvcuda::Normalize op;
    ASSERT_NO_THROW(op(stream, src, baseT, scaleT, dstRef, gscale, gshift, eps, flags));
    ASSERT_NO_THROW(op(stream, src, MakeFloat4(baseVals), MakeFloat4(scaleVals), baseCount, scaleCount, dstNew, gscale,
                       gshift, eps, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    auto refData = dstRef.exportData<nvcv::TensorDataStridedCuda>();
    auto newData = dstNew.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, refData);
    ASSERT_NE(nullptr, newData);
    auto refAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*refData);
    auto newAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*newData);
    ASSERT_TRUE(refAccess);
    ASSERT_TRUE(newAccess);

    for (int i = 0; i < numImages; ++i)
    {
        auto refVec = DownloadScalarTensorSample<T>(*refAccess, i, width, height, channels, isPlanar);
        auto newVec = DownloadScalarTensorSample<T>(*newAccess, i, width, height, channels, isPlanar);
        EXPECT_EQ(refVec, newVec) << "sample " << i;
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

struct FlatPlanarF32GoldShape
{
    int     batch;
    int     height;
    int     width;
    int     sourceOffset;
    int     outputOffset;
    int64_t rowStride;
    int64_t planeStride;
};

static float FlatPlanarF32SourceValue(int64_t ordinal, float base)
{
    const std::array<float, 10> exceptional{0.f,
                                            -0.f,
                                            std::numeric_limits<float>::denorm_min(),
                                            -std::numeric_limits<float>::denorm_min(),
                                            std::numeric_limits<float>::max(),
                                            std::numeric_limits<float>::lowest(),
                                            std::numeric_limits<float>::infinity(),
                                            -std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::quiet_NaN(),
                                            0.5f};
    if (ordinal % 32 < 10)
        return exceptional[ordinal % 32];
    if (ordinal % 32 == 10)
        return base;
    return static_cast<float>((ordinal * 17) % 257 - 128) * 0.125f;
}

static float FlatPlanarF32GoldElement(float value, float base, float multiplier, float globalScale, float globalShift)
{
    volatile float delta = value - base; // NOSONAR - Force F32 subtraction rounding independently of device arithmetic.
    volatile float product = delta * multiplier; // NOSONAR - Preserve the separate F32 multiply before the final FMA.
    return std::fma(product, globalScale, globalShift);
}

static void FillFlatPlanarF32Gold(const FlatPlanarF32GoldShape &shape, const std::vector<float> &baseValues,
                                  const std::vector<float> &scaleValues, uint32_t flags, float globalScale,
                                  float globalShift, std::vector<uint8_t> &input, std::vector<uint8_t> &gold)
{
    constexpr int channels = 3;
    for (int plane = 0; plane < shape.batch * channels; ++plane)
    {
        const int   channel    = plane % channels;
        const float b          = baseValues[baseValues.size() == 1 ? 0 : channel];
        const float scale      = scaleValues[scaleValues.size() == 1 ? 0 : channel];
        const float multiplier = flags & CVCUDA_NORMALIZE_SCALE_IS_STDDEV ? 1.f / std::sqrt(scale * scale) : scale;
        for (int row = 0; row < shape.height; ++row)
        {
            for (int column = 0; column < shape.width; ++column)
            {
                const int64_t ordinal  = (static_cast<int64_t>(plane) * shape.height + row) * shape.width + column;
                const float   value    = FlatPlanarF32SourceValue(ordinal, b);
                const float   expected = FlatPlanarF32GoldElement(value, b, multiplier, globalScale, globalShift);
                const int64_t offset
                    = static_cast<int64_t>(plane) * shape.planeStride + row * shape.rowStride + column * sizeof(float);
                std::memcpy(input.data() + shape.sourceOffset + offset, &value, sizeof(value));
                std::memcpy(gold.data() + shape.outputOffset + offset, &expected, sizeof(expected));
            }
        }
    }
}

static void MatchFlatPlanarF32GoldNaNRow(int width, int64_t rowOffset, std::vector<uint8_t> &gold,
                                         const std::vector<uint8_t> &actual)
{
    for (int column = 0; column < width; ++column)
    {
        const int64_t offset = rowOffset + column * sizeof(float);
        float         expected;
        float         observed;
        std::memcpy(&expected, gold.data() + offset, sizeof(expected));
        std::memcpy(&observed, actual.data() + offset, sizeof(observed));
        if (std::isnan(expected))
        {
            ASSERT_TRUE(std::isnan(observed)) << "at byte " << offset;
            // NaN payload propagation is not part of the host/device arithmetic contract.
            std::memcpy(gold.data() + offset, &observed, sizeof(observed));
        }
    }
}

static void MatchFlatPlanarF32GoldNaNs(const FlatPlanarF32GoldShape &shape, std::vector<uint8_t> &gold,
                                       const std::vector<uint8_t> &actual)
{
    constexpr int channels = 3;
    for (int plane = 0; plane < shape.batch * channels; ++plane)
    {
        for (int row = 0; row < shape.height; ++row)
        {
            const int64_t rowOffset
                = shape.outputOffset + static_cast<int64_t>(plane) * shape.planeStride + row * shape.rowStride;
            ASSERT_NO_FATAL_FAILURE(MatchFlatPlanarF32GoldNaNRow(shape.width, rowOffset, gold, actual));
        }
    }
}

// Dense large tensors and their storage/parameter fallbacks must preserve both the old GPU
// expression and an independently rounded host reference, including signed zero and non-finites.
static void RunFlatPlanarF32Case(int batch, int height, int width, int sourceOffset = 0, int destinationOffset = 0,
                                 int rowPadding = 0, bool inPlace = false, bool scalarBase = false,
                                 bool scalarScale = false, int preset = 0, uint32_t flags = 0, float globalScale = 1.f,
                                 float globalShift = 0.f)
{
    SCOPED_TRACE(testing::Message() << "N=" << batch << " H=" << height << " W=" << width << " srcOffset="
                                    << sourceOffset << " dstOffset=" << destinationOffset << " padding=" << rowPadding
                                    << " inPlace=" << inPlace << " scalarBase=" << scalarBase
                                    << " scalarScale=" << scalarScale << " preset=" << preset << " flags=" << flags);
    constexpr int               channels     = 3;
    const int64_t               rowStride    = static_cast<int64_t>(width) * sizeof(float) + rowPadding;
    const int64_t               planeStride  = rowStride * height;
    const int64_t               sampleStride = planeStride * channels;
    const int                   outputOffset = inPlace ? sourceOffset : destinationOffset;
    const int64_t               bytes        = sampleStride * batch + std::max(sourceOffset, outputOffset) + 64;
    const nvcv::TensorShape     shape({batch, channels, height, width}, nvcv::TENSOR_NCHW);
    std::array<nvcv::Tensor, 3> owners;
    std::array<nvcv::Tensor, 3> tensors;
    std::array<nvcv::TensorDataStridedCuda::Buffer, 3> buffers{};
    for (int side = 0; side < 3; ++side)
    {
        owners[side]    = nvcv::Tensor(nvcv::TensorShape({bytes}, "W"), nvcv::TYPE_U8);
        const auto data = owners[side].exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_TRUE(data);
        buffers[side].basePtr
            = reinterpret_cast<NVCVByte *>(data->basePtr()) + (side == 0 ? sourceOffset : outputOffset);
        buffers[side].strides[0] = sampleStride;
        buffers[side].strides[1] = planeStride;
        buffers[side].strides[2] = rowStride;
        buffers[side].strides[3] = sizeof(float);
        tensors[side] = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_F32, buffers[side]});
    }
    const float                               nan  = std::numeric_limits<float>::quiet_NaN();
    const float                               inf  = std::numeric_limits<float>::infinity();
    const float                               tiny = std::numeric_limits<float>::denorm_min();
    const float                               huge = std::numeric_limits<float>::max();
    const std::array<std::array<float, 3>, 6> bases{
        {{0.5f, 0.5f, 0.5f},
         {0.485f, 0.456f, 0.406f},
         {0.25f, -0.5f, 0.f},
         {nan, inf, -inf},
         {0.f, -0.f, 1.f},
         {tiny, -tiny, huge}}
    };
    const std::array<std::array<float, 3>, 6> scales{
        {{2.f, 2.f, 2.f},
         {float(1.0 / 0.229), float(1.0 / 0.224), float(1.0 / 0.225)},
         {-1.25f, -0.f, -2.f},
         {1.f, -2.f, 0.5f},
         {nan, inf, -inf},
         {huge, -huge, tiny}}
    };
    const std::vector<float> baseValues(bases[preset].begin(), bases[preset].begin() + (scalarBase ? 1 : channels));
    const std::vector<float> scaleValues(scales[preset].begin(), scales[preset].begin() + (scalarScale ? 1 : channels));
    nvcv::Tensor base(nvcv::TensorShape({1, static_cast<int64_t>(baseValues.size()), 1, 1}, "NCHW"), nvcv::TYPE_F32);
    nvcv::Tensor scale(nvcv::TensorShape({1, static_cast<int64_t>(scaleValues.size()), 1, 1}, "NCHW"), nvcv::TYPE_F32);
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(base, baseValues));
    ASSERT_NO_FATAL_FAILURE(FillPlanarParamTensor(scale, scaleValues));
    constexpr uint8_t            sentinel = 0xA5;
    std::vector<uint8_t>         input(bytes, sentinel);
    std::vector<uint8_t>         gold(bytes, sentinel);
    std::vector<uint8_t>         actual(bytes);
    std::vector<uint8_t>         reference(bytes);
    const FlatPlanarF32GoldShape goldShape{batch, height, width, sourceOffset, outputOffset, rowStride, planeStride};
    FillFlatPlanarF32Gold(goldShape, baseValues, scaleValues, flags, globalScale, globalShift, input, gold);
    test::StreamGuard streamGuard;
    const auto        stream = streamGuard.get();
    ASSERT_NE(nullptr, stream);
    const auto sourceData = owners[0].exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(sourceData->basePtr(), input.data(), bytes, cudaMemcpyHostToDevice, stream));
    for (int side : {1, 2})
    {
        const auto data = owners[side].exportData<nvcv::TensorDataStridedCuda>();
        ASSERT_EQ(cudaSuccess, cudaMemsetAsync(data->basePtr(), sentinel, bytes, stream));
    }
    cvcuda::Normalize op;
    ASSERT_NO_THROW(op(stream, tensors[0], base, scale, tensors[1], globalScale, globalShift, 0.f, flags));
    ASSERT_NO_THROW(op(stream, tensors[0], MakeFloat4(baseValues), MakeFloat4(scaleValues), baseValues.size(),
                       scaleValues.size(), inPlace ? tensors[0] : tensors[2], globalScale, globalShift, 0.f, flags));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    const auto referenceData = owners[1].exportData<nvcv::TensorDataStridedCuda>();
    const auto actualData    = owners[inPlace ? 0 : 2].exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_EQ(cudaSuccess, cudaMemcpy(reference.data(), referenceData->basePtr(), bytes, cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), actualData->basePtr(), bytes, cudaMemcpyDeviceToHost));
    ASSERT_EQ(0, std::memcmp(reference.data(), actual.data(), bytes))
        << "by-value differs from the retained tensor path";
    ASSERT_NO_FATAL_FAILURE(MatchFlatPlanarF32GoldNaNs(goldShape, gold, actual));
    EXPECT_EQ(0, std::memcmp(gold.data(), actual.data(), bytes)) << "pixels or sentinel padding differ from CPU gold";
}

enum class NormalizeAlignmentPath
{
    TensorPlanar,
    TensorInterleaved,
    VarShapePlanar,
    TensorPlanarSpatial,
    VarShapeInterleaved
};

struct NormalizeAlignmentSpec
{
    bool              varShape;
    bool              planar;
    bool              spatial;
    int               width;
    int               height;
    int               channels;
    int               rowStride;
    int               planeStride;
    int               bytes;
    int               sourceOffset;
    int               destinationOffset;
    nvcv::DataType    dtype;
    nvcv::ImageFormat format;
};

template<typename T>
static nvcv::DataType NormalizeAlignmentDataType()
{
    if constexpr (std::is_same_v<T, float>)
        return nvcv::TYPE_F32;
    else if constexpr (std::is_same_v<T, __half>)
        return nvcv::TYPE_F16;
    else
        return nvcv::TYPE_U8;
}

template<typename T>
static nvcv::ImageFormat NormalizeAlignmentFormat(bool planar)
{
    if constexpr (std::is_same_v<T, float>)
        return planar ? nvcv::FMT_RGBf32p : nvcv::FMT_F32;
    else if constexpr (std::is_same_v<T, __half>)
        return planar ? nvcv::FMT_RGBf16p : nvcv::FMT_F16;
    else
        return planar ? nvcv::FMT_RGB8p : nvcv::FMT_U8;
}

template<typename T>
static NormalizeAlignmentSpec MakeNormalizeAlignmentSpec(NormalizeAlignmentPath path, bool offsetDestination)
{
    const bool varShape = path != NormalizeAlignmentPath::TensorPlanar
                       && path != NormalizeAlignmentPath::TensorPlanarSpatial
                       && path != NormalizeAlignmentPath::TensorInterleaved;
    const bool planar
        = path != NormalizeAlignmentPath::TensorInterleaved && path != NormalizeAlignmentPath::VarShapeInterleaved;
    const bool    spatial           = path == NormalizeAlignmentPath::TensorPlanarSpatial;
    constexpr int width             = 37;
    constexpr int height            = 3;
    const int     channels          = planar ? 3 : 1;
    const int     rowStride         = ((width * sizeof(T) + 15) / 16) * 16;
    const int     planeStride       = rowStride * height + 16;
    const int     bytes             = planeStride * channels + sizeof(T) + 32;
    const int     sourceOffset      = offsetDestination ? 0 : sizeof(T);
    const int     destinationOffset = offsetDestination ? sizeof(T) : 0;
    return {varShape,
            planar,
            spatial,
            width,
            height,
            channels,
            rowStride,
            planeStride,
            bytes,
            sourceOffset,
            destinationOffset,
            NormalizeAlignmentDataType<T>(),
            NormalizeAlignmentFormat<T>(planar)};
}

template<typename T>
static void WrapNormalizeAlignmentStorage(const NormalizeAlignmentSpec &spec, int offset, nvcv::Tensor &owner,
                                          nvcv::Tensor &tensor, nvcv::ImageBatchVarShape &batch)
{
    owner           = nvcv::Tensor(nvcv::TensorShape({spec.bytes}, "W"), nvcv::TYPE_U8);
    const auto data = owner.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(data);
    auto pointer = reinterpret_cast<NVCVByte *>(data->basePtr()) + offset;
    if (spec.varShape)
    {
        nvcv::ImageDataStridedCuda::Buffer buffer{};
        buffer.numPlanes = spec.channels;
        for (int channel = 0; channel < spec.channels; ++channel)
        {
            buffer.planes[channel].width     = spec.width;
            buffer.planes[channel].height    = spec.height;
            buffer.planes[channel].rowStride = spec.rowStride;
            buffer.planes[channel].basePtr   = pointer + channel * spec.planeStride;
        }
        batch.pushBack(nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{spec.format, buffer}));
    }
    else
    {
        const auto shape = MakeScalarTensorShape(spec.planar ? nvcv::TENSOR_NCHW : nvcv::TENSOR_NHWC, 1, spec.channels,
                                                 spec.height, spec.width);
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = pointer;
        buffer.strides[0] = spec.channels * spec.planeStride;
        buffer.strides[1] = spec.planar ? spec.planeStride : spec.rowStride;
        buffer.strides[2] = spec.planar ? spec.rowStride : sizeof(T);
        buffer.strides[3] = sizeof(T);
        tensor            = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, spec.dtype, buffer});
    }
}

template<typename T>
static void FillNormalizeAlignmentGold(const NormalizeAlignmentSpec &spec, std::vector<uint8_t> &input,
                                       std::vector<uint8_t> &gold)
{
    constexpr bool isHalf = std::is_same_v<T, __half>;
    const auto     encode = [](float value) -> T
    {
        if constexpr (isHalf)
            return __float2half_rn(value);
        else
            return static_cast<T>(value);
    };
    for (int channel = 0; channel < spec.channels; ++channel)
        for (int row = 0; row < spec.height; ++row)
            for (int column = 0; column < spec.width; ++column)
            {
                const int ordinal  = (channel * spec.height + row) * spec.width + column;
                const T   value    = encode(static_cast<float>((ordinal % 64) * 2 + 1));
                const T   expected = encode(static_cast<float>(ordinal % 64));
                const int offset   = channel * spec.planeStride + row * spec.rowStride + column * sizeof(T);
                std::memcpy(input.data() + spec.sourceOffset + offset, &value, sizeof(T));
                std::memcpy(gold.data() + spec.destinationOffset + offset, &expected, sizeof(T));
            }
}

template<typename T>
static void RunNormalizeVectorAlignmentCase(NormalizeAlignmentPath path, bool offsetDestination)
{
    const auto spec = MakeNormalizeAlignmentSpec<T>(path, offsetDestination);
    SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(path) << " dtype=" << spec.dtype
                                    << " offsetDestination=" << offsetDestination);
    std::array<nvcv::Tensor, 2>             owners;
    std::array<nvcv::Tensor, 2>             tensors;
    std::array<nvcv::ImageBatchVarShape, 2> batches{nvcv::ImageBatchVarShape(1), nvcv::ImageBatchVarShape(1)};
    for (int side = 0; side < 2; ++side)
    {
        const int offset = side == 0 ? spec.sourceOffset : spec.destinationOffset;
        ASSERT_NO_FATAL_FAILURE(
            WrapNormalizeAlignmentStorage<T>(spec, offset, owners[side], tensors[side], batches[side]));
    }
    const auto   paramLayout = spec.planar ? nvcv::TENSOR_NCHW : nvcv::TENSOR_NHWC;
    const auto   baseShape   = MakeScalarTensorShape(paramLayout, 1, spec.channels, spec.spatial ? spec.height : 1, 1);
    const auto   scaleShape  = MakeScalarTensorShape(paramLayout, 1, spec.channels, 1, 1);
    nvcv::Tensor base(baseShape, nvcv::TYPE_F32);
    nvcv::Tensor scale(scaleShape, nvcv::TYPE_F32);
    const auto   baseData  = base.exportData<nvcv::TensorDataStridedCuda>();
    const auto   scaleData = scale.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(baseData && scaleData);
    auto baseAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*baseData);
    auto scaleAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*scaleData);
    ASSERT_TRUE(baseAccess && scaleAccess);
    ASSERT_NO_FATAL_FAILURE(UploadScalarTensorSample<float>(
        *baseAccess, 0, std::vector<float>(spec.channels * (spec.spatial ? spec.height : 1), 1.f), 1,
        spec.spatial ? spec.height : 1, spec.channels, spec.planar));
    ASSERT_NO_FATAL_FAILURE(UploadScalarTensorSample<float>(*scaleAccess, 0,
                                                            std::vector<float>(spec.channels, spec.planar ? 0.5f : 2.f),
                                                            1, 1, spec.channels, spec.planar));
    constexpr uint8_t    sentinel = 0xA5;
    std::vector<uint8_t> input(spec.bytes, sentinel);
    std::vector<uint8_t> gold(spec.bytes, sentinel);
    std::vector<uint8_t> actual(spec.bytes);
    std::vector<uint8_t> sourceAfter(spec.bytes);
    FillNormalizeAlignmentGold<T>(spec, input, gold);
    test::StreamGuard streamGuard;
    const auto        stream = streamGuard.get();
    ASSERT_NE(nullptr, stream);
    const auto sourceData      = owners[0].exportData<nvcv::TensorDataStridedCuda>();
    const auto destinationData = owners[1].exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_EQ(cudaSuccess,
              cudaMemcpyAsync(sourceData->basePtr(), input.data(), spec.bytes, cudaMemcpyHostToDevice, stream));
    cvcuda::Normalize op;
    const auto        submit = [&](bool byValue)
    {
        ASSERT_EQ(cudaSuccess, cudaMemsetAsync(destinationData->basePtr(), sentinel, spec.bytes, stream));
        const uint32_t flags = spec.planar ? normalScale : scaleIsStdDev;
        if (spec.varShape)
            ASSERT_NO_THROW(op(stream, batches[0], base, scale, batches[1], 1.f, 0.f, 0.f, flags));
        else if (byValue)
            ASSERT_NO_THROW(op(stream, tensors[0], float4{1.f, 1.f, 1.f, 1.f},
                               spec.planar ? float4{0.5f, 0.5f, 0.5f, 0.5f} : float4{2.f, 2.f, 2.f, 2.f}, spec.channels,
                               spec.channels, tensors[1], 1.f, 0.f, 0.f, flags));
        else
            ASSERT_NO_THROW(op(stream, tensors[0], base, scale, tensors[1], 1.f, 0.f, 0.f, flags));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(actual.data(), destinationData->basePtr(), spec.bytes, cudaMemcpyDeviceToHost));
        EXPECT_EQ(gold, actual);
    };
    ASSERT_NO_FATAL_FAILURE(submit(false));
    if (!spec.varShape)
    {
        ASSERT_NO_FATAL_FAILURE(submit(true));
    }
    ASSERT_EQ(cudaSuccess, cudaMemcpy(sourceAfter.data(), sourceData->basePtr(), spec.bytes, cudaMemcpyDeviceToHost));
    EXPECT_EQ(input, sourceAfter);
}

TEST(OpNormalize, wrapped_tensor_planar_vector_alignment)
{
    for (bool offsetDestination : {false, true})
    {
        RunNormalizeVectorAlignmentCase<float>(NormalizeAlignmentPath::TensorPlanar, offsetDestination);
        RunNormalizeVectorAlignmentCase<uint8_t>(NormalizeAlignmentPath::TensorPlanar, offsetDestination);
        RunNormalizeVectorAlignmentCase<uint8_t>(NormalizeAlignmentPath::TensorPlanarSpatial, offsetDestination);
        RunNormalizeVectorAlignmentCase<__half>(NormalizeAlignmentPath::TensorPlanar, offsetDestination);
    }
}

TEST(OpNormalize, wrapped_tensor_interleaved_stddev_vector_alignment)
{
    for (bool offsetDestination : {false, true})
    {
        RunNormalizeVectorAlignmentCase<float>(NormalizeAlignmentPath::TensorInterleaved, offsetDestination);
        RunNormalizeVectorAlignmentCase<uint8_t>(NormalizeAlignmentPath::TensorInterleaved, offsetDestination);
    }
}

TEST(OpNormalize, wrapped_varshape_planar_vector_alignment)
{
    for (bool offsetDestination : {false, true})
    {
        RunNormalizeVectorAlignmentCase<float>(NormalizeAlignmentPath::VarShapePlanar, offsetDestination);
        RunNormalizeVectorAlignmentCase<uint8_t>(NormalizeAlignmentPath::VarShapePlanar, offsetDestination);
        RunNormalizeVectorAlignmentCase<__half>(NormalizeAlignmentPath::VarShapePlanar, offsetDestination);
    }
}

TEST(OpNormalize, wrapped_varshape_interleaved_stddev_vector_alignment)
{
    for (bool offsetDestination : {false, true})
    {
        RunNormalizeVectorAlignmentCase<float>(NormalizeAlignmentPath::VarShapeInterleaved, offsetDestination);
        RunNormalizeVectorAlignmentCase<uint8_t>(NormalizeAlignmentPath::VarShapeInterleaved, offsetDestination);
    }
}

TEST(OpNormalize, large_varshape_stddev_alignment_dispatch_bit_identity)
{
    // Cross the host handle chunk boundary and exercise the large-image vector body plus its tail.
    constexpr int                            samples  = 33;
    constexpr int                            height   = 1024;
    constexpr int                            width    = 1537;
    constexpr uint8_t                        sentinel = 0xA5;
    std::array<std::vector<nvcv::Tensor>, 2> owners;
    std::array<nvcv::ImageBatchVarShape, 2>  batches{nvcv::ImageBatchVarShape(samples),
                                                    nvcv::ImageBatchVarShape(samples)};
    for (auto &side : owners) side.reserve(samples);
    nvcv::Tensor base(nvcv::TensorShape({1, 1, 1, 1}, "NHWC"), nvcv::TYPE_F32);
    nvcv::Tensor scale(nvcv::TensorShape({1, 1, 1, 1}, "NHWC"), nvcv::TYPE_F32);
    const auto   baseData  = base.exportData<nvcv::TensorDataStridedCuda>();
    const auto   scaleData = scale.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(baseData && scaleData);
    auto baseAccess  = nvcv::TensorDataAccessStridedImagePlanar::Create(*baseData);
    auto scaleAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*scaleData);
    ASSERT_TRUE(baseAccess && scaleAccess);
    ASSERT_NO_FATAL_FAILURE(UploadScalarTensorSample<float>(*baseAccess, 0, {1.f}, 1, 1, 1, false));
    ASSERT_NO_FATAL_FAILURE(UploadScalarTensorSample<float>(*scaleAccess, 0, {2.f}, 1, 1, 1, false));
    test::StreamGuard streamGuard;
    const auto        stream = streamGuard.get();
    cvcuda::Normalize op;

    const auto runMode = [&](int mode)
    {
        SCOPED_TRACE(testing::Message() << "mode=" << mode);
        const auto storage = [&](int side, int sample)
        {
            const int offset = (side == 0 ? 4 : 8) + ((mode == 1 && side == 0 && sample == samples - 1) ? 1 : 0);
            const int pitch  = ((width + 3) & ~3) + ((mode == 2 && side == 1 && sample == samples / 2) ? 1 : 0);
            return std::array<int, 3>{offset, pitch, offset + height * pitch + 8};
        };
        const auto gold = [&](int side, int sample)
        {
            const auto [offset, pitch, bytes] = storage(side, sample);
            std::vector<uint8_t> values(bytes, sentinel);
            for (int row = 0; row < height; ++row)
                for (int column = 0; column < width; ++column)
                {
                    const int value = (sample * 37 + row * 11 + column * 3) % 128;
                    // Odd inputs make (input - 1) / sqrt(2 * 2) exact integer output, independently of casting.
                    values[offset + row * pitch + column] = static_cast<uint8_t>(side == 0 ? 2 * value + 1 : value);
                }
            return values;
        };
        // Reuse the batch handles after changing alignment so selection cannot be cached by handle.
        for (int side = 0; side < 2; ++side)
        {
            batches[side].clear();
            owners[side].clear();
            for (int sample = 0; sample < samples; ++sample)
            {
                const auto [offset, pitch, bytes] = storage(side, sample);
                owners[side].emplace_back(nvcv::TensorShape({bytes}, "W"), nvcv::TYPE_U8);
                const auto data = owners[side].back().exportData<nvcv::TensorDataStridedCuda>();
                ASSERT_TRUE(data);
                nvcv::ImageDataStridedCuda::Buffer buffer{};
                buffer.numPlanes           = 1;
                buffer.planes[0].width     = width;
                buffer.planes[0].height    = height;
                buffer.planes[0].rowStride = pitch;
                buffer.planes[0].basePtr   = reinterpret_cast<NVCVByte *>(data->basePtr()) + offset;
                ASSERT_EQ(side == 0 && mode == 1 && sample == samples - 1 ? 1u : 0u,
                          reinterpret_cast<uintptr_t>(buffer.planes[0].basePtr) % alignof(uchar4));
                batches[side].pushBack(nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{nvcv::FMT_U8, buffer}));
                if (side == 0)
                {
                    const auto input = gold(side, sample);
                    ASSERT_EQ(cudaSuccess,
                              cudaMemcpyAsync(data->basePtr(), input.data(), bytes, cudaMemcpyHostToDevice, stream));
                    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
                }
                else
                {
                    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(data->basePtr(), sentinel, bytes, stream));
                }
            }
        }
        std::array<std::array<int, samples>, 2> references{};
        for (int side = 0; side < 2; ++side)
            for (int sample = 0; sample < samples; ++sample)
                references[side][sample] = batches[side][sample].refCount();
        ASSERT_NO_THROW(op(stream, batches[0], base, scale, batches[1], 1.f, 0.f, 0.f, scaleIsStdDev));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        for (int side = 0; side < 2; ++side)
            for (int sample = 0; sample < samples; ++sample)
            {
                SCOPED_TRACE(testing::Message() << "side=" << side << " sample=" << sample);
                EXPECT_EQ(references[side][sample], batches[side][sample].refCount());
                const auto           expected = gold(side, sample);
                std::vector<uint8_t> actual(expected.size());
                const auto           data = owners[side][sample].exportData<nvcv::TensorDataStridedCuda>();
                ASSERT_TRUE(data);
                ASSERT_EQ(cudaSuccess,
                          cudaMemcpy(actual.data(), data->basePtr(), actual.size(), cudaMemcpyDeviceToHost));
                EXPECT_EQ(expected, actual);
            }
    };
    for (int mode = 0; mode < 3; ++mode)
    {
        ASSERT_NO_FATAL_FAILURE(runMode(mode));
    }
}

TEST(OpNormalizeScalar, large_planar_f32_bit_identity)
{
    for (int preset : {0, 1, 2}) RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, false, preset);
    for (const auto &[scalarBase, scalarScale] : {
             std::pair{ true, false},
             std::pair{false,  true},
             std::pair{ true,  true}
    })
        RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, scalarBase, scalarScale, 2);
    RunFlatPlanarF32Case(1, 13241, 264);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, false, 2, normalScale, 1.f, -0.f);
}

TEST(OpNormalizeScalar, large_planar_f32_exceptional_coefficients)
{
    for (int preset : {3, 4, 5}) RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, false, preset);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, true, false, 3);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, true, 4);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, true, true, 5);
}

TEST(OpNormalizeScalar, preprocessing_sizes_independent_gold)
{
    for (int preset : {0, 1})
    {
        RunFlatPlanarF32Case(32, 480, 854, 0, 0, 0, false, false, false, preset);
        RunFlatPlanarF32Case(32, 1080, 1920, 0, 0, 0, false, false, false, preset);
    }
}

TEST(OpNormalizeScalar, large_planar_f32_storage_and_dispatch_fallbacks)
{
    RunFlatPlanarF32Case(1, 1, 3495248); // Immediately below the flat-dispatch element threshold.
    RunFlatPlanarF32Case(1, 1, 3495256); // Immediately above it, with a partial final tile.
    RunFlatPlanarF32Case(13654, 1, 256); // Minimum admitted spatial size and many channel boundaries.
    RunFlatPlanarF32Case(32, 448, 448, 4);
    RunFlatPlanarF32Case(32, 448, 448, 0, 4);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 4);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, true);
    RunFlatPlanarF32Case(32, 447, 449);
    RunFlatPlanarF32Case(1, 17, 19);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, false, 0, scaleIsStdDev);
    RunFlatPlanarF32Case(32, 448, 448, 0, 0, 0, false, false, false, 0, normalScale, 1.5f, -0.25f);
}

TEST(OpNormalizeScalar, large_planar_f32_plane_and_sample_padding)
{
    constexpr int                     batch            = 32;
    constexpr int                     channels         = 3;
    constexpr int                     height           = 448;
    constexpr int                     width            = 448;
    constexpr int64_t                 rowStride        = width * sizeof(float);
    constexpr int64_t                 densePlaneStride = height * rowStride;
    constexpr int64_t                 padding          = 32;
    constexpr uint8_t                 sentinel         = 0xA5;
    const float4                      base{0.25f, -0.5f, 1.f, 0.f};
    const float4                      scale{2.f, -0.5f, 1.25f, 0.f};
    const std::array<float, channels> baseValues{base.x, base.y, base.z};
    const std::array<float, channels> scaleValues{scale.x, scale.y, scale.z};
    const nvcv::TensorShape           shape({batch, channels, height, width}, nvcv::TENSOR_NCHW);

    const auto runMode = [&](int mode)
    {
        const int  paddedSide = mode / 2;
        const bool padPlane   = mode % 2 == 0;
        SCOPED_TRACE(testing::Message() << "paddedSide=" << paddedSide << " padPlane=" << padPlane);
        std::array<int64_t, 2> planeStrides{densePlaneStride, densePlaneStride};
        std::array<int64_t, 2> sampleStrides{channels * densePlaneStride, channels * densePlaneStride};
        // Keep every row and plane aligned so only storage density excludes the flat kernel.
        planeStrides[paddedSide] += padPlane ? padding : 0;
        sampleStrides[paddedSide] = channels * planeStrides[paddedSide] + (padPlane ? 0 : padding);
        const std::array<int64_t, 2> bytes{batch * sampleStrides[0] + 64, batch * sampleStrides[1] + 64};
        std::array<nvcv::Tensor, 2>  owners;
        std::array<nvcv::Tensor, 2>  tensors;
        std::array<nvcv::TensorDataStridedCuda::Buffer, 2> buffers{};
        for (int side = 0; side < 2; ++side)
        {
            owners[side]    = nvcv::Tensor(nvcv::TensorShape({bytes[side]}, "W"), nvcv::TYPE_U8);
            const auto data = owners[side].exportData<nvcv::TensorDataStridedCuda>();
            ASSERT_TRUE(data);
            ASSERT_EQ(0u, reinterpret_cast<uintptr_t>(data->basePtr()) & 31u);
            buffers[side].basePtr    = reinterpret_cast<NVCVByte *>(data->basePtr());
            buffers[side].strides[0] = sampleStrides[side];
            buffers[side].strides[1] = planeStrides[side];
            buffers[side].strides[2] = rowStride;
            buffers[side].strides[3] = sizeof(float);
            tensors[side] = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_F32, buffers[side]});
        }
        std::vector<uint8_t> input(bytes[0], sentinel);
        std::vector<uint8_t> gold(bytes[1], sentinel);
        for (int sample = 0; sample < batch; ++sample)
            for (int channel = 0; channel < channels; ++channel)
                for (int pixel = 0; pixel < height * width; ++pixel)
                {
                    const int     row    = pixel / width;
                    const int     column = pixel % width;
                    const int64_t ordinal
                        = ((static_cast<int64_t>(sample) * channels + channel) * height + row) * width + column;
                    // Binary fractions keep every operation exactly representable in FP32.
                    const float value = static_cast<float>(ordinal % 257 - 128) * 0.25f;
                    const float expected
                        = FlatPlanarF32GoldElement(value, baseValues[channel], scaleValues[channel], 1.f, 0.f);
                    const int64_t sourceOffset = sample * sampleStrides[0] + channel * planeStrides[0] + row * rowStride
                                               + column * sizeof(float);
                    const int64_t destinationOffset = sample * sampleStrides[1] + channel * planeStrides[1]
                                                    + row * rowStride + column * sizeof(float);
                    std::memcpy(input.data() + sourceOffset, &value, sizeof(value));
                    std::memcpy(gold.data() + destinationOffset, &expected, sizeof(expected));
                }
        test::StreamGuard streamGuard;
        const auto        stream = streamGuard.get();
        ASSERT_NE(nullptr, stream);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpyAsync(buffers[0].basePtr, input.data(), input.size(), cudaMemcpyHostToDevice, stream));
        ASSERT_EQ(cudaSuccess, cudaMemsetAsync(buffers[1].basePtr, sentinel, bytes[1], stream));
        cvcuda::Normalize op;
        ASSERT_NO_THROW(
            op(stream, tensors[0], base, scale, channels, channels, tensors[1], 1.f, 0.f, 0.f, normalScale));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        std::vector<uint8_t> actual(bytes[1]);
        std::vector<uint8_t> sourceAfter(bytes[0]);
        ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), buffers[1].basePtr, actual.size(), cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(sourceAfter.data(), buffers[0].basePtr, sourceAfter.size(), cudaMemcpyDeviceToHost));
        EXPECT_EQ(0, std::memcmp(gold.data(), actual.data(), actual.size()))
            << "output pixels, padding or suffix differ";
        EXPECT_EQ(0, std::memcmp(input.data(), sourceAfter.data(), input.size()))
            << "source pixels, padding or suffix changed";
    };
    for (int mode = 0; mode < 4; ++mode)
    {
        ASSERT_NO_FATAL_FAILURE(runMode(mode));
    }
}

using ScalarIdentityProfile = std::tuple<float, float, float>;
using ScalarIdentityParams  = std::tuple<nvcv::TensorLayout, int, uint32_t, bool, bool, ScalarIdentityProfile>;

static const ScalarIdentityProfile identityProfile{1.f, 0.f, 0.f};
static const ScalarIdentityProfile adjustedProfile{2.f, 5.f, 1e-4f};

class OpNormalizeScalarIdentity : public testing::TestWithParam<ScalarIdentityParams>
{
};

TEST_P(OpNormalizeScalarIdentity, matches_tensor_path)
{
    const auto &[layout, channels, flags, scalarBase, scalarScale, profile] = GetParam();
    const auto &[globalScale, globalShift, epsilon]                         = profile;

    RunScalarBitIdentityCase<uint8_t>(nvcv::TYPE_U8, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                      globalShift, epsilon);
    RunScalarBitIdentityCase<int8_t>(nvcv::TYPE_S8, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                     globalShift, epsilon);
    RunScalarBitIdentityCase<uint16_t>(nvcv::TYPE_U16, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                       globalShift, epsilon);
    RunScalarBitIdentityCase<int16_t>(nvcv::TYPE_S16, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                      globalShift, epsilon);
    RunScalarBitIdentityCase<int32_t>(nvcv::TYPE_S32, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                      globalShift, epsilon);
    RunScalarBitIdentityCase<float>(nvcv::TYPE_F32, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                    globalShift, epsilon);
    // F16 rides the same bit-identity oracle; samples move as raw 16-bit patterns (see
    // MakePlanarHostImageF16Bits), so both paths consume and produce identical half bits.
    RunScalarBitIdentityCase<uint16_t>(nvcv::TYPE_F16, layout, channels, flags, scalarBase, scalarScale, globalScale,
                                       globalShift, epsilon, MakePlanarHostImageF16Bits);
}

INSTANTIATE_TEST_SUITE_P(
    AxisCovering, OpNormalizeScalarIdentity,
    testing::Values(ScalarIdentityParams{nvcv::TENSOR_NHWC, 1, normalScale, false, false, identityProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, normalScale, false, false, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, normalScale, false, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, scaleIsStdDev, false, false, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, scaleIsStdDev, false, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, scaleIsStdDev, true, false, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NHWC, 3, scaleIsStdDev, true, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NCHW, 3, normalScale, false, false, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NCHW, 3, normalScale, false, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NCHW, 3, scaleIsStdDev, false, false, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NCHW, 3, scaleIsStdDev, false, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_NCHW, 3, scaleIsStdDev, true, true, adjustedProfile},
                    ScalarIdentityParams{nvcv::TENSOR_CHW, 4, normalScale, true, false, adjustedProfile}));

// Equivalent-layout parity (COV-PARITY / TST-7): the by-value path on native planar (NCHW) input must
// match the by-value path on interleaved (NHWC) input for the same logical pixels and per-channel
// base/scale -- i.e. no reformat is needed to get the planar result.
TEST(OpNormalizeScalar, planar_matches_interleaved)
{
    const int numImages = 2;
    const int width     = 13;
    const int height    = 9;
    const int channels  = 3;

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::Tensor srcHWC(nvcv::TensorShape({numImages, height, width, channels}, nvcv::TENSOR_NHWC), nvcv::TYPE_F32);
    nvcv::Tensor dstHWC(nvcv::TensorShape({numImages, height, width, channels}, nvcv::TENSOR_NHWC), nvcv::TYPE_F32);
    nvcv::Tensor srcCHW(nvcv::TensorShape({numImages, channels, height, width}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    nvcv::Tensor dstCHW(nvcv::TensorShape({numImages, channels, height, width}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);

    auto hwcData = srcHWC.exportData<nvcv::TensorDataStridedCuda>();
    auto chwData = srcCHW.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, hwcData);
    ASSERT_NE(nullptr, chwData);
    auto hwcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*hwcData);
    auto chwAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*chwData);
    ASSERT_TRUE(hwcAccess);
    ASSERT_TRUE(chwAccess);

    // Same logical HWC-ordered images uploaded interleaved (NHWC) and deinterleaved (NCHW).
    std::vector<std::vector<float>> srcVec(numImages);
    for (int i = 0; i < numImages; ++i)
    {
        srcVec[i] = MakePlanarHostImage<float>(i, width, height, channels);
        ASSERT_NO_FATAL_FAILURE(
            UploadScalarTensorSample<float>(*hwcAccess, i, srcVec[i], width, height, channels, false));
    }
    for (int i = 0; i < numImages; ++i)
    {
        ASSERT_NO_FATAL_FAILURE(
            UploadScalarTensorSample<float>(*chwAccess, i, srcVec[i], width, height, channels, true));
    }

    const std::vector<float> baseVals{0.40f, 0.45f, 0.50f};
    const std::vector<float> scaleVals{0.20f, 0.23f, 0.26f};

    cvcuda::Normalize op;
    ASSERT_NO_THROW(
        op(stream, srcHWC, MakeFloat4(baseVals), MakeFloat4(scaleVals), channels, channels, dstHWC, 2.f, 5.f, 0.f, 0));
    ASSERT_NO_THROW(
        op(stream, srcCHW, MakeFloat4(baseVals), MakeFloat4(scaleVals), channels, channels, dstCHW, 2.f, 5.f, 0.f, 0));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    auto dHWCData = dstHWC.exportData<nvcv::TensorDataStridedCuda>();
    auto dCHWData = dstCHW.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_NE(nullptr, dHWCData);
    ASSERT_NE(nullptr, dCHWData);
    auto dHWCAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dHWCData);
    auto dCHWAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dCHWData);
    ASSERT_TRUE(dHWCAccess);
    ASSERT_TRUE(dCHWAccess);

    for (int i = 0; i < numImages; ++i)
    {
        auto outHWC = DownloadScalarTensorSample<float>(*dHWCAccess, i, width, height, channels, false);
        auto outCHW = DownloadScalarTensorSample<float>(*dCHWAccess, i, width, height, channels, true);
        EXPECT_EQ(outHWC, outCHW) << "sample " << i;
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_invalid_param_count)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const nvcv::TensorShape shape({2, 9, 13, 3}, nvcv::TENSOR_NHWC); // 3-channel input
    auto                    src = nvcv::Tensor(shape, nvcv::TYPE_F32);
    auto                    dst = nvcv::Tensor(shape, nvcv::TYPE_F32);
    cvcuda::Normalize       op;
    float4                  v{0.5f, 0.5f, 0.5f, 0.f};

    // A count that is neither 1 (broadcast) nor the channel count (3) is rejected.
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 2, 3, dst, 1.f, 0.f, 0.f, 0); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 3, 4, dst, 1.f, 0.f, 0.f, 0); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_batch_exceeding_grid_z)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const nvcv::TensorShape shape({65536, 1, 1, 1}, nvcv::TENSOR_NHWC);
    nvcv::Tensor            src(shape, nvcv::TYPE_U8);
    nvcv::Tensor            dst(shape, nvcv::TYPE_U8);
    cvcuda::Normalize       op;
    float4                  base{0.f, 0.f, 0.f, 0.f};
    float4                  scale{1.f, 0.f, 0.f, 0.f};

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, base, scale, 1, 1, dst, 1.f, 0.f, 0.f, normalScale); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_planar_planes_exceeding_grid_z)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    // Planar kernels launch one grid.z plane per sample and channel. This stays small in memory
    // while exceeding the CUDA grid.z limit: 21846 * 3 = 65538.
    const nvcv::TensorShape shape({21846, 3, 1, 1}, nvcv::TENSOR_NCHW);
    nvcv::Tensor            src(shape, nvcv::TYPE_U8);
    nvcv::Tensor            dst(shape, nvcv::TYPE_U8);
    cvcuda::Normalize       op;
    float4                  base{0.f, 0.f, 0.f, 0.f};
    float4                  scale{1.f, 1.f, 1.f, 0.f};

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, base, scale, 3, 3, dst, 1.f, 0.f, 0.f, normalScale); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_invalid_layout_and_format_mismatch)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    cvcuda::Normalize op;
    float4            value{1.f, 1.f, 1.f, 0.f};

    nvcv::Tensor invalidSrc(
        {
            {13, 9, 3, 2},
            "ABCD"
    },
        nvcv::TYPE_F32);
    nvcv::Tensor invalidDst(
        {
            {13, 9, 3, 2},
            "ABCD"
    },
        nvcv::TYPE_F32);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&]() { op(stream, invalidSrc, value, value, 3, 3, invalidDst, 1.f, 0.f, 0.f, normalScale); }));

    nvcv::Tensor src(
        {
            {2, 9, 13, 3},
            "NHWC"
    },
        nvcv::TYPE_F32);
    nvcv::Tensor dst(
        {
            {2, 3, 9, 13},
            "NCHW"
    },
        nvcv::TYPE_F32);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, value, value, 3, 3, dst, 1.f, 0.f, 0.f, normalScale); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// Covers the by-value submit's own dispatch (normalizeScalar / normalizeScalarPlanar); the
// arithmetic is already golded by OpNormalize.tensor_f64_ref through the same case body.
TEST(OpNormalizeScalar, float64_correctness)
{
    for (uint32_t flags : {normalScale, scaleIsStdDev})
    {
        RunTensorF64Case(3, false, 13, 9, 2, ParamMode::PerChannel, flags, F64Params::ByValue);
        RunTensorF64Case(3, true, 13, 9, 2, ParamMode::PerChannel, flags, F64Params::ByValue);
        // Scalar (broadcast) params exercise the count==1 lane of the float4.
        RunTensorF64Case(1, false, 21, 7, 1, ParamMode::Scalar, flags, F64Params::ByValue);
    }
}

TEST(OpNormalizeScalar_Negative, rejects_unsupported_channels)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    // 2-channel input is not a supported channel count.
    const nvcv::TensorShape shape({2, 9, 13, 2}, nvcv::TENSOR_NHWC);
    auto                    src = nvcv::Tensor(shape, nvcv::TYPE_F32);
    auto                    dst = nvcv::Tensor(shape, nvcv::TYPE_F32);
    cvcuda::Normalize       op;
    float4                  v{0.5f, 0.5f, 0.f, 0.f};

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 2, 2, dst, 1.f, 0.f, 0.f, 0); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_mismatched_output_dtype)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    // The header contract requires output dtype == input dtype; the kernels dispatch on the input
    // dtype and would write the wrong element type through the output wrap.
    const nvcv::TensorShape shape({2, 9, 13, 3}, nvcv::TENSOR_NHWC);
    auto                    src = nvcv::Tensor(shape, nvcv::TYPE_F32);
    auto                    dst = nvcv::Tensor(shape, nvcv::TYPE_S32);
    cvcuda::Normalize       op;
    float4                  v{0.5f, 0.5f, 0.5f, 0.f};

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 3, 3, dst, 1.f, 0.f, 0.f, 0); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalizeScalar_Negative, rejects_mismatched_output_shape)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    // The header contract requires output extents == input extents; the kernels bounds-check
    // against the input extents only, so a smaller output would be written out of bounds.
    cvcuda::Normalize op;
    float4            v{0.5f, 0.5f, 0.5f, 0.f};

    nvcv::Tensor src(nvcv::TensorShape({2, 9, 13, 3}, nvcv::TENSOR_NHWC), nvcv::TYPE_F32);
    nvcv::Tensor dstSmallH(nvcv::TensorShape({2, 4, 13, 3}, nvcv::TENSOR_NHWC), nvcv::TYPE_F32);
    nvcv::Tensor dstSmallN(nvcv::TensorShape({1, 9, 13, 3}, nvcv::TENSOR_NHWC), nvcv::TYPE_F32);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 3, 3, dstSmallH, 1.f, 0.f, 0.f, 0); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, src, v, v, 3, 3, dstSmallN, 1.f, 0.f, 0.f, 0); }));

    // Planar path validates the same contract.
    nvcv::Tensor srcP(nvcv::TensorShape({2, 3, 9, 13}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    nvcv::Tensor dstPSmallW(nvcv::TensorShape({2, 3, 9, 7}, nvcv::TENSOR_NCHW), nvcv::TYPE_F32);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&]() { op(stream, srcP, v, v, 3, 3, dstPSmallW, 1.f, 0.f, 0.f, 0); }));

    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalize_Negative, tensor_planar_invalid_param_shape)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    constexpr int width     = 13;
    constexpr int height    = 11;
    constexpr int numImages = 2;
    constexpr int channels  = 3;

    nvcv::Tensor imgSrc(numImages, {width, height}, nvcv::FMT_RGB8p);
    nvcv::Tensor imgDst(numImages, {width, height}, nvcv::FMT_RGB8p);
    nvcv::Tensor imgBase(
        {
            {numImages + 1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);
    nvcv::Tensor imgScale(
        {
            {1, channels, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_F32);

    cvcuda::Normalize normalizeOp;
    EXPECT_EQ(
        NVCV_ERROR_INVALID_ARGUMENT,
        nvcv::ProtectCall([&] { normalizeOp(stream, imgSrc, imgBase, imgScale, imgDst, 1.f, 0.f, 0.f, normalScale); }));

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalize_Negative, varshape_planar_invalid_param_shape)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    constexpr int width     = 13;
    constexpr int height    = 11;
    constexpr int numImages = 2;
    constexpr int channels  = 3;

    std::vector<nvcv::Image> imgSrc;
    std::vector<nvcv::Image> imgDst;
    for (int i = 0; i < numImages; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{width + i, height + i}, nvcv::FMT_RGB8p);
        imgDst.emplace_back(imgSrc.back().size(), nvcv::FMT_RGB8p);
    }

    nvcv::ImageBatchVarShape batchSrc(numImages);
    nvcv::ImageBatchVarShape batchDst(numImages);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::Normalize normalizeOp;

    auto expectInvalidArgument = [&](nvcv::Tensor &imgBase, nvcv::Tensor &imgScale)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall(
                      [&] { normalizeOp(stream, batchSrc, imgBase, imgScale, batchDst, 1.f, 0.f, 0.f, normalScale); }));
    };

    {
        nvcv::Tensor imgBase(
            {
                {numImages, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);
        nvcv::Tensor imgScale(
            {
                {1, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);

        expectInvalidArgument(imgBase, imgScale);
    }

    {
        nvcv::Tensor imgBase(
            {
                {1, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);
        nvcv::Tensor imgScale(
            {
                {numImages, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);

        expectInvalidArgument(imgBase, imgScale);
    }

    {
        nvcv::Tensor imgBase(
            {
                {1, 1, 1, channels},
                "NHWC"
        },
            nvcv::TYPE_F32);
        nvcv::Tensor imgScale(
            {
                {1, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);

        expectInvalidArgument(imgBase, imgScale);
    }

    {
        nvcv::Tensor imgBase(
            {
                {1, channels, 1, 1},
                "NCHW"
        },
            nvcv::TYPE_F32);
        nvcv::Tensor imgScale(
            {
                {1, 1, 1, channels},
                "NHWC"
        },
            nvcv::TYPE_F32);

        expectInvalidArgument(imgBase, imgScale);
    }

    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// clang-format off
NVCV_TEST_SUITE_P(OpNormalize_Negative, test::ValueList<nvcv::ImageFormat, nvcv::ImageFormat, bool>{
    // inFmt, outFmt, isVarShapeDifferentFormatTest
    {nvcv::FMT_RGB8, nvcv::FMT_RGB8p, false},
    {nvcv::FMT_RGB8, nvcv::FMT_RGB8, true},
    {nvcv::FMT_2F32, nvcv::FMT_2F32, false},
    {nvcv::FMT_U16, nvcv::FMT_U16, false},
});

// clang-format on

TEST_P(OpNormalize_Negative, op)
{
    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    nvcv::ImageFormat inFmt  = GetParamValue<0>();
    nvcv::ImageFormat outFmt = GetParamValue<1>();
    if (bool isVarShapeDifferentFormatTest = GetParamValue<2>(); isVarShapeDifferentFormatTest)
    {
        GTEST_SKIP() << "Skip varshape different format test for tensor test";
    }
    if (inFmt == nvcv::FMT_U16 && outFmt == nvcv::FMT_U16)
    {
        GTEST_SKIP() << "Skip U16 test for tensor test";
    }

    int width     = 24;
    int height    = 24;
    int numImages = 2;

    uint32_t flags       = normalScale;
    float    globalScale = 0.f;
    float    globalShift = 0.f;
    float    epsilon     = 0.f;

    int baseWidth      = 1;
    int scaleWidth     = 1;
    int baseHeight     = 1;
    int scaleHeight    = 1;
    int baseNumImages  = 1;
    int scaleNumImages = 1;

    nvcv::ImageFormat baseFormat  = nvcv::FMT_F32;
    nvcv::ImageFormat scaleFormat = nvcv::FMT_F32;

    // Create input and output tensors
    nvcv::Tensor imgSrc = nvcv::util::CreateTensor(numImages, width, height, inFmt);
    nvcv::Tensor imgBase(baseNumImages, {baseWidth, baseHeight}, baseFormat);
    nvcv::Tensor imgScale(scaleNumImages, {scaleWidth, scaleHeight}, scaleFormat);
    nvcv::Tensor imgDst = nvcv::util::CreateTensor(numImages, width, height, outFmt);

    // Generate test result
    cvcuda::Normalize normalizeOp;
    EXPECT_EQ(
        NVCV_ERROR_INVALID_ARGUMENT,
        nvcv::ProtectCall(
            [&normalizeOp, &stream, &imgSrc, &imgBase, &imgScale, &imgDst, &globalScale, &globalShift, &epsilon, &flags]
            { normalizeOp(stream, imgSrc, imgBase, imgScale, imgDst, globalScale, globalShift, epsilon, flags); }));

    // Get test data back
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST_P(OpNormalize_Negative, varshape_op)
{
    nvcv::ImageFormat inFmt                         = GetParamValue<0>();
    nvcv::ImageFormat outFmt                        = GetParamValue<1>();
    bool              isVarShapeDifferentFormatTest = GetParamValue<2>();

    if (inFmt == nvcv::FMT_2F32 && outFmt == nvcv::FMT_2F32)
    {
        GTEST_SKIP() << "2-channel interleaved varshape normalize is supported";
    }

    cudaStream_t stream;
    EXPECT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    std::vector<std::pair<nvcv::ImageFormat, nvcv::ImageFormat>> testSet{
        {isVarShapeDifferentFormatTest ? nvcv::FMT_U16 : inFmt,                                                 outFmt},
        {                                                inFmt, isVarShapeDifferentFormatTest ? nvcv::FMT_U16 : outFmt}
    };

    // check
    if (isVarShapeDifferentFormatTest)
    {
        ASSERT_NE(testSet[0].first, inFmt);
        ASSERT_EQ(testSet[0].second, outFmt);
        ASSERT_EQ(testSet[1].first, inFmt);
        ASSERT_NE(testSet[1].second, outFmt);
    }
    else
    {
        testSet.pop_back();
        ASSERT_EQ(testSet[0].first, inFmt);
        ASSERT_EQ(testSet[0].second, outFmt);
    }

    for (const auto &[inputFmtExtra, outputFmtExtra] : testSet)
    {
        int width     = 24;
        int height    = 24;
        int numImages = 5;

        uint32_t flags       = normalScale;
        float    globalScale = 0.f;
        float    globalShift = 0.f;
        float    epsilon     = 0.f;

        nvcv::ImageFormat baseFormat  = nvcv::FMT_F32;
        nvcv::ImageFormat scaleFormat = nvcv::FMT_F32;

        std::default_random_engine rng; // NOSONAR: test data only.

        // Create input and output varshape

        std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
        std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));

        std::vector<nvcv::Image> imgSrc;
        std::vector<nvcv::Image> imgDst;

        for (int i = 0; i < numImages - 1; ++i)
        {
            imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, inFmt);
            imgDst.emplace_back(imgSrc[i].size(), outFmt);
        }
        imgSrc.emplace_back(imgSrc[0].size(), inputFmtExtra);
        imgDst.emplace_back(imgSrc.back().size(), outputFmtExtra);

        nvcv::ImageBatchVarShape batchSrc(numImages);
        nvcv::ImageBatchVarShape batchDst(numImages);
        batchSrc.pushBack(imgSrc.begin(), imgSrc.end());
        batchDst.pushBack(imgDst.begin(), imgDst.end());

        // Create base tensor
        nvcv::Tensor imgBase(
            {
                {1, 1, 1, baseFormat.numChannels()},
                nvcv::TENSOR_NHWC
        },
            baseFormat.planeDataType(0));

        // Create scale tensor
        nvcv::Tensor imgScale(
            {
                {1, 1, 1, scaleFormat.numChannels()},
                nvcv::TENSOR_NHWC
        },
            scaleFormat.planeDataType(0));

        // Generate test result
        cvcuda::Normalize normalizeOp;
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall(
                                                   [&normalizeOp, &stream, &batchSrc, &imgBase, &imgScale, &batchDst,
                                                    &globalScale, &globalShift, &epsilon, &flags] {
                                                       normalizeOp(stream, batchSrc, imgBase, imgScale, batchDst,
                                                                   globalScale, globalShift, epsilon, flags);
                                                   }));

        // Get test data back
        EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    }
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpNormalize_Negative, create_null_handle)
{
    EXPECT_EQ(cvcudaNormalizeCreate(nullptr), NVCV_ERROR_INVALID_ARGUMENT);
}

// =============================================================================
// Planar (NCHW/CHW) parity: Normalize treats channels independently, so the planar layout must
// produce exactly the same pixels as the interleaved path. These tests feed identical data in both
// layouts through cvcuda::Normalize and require the (re-interleaved) planar output to match the
// interleaved output bit-for-bit. Scalar (single-channel F32) base/scale are layout-agnostic, so any
// divergence is a real planar-vs-interleaved bug, not a parameter-layout artifact.
// =============================================================================

namespace {

// 1x1x1 single-channel F32 scalar param (base or scale), broadcast to every channel by Normalize.
nvcv::Tensor MakeScalarNormalizeParam(float value)
{
    nvcv::Tensor t    = nvcv::util::CreateTensor(1, 1, 1, nvcv::FMT_F32);
    auto         data = t.exportData<nvcv::TensorDataStridedCuda>();
    EXPECT_NE(nullptr, data);
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    EXPECT_TRUE(access);
    EXPECT_EQ(cudaSuccess, cudaMemcpy(access->sampleData(0), &value, sizeof(float), cudaMemcpyHostToDevice));
    return t;
}

// Normalize identical data in interleaved and planar tensor layout; outputs must match bit-for-bit.
// The shared scaffolding (upload/run/download/compare) lives in PlanarParityUtils.hpp; here we only
// bind the Normalize call with scalar base/scale (the same params for both layouts).
void RunNormalizePlanarParityTensorCase(nvcv::ImageFormat planarFmt, nvcv::ImageFormat interleavedFmt, int w, int h,
                                        int numImages)
{
    nvcv::Tensor base  = MakeScalarNormalizeParam(10.f);
    nvcv::Tensor scale = MakeScalarNormalizeParam(2.f);
    test::planar::RunTensorParity(
        planarFmt, interleavedFmt, w, h, w, h, numImages,
        [&base, &scale](cudaStream_t s, const nvcv::Tensor &src, const nvcv::Tensor &dst, nvcv::ImageFormat)
        {
            cvcuda::Normalize op;
            EXPECT_NO_THROW(op(s, src, base, scale, dst, 1.5f, 3.f, 0.f, 0));
        });
}

// Var-shape counterpart of RunNormalizePlanarParityTensorCase.
void RunNormalizePlanarParityVarShapeCase(nvcv::ImageFormat planarFmt, nvcv::ImageFormat interleavedFmt, int w, int h,
                                          int numImages)
{
    nvcv::Tensor base  = MakeScalarNormalizeParam(10.f);
    nvcv::Tensor scale = MakeScalarNormalizeParam(2.f);
    test::planar::RunVarShapeParity(planarFmt, interleavedFmt, w, h, w, h, numImages,
                                    [&base, &scale](cudaStream_t s, const nvcv::ImageBatchVarShape &src,
                                                    const nvcv::ImageBatchVarShape &dst, nvcv::ImageFormat)
                                    {
                                        cvcuda::Normalize op;
                                        EXPECT_NO_THROW(op(s, src, base, scale, dst, 1.5f, 3.f, 0.f, 0));
                                    });
}

} // namespace

// Parameters: width, height, numImages, planarFmt, interleavedFmt
NVCV_TEST_SUITE_P(OpNormalizePlanar,
                  test::ValueList<int, int, int, nvcv::ImageFormat, nvcv::ImageFormat>{
  // RGB8 (3 channel uint8).
                      {64, 48, 2,    nvcv::FMT_RGB8p,    nvcv::FMT_RGB8},
                      {33, 17, 1,    nvcv::FMT_RGB8p,    nvcv::FMT_RGB8},
 // RGBA8 (4 channel uint8).
                      {64, 48, 2,   nvcv::FMT_RGBA8p,   nvcv::FMT_RGBA8},
 // Float planar (3 and 4 channel) -- exercises the float kernel path bit-exactly.
                      {64, 48, 2,  nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32},
                      {50, 40, 1,  nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32},
                      {64, 48, 2, nvcv::FMT_RGBAf32p, nvcv::FMT_RGBAf32},
 // F16 planar (3 and 4 channel) -- the planar half kernel must match the interleaved one
  // bit-for-bit (identical float expression, one half rounding on the store).
                      {64, 48, 2,  nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16},
                      {33, 17, 1, nvcv::FMT_RGBAf16p, nvcv::FMT_RGBAf16},
});

TEST_P(OpNormalizePlanar, tensor_matches_interleaved)
{
    RunNormalizePlanarParityTensorCase(GetParamValue<3>(), GetParamValue<4>(), GetParamValue<0>(), GetParamValue<1>(),
                                       GetParamValue<2>());
}

TEST_P(OpNormalizePlanar, varshape_matches_interleaved)
{
    RunNormalizePlanarParityVarShapeCase(GetParamValue<3>(), GetParamValue<4>(), GetParamValue<0>(), GetParamValue<1>(),
                                         GetParamValue<2>());
}

TEST(OpNormalize, tensor_single_channel_scalar_broadcast_layout_parity)
{
    nvcv::Tensor base  = MakeScalarNormalizeParam(3.5f);
    nvcv::Tensor scale = MakeScalarNormalizeParam(0.25f);

    test::planar::RunTensorSingleChannelLayoutParity(
        7, 5, 7, 5, 2, nvcv::TYPE_U8,
        [&base, &scale](cudaStream_t stream, const nvcv::Tensor &src, const nvcv::Tensor &dst)
        {
            cvcuda::Normalize op;
            EXPECT_NO_THROW(op(stream, src, base, scale, dst, 1.5f, 2.f, 0.f, normalScale));
        });
}

TEST(OpNormalize_Negative, rejects_tensor_sample_stride_overflow)
{
    constexpr int64_t batch                 = 2;
    constexpr int64_t oversizedSampleStride = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / batch + 1;
    constexpr int64_t compactSampleStride   = 1;

    const nvcv::TensorShape shape{
        {batch, 1, 1, 1},
        "NHWC"
    };
    auto makeTensor = [&shape](int64_t sampleStride)
    {
        NVCVByte *allocation = nullptr;
        EXPECT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&allocation), 1));

        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = allocation;
        buffer.strides[0] = sampleStride;
        buffer.strides[1] = 1;
        buffer.strides[2] = 1;
        buffer.strides[3] = 1;
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer},
                                    nvcv::TensorDataCleanupCallback{[allocation](const nvcv::TensorData &)
                                                                    {
                                                                        EXPECT_EQ(cudaSuccess, cudaFree(allocation));
                                                                    }});
    };

    nvcv::Tensor      srcLarge   = makeTensor(oversizedSampleStride);
    nvcv::Tensor      dstCompact = makeTensor(compactSampleStride);
    nvcv::Tensor      srcCompact = makeTensor(compactSampleStride);
    nvcv::Tensor      dstLarge   = makeTensor(oversizedSampleStride);
    nvcv::Tensor      base       = MakeScalarNormalizeParam(0.f);
    nvcv::Tensor      scale      = MakeScalarNormalizeParam(1.f);
    cvcuda::Normalize op;

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { op(nullptr, srcLarge, base, scale, dstCompact, 1.f, 0.f, 0.f, normalScale); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { op(nullptr, srcCompact, base, scale, dstLarge, 1.f, 0.f, 0.f, normalScale); }));
}

TEST(OpNormalize_Negative, rejects_unclassifiable_tensor_dtypes)
{
    nvcv::Tensor      base  = MakeScalarNormalizeParam(0.f);
    nvcv::Tensor      scale = MakeScalarNormalizeParam(1.f);
    cvcuda::Normalize op;

    auto expectRejected = [&](const nvcv::DataType &dtype)
    {
        const nvcv::TensorShape shape{
            {1, 24, 24, 1},
            "NHWC"
        };
        nvcv::Tensor src(shape, dtype);
        nvcv::Tensor dst(shape, dtype);

        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { op(nullptr, src, base, scale, dst, 1.f, 0.f, 0.f, normalScale); }));
    };

    expectRejected(nvcv::DataType{nvcv::DataKind::FLOAT, nvcv::Packing::X8});
    expectRejected(nvcv::DataType{nvcv::DataKind::SIGNED, nvcv::Packing::X64});
    expectRejected(nvcv::DataType{nvcv::DataKind::UNSIGNED, nvcv::Packing::X32});
    expectRejected(nvcv::DataType{nvcv::DataKind::COMPLEX, nvcv::Packing::X64});
}

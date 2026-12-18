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

#include "Bt601LimitedReference.hpp"
#include "CvtColorUtils.hpp"
#include "Definitions.hpp"
#include "HalfTestUtils.hpp"
#include "PlanarParityUtils.hpp"
#include "TestUtils.hpp"

#include <common/TensorDataUtils.hpp>
#include <common/ValueTests.hpp>
#include <cvcuda/OpCvtColor.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorDataAccess.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>

namespace test = nvcv::test;
namespace util = nvcv::util;
namespace cuda = nvcv::cuda;

using std::vector;

TEST(OpCvtColor, unbatched_large_strides_preserve_pixels)
{
    constexpr size_t span = size_t{1} << 31;
    size_t           freeBytes{};
    size_t           totalBytes{};
    ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&freeBytes, &totalBytes));
    if (freeBytes < span + (size_t{64} << 20))
    {
        GTEST_SKIP() << "Large-stride regression requires 2 GiB of device storage";
    }
    unsigned char *allocation{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&allocation, span + 16));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> storage(allocation, &cudaFree);

    const auto checkLayout = [&](bool planar)
    {
        SCOPED_TRACE(planar ? "CHW plane span" : "HWC row stride");
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = reinterpret_cast<NVCVByte *>(allocation);
        buffer.strides[0] = planar ? span / 2 : span;
        buffer.strides[1] = buffer.strides[2] = 1;
        const auto shape = planar ? nvcv::TensorShape{{3, 1, 1}, "CHW"}
                                  : nvcv::TensorShape{{2, 1, 1}, "HWC"};
        auto src = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
        nvcv::Tensor dst(planar ? nvcv::TensorShape{{3, 1, 1}, "CHW"}
                               : nvcv::TensorShape{{2, 1, 3}, "HWC"}, nvcv::TYPE_U8);
        const unsigned char input[] = {17, 39, 61};
        ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation, input, 1, cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation + span, input + 2, 1, cudaMemcpyHostToDevice));
        if (planar)
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation + span / 2, input + 1, 1, cudaMemcpyHostToDevice));
        }
        cvcuda::CvtColor op;
        ASSERT_NO_THROW(op(nullptr, src, dst, planar ? NVCV_COLOR_BGR2RGB : NVCV_COLOR_GRAY2RGB));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        auto out = dst.exportData<nvcv::TensorDataStridedCuda>();
        for (int i = 0; i < (planar ? 3 : 6); ++i)
        {
            const int64_t offset = planar ? i * out->stride(0) : (i / 3) * out->stride(0) + i % 3;
            unsigned char actual{};
            ASSERT_EQ(cudaSuccess, cudaMemcpy(&actual, out->basePtr() + offset, 1, cudaMemcpyDeviceToHost));
            EXPECT_EQ(actual, planar ? input[2 - i] : input[i < 3 ? 0 : 2]);
        }
    };
    ASSERT_NO_FATAL_FAILURE(checkLayout(false));
    ASSERT_NO_FATAL_FAILURE(checkLayout(true));
}

static NVCVColorConversionCode AlphaConversionCode(int channels, bool premultiply, bool bgr = false)
{
    if (channels == 2)
        return premultiply ? NVCV_COLOR_LA2mLA : NVCV_COLOR_mLA2LA;
    if (bgr)
        return premultiply ? NVCV_COLOR_BGRA2mBGRA : NVCV_COLOR_mBGRA2BGRA;
    return premultiply ? NVCV_COLOR_RGBA2mRGBA : NVCV_COLOR_mRGBA2RGBA;
}

static uint8_t AlphaConversionReference(unsigned color, unsigned alpha, bool premultiply)
{
    if (premultiply)
        return static_cast<uint8_t>((color * alpha + 127) / 255);
    if (alpha == 0 || alpha == 255)
        return static_cast<uint8_t>(color);
    return static_cast<uint8_t>(std::min(255u, color * 255 / alpha));
}

static std::vector<uint8_t> GenerateExhaustiveAlphaSource(int channels)
{
    std::vector<uint8_t> source(256 * 256 * channels);
    for (int alpha = 0; alpha < 256; ++alpha)
        for (int color = 0; color < 256; ++color)
        {
            const int offset = (alpha * 256 + color) * channels;
            for (int channel = 0; channel < channels - 1; ++channel)
                source[offset + channel] = static_cast<uint8_t>((color + channel * 71) % 256);
            source[offset + channels - 1] = static_cast<uint8_t>(alpha);
        }
    return source;
}

static std::vector<uint8_t> GenerateAlphaReference(const std::vector<uint8_t> &source, int channels, bool premultiply)
{
    auto expected = source;
    for (size_t offset = 0; offset < source.size(); offset += channels)
    {
        const unsigned alpha = source[offset + channels - 1];
        for (int channel = 0; channel < channels - 1; ++channel)
            expected[offset + channel] = AlphaConversionReference(source[offset + channel], alpha, premultiply);
    }
    return expected;
}

static nvcv::TensorShape AlphaConversionShape(const char *layout, int channels, int samples, bool isPlanar,
                                              bool batched)
{
    if (batched)
        return isPlanar ? nvcv::TensorShape{{samples, channels, 256, 256}, layout}
                        : nvcv::TensorShape{{samples, 256, 256, channels}, layout};
    return isPlanar ? nvcv::TensorShape{{channels, 256, 256}, layout}
                    : nvcv::TensorShape{{256, 256, channels}, layout};
}

static void CheckAlphaConversionLayout(const cvcuda::CvtColor &op, const std::vector<uint8_t> &source,
                                       const std::vector<uint8_t> &expected, int channels, NVCVColorConversionCode code,
                                       const char *layout)
{
    namespace planar = nvcv::test::planar;
    SCOPED_TRACE(layout);
    SCOPED_TRACE(static_cast<int>(code));
    const bool         isPlanar = layout[0] == 'C' || layout[1] == 'C';
    const bool         batched  = layout[0] == 'N';
    const int          samples  = batched ? 2 : 1;
    const auto         shape    = AlphaConversionShape(layout, channels, samples, isPlanar, batched);
    const nvcv::Tensor input{shape, nvcv::TYPE_U8};
    const nvcv::Tensor output{shape, nvcv::TYPE_U8};
    const auto         src
        = nvcv::TensorDataAccessStridedImagePlanar::Create(input.exportData<nvcv::TensorDataStridedCuda>().value());
    const auto dst
        = nvcv::TensorDataAccessStridedImagePlanar::Create(output.exportData<nvcv::TensorDataStridedCuda>().value());
    for (int sample = 0; sample < samples; ++sample)
    {
        if (isPlanar)
            planar::UploadPlanarSample(*src, sample, planar::DeinterleaveToPlanes(source, 256, 256, channels, 1), 256,
                                       256, channels, 1);
        else
            planar::UploadInterleavedSample(*src, sample, source, 256, 256, 256 * channels);
    }
    ASSERT_NO_THROW(op(nullptr, input, output, code));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    for (int sample = 0; sample < samples; ++sample)
    {
        const auto actual
            = isPlanar ? planar::InterleaveFromPlanes(planar::DownloadPlanarSample(*dst, sample, 256, 256, channels, 1),
                                                      256, 256, channels, 1)
                       : planar::DownloadInterleavedSample(*dst, sample, 256, 256, 256 * channels);
        EXPECT_EQ(actual, expected);
    }
}

static void CheckAlphaConversionLayouts(const cvcuda::CvtColor &op, const std::vector<uint8_t> &source,
                                        const std::vector<uint8_t> &expected, int channels,
                                        NVCVColorConversionCode code)
{
    for (const auto *layout : {"HWC", "NHWC", "CHW", "NCHW"})
    {
        CheckAlphaConversionLayout(op, source, expected, channels, code, layout);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

TEST(OpCvtColor, alpha_conversion_exhaustive)
{
    const cvcuda::CvtColor op;
    for (int channels : {2, 4})
    {
        const auto source = GenerateExhaustiveAlphaSource(channels);
        for (bool premultiply : {false, true})
        {
            const auto code     = AlphaConversionCode(channels, premultiply);
            const auto expected = GenerateAlphaReference(source, channels, premultiply);
            CheckAlphaConversionLayouts(op, source, expected, channels, code);
            if (::testing::Test::HasFatalFailure())
                return;
        }
    }
}

static void CheckAlphaConversionSingleton(const cvcuda::CvtColor &op, const nvcv::TensorShape &shape,
                                          nvcv::TensorDataStridedCuda::Buffer &buffer)
{
    for (int axis = 0; axis < shape.rank(); ++axis) buffer.strides[axis] = shape[axis] == 1 ? 0 : 1;
    const auto         input = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
    const nvcv::Tensor output(shape, nvcv::TYPE_U8);
    ASSERT_NO_THROW(op(nullptr, input, output, NVCV_COLOR_RGBA2mRGBA));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    std::array<uint8_t, 4> actual{};
    const auto             access
        = nvcv::TensorDataAccessStridedImagePlanar::Create(output.exportData<nvcv::TensorDataStridedCuda>().value());
    for (int channel = 0; channel < 4; ++channel)
        ASSERT_EQ(cudaSuccess, cudaMemcpy(&actual[channel], access->chData(channel), 1, cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual, (std::array<uint8_t, 4>{64, 64, 127, 127}));
}

TEST(OpCvtColor, alpha_conversion_singleton_strides)
{
    const nvcv::Tensor                  storage({{4}, "C"}, nvcv::TYPE_U8);
    const std::array<uint8_t, 4>        pixels{129, 128, 255, 127};
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr = reinterpret_cast<NVCVByte *>(storage.exportData<nvcv::TensorDataStridedCuda>()->basePtr());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(buffer.basePtr, pixels.data(), pixels.size(), cudaMemcpyHostToDevice));
    const cvcuda::CvtColor op;
    for (const auto &shape : {
             nvcv::TensorShape{   {1, 1, 4},  "HWC"},
             nvcv::TensorShape{{1, 1, 1, 4}, "NHWC"},
             nvcv::TensorShape{   {4, 1, 1},  "CHW"},
             nvcv::TensorShape{{1, 4, 1, 1}, "NCHW"}
    })
    {
        CheckAlphaConversionSingleton(op, shape, buffer);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

static void CheckAlphaConversionLargeStride(const cvcuda::CvtColor &op, unsigned char *allocation, size_t span,
                                            bool planar)
{
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr    = reinterpret_cast<NVCVByte *>(allocation);
    buffer.strides[0] = span;
    buffer.strides[1] = planar ? 1 : 2;
    buffer.strides[2] = 1;
    const auto shape = planar ? nvcv::TensorShape{{2, 1, 1}, "CHW"} : nvcv::TensorShape{{2, 1, 2}, "HWC"};
    const auto         input = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
    const nvcv::Tensor output(shape, nvcv::TYPE_U8);
    const std::array<uint8_t, 2> first{129, 127};
    const std::array<uint8_t, 2> last{128, 1};
    ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation, first.data(), planar ? 1 : 2, cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation + span, planar ? last.data() + 1 : last.data(), planar ? 1 : 2,
                                      cudaMemcpyHostToDevice));
    ASSERT_NO_THROW(op(nullptr, input, output, NVCV_COLOR_LA2mLA));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    const auto access
        = nvcv::TensorDataAccessStridedImagePlanar::Create(output.exportData<nvcv::TensorDataStridedCuda>().value());
    const auto                 actual   = planar ? nvcv::test::planar::DownloadPlanarSample(*access, 0, 1, 1, 2, 1)
                                                 : nvcv::test::planar::DownloadInterleavedSample(*access, 0, 1, 2, 2);
    const std::vector<uint8_t> expected = planar ? std::vector<uint8_t>{1, 1} : std::vector<uint8_t>{64, 127, 1, 1};
    EXPECT_EQ(actual, expected);
}

TEST(OpCvtColor, alpha_conversion_large_strides)
{
    constexpr size_t span = size_t{1} << 31;
    size_t           freeBytes{};
    size_t           totalBytes{};
    ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&freeBytes, &totalBytes));
    if (freeBytes < span + (size_t{64} << 20))
        GTEST_SKIP() << "Alpha large-stride regression requires 2 GiB of device storage";
    unsigned char *allocation{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&allocation, span + 64));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> storage(allocation, &cudaFree);
    const cvcuda::CvtColor                              op;
    for (bool planar : {false, true})
    {
        CheckAlphaConversionLargeStride(op, allocation, span, planar);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

static std::vector<uint8_t> GenerateAlphaVarShapeSource(std::vector<uint8_t> &expected, int sample, int width,
                                                        int height, int channels, bool premultiply)
{
    std::vector<uint8_t> source(width * height * channels);
    for (size_t offset = 0; offset < source.size(); offset += channels)
    {
        const auto alpha = static_cast<uint8_t>((offset / channels * 43 + sample * 71) % 256);
        for (int channel = 0; channel < channels; ++channel)
        {
            const auto color = static_cast<uint8_t>((offset * 17 + channel * 59 + sample) % 256);
            if (channel == channels - 1)
            {
                source[offset + channel] = alpha;
                expected.push_back(alpha);
            }
            else
            {
                source[offset + channel] = color;
                expected.push_back(AlphaConversionReference(color, alpha, premultiply));
            }
        }
    }
    return source;
}

static void CheckAlphaVarShapeOutput(std::vector<uint8_t> &expected, const std::vector<uint8_t> &interleaved,
                                     const std::vector<uint8_t> &planarOutput)
{
    ASSERT_GE(expected.size(), interleaved.size());
    const std::vector<uint8_t> reference(expected.begin(), expected.begin() + interleaved.size());
    EXPECT_EQ(interleaved, reference);
    EXPECT_EQ(planarOutput, reference);
    expected.erase(expected.begin(), expected.begin() + interleaved.size());
}

TEST(OpCvtColor, alpha_conversion_varshape_parity)
{
    namespace planar = nvcv::test::planar;
    const cvcuda::CvtColor          op;
    const std::vector<nvcv::Size2D> sizes{
        { 1, 1},
        {17, 5},
        {33, 9}
    };
    const nvcv::ImageFormat la{nvcv::MemLayout::PITCH_LINEAR, nvcv::DataKind::UNSIGNED, nvcv::Swizzle::S_XXXY,
                               nvcv::Packing::X8_Y8};
    const nvcv::ImageFormat laPlanar{nvcv::MemLayout::PITCH_LINEAR, nvcv::DataKind::UNSIGNED, nvcv::Swizzle::S_XXXY,
                                     nvcv::Packing::X8, nvcv::Packing::X8};
    for (const auto &[planarFormat, interleavedFormat] : {
             std::pair{        laPlanar,              la},
             std::pair{nvcv::FMT_RGBA8p, nvcv::FMT_RGBA8},
             std::pair{nvcv::FMT_BGRA8p, nvcv::FMT_BGRA8}
    })
        for (bool premultiply : {false, true})
        {
            const int            channels = planarFormat.numChannels();
            const auto           code     = AlphaConversionCode(channels, premultiply, true);
            std::vector<uint8_t> expected;
            planar::RunVarShapeParity(
                planarFormat, interleavedFormat, sizes, sizes,
                [&op, code](cudaStream_t stream, const auto &src, const auto &dst, nvcv::ImageFormat)
                { op(stream, src, dst, code); },
                [&expected, channels, premultiply](int sample, int width, int height, int)
                { return GenerateAlphaVarShapeSource(expected, sample, width, height, channels, premultiply); },
                [&expected](const auto &interleaved, const auto &planarOutput)
                { CheckAlphaVarShapeOutput(expected, interleaved, planarOutput); });
            EXPECT_TRUE(expected.empty());
        }
}

static void CheckAlphaVarShapeContract(const cvcuda::CvtColor &op, NVCVColorConversionCode code)
{
    namespace planar               = nvcv::test::planar;
    const nvcv::ImageFormat format = code == NVCV_COLOR_LA2mLA || code == NVCV_COLOR_mLA2LA
                                       ? nvcv::ImageFormat{nvcv::MemLayout::PITCH_LINEAR, nvcv::DataKind::UNSIGNED,
                                                           nvcv::Swizzle::S_XXXY, nvcv::Packing::X8_Y8}
                                       : nvcv::FMT_RGBA8;
    const auto              invoke = [&op, code](cudaStream_t stream, const auto &src, const auto &dst)
    {
        op(stream, src, dst, code);
    };
    for (const auto wrongFormat : {nvcv::FMT_Y8, nvcv::FMT_RGB8, nvcv::FMT_RGBAf32})
        planar::ExpectVarShapeRejected({wrongFormat}, {wrongFormat}, invoke);
    for (const auto wrongFormat : {nvcv::FMT_RGBAf32, nvcv::FMT_BGRA8, nvcv::FMT_RGBA8p})
        planar::ExpectVarShapeRejected({format}, {wrongFormat}, invoke);
    planar::ExpectVarShapeRejected({nvcv::FMT_RGBAf32}, {format}, invoke);
    const nvcv::Image        input({17, 5}, format);
    const nvcv::Image        output({17, 5}, format);
    const nvcv::Image        wrongSize({17, 6}, format);
    nvcv::ImageBatchVarShape source(2);
    nvcv::ImageBatchVarShape destination(2);
    nvcv::ImageBatchVarShape mismatched(2);
    nvcv::ImageBatchVarShape alias(2);
    nvcv::ImageBatchVarShape duplicateOutput(2);
    source.pushBack(input);
    destination.pushBack(output);
    mismatched.pushBack(wrongSize);
    alias.pushBack(input);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&op, &source, &mismatched, code] { op(nullptr, source, mismatched, code); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&op, &source, &alias, code] { op(nullptr, source, alias, code); }));
    source.pushBack(input);
    duplicateOutput.pushBack(output);
    duplicateOutput.pushBack(output);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&op, &source, &destination, code] { op(nullptr, source, destination, code); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&op, &source, &duplicateOutput, code]
                                                             { op(nullptr, source, duplicateOutput, code); }));
    const int         channels = format.numChannels();
    const nvcv::Image storage({18, 5}, format);
    const auto        data = storage.exportData<nvcv::ImageDataStridedCuda>();
    ASSERT_TRUE(data);
    nvcv::ImageDataStridedCuda::Buffer buffer{};
    buffer.numPlanes       = 1;
    buffer.planes[0]       = data->plane(0);
    buffer.planes[0].width = 17;
    const auto firstView   = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{format, buffer});
    buffer.planes[0].basePtr += channels;
    const auto                 secondView = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{format, buffer});
    const size_t               bytes      = static_cast<size_t>(data->plane(0).rowStride) * 4 + 18 * channels;
    const std::vector<uint8_t> initial(bytes, 0x5A);
    std::vector<uint8_t>       actual(bytes);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(data->plane(0).basePtr, initial.data(), bytes, cudaMemcpyHostToDevice));
    nvcv::ImageBatchVarShape partialSource(2);
    nvcv::ImageBatchVarShape partialDestination(2);
    partialSource.pushBack(input);
    partialSource.pushBack(firstView);
    partialDestination.pushBack(secondView);
    partialDestination.pushBack(output);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { op(nullptr, partialSource, partialDestination, code); }));
    partialSource.clear();
    partialSource.pushBack(input);
    partialSource.pushBack(input);
    partialDestination.clear();
    partialDestination.pushBack(firstView);
    partialDestination.pushBack(secondView);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { op(nullptr, partialSource, partialDestination, code); }));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), data->plane(0).basePtr, bytes, cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual, initial);
    const nvcv::ImageBatchVarShape emptySource(1);
    const nvcv::ImageBatchVarShape emptyDestination(1);
    EXPECT_NO_THROW(op(nullptr, emptySource, emptyDestination, code));
}

TEST(OpCvtColor_negative, alpha_conversion_varshape_contract)
{
    const cvcuda::CvtColor op;
    for (const auto code : {NVCV_COLOR_RGBA2mRGBA, NVCV_COLOR_mRGBA2RGBA, NVCV_COLOR_LA2mLA, NVCV_COLOR_mLA2LA})
    {
        CheckAlphaVarShapeContract(op, code);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

TEST(OpCvtColor, alpha_conversion_enum_compatibility)
{
    EXPECT_EQ(NVCV_COLOR_RGBA2mRGBA, 125);
    EXPECT_EQ(NVCV_COLOR_mRGBA2RGBA, 126);
    EXPECT_EQ(NVCV_COLOR_BGRA2mBGRA, NVCV_COLOR_RGBA2mRGBA);
    EXPECT_EQ(NVCV_COLOR_mBGRA2BGRA, NVCV_COLOR_mRGBA2RGBA);
    EXPECT_EQ(NVCV_COLOR_BGRA2GRAY_TV, 151);
    EXPECT_EQ(NVCV_COLOR_LA2mLA, 152);
    EXPECT_EQ(NVCV_COLOR_mLA2LA, 153);
    EXPECT_EQ(NVCV_COLORCVT_MAX, 160);
}

TEST(OpCvtColor_negative, alpha_conversion_tensor_contract)
{
    cvcuda::CvtColor op;
    for (auto code : {NVCV_COLOR_RGBA2mRGBA, NVCV_COLOR_mRGBA2RGBA, NVCV_COLOR_LA2mLA, NVCV_COLOR_mLA2LA})
    {
        const int    channels = code == NVCV_COLOR_LA2mLA || code == NVCV_COLOR_mLA2LA ? 2 : 4;
        nvcv::Tensor input{
            nvcv::TensorShape{{2, 3, channels}, "HWC"},
            nvcv::TYPE_U8
        };
        nvcv::Tensor wrongSize{
            nvcv::TensorShape{{3, 3, channels}, "HWC"},
            nvcv::TYPE_U8
        };
        nvcv::Tensor wrongChannels{
            nvcv::TensorShape{{2, 3, 3}, "HWC"},
            nvcv::TYPE_U8
        };
        nvcv::Tensor wrongType{
            nvcv::TensorShape{{2, 3, channels}, "HWC"},
            nvcv::TYPE_F32
        };
        nvcv::Tensor wrongLayout{
            nvcv::TensorShape{{channels, 2, 3}, "CHW"},
            nvcv::TYPE_U8
        };
        for (const auto &output : {input, wrongSize, wrongChannels, wrongType, wrongLayout})
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, input, output, code); }));
        nvcv::Tensor tooManySamples(
            {
                {65536, 1, 1, channels},
                "NHWC"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor tooManyOutputs(tooManySamples.shape(), nvcv::TYPE_U8);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { op(nullptr, tooManySamples, tooManyOutputs, code); }));
        nvcv::Tensor storage(
            {
                {1, 1, channels + 1},
                "HWC"
        },
            nvcv::TYPE_U8);
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = reinterpret_cast<NVCVByte *>(storage.exportData<nvcv::TensorDataStridedCuda>()->basePtr());
        buffer.strides[0] = buffer.strides[1] = channels;
        buffer.strides[2]                     = 1;
        const nvcv::TensorShape shape{
            {1, 1, channels},
            "HWC"
        };
        auto partialInput = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
        ++buffer.basePtr;
        auto partialOutput = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { op(nullptr, partialInput, partialOutput, code); }));
    }
}

static int ScaledSize(int size, double scale)
{
    return static_cast<int>(size * scale);
}

#define NVCV_IMAGE_FORMAT_RGBS8  NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZ1, ASSOCIATED, X8_Y8_Z8)
#define NVCV_IMAGE_FORMAT_BGRS8  NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYX1, ASSOCIATED, X8_Y8_Z8)
#define NVCV_IMAGE_FORMAT_RGBAS8 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZW, ASSOCIATED, X8_Y8_Z8_W8)
#define NVCV_IMAGE_FORMAT_BGRAS8 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYXW, ASSOCIATED, X8_Y8_Z8_W8)
#define NVCV_IMAGE_FORMAT_YS8    NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, SIGNED, X000, ASSOCIATED, X8)
#define NVCV_IMAGE_FORMAT_YS8_ER NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601_ER, NONE, PL, UNSIGNED, X000, ASSOCIATED, X8)

#define NVCV_IMAGE_FORMAT_BGR16 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, UNSIGNED, ZYX1, ASSOCIATED, X16_Y16_Z16)
#define NVCV_IMAGE_FORMAT_RGB16 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, UNSIGNED, XYZ1, ASSOCIATED, X16_Y16_Z16)
#define NVCV_IMAGE_FORMAT_BGRA16 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, UNSIGNED, ZYXW, ASSOCIATED, X16_Y16_Z16_W16)
#define NVCV_IMAGE_FORMAT_RGBA16 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, UNSIGNED, XYZW, ASSOCIATED, X16_Y16_Z16_W16)
#define NVCV_IMAGE_FORMAT_YUV16 NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, UNSIGNED, XYZ1, ASSOCIATED, X16_Y16_Z16)

#define NVCV_IMAGE_FORMAT_YS16   NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, SIGNED, X000, ASSOCIATED, X16)
#define NVCV_IMAGE_FORMAT_BGRS16 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYX1, ASSOCIATED, X16_Y16_Z16)
#define NVCV_IMAGE_FORMAT_RGBS16 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZ1, ASSOCIATED, X16_Y16_Z16)
#define NVCV_IMAGE_FORMAT_BGRAS16 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYXW, ASSOCIATED, X16_Y16_Z16_W16)
#define NVCV_IMAGE_FORMAT_RGBAS16 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZW, ASSOCIATED, X16_Y16_Z16_W16)

#define NVCV_IMAGE_FORMAT_YUVf16 NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, XYZ1, ASSOCIATED, X16_Y16_Z16)
#define NVCV_IMAGE_FORMAT_Yf16   NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, X000, ASSOCIATED, X16)
#define NVCV_IMAGE_FORMAT_HSVf16 NVCV_DETAIL_MAKE_COLOR_FMT1(HSV, UNDEFINED, PL, FLOAT, XYZ0, ASSOCIATED, X16_Y16_Z16)

#define NVCV_IMAGE_FORMAT_YS32   NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, SIGNED, X000, ASSOCIATED, X32)
#define NVCV_IMAGE_FORMAT_BGRS32 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYX1, ASSOCIATED, X32_Y32_Z32)
#define NVCV_IMAGE_FORMAT_RGBS32 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZ1, ASSOCIATED, X32_Y32_Z32)
#define NVCV_IMAGE_FORMAT_BGRAS32 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, ZYXW, ASSOCIATED, X32_Y32_Z32_W32)
#define NVCV_IMAGE_FORMAT_RGBAS32 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, SIGNED, XYZW, ASSOCIATED, X32_Y32_Z32_W32)

#define NVCV_IMAGE_FORMAT_YUVf32 NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, XYZ1, ASSOCIATED, X32_Y32_Z32)
#define NVCV_IMAGE_FORMAT_Yf32   NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, X000, ASSOCIATED, X32)
#define NVCV_IMAGE_FORMAT_HSVf32 NVCV_DETAIL_MAKE_COLOR_FMT1(HSV, UNDEFINED, PL, FLOAT, XYZ0, ASSOCIATED, X32_Y32_Z32)

#define NVCV_IMAGE_FORMAT_BGRf64 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, FLOAT, ZYX1, ASSOCIATED, X64_Y64_Z64)
#define NVCV_IMAGE_FORMAT_RGBf64 NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, FLOAT, XYZ1, ASSOCIATED, X64_Y64_Z64)
#define NVCV_IMAGE_FORMAT_BGRAf64 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, FLOAT, ZYXW, ASSOCIATED, X64_Y64_Z64_W64)
#define NVCV_IMAGE_FORMAT_RGBAf64 \
    NVCV_DETAIL_MAKE_COLOR_FMT1(RGB, UNDEFINED, PL, FLOAT, XYZW, ASSOCIATED, X64_Y64_Z64_W64)
#define NVCV_IMAGE_FORMAT_HSVf64 NVCV_DETAIL_MAKE_COLOR_FMT1(HSV, UNDEFINED, PL, FLOAT, XYZ0, ASSOCIATED, X64_Y64_Z64)
#define NVCV_IMAGE_FORMAT_Yf64   NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, X000, ASSOCIATED, X64)
#define NVCV_IMAGE_FORMAT_YUVf64 NVCV_DETAIL_MAKE_YCbCr_FMT1(BT601, NONE, PL, FLOAT, XYZ1, ASSOCIATED, X64_Y64_Z64)

// clang-format off

//--------------------------------------------------------------------------------------------------------------------//
static bool IsInterleavedYuv422(nvcv::ImageFormat fmt)
{
    return fmt == NVCV_IMAGE_FORMAT_UYVY || fmt == NVCV_IMAGE_FORMAT_UYVY_ER || fmt == NVCV_IMAGE_FORMAT_YUYV
        || fmt == NVCV_IMAGE_FORMAT_YUYV_ER;
}

static bool IsSemiPlanarYuv420(nvcv::ImageFormat fmt)
{
    return fmt == NVCV_IMAGE_FORMAT_NV12 || fmt == NVCV_IMAGE_FORMAT_NV12_ER || fmt == NVCV_IMAGE_FORMAT_NV21
        || fmt == NVCV_IMAGE_FORMAT_NV21_ER;
}

static bool IsBGR(nvcv::Swizzle swizzle)
{
    return swizzle == nvcv::Swizzle::S_ZYXW || swizzle == nvcv::Swizzle::S_ZYX1
        || swizzle == nvcv::Swizzle::S_ZYX0;
}

static bool IsHsvToRgb(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_HSV2BGR || code == NVCV_COLOR_HSV2BGR_FULL || code == NVCV_COLOR_HSV2RGB
        || code == NVCV_COLOR_HSV2RGB_FULL;
}

static bool IsFullHsvToRgb(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_HSV2BGR_FULL || code == NVCV_COLOR_HSV2RGB_FULL;
}

static bool IsLabToRgb(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_Lab2BGR || code == NVCV_COLOR_Lab2RGB || code == NVCV_COLOR_Lab2LBGR
        || code == NVCV_COLOR_Lab2LRGB;
}

static bool IsLabConversion(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_BGR2Lab || code == NVCV_COLOR_RGB2Lab || code == NVCV_COLOR_Lab2BGR
        || code == NVCV_COLOR_Lab2RGB || code == NVCV_COLOR_LBGR2Lab || code == NVCV_COLOR_LRGB2Lab
        || code == NVCV_COLOR_Lab2LBGR || code == NVCV_COLOR_Lab2LRGB;
}

static bool IsLinearLabConversion(NVCVColorConversionCode code)
{
    return code == NVCV_COLOR_LBGR2Lab || code == NVCV_COLOR_LRGB2Lab || code == NVCV_COLOR_Lab2LBGR
        || code == NVCV_COLOR_Lab2LRGB;
}

template<typename T, bool full>
static void GenerateHsvSource(vector<T> &srcVec, int srcWdth, int srcHght, int imgs, size_t numPixels, RandEng &randEng)
{
    constexpr size_t minCntAllHSV = 90 * 256 * 256; // Minimum # of pixels to call generateAllHSV.
    constexpr double minMultHSV   = -0.5;           // Set hue range multiplier to be outside normal range
    constexpr double maxMultHSV   = 1.5;            // to test robustness to wrapped hue values.

    if (numPixels >= minCntAllHSV)
    {
        generateAllHSV<T, full>(srcVec, srcWdth, srcHght, imgs);
        return;
    }

    generateRandHSV<T, full>(srcVec, randEng, minMultHSV, maxMultHSV);
}

template<typename T>
static void PopulateSource(vector<T> &srcVec, int srcWdth, int srcHght, int imgs, int srcChannels, size_t numPixels,
                           bool srcRGBA, bool srcBGR, NVCVColorConversionCode code, RandEng &randEng)
{
    constexpr size_t minCntAllRGB = 128 * 256 * 256; // Minimum # of pixels to call generateAllRGB.

    if (srcChannels <= 2)
    {
        generateRandVec(srcVec, randEng);
        return;
    }

    if (IsHsvToRgb(code))
    {
        if (IsFullHsvToRgb(code))
        {
            GenerateHsvSource<T, true>(srcVec, srcWdth, srcHght, imgs, numPixels, randEng);
        }
        else
        {
            GenerateHsvSource<T, false>(srcVec, srcWdth, srcHght, imgs, numPixels, randEng);
        }
        return;
    }

    if (IsLabToRgb(code))
    {
        if constexpr (std::is_floating_point_v<T>)
        {
            std::uniform_real_distribution lightness(0.0, 100.0);
            std::uniform_real_distribution chroma(-128.0, 127.0);
            for (size_t i = 0; i < numPixels; ++i)
            {
                srcVec[3 * i]     = static_cast<T>(lightness(randEng));
                srcVec[3 * i + 1] = static_cast<T>(chroma(randEng));
                srcVec[3 * i + 2] = static_cast<T>(chroma(randEng));
            }
        }
        else
        {
            generateRandVec(srcVec, randEng);
        }
        return;
    }

    if (numPixels >= minCntAllRGB)
    {
        generateAllRGB(srcVec, srcWdth, srcHght, imgs, srcRGBA, srcBGR);
        return;
    }

    generateRandTestRGB(srcVec, randEng, srcRGBA, srcBGR);
}

template<typename T>
static bool BuildBasicColorReference(vector<T> &refVec, const vector<T> &srcVec, NVCVColorConversionCode code,
                                     size_t numPixels, bool srcRGBA, bool srcBGR, bool dstRGBA, bool dstBGR)
{
    switch (code) // NOSONAR: reference implementation covers each supported conversion code.
    {
    case NVCV_COLOR_BGR2BGRA:
    case NVCV_COLOR_BGRA2BGR:
        changeAlpha<T>(refVec, srcVec, numPixels, srcRGBA, dstRGBA);
        return true;

    case NVCV_COLOR_BGR2RGBA:
    case NVCV_COLOR_RGBA2BGR:
    case NVCV_COLOR_BGR2RGB:
    case NVCV_COLOR_BGRA2RGBA:
        convertRGBtoBGR<T>(refVec, srcVec, numPixels, srcRGBA, dstRGBA);
        return true;

    case NVCV_COLOR_BGR2GRAY:
    case NVCV_COLOR_RGB2GRAY:
    case NVCV_COLOR_BGRA2GRAY:
    case NVCV_COLOR_RGBA2GRAY:
        convertRGBtoGray<T>(refVec, srcVec, numPixels, srcRGBA, srcBGR);
        return true;

    case NVCV_COLOR_GRAY2BGR:
    case NVCV_COLOR_GRAY2BGRA:
        convertGrayToRGB<T>(refVec, srcVec, numPixels, dstRGBA);
        return true;

    case NVCV_COLOR_BGR2HSV:
    case NVCV_COLOR_RGB2HSV:
        convertRGBtoHSV<T, false>(refVec, srcVec, numPixels, srcRGBA, srcBGR);
        return true;

    case NVCV_COLOR_HSV2BGR:
    case NVCV_COLOR_HSV2RGB:
        convertHSVtoRGB<T, false>(refVec, srcVec, numPixels, dstRGBA, dstBGR);
        return true;

    case NVCV_COLOR_BGR2HSV_FULL:
    case NVCV_COLOR_RGB2HSV_FULL:
        convertRGBtoHSV<T, true>(refVec, srcVec, numPixels, srcRGBA, srcBGR);
        return true;

    case NVCV_COLOR_HSV2BGR_FULL:
    case NVCV_COLOR_HSV2RGB_FULL:
        convertHSVtoRGB<T, true>(refVec, srcVec, numPixels, dstRGBA, dstBGR);
        return true;

    case NVCV_COLOR_BGR2Lab:
    case NVCV_COLOR_RGB2Lab:
    case NVCV_COLOR_LBGR2Lab:
    case NVCV_COLOR_LRGB2Lab:
        convertRGBtoLab<T>(refVec, srcVec, numPixels, srcBGR, !IsLinearLabConversion(code));
        return true;

    case NVCV_COLOR_Lab2BGR:
    case NVCV_COLOR_Lab2RGB:
    case NVCV_COLOR_Lab2LBGR:
    case NVCV_COLOR_Lab2LRGB:
        convertLabToRGB<T>(refVec, srcVec, numPixels, dstBGR, !IsLinearLabConversion(code));
        return true;

    case NVCV_COLOR_BGR2YUV:
    case NVCV_COLOR_RGB2YUV:
        convertRGBtoYUV_PAL<T>(refVec, srcVec, numPixels, srcRGBA, srcBGR);
        return true;

    case NVCV_COLOR_YUV2BGR:
    case NVCV_COLOR_YUV2RGB:
        convertYUVtoRGB_PAL<T>(refVec, srcVec, numPixels, dstRGBA, dstBGR);
        return true;

    default:
        return false;
    }
}

template<typename T>
static bool BuildYuvToColorReference(vector<T> &refVec, const vector<T> &srcVec, NVCVColorConversionCode code, int wdth,
                                     int hght, int imgs, size_t numPixels, bool dstRGBA, bool dstBGR)
{
    switch (code) // NOSONAR: reference implementation covers each supported YUV conversion code.
    {
    case NVCV_COLOR_YUV2RGB_NV12:
    case NVCV_COLOR_YUV2BGR_NV12:
    case NVCV_COLOR_YUV2RGBA_NV12:
    case NVCV_COLOR_YUV2BGRA_NV12:
        convertNV12toRGB<T>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, false);
        return true;

    case NVCV_COLOR_YUV2RGB_NV21:
    case NVCV_COLOR_YUV2BGR_NV21:
    case NVCV_COLOR_YUV2RGBA_NV21:
    case NVCV_COLOR_YUV2BGRA_NV21:
        convertNV12toRGB<T>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, true);
        return true;

    case NVCV_COLOR_YUV2RGB_YV12:
    case NVCV_COLOR_YUV2BGR_YV12:
    case NVCV_COLOR_YUV2RGBA_YV12:
    case NVCV_COLOR_YUV2BGRA_YV12:
        convertYUVtoRGB_420<T>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, true);
        return true;

    case NVCV_COLOR_YUV2RGB_IYUV:
    case NVCV_COLOR_YUV2BGR_IYUV:
    case NVCV_COLOR_YUV2RGBA_IYUV:
    case NVCV_COLOR_YUV2BGRA_IYUV:
        convertYUVtoRGB_420<T>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, false);
        return true;

    case NVCV_COLOR_YUV2GRAY_420:
        convertYUVtoGray_420<T>(refVec, srcVec, wdth, hght, imgs);
        return true;

    case NVCV_COLOR_YUV2RGB_UYVY:
    case NVCV_COLOR_YUV2BGR_UYVY:
    case NVCV_COLOR_YUV2RGBA_UYVY:
    case NVCV_COLOR_YUV2BGRA_UYVY:
        convertYUVtoRGB_422<T, false>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, false);
        return true;

    case NVCV_COLOR_YUV2RGB_YUY2:
    case NVCV_COLOR_YUV2BGR_YUY2:
    case NVCV_COLOR_YUV2RGBA_YUY2:
    case NVCV_COLOR_YUV2BGRA_YUY2:
        convertYUVtoRGB_422<T, true>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, false);
        return true;

    case NVCV_COLOR_YUV2RGB_YVYU:
    case NVCV_COLOR_YUV2BGR_YVYU:
    case NVCV_COLOR_YUV2RGBA_YVYU:
    case NVCV_COLOR_YUV2BGRA_YVYU:
        convertYUVtoRGB_422<T, true>(refVec, srcVec, wdth, hght, imgs, dstRGBA, dstBGR, true);
        return true;

    case NVCV_COLOR_YUV2GRAY_UYVY:
        convertYUVtoGray_422<T, false>(refVec, srcVec, numPixels);
        return true;

    case NVCV_COLOR_YUV2GRAY_YUY2:
        convertYUVtoGray_422<T, true>(refVec, srcVec, numPixels);
        return true;

    default:
        return false;
    }
}

template<typename T>
static bool BuildColorToYuvReference(vector<T> &refVec, const vector<T> &srcVec, NVCVColorConversionCode code, int wdth,
                                     int hght, int imgs, bool srcRGBA, bool srcBGR)
{
    switch (code)
    {
    case NVCV_COLOR_RGB2YUV_I420:
    case NVCV_COLOR_BGR2YUV_I420:
    case NVCV_COLOR_RGBA2YUV_I420:
    case NVCV_COLOR_BGRA2YUV_I420:
        convertRGBtoYUV_420<T>(refVec, srcVec, wdth, hght, imgs, srcRGBA, srcBGR, false);
        return true;

    case NVCV_COLOR_RGB2YUV_YV12:
    case NVCV_COLOR_BGR2YUV_YV12:
    case NVCV_COLOR_RGBA2YUV_YV12:
    case NVCV_COLOR_BGRA2YUV_YV12:
        convertRGBtoYUV_420<T>(refVec, srcVec, wdth, hght, imgs, srcRGBA, srcBGR, true);
        return true;

    case NVCV_COLOR_RGB2YUV_NV12:
    case NVCV_COLOR_BGR2YUV_NV12:
    case NVCV_COLOR_RGBA2YUV_NV12:
    case NVCV_COLOR_BGRA2YUV_NV12:
        convertRGBtoNV12<T>(refVec, srcVec, wdth, hght, imgs, srcRGBA, srcBGR, false);
        return true;

    case NVCV_COLOR_RGB2YUV_NV21:
    case NVCV_COLOR_BGR2YUV_NV21:
    case NVCV_COLOR_RGBA2YUV_NV21:
    case NVCV_COLOR_BGRA2YUV_NV21:
        convertRGBtoNV12<T>(refVec, srcVec, wdth, hght, imgs, srcRGBA, srcBGR, true);
        return true;

    default:
        return false;
    }
}

template<typename T>
static bool BuildCvtColorReference(vector<T> &refVec, const vector<T> &srcVec, NVCVColorConversionCode code,
                                   size_t numPixels, int wdth, int hght, int imgs, bool srcRGBA, bool srcBGR,
                                   bool dstRGBA, bool dstBGR)
{
    return BuildBasicColorReference(refVec, srcVec, code, numPixels, srcRGBA, srcBGR, dstRGBA, dstBGR)
        || BuildYuvToColorReference(refVec, srcVec, code, wdth, hght, imgs, numPixels, dstRGBA, dstBGR)
        || BuildColorToYuvReference(refVec, srcVec, code, wdth, hght, imgs, srcRGBA, srcBGR);
}

//--------------------------------------------------------------------------------------------------------------------//
template<typename T>
static void verifyOutput(nvcv::Tensor srcTensor, nvcv::ImageFormat srcFrmt,
                         nvcv::Tensor dstTensor, nvcv::ImageFormat dstFrmt,
                         NVCVColorConversionCode code, int wdth, int hght, int imgs, double maxDiff)
{
    auto srcData = srcTensor.exportData<nvcv::TensorDataStridedCuda>();
    auto dstData = dstTensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(srcData);
    ASSERT_TRUE(dstData);

    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(srcAccess);
    ASSERT_TRUE(dstAccess);

    int srcChannels = srcAccess->numChannels();
    int dstChannels = dstAccess->numChannels();

    ASSERT_LE(srcChannels, 4);
    ASSERT_LE(dstChannels, 4);

    int srcWdth = wdth;
    int srcHght = hght;
    int dstWdth = wdth;
    int dstHght = hght;

    if (IsInterleavedYuv422(srcFrmt))
        srcWdth = srcWdth << 1;
    if (IsSemiPlanarYuv420(srcFrmt))
        srcHght = (srcHght * 3) >> 1;
    ASSERT_EQ(srcWdth, srcAccess->numCols());
    ASSERT_EQ(srcHght, srcAccess->numRows());

    if (IsInterleavedYuv422(dstFrmt))
        dstWdth = dstWdth << 1;
    if (IsSemiPlanarYuv420(dstFrmt))
        dstHght = (dstHght * 3) >> 1;
    ASSERT_EQ(dstWdth, dstAccess->numCols());
    ASSERT_EQ(dstHght, dstAccess->numRows());

    int srcRowElems = srcChannels * srcWdth;
    int dstRowElems = dstChannels * dstWdth;

    size_t numPixels = (size_t)imgs * (size_t)wdth * (size_t)hght;
    size_t srcElems  = (size_t)imgs * (size_t)srcWdth * (size_t)srcHght * (size_t)srcChannels;
    size_t dstElems  = (size_t)imgs * (size_t)dstWdth * (size_t)dstHght * (size_t)dstChannels;

    size_t srcPitchCPU = srcRowElems * sizeof(T);
    size_t dstPitchCPU = dstRowElems * sizeof(T);

    nvcv::Swizzle srcSwizzle = srcFrmt.swizzle();
    nvcv::Swizzle dstSwizzle = dstFrmt.swizzle();

    vector<T> srcVec(srcElems);
    vector<T> refVec(dstElems);

    bool srcBGR  = IsBGR(srcSwizzle);
    bool dstBGR  = IsBGR(dstSwizzle);
    bool srcRGBA = (srcChannels == 4);
    bool dstRGBA = (dstChannels == 4);

    RandEng randEng(0); // NOSONAR: deterministic test data, not security-sensitive.

    PopulateSource(srcVec, srcWdth, srcHght, imgs, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);

    // Copy source from image vector to device tensor.
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcData->basePtr(), srcAccess->rowStride(), srcVec.data(), srcPitchCPU,
                                        srcPitchCPU, (size_t)imgs * (size_t)srcHght, cudaMemcpyHostToDevice));

    bool success = BuildCvtColorReference(refVec, srcVec, code, numPixels, wdth, hght, imgs, srcRGBA, srcBGR, dstRGBA,
                                          dstBGR);
    if (!success)
    {
        std::cerr << "**** ERROR: Color conversion not implemented for conversion code " << code << ". ****\n\n";
    }

    if (success)
    {
        // Run color conversion operator.
        cudaStream_t stream;

        ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

        cvcuda::CvtColor convertColor;

        EXPECT_NO_THROW(convertColor(stream, srcTensor, dstTensor, code));

        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
        ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

        // Copy destination tensor back to host.
        vector<T> dstVec(dstElems);

        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(dstVec.data(), dstPitchCPU, dstData->basePtr(), dstAccess->rowStride(),
                                            dstPitchCPU, (size_t)imgs * (size_t)dstHght, cudaMemcpyDeviceToHost));

        constexpr unsigned int maxErrCnt = 16;

        // Compare "gold" reference to computed output.
        if (dstFrmt == NVCV_IMAGE_FORMAT_HSV8 || dstFrmt == NVCV_IMAGE_FORMAT_HSVf32)
        {
            const bool full = (code == NVCV_COLOR_BGR2HSV_FULL || code == NVCV_COLOR_RGB2HSV_FULL);
            double     range = 360.0;
            if constexpr (sizeof(T) == 1)
            {
                range = full ? 256.0 : 180.0;
            }

            EXPECT_NEAR_HSV_VEC_CNT(refVec, dstVec, range, maxDiff, maxErrCnt, success);
        }
        else
            EXPECT_NEAR_VEC_CNT(refVec, dstVec, maxDiff, maxErrCnt, success);
    }
    else
    {
        GTEST_SKIP() << "Waived: this test hasn't been implemented.";
    }
}

//--------------------------------------------------------------------------------------------------------------------//
// F16 path: the operator computes in float and rounds once to half, so outputs are validated
// against the existing FP32 CPU reference evaluated on half-quantized inputs (see the tolerance
// policy in HalfTestUtils.hpp). The row's maxDiff column carries the half-ULP budget (kUlps);
// 0 requires bit-exact 16-bit output patterns (pure data movement / alpha insertion).
static void verifyOutputF16(nvcv::Tensor srcTensor, nvcv::ImageFormat srcFrmt, nvcv::Tensor dstTensor,
                            nvcv::ImageFormat dstFrmt, NVCVColorConversionCode code, int wdth, int hght, int imgs,
                            double kUlps)
{
    // The F16 rows never use subsampled or interleaved-YUV formats (those stay 8-bit only).
    ASSERT_FALSE(IsInterleavedYuv422(srcFrmt) || IsInterleavedYuv422(dstFrmt));
    ASSERT_FALSE(IsSemiPlanarYuv420(srcFrmt) || IsSemiPlanarYuv420(dstFrmt));

    auto srcData = srcTensor.exportData<nvcv::TensorDataStridedCuda>();
    auto dstData = dstTensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(srcData);
    ASSERT_TRUE(dstData);

    auto srcAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    auto dstAccess = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(srcAccess);
    ASSERT_TRUE(dstAccess);

    const int srcChannels = srcAccess->numChannels();
    const int dstChannels = dstAccess->numChannels();

    const size_t numPixels = (size_t)imgs * (size_t)wdth * (size_t)hght;
    const size_t srcElems  = numPixels * (size_t)srcChannels;
    const size_t dstElems  = numPixels * (size_t)dstChannels;

    const size_t srcPitchCPU = (size_t)wdth * srcChannels * sizeof(__half);
    const size_t dstPitchCPU = (size_t)wdth * dstChannels * sizeof(__half);

    const bool srcBGR  = IsBGR(srcFrmt.swizzle());
    const bool dstBGR  = IsBGR(dstFrmt.swizzle());
    const bool srcRGBA = (srcChannels == 4);
    const bool dstRGBA = (dstChannels == 4);

    RandEng randEng(0); // NOSONAR: deterministic test data, not security-sensitive.

    // Generate float test data and quantize it to half so the operator and the FP32 reference
    // consume identical half-representable inputs.
    vector<float> srcVec(srcElems);
    PopulateSource(srcVec, wdth, hght, imgs, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);
    test::QuantizeToHalf(srcVec);

    const std::vector<uint8_t> srcHalf = test::FloatToHalfBytes(srcVec);
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcData->basePtr(), srcAccess->rowStride(), srcHalf.data(), srcPitchCPU,
                                        srcPitchCPU, (size_t)imgs * (size_t)hght, cudaMemcpyHostToDevice));

    vector<float> refVec(dstElems);
    ASSERT_TRUE(BuildCvtColorReference(refVec, srcVec, code, numPixels, wdth, hght, imgs, srcRGBA, srcBGR, dstRGBA,
                                       dstBGR));

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    cvcuda::CvtColor convertColor;
    EXPECT_NO_THROW(convertColor(stream, srcTensor, dstTensor, code));

    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    std::vector<uint8_t> dstHalf(dstElems * sizeof(__half));
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(dstHalf.data(), dstPitchCPU, dstData->basePtr(), dstAccess->rowStride(),
                                        dstPitchCPU, (size_t)imgs * (size_t)hght, cudaMemcpyDeviceToHost));

    if (kUlps == 0.0)
    {
        // Pure data movement (channel swap, gray broadcast, alpha = 1.0 insertion): the output
        // bit patterns must match the half-rounded reference exactly.
        const auto *dstVals = reinterpret_cast<const __half *>(dstHalf.data());
        for (size_t i = 0; i < refVec.size(); ++i)
        {
            const __half expected = __float2half(refVec[i]);
            EXPECT_EQ(reinterpret_cast<const uint16_t &>(expected), reinterpret_cast<const uint16_t &>(dstVals[i]))
                << "F16 output bits differ at index " << i;
        }
    }
    else
    {
        // Lab's matrix products and piecewise nonlinear stages can produce small cancellation
        // differences around zero. Half of the smallest normal F16 value is a negligible absolute
        // floor for Lab's documented channel ranges; other conversions retain the ULP-only bound.
        const float absToleranceFloor = IsLabConversion(code) ? 0x1p-15f : 0.f;
        test::ExpectNearHalfUlps(refVec, test::HalfBytesToFloat(dstHalf), static_cast<float>(kUlps),
                                 absToleranceFloor);
    }
}

//--------------------------------------------------------------------------------------------------------------------//

#define ERR2_3 (2.0 / 1024.0) // 0.0009765625    --> approximates 2e-3 but can be exactly represented in floating point.
#define ERR1_3 (1.0 / 1024.0) // 0.0009765625    --> approximates 1e-3 but can be exactly represented in floating point.
#define ERR1_4 (1.0 / 8192.0) // 0.0001220703125 --> approximates 1e-4 but can be exactly represented in floating point.

NVCV_TEST_SUITE_P(OpCvtColor,
test::ValueList<int, int, int, NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode, double>
{
    //  W,   H,  N,  Input Format,               Output Format,              Convert Code,         maxDiff
    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_BGRA2RGBA,     0.0},
    {  38,  52,  4,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_RGB2BGR,       0.0},
    {  52,  38,  7,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_BGR2RGB,       0.0},

    // Widths pinned to the interleaved element stream's carrier: an exact multiple of its four-pixel
    // group (no trailing partial carrier), and one pixel short of a multiple (the widest tail). The
    // 2-byte rows below do the same against its two-pixel group.
    {  64,   7,  2,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_BGR2RGB,       0.0},
    {  67,   5,  3,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_BGR2RGBA,      0.0},
    {  64,   5,  2,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_RGBA2BGR,      0.0},
    {  67,   3,  2,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_RGBA2BGRA,     0.0},
    {  64,   3,  2,  NVCV_IMAGE_FORMAT_BGRS8,    NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_BGR2RGBA,      0.0},

    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGRS8,    NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_IMAGE_FORMAT_BGRS8,    NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGBS8,    NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_IMAGE_FORMAT_RGBS8,    NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS8,    NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_IMAGE_FORMAT_BGRS8,    NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS8,    NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_IMAGE_FORMAT_RGBS8,    NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_BGRA2RGBA,     0.0},

    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRA16,   NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRA16,   NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRA16,   NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_BGRA2RGBA,     0.0},

    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_COLOR_BGRA2RGBA,     0.0},
    {  38,  52,  2,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_RGB2BGR,       0.0},
    {  52,  38,  4,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_BGR2RGB,       0.0},
    {  64,   3,  2,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_BGR2RGBA,      0.0},
    {  65,   3,  2,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_RGBA2BGR,      0.0},
    {  65,   5,  2,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_IMAGE_FORMAT_RGBS16,   NVCV_COLOR_BGR2RGB,       0.0},

    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_BGRA2RGBA,     0.0},
    {  38,  58,  2,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_BGRS32,   NVCV_COLOR_RGB2BGR,       0.0},
    {  52,  22,  4,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_IMAGE_FORMAT_RGBS32,   NVCV_COLOR_BGR2RGB,       0.0},

    // F16 maxDiff is a half-ULP budget vs the FP32 reference (see verifyOutputF16): 0 = pure
    // data movement incl. the alpha = 1.0 insertion (bit-exact), 2 = one float mul-add chain
    // (luma), 4 = YUV offset/scale chains, 8 = HSV sector/hue arithmetic.
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_BGRA2BGR,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_BGRA2RGBA,     0.0},
    { 129,  61,  4,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_BGR2BGRA,      0.0},
    {  63,  31,  3,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_RGB2RGBA,      0.0},
    {  42, 111,  2,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  21,  72,  2,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_RGB2BGRA,      0.0},
    {  54,  77,  3,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_BGR2RGB,       0.0},
    {  64,   5,  2,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  65,   5,  2,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_RGBA2BGR,      0.0},

    { 129,  61,  4,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_BGR2BGRA,      0.0},
    { 129,  61,  4,  NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_BGRA2BGR,      0.0},
    {  63,  31,  3,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_RGB2RGBA,      0.0},
    {  63,  31,  3,  NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_RGBA2RGB,      0.0},
    {  42, 111,  2,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  42, 111,  2,  NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_RGBA2BGR,      0.0},
    {  21,  72,  2,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_RGB2BGRA,      0.0},
    {  21,  72,  2,  NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_BGRA2RGB,      0.0},
    {  23,  31,  3,  NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_RGBA2BGRA,     0.0},
    {  23,  31,  3,  NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_BGRA2RGBA,     0.0},
    {  44,  88,  1,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_RGB2BGR,       0.0},
    {  54,  77,  3,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_BGR2RGB,       0.0},

    { 177, 113,  1,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_BGR2BGRA,      0.0},
    { 113, 176,  2,  NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_BGRA2BGR,      0.0},
    { 335, 432,  2,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_RGB2RGBA,      0.0},
    { 431, 336,  2,  NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_BGR2RGBA,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_RGB2BGRA,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_RGBA2BGRA,     0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_BGRA2RGBA,     0.0},
    {  44,  77,  1,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_RGB2BGR,       0.0},
    {  77,  44,  3,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_BGR2RGB,       0.0},

    {  23,  21, 63,  NVCV_IMAGE_FORMAT_Y8_ER,    NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_GRAY2BGR,      0.0},
    {  21,  22, 63,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_Y8_ER,    NVCV_COLOR_BGR2GRAY,      1.0},
    { 401, 202,  5,  NVCV_IMAGE_FORMAT_Y8_ER,    NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_GRAY2RGB,      0.0},
    { 201, 402,  5,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_Y8_ER,    NVCV_COLOR_RGB2GRAY,      1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_Y8_ER,    NVCV_COLOR_RGB2GRAY,      1.0},
    {  44,  45,  2,  NVCV_IMAGE_FORMAT_YS8,      NVCV_IMAGE_FORMAT_BGRS8,    NVCV_COLOR_GRAY2BGR,      0.0},
    {  44,  45,  4,  NVCV_IMAGE_FORMAT_YS8,      NVCV_IMAGE_FORMAT_RGBS8,    NVCV_COLOR_GRAY2RGB,      0.0},

    {  32,  22,  4,  NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_GRAY2BGR,      0.0},
    {  32,  20,  4,  NVCV_IMAGE_FORMAT_YS16,     NVCV_IMAGE_FORMAT_BGRS16,   NVCV_COLOR_GRAY2BGR,      0.0},
    {  32,  21,  4,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_Y16,      NVCV_COLOR_BGR2GRAY,      2.0},
    {  54,  66,  5,  NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_GRAY2RGB,      0.0},
    {  54,  66,  5,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_Y16,      NVCV_COLOR_RGB2GRAY,      2.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_Y16,      NVCV_COLOR_RGB2GRAY,      2.0},

    {  52,  22,  2,  NVCV_IMAGE_FORMAT_Yf16,     NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_GRAY2BGR,      0.0},
    {  25,  11,  2,  NVCV_IMAGE_FORMAT_Yf16,     NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_GRAY2BGRA,     0.0},
    {  64,  21,  4,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_Yf16,     NVCV_COLOR_BGR2GRAY,      2.0},
    { 121,  66,  5,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_Yf16,     NVCV_COLOR_RGB2GRAY,      2.0},
    {   8,  14,  7,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_IMAGE_FORMAT_Yf16,     NVCV_COLOR_BGRA2GRAY,     2.0},

    {  44,  17,  7,  NVCV_IMAGE_FORMAT_YS32,     NVCV_IMAGE_FORMAT_BGRS32,   NVCV_COLOR_GRAY2BGR,      0.0},
    {  88,  34,  4,  NVCV_IMAGE_FORMAT_YS32,     NVCV_IMAGE_FORMAT_RGBS32,   NVCV_COLOR_GRAY2RGB,      0.0},

    {  64,  21,  3,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_GRAY2BGR,   ERR1_4},
    {  64,  21,  4,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_Yf32,     NVCV_COLOR_BGR2GRAY,   ERR1_4},
    { 121,  66,  6,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_GRAY2RGB,   ERR1_4},
    { 121,  66,  5,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_Yf32,     NVCV_COLOR_RGB2GRAY,   ERR1_4},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_Yf32,     NVCV_COLOR_RGB2GRAY,   ERR1_4},

    {  68,  33,  3,  NVCV_IMAGE_FORMAT_Yf64,     NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_GRAY2BGR,   ERR1_4},
    { 127,  28,  6,  NVCV_IMAGE_FORMAT_Yf64,     NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_GRAY2RGB,   ERR1_4},

    // codes 9 to 11
    {  25,  21,  5,   NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_GRAY2BGRA,     0.0},
    {  44,  21,  5,   NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_GRAY2RGBA,     0.0},
    {  21,  22, 11,   NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_BGRA2GRAY,     1.0},
    {  28,  22,  7,   NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_RGBA2GRAY,     1.0},

    {  14,  7,  8,   NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_GRAY2BGRA,     0.0},
    {  22, 17,  8,   NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_GRAY2RGBA,     0.0},
    {  17,  22,  6,  NVCV_IMAGE_FORMAT_BGRA16,   NVCV_IMAGE_FORMAT_Y16,      NVCV_COLOR_BGRA2GRAY,     2.0},
    {  57,  27,  6,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_Y16,      NVCV_COLOR_RGBA2GRAY,     2.0},

    {  45,  17, 6,   NVCV_IMAGE_FORMAT_YS32,     NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_GRAY2BGRA,     0.0},
    {  45,  28, 3,   NVCV_IMAGE_FORMAT_YS32,     NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_GRAY2RGBA,     0.0},

    {  25, 11,  2,   NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_GRAY2BGRA,  ERR1_4},
    {  14,  8, 10,   NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_GRAY2RGBA,  ERR1_4},
    {  8,  14,  7,   NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_COLOR_BGRA2GRAY,  ERR1_4},
    {  22, 87,  4,   NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_COLOR_RGBA2GRAY,  ERR1_4},

    {  77,  21, 7,   NVCV_IMAGE_FORMAT_Yf64,     NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_GRAY2BGRA,  ERR1_4},
    {  62,  27, 7,   NVCV_IMAGE_FORMAT_Yf64,     NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_GRAY2RGBA,  ERR1_4},

    // Codes 12 to 39 are not implemented
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV,       1.0},
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_HSV2BGR,       1.0},
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_HSV8,    NVCV_IMAGE_FORMAT_BGRA8,     NVCV_COLOR_HSV2BGR,       1.0},
    { 366,  14,  5,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV,       1.0},
    { 366,  14,  5,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_HSV2RGB,       1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV,       1.0},
    {2880,4096,  1,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_HSV2RGB,       1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV,       1.0},
    {4096,4096,  2,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_HSV2BGR,       1.0},

    // Hue computation differs slightly because CUDA kernel adds FLT_EPSILON to denominator for 'diff' division.
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_HSVf32,   NVCV_COLOR_BGR2HSV,    ERR2_3},
    {  33, 525,  3,  NVCV_IMAGE_FORMAT_HSVf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_HSV2BGR,    ERR1_4},
    {  33, 525,  4,  NVCV_IMAGE_FORMAT_HSVf32,  NVCV_IMAGE_FORMAT_BGRAf32,   NVCV_COLOR_HSV2BGR,    ERR1_4},
    { 365,  14,  5,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_HSVf32,   NVCV_COLOR_RGB2HSV,    ERR2_3},
    { 367, 223,  2,  NVCV_IMAGE_FORMAT_HSVf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_HSV2RGB,    ERR1_4},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_HSVf32,   NVCV_COLOR_RGB2HSV,    ERR2_3},
    {5760,4096,  1,  NVCV_IMAGE_FORMAT_HSVf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_RGB2HSV,    ERR2_3},

    // F16 HSV: 8 half-ULPs (sector select + divisions; see verifyOutputF16 comment).
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_HSVf16,   NVCV_COLOR_BGR2HSV,       8.0},
    {  33, 525,  3,  NVCV_IMAGE_FORMAT_HSVf16,   NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_HSV2BGR,       8.0},
    {  33, 525,  4,  NVCV_IMAGE_FORMAT_HSVf16,   NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_HSV2BGR,       8.0},
    { 365,  14,  5,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_HSVf16,   NVCV_COLOR_RGB2HSV,       8.0},
    { 367, 223,  2,  NVCV_IMAGE_FORMAT_HSVf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_HSV2RGB,       8.0},

    // CIE Lab uses OpenCV-compatible U8 packing and conventional floating-point ranges.
    { 131,  59,  2,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_BGR2Lab,       1.0},
    { 127,  61,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_RGB2Lab,       1.0},
    { 109,  71,  2,  NVCV_IMAGE_FORMAT_LAB8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_Lab2BGR,       1.0},
    { 113,  67,  2,  NVCV_IMAGE_FORMAT_LAB8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_Lab2RGB,       1.0},
    { 103,  57,  2,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_LBGR2Lab,      1.0},
    { 101,  63,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_LRGB2Lab,      1.0},
    {  97,  69,  2,  NVCV_IMAGE_FORMAT_LAB8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_Lab2LBGR,      1.0},
    { 107,  65,  3,  NVCV_IMAGE_FORMAT_LAB8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_Lab2LRGB,      1.0},
    {  89,  55,  3,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_LABf32,   NVCV_COLOR_BGR2Lab,    ERR2_3},
    {  91,  53,  2,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_LABf32,   NVCV_COLOR_RGB2Lab,    ERR2_3},
    {  85,  51,  2,  NVCV_IMAGE_FORMAT_LABf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_Lab2BGR,    ERR2_3},
    {  87,  49,  3,  NVCV_IMAGE_FORMAT_LABf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_Lab2RGB,    ERR2_3},
    {  83,  47,  2,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_LABf32,   NVCV_COLOR_LBGR2Lab,   ERR2_3},
    {  81,  45,  3,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_LABf32,   NVCV_COLOR_LRGB2Lab,   ERR2_3},
    {  77,  43,  2,  NVCV_IMAGE_FORMAT_LABf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_Lab2LBGR,   ERR2_3},
    {  75,  41,  3,  NVCV_IMAGE_FORMAT_LABf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_Lab2LRGB,   ERR2_3},
    {  71,  39,  2,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_LABf16,   NVCV_COLOR_BGR2Lab,       8.0},
    {  79,  43,  2,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_LABf16,   NVCV_COLOR_RGB2Lab,       8.0},
    {  69,  37,  3,  NVCV_IMAGE_FORMAT_LABf16,   NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_Lab2BGR,       8.0},
    {  73,  47,  3,  NVCV_IMAGE_FORMAT_LABf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_Lab2RGB,       8.0},
    {  67,  35,  2,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_LABf16,   NVCV_COLOR_LBGR2Lab,      8.0},
    {  65,  33,  3,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_LABf16,   NVCV_COLOR_LRGB2Lab,      8.0},
    {  63,  31,  2,  NVCV_IMAGE_FORMAT_LABf16,   NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_Lab2LBGR,      8.0},
    {  61,  29,  3,  NVCV_IMAGE_FORMAT_LABf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_Lab2LRGB,      8.0},

    // Codes 42 to 53 except 44 to 45, 58 to 65, and 68 to 69 are not implemented.
    { 112, 157,  4,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV_FULL,  1.0},
    { 112, 157,  4,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_HSV2BGR_FULL,  1.0},
    { 333,  13,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV_FULL,  1.0},
    { 333,  13,  3,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_HSV2RGB_FULL,  1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV_FULL,  1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_RGB2HSV_FULL,  1.0},

    // Codes 72 to 73, 76 to 77, and 80 to 81 are not implemented.
    { 133,  22,  2,  NVCV_IMAGE_FORMAT_YUV8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR,       1.0},
    { 133,  22,  2,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_YUV8,     NVCV_COLOR_BGR2YUV,       1.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB,       1.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_YUV8,     NVCV_COLOR_RGB2YUV,       1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_YUV8,     NVCV_COLOR_RGB2YUV,       1.0},

    { 133,  21,  3,  NVCV_IMAGE_FORMAT_YUV16,    NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_YUV2BGR,       1.0},
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_YUV16,    NVCV_COLOR_BGR2YUV,       2.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUV16,    NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_YUV2RGB,       1.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_YUV16,    NVCV_COLOR_RGB2YUV,       2.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_YUV16,    NVCV_COLOR_RGB2YUV,       2.0},

    { 133,  21,  3,  NVCV_IMAGE_FORMAT_YUVf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_YUV2BGR,    ERR1_4},
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_YUVf32,   NVCV_COLOR_BGR2YUV,    ERR1_4},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUVf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_YUV2RGB,    ERR1_4},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_YUVf32,   NVCV_COLOR_RGB2YUV,    ERR1_4},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_YUVf32,   NVCV_COLOR_RGB2YUV,    ERR1_4},

    // F16 YUV: 4 half-ULPs (see verifyOutputF16 comment).
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_YUVf16,   NVCV_IMAGE_FORMAT_BGRf16,   NVCV_COLOR_YUV2BGR,       4.0},
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_YUVf16,   NVCV_COLOR_BGR2YUV,       4.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUVf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_YUV2RGB,       4.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_YUVf16,   NVCV_COLOR_RGB2YUV,       4.0},
    // Codes 86 to 89 are not implemented
    // Codes 90 to 147 dealing with subsampled planes (NV12, etc. formats) are postponed (see comment below)
    //     Codes 109, 110, 113, 114 dealing with VYUY format are not implemented
    //     Codes 135 to 139 dealing edge-aware demosaicing are not implemented

    { 120,  20,  2,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_I420,  2.0},
    { 120,  20,  2,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGB2YUV_I420,  1.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_I420,  2.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_BGR2YUV_I420,  1.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_I420, 2.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGBA2YUV_I420, 1.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_I420, 2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_BGRA2YUV_I420, 1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGB2YUV_I420,  1.0},

    { 140,  80,  6,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_YV12,  2.0},
    { 140,  80,  6,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGB2YUV_YV12,  1.0},
    { 160,  60,  5,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_YV12,  2.0},
    { 160,  60,  5,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_BGR2YUV_YV12,  1.0},
    {  60, 100,  4,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_YV12, 2.0},
    {  60, 100,  4,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGBA2YUV_YV12, 1.0},
    {  80,  80,  3,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_YV12, 2.0},
    {  80,  80,  3,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_BGRA2YUV_YV12, 1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGB2YUV_YV12,  1.0},

    // NV12, ... makes varShape raise an error:
    // "NVCV_ERROR_NOT_IMPLEMENTED: Batch image format must not have subsampled planes, but it is: X"
    { 120,  20,  2,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_NV12,  2.0},
    { 120,  20,  2,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGB2YUV_NV12,  1.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_NV12,  2.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_BGR2YUV_NV12,  1.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_NV12, 2.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGBA2YUV_NV12, 1.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_NV12, 2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_BGRA2YUV_NV12, 1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV12,     NVCV_COLOR_RGB2YUV_NV12,  1.0},

    { 140,  80,  6,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_NV21,  2.0},
    { 140,  80,  6,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGB2YUV_NV21,  1.0},
    { 160,  60,  5,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_NV21,  2.0},
    { 160,  60,  5,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_BGR2YUV_NV21,  1.0},
    {  60, 100,  4,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_NV21, 2.0},
    {  60, 100,  4,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGBA2YUV_NV21, 1.0},
    {  80,  80,  3,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_NV21, 2.0},
    {  80,  80,  3,  NVCV_IMAGE_FORMAT_BGRA8,    NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_BGRA2YUV_NV21, 1.0},
    {4096,4096,  1,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGB2YUV_NV21,  1.0},
    {4096,4096,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_RGB2YUV_NV21,  1.0},
    {4096,4096,  4,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_NV21,  2.0},

    {  80, 120,  2,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_YUV2GRAY_420,  0.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_YUV2GRAY_420,  0.0},

    { 120,  20,  2,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_UYVY,  2.0},
    { 120,  20,  2,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_UYVY,  2.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_UYVY, 2.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_UYVY, 2.0},

    {  80, 120,  4,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_YUY2,  2.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_YUY2,  2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_YVYU,  2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_YVYU,  2.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_YUY2, 2.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_YUY2, 2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_YVYU, 2.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_YVYU, 2.0},

    {  80, 120,  2,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_YUV2GRAY_UYVY,  0.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_YUV2GRAY_YUY2,  0.0},

});

// clang-format on

//--------------------------------------------------------------------------------------------------------------------//
TEST_P(OpCvtColor, correct_output)
{
    int wdth = GetParamValue<0>();
    int hght = GetParamValue<1>();
    int imgs = GetParamValue<2>();

    nvcv::ImageFormat srcFrmt{GetParamValue<3>()};
    nvcv::ImageFormat dstFrmt{GetParamValue<4>()};

    NVCVColorConversionCode code{GetParamValue<5>()};

    double maxDiff{GetParamValue<6>()};

    // Create input and output tensors.
    nvcv::Tensor srcTensor = util::CreateTensor(imgs, wdth, hght, srcFrmt);
    nvcv::Tensor dstTensor = util::CreateTensor(imgs, wdth, hght, dstFrmt);

    NVCVDataType dataType;
    ASSERT_EQ(nvcvImageFormatGetPlaneDataType(static_cast<NVCVImageFormat>(srcFrmt), 0, &dataType), NVCV_SUCCESS);

    switch (dataType) // NOSONAR: typed test dispatch covers all supported source channel layouts.
    {
    case NVCV_DATA_TYPE_U8:
    case NVCV_DATA_TYPE_2U8:
    case NVCV_DATA_TYPE_3U8:
    case NVCV_DATA_TYPE_4U8:
    case NVCV_DATA_TYPE_S8:
    case NVCV_DATA_TYPE_2S8:
    case NVCV_DATA_TYPE_3S8:
    case NVCV_DATA_TYPE_4S8:
        verifyOutput<uint8_t>(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;

    case NVCV_DATA_TYPE_U16:
    case NVCV_DATA_TYPE_2U16:
    case NVCV_DATA_TYPE_3U16:
    case NVCV_DATA_TYPE_4U16:
    case NVCV_DATA_TYPE_S16:
    case NVCV_DATA_TYPE_2S16:
    case NVCV_DATA_TYPE_3S16:
    case NVCV_DATA_TYPE_4S16:
        verifyOutput<uint16_t>(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;

    case NVCV_DATA_TYPE_F16: // F16 validates against the FP32 reference; maxDiff is the half-ULP budget.
    case NVCV_DATA_TYPE_2F16:
    case NVCV_DATA_TYPE_3F16:
    case NVCV_DATA_TYPE_4F16:
        verifyOutputF16(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;

    case NVCV_DATA_TYPE_S32:
    case NVCV_DATA_TYPE_2S32:
    case NVCV_DATA_TYPE_3S32:
    case NVCV_DATA_TYPE_4S32:
        verifyOutput<int32_t>(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;

    case NVCV_DATA_TYPE_F32:
    case NVCV_DATA_TYPE_2F32:
    case NVCV_DATA_TYPE_3F32:
    case NVCV_DATA_TYPE_4F32:
        verifyOutput<float>(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;

    case NVCV_DATA_TYPE_F64:
    case NVCV_DATA_TYPE_2F64:
    case NVCV_DATA_TYPE_3F64:
    case NVCV_DATA_TYPE_4F64:
        verifyOutput<double>(srcTensor, srcFrmt, dstTensor, dstFrmt, code, wdth, hght, imgs, maxDiff);
        break;
    default:
        FAIL() << "Unsupported tensor data type.";
    }
}

//--------------------------------------------------------------------------------------------------------------------//

NVCV_TEST_SUITE_P(OpCvtColorVarShapeReference,
                  test::ValueList<NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode, int>{
  //  Input Format,            Output Format,           Conversion Code,       Max Diff
                      { NVCV_IMAGE_FORMAT_RGB8,  NVCV_IMAGE_FORMAT_BGR8,  NVCV_COLOR_RGB2BGR, 0},
                      { NVCV_IMAGE_FORMAT_RGB8, NVCV_IMAGE_FORMAT_RGBA8, NVCV_COLOR_RGB2RGBA, 0},
                      {NVCV_IMAGE_FORMAT_RGBA8,  NVCV_IMAGE_FORMAT_RGB8, NVCV_COLOR_RGBA2RGB, 0},
                      { NVCV_IMAGE_FORMAT_RGB8,    NVCV_IMAGE_FORMAT_Y8, NVCV_COLOR_RGB2GRAY, 1},
                      { NVCV_IMAGE_FORMAT_HSV8,  NVCV_IMAGE_FORMAT_RGB8,  NVCV_COLOR_HSV2RGB, 1},
                      { NVCV_IMAGE_FORMAT_BGR8,  NVCV_IMAGE_FORMAT_LAB8,  NVCV_COLOR_BGR2Lab, 1},
                      { NVCV_IMAGE_FORMAT_RGB8,  NVCV_IMAGE_FORMAT_LAB8,  NVCV_COLOR_RGB2Lab, 1},
                      { NVCV_IMAGE_FORMAT_LAB8,  NVCV_IMAGE_FORMAT_BGR8,  NVCV_COLOR_Lab2BGR, 1},
                      { NVCV_IMAGE_FORMAT_LAB8,  NVCV_IMAGE_FORMAT_RGB8,  NVCV_COLOR_Lab2RGB, 1},
                      { NVCV_IMAGE_FORMAT_BGR8,  NVCV_IMAGE_FORMAT_LAB8, NVCV_COLOR_LBGR2Lab, 1},
                      { NVCV_IMAGE_FORMAT_RGB8,  NVCV_IMAGE_FORMAT_LAB8, NVCV_COLOR_LRGB2Lab, 1},
                      { NVCV_IMAGE_FORMAT_LAB8,  NVCV_IMAGE_FORMAT_BGR8, NVCV_COLOR_Lab2LBGR, 1},
                      { NVCV_IMAGE_FORMAT_LAB8,  NVCV_IMAGE_FORMAT_RGB8, NVCV_COLOR_Lab2LRGB, 1},
});

template<typename T>
static void RunCvtColorVarShapeReference(nvcv::ImageFormat srcFormat, nvcv::ImageFormat dstFormat,
                                         NVCVColorConversionCode code, double maxDiff)
{
    // Odd, nonuniform dimensions cover scalar tails and per-image var-shape addressing.
    const std::vector<nvcv::Size2D> sizes{
        {31, 23},
        {37, 19},
        {65, 17}
    };
    const int srcChannels = srcFormat.numChannels();
    const int dstChannels = dstFormat.numChannels();

    std::vector<nvcv::Image>    srcImages;
    std::vector<nvcv::Image>    dstImages;
    std::vector<std::vector<T>> srcVectors;
    std::vector<std::vector<T>> refVectors;
    srcImages.reserve(sizes.size());
    dstImages.reserve(sizes.size());
    srcVectors.reserve(sizes.size());
    refVectors.reserve(sizes.size());

    RandEng randEng(0); // NOSONAR: deterministic test data, not security-sensitive.
    for (const nvcv::Size2D &size : sizes)
    {
        const size_t numPixels = static_cast<size_t>(size.w) * size.h;
        srcVectors.emplace_back(numPixels * srcChannels);
        refVectors.emplace_back(numPixels * dstChannels);

        const bool srcRGBA = srcChannels == 4;
        const bool dstRGBA = dstChannels == 4;
        const bool srcBGR  = IsBGR(srcFormat.swizzle());
        const bool dstBGR  = IsBGR(dstFormat.swizzle());
        PopulateSource(srcVectors.back(), size.w, size.h, 1, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);
        ASSERT_TRUE(BuildCvtColorReference(refVectors.back(), srcVectors.back(), code, numPixels, size.w, size.h, 1,
                                           srcRGBA, srcBGR, dstRGBA, dstBGR));

        srcImages.emplace_back(size, srcFormat);
        dstImages.emplace_back(size, dstFormat);
        auto srcData = srcImages.back().exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(srcData);
        const size_t srcRowBytes = static_cast<size_t>(size.w) * srcFormat.planePixelStrideBytes(0);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVectors.back().data(),
                               srcRowBytes, srcRowBytes, size.h, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape srcBatch(static_cast<int32_t>(sizes.size()));
    nvcv::ImageBatchVarShape dstBatch(static_cast<int32_t>(sizes.size()));
    srcBatch.pushBack(srcImages.begin(), srcImages.end());
    dstBatch.pushBack(dstImages.begin(), dstImages.end());

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::CvtColor op;
    EXPECT_NO_THROW(op(stream, srcBatch, dstBatch, code));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    for (size_t i = 0; i < sizes.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto dstData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(dstData);
        const size_t   dstRowBytes = static_cast<size_t>(sizes[i].w) * dstFormat.planePixelStrideBytes(0);
        std::vector<T> dstVector(static_cast<size_t>(sizes[i].h) * sizes[i].w * dstChannels);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(dstVector.data(), dstRowBytes, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowBytes, sizes[i].h, cudaMemcpyDeviceToHost));

        if (maxDiff == 0)
        {
            EXPECT_EQ(refVectors[i], dstVector);
        }
        else
        {
            ASSERT_EQ(refVectors[i].size(), dstVector.size());
            for (size_t j = 0; j < refVectors[i].size(); ++j)
            {
                // Conversion-specific tolerances cover nonlinear and matrix rounding against the scalar reference.
                EXPECT_NEAR(refVectors[i][j], dstVector[j], maxDiff) << "At index " << j;
            }
        }
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST_P(OpCvtColorVarShapeReference, benchmark_kernels_match_independent_reference)
{
    RunCvtColorVarShapeReference<uint8_t>(nvcv::ImageFormat{GetParamValue<0>()}, nvcv::ImageFormat{GetParamValue<1>()},
                                          GetParamValue<2>(), GetParamValue<3>());
}

NVCV_TEST_SUITE_P(OpCvtColorVarShapeReferenceF32,
                  test::ValueList<NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode, double>{
  //  Input Format,              Output Format,             Conversion Code,       Max Diff
                      {NVCV_IMAGE_FORMAT_RGBf32, NVCV_IMAGE_FORMAT_RGBAf32, NVCV_COLOR_RGB2RGBA,    0.0},
                      {NVCV_IMAGE_FORMAT_BGRf32,  NVCV_IMAGE_FORMAT_LABf32,  NVCV_COLOR_BGR2Lab, ERR2_3},
                      {NVCV_IMAGE_FORMAT_RGBf32,  NVCV_IMAGE_FORMAT_LABf32,  NVCV_COLOR_RGB2Lab, ERR2_3},
                      {NVCV_IMAGE_FORMAT_LABf32,  NVCV_IMAGE_FORMAT_BGRf32,  NVCV_COLOR_Lab2BGR, ERR2_3},
                      {NVCV_IMAGE_FORMAT_LABf32,  NVCV_IMAGE_FORMAT_RGBf32,  NVCV_COLOR_Lab2RGB, ERR2_3},
                      {NVCV_IMAGE_FORMAT_BGRf32,  NVCV_IMAGE_FORMAT_LABf32, NVCV_COLOR_LBGR2Lab, ERR2_3},
                      {NVCV_IMAGE_FORMAT_RGBf32,  NVCV_IMAGE_FORMAT_LABf32, NVCV_COLOR_LRGB2Lab, ERR2_3},
                      {NVCV_IMAGE_FORMAT_LABf32,  NVCV_IMAGE_FORMAT_BGRf32, NVCV_COLOR_Lab2LBGR, ERR2_3},
                      {NVCV_IMAGE_FORMAT_LABf32,  NVCV_IMAGE_FORMAT_RGBf32, NVCV_COLOR_Lab2LRGB, ERR2_3},
});

TEST_P(OpCvtColorVarShapeReferenceF32, benchmark_kernels_match_independent_reference)
{
    RunCvtColorVarShapeReference<float>(nvcv::ImageFormat{GetParamValue<0>()}, nvcv::ImageFormat{GetParamValue<1>()},
                                        GetParamValue<2>(), GetParamValue<3>());
}

//--------------------------------------------------------------------------------------------------------------------//

// clang-format off

// F16 var-shape correctness: FP32 reference on half-quantized inputs; the last column is the
// half-ULP budget per the HalfTestUtils.hpp policy (0 = bit-exact data movement, 2 = luma
// mul-add chain, 4 = YUV offset/scale chains, 8 = nonlinear HSV/Lab arithmetic).
NVCV_TEST_SUITE_P(OpCvtColorVarShapeF16,
                  test::ValueList<NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode, double>{
  //  Input Format,             Output Format,            Conversion Code,      kUlps
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_RGBAf16, NVCV_COLOR_RGB2RGBA, 0.0},
    {NVCV_IMAGE_FORMAT_RGBAf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_RGBA2RGB, 0.0},
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_Yf16,    NVCV_COLOR_RGB2GRAY, 2.0},
    {   NVCV_IMAGE_FORMAT_Yf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_GRAY2RGB, 0.0},
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_YUVf16,  NVCV_COLOR_RGB2YUV,  4.0},
    { NVCV_IMAGE_FORMAT_YUVf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_YUV2RGB,  4.0},
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_HSVf16,  NVCV_COLOR_RGB2HSV,  8.0},
    { NVCV_IMAGE_FORMAT_HSVf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_HSV2RGB,  8.0},
    { NVCV_IMAGE_FORMAT_BGRf16, NVCV_IMAGE_FORMAT_LABf16,  NVCV_COLOR_BGR2Lab,  8.0},
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_LABf16,  NVCV_COLOR_RGB2Lab,  8.0},
    { NVCV_IMAGE_FORMAT_LABf16, NVCV_IMAGE_FORMAT_BGRf16,  NVCV_COLOR_Lab2BGR,  8.0},
    { NVCV_IMAGE_FORMAT_LABf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_Lab2RGB,  8.0},
    { NVCV_IMAGE_FORMAT_BGRf16, NVCV_IMAGE_FORMAT_LABf16,  NVCV_COLOR_LBGR2Lab, 8.0},
    { NVCV_IMAGE_FORMAT_RGBf16, NVCV_IMAGE_FORMAT_LABf16,  NVCV_COLOR_LRGB2Lab, 8.0},
    { NVCV_IMAGE_FORMAT_LABf16, NVCV_IMAGE_FORMAT_BGRf16,  NVCV_COLOR_Lab2LBGR, 8.0},
    { NVCV_IMAGE_FORMAT_LABf16, NVCV_IMAGE_FORMAT_RGBf16,  NVCV_COLOR_Lab2LRGB, 8.0},
});

// clang-format on

TEST_P(OpCvtColorVarShapeF16, correct_output)
{
    nvcv::ImageFormat       srcFormat{GetParamValue<0>()};
    nvcv::ImageFormat       dstFormat{GetParamValue<1>()};
    NVCVColorConversionCode code{GetParamValue<2>()};
    double                  kUlps = GetParamValue<3>();

    // Odd, nonuniform dimensions cover scalar tails and per-image var-shape addressing.
    const std::vector<nvcv::Size2D> sizes{
        {31, 23},
        {37, 19},
        {65, 17}
    };
    const int srcChannels = srcFormat.numChannels();
    const int dstChannels = dstFormat.numChannels();

    std::vector<nvcv::Image>        srcImages;
    std::vector<nvcv::Image>        dstImages;
    std::vector<std::vector<float>> refVectors;

    RandEng randEng(0); // NOSONAR: deterministic test data, not security-sensitive.
    for (const nvcv::Size2D &size : sizes)
    {
        const size_t numPixels = static_cast<size_t>(size.w) * size.h;

        // Generate float test data quantized to half so the operator and the FP32 reference
        // consume identical half-representable inputs.
        std::vector<float> srcVec(numPixels * srcChannels);
        const bool         srcRGBA = srcChannels == 4;
        const bool         dstRGBA = dstChannels == 4;
        const bool         srcBGR  = IsBGR(srcFormat.swizzle());
        const bool         dstBGR  = IsBGR(dstFormat.swizzle());
        PopulateSource(srcVec, size.w, size.h, 1, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);
        test::QuantizeToHalf(srcVec);

        refVectors.emplace_back(numPixels * dstChannels);
        ASSERT_TRUE(BuildCvtColorReference(refVectors.back(), srcVec, code, numPixels, size.w, size.h, 1, srcRGBA,
                                           srcBGR, dstRGBA, dstBGR));

        srcImages.emplace_back(size, srcFormat);
        dstImages.emplace_back(size, dstFormat);
        auto srcData = srcImages.back().exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(srcData);
        const std::vector<uint8_t> srcHalf     = test::FloatToHalfBytes(srcVec);
        const size_t               srcRowBytes = static_cast<size_t>(size.w) * srcChannels * sizeof(__half);
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcHalf.data(),
                                            srcRowBytes, srcRowBytes, size.h, cudaMemcpyHostToDevice));
    }

    nvcv::ImageBatchVarShape srcBatch(static_cast<int32_t>(sizes.size()));
    nvcv::ImageBatchVarShape dstBatch(static_cast<int32_t>(sizes.size()));
    srcBatch.pushBack(srcImages.begin(), srcImages.end());
    dstBatch.pushBack(dstImages.begin(), dstImages.end());

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::CvtColor op;
    EXPECT_NO_THROW(op(stream, srcBatch, dstBatch, code));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    for (size_t i = 0; i < sizes.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto dstData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(dstData);
        const size_t         dstRowBytes = static_cast<size_t>(sizes[i].w) * dstChannels * sizeof(__half);
        std::vector<uint8_t> dstHalf(static_cast<size_t>(sizes[i].h) * dstRowBytes);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2D(dstHalf.data(), dstRowBytes, dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                               dstRowBytes, sizes[i].h, cudaMemcpyDeviceToHost));

        if (kUlps == 0.0)
        {
            // Pure data movement (channel swap, gray broadcast, alpha = 1.0 insertion).
            const auto *dstVals = reinterpret_cast<const __half *>(dstHalf.data());
            for (size_t j = 0; j < refVectors[i].size(); ++j)
            {
                const __half expected = __float2half(refVectors[i][j]);
                EXPECT_EQ(reinterpret_cast<const uint16_t &>(expected), reinterpret_cast<const uint16_t &>(dstVals[j]))
                    << "F16 output bits differ at index " << j;
            }
        }
        else
        {
            // Lab's matrix products and piecewise nonlinear stages can produce small cancellation
            // differences around zero. Use half of the smallest normal F16 value as an absolute floor.
            const float absToleranceFloor = IsLabConversion(code) ? 0x1p-15f : 0.f;
            test::ExpectNearHalfUlps(refVectors[i], test::HalfBytesToFloat(dstHalf), static_cast<float>(kUlps),
                                     absToleranceFloor);
        }
    }
}

//--------------------------------------------------------------------------------------------------------------------//

template<typename T>
static std::vector<uint8_t> GenerateCvtColorPlanarParitySource(int width, int height, int numImages, int srcChannels,
                                                               NVCVColorConversionCode code, bool srcRGBA, bool srcBGR)
{
    const size_t   numPixels = static_cast<size_t>(numImages) * height * width;
    std::vector<T> srcVec(numPixels * srcChannels);
    RandEng        randEng(0); // NOSONAR: deterministic test data, not security-sensitive.

    PopulateSource(srcVec, width, height, numImages, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);

    std::vector<uint8_t> srcBytes(srcVec.size() * sizeof(T));
    std::memcpy(srcBytes.data(), srcVec.data(), srcBytes.size());
    return srcBytes;
}

// F16 sources are generated as float and narrowed to half: the host-side generators are not
// instantiated for __half, and parity only needs identical bytes on both layouts.
template<>
std::vector<uint8_t> GenerateCvtColorPlanarParitySource<__half>(int width, int height, int numImages, int srcChannels,
                                                                NVCVColorConversionCode code, bool srcRGBA, bool srcBGR)
{
    const size_t       numPixels = static_cast<size_t>(numImages) * height * width;
    std::vector<float> srcVec(numPixels * srcChannels);
    RandEng            randEng(0); // NOSONAR: deterministic test data, not security-sensitive.

    PopulateSource(srcVec, width, height, numImages, srcChannels, numPixels, srcRGBA, srcBGR, code, randEng);

    return test::FloatToHalfBytes(srcVec);
}

template<typename T>
static void RunCvtColorTensorPlanarParity(int width, int height, int numImages, int srcChannels, int dstChannels,
                                          NVCVColorConversionCode code, bool srcRGBA, bool srcBGR)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    constexpr int        elemSize     = sizeof(T);
    const int            srcRowStride = width * srcChannels * elemSize;
    const int            dstRowStride = width * dstChannels * elemSize;
    const nvcv::DataType dtype        = []
    {
        if constexpr (std::is_same_v<T, float>)
        {
            return nvcv::TYPE_F32;
        }
        else if constexpr (std::is_same_v<T, __half>)
        {
            return nvcv::TYPE_F16;
        }
        else
        {
            return nvcv::TYPE_U8;
        }
    }();

    nvcv::Tensor srcI(
        {
            {numImages, height, width, srcChannels},
            "NHWC"
    },
        dtype);
    nvcv::Tensor dstI(
        {
            {numImages, height, width, dstChannels},
            "NHWC"
    },
        dtype);
    nvcv::Tensor srcP(
        {
            {numImages, srcChannels, height, width},
            "NCHW"
    },
        dtype);
    nvcv::Tensor dstP(
        {
            {numImages, dstChannels, height, width},
            "NCHW"
    },
        dtype);

    auto srcIData = srcI.exportData<nvcv::TensorDataStridedCuda>();
    auto dstIData = dstI.exportData<nvcv::TensorDataStridedCuda>();
    auto srcPData = srcP.exportData<nvcv::TensorDataStridedCuda>();
    auto dstPData = dstP.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(srcIData && dstIData && srcPData && dstPData);

    auto srcIAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcIData);
    auto dstIAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstIData);
    auto srcPAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcPData);
    auto dstPAcc = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstPData);
    ASSERT_TRUE(srcIAcc && dstIAcc && srcPAcc && dstPAcc);

    const auto srcHwcBytes
        = GenerateCvtColorPlanarParitySource<T>(width, height, numImages, srcChannels, code, srcRGBA, srcBGR);
    const size_t sampleBytes = static_cast<size_t>(height) * srcRowStride;
    for (int i = 0; i < numImages; ++i)
    {
        const auto           sampleStart = srcHwcBytes.begin() + static_cast<ptrdiff_t>(i * sampleBytes);
        std::vector<uint8_t> hwc(sampleStart, sampleStart + static_cast<ptrdiff_t>(sampleBytes));

        test::planar::UploadInterleavedSample(*srcIAcc, i, hwc, width, height, srcRowStride);
        test::planar::UploadPlanarSample(*srcPAcc, i,
                                         test::planar::DeinterleaveToPlanes(hwc, width, height, srcChannels, elemSize),
                                         width, height, srcChannels, elemSize);
    }

    cvcuda::CvtColor op;
    EXPECT_NO_THROW(op(stream, srcI, dstI, code));
    EXPECT_NO_THROW(op(stream, srcP, dstP, code));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        auto gpuInter    = test::planar::DownloadInterleavedSample(*dstIAcc, i, width, height, dstRowStride);
        auto planesOut   = test::planar::DownloadPlanarSample(*dstPAcc, i, width, height, dstChannels, elemSize);
        auto planarInter = test::planar::InterleaveFromPlanes(planesOut, width, height, dstChannels, elemSize);

        if constexpr (std::is_same_v<T, float>)
        {
            ASSERT_EQ(gpuInter.size(), planarInter.size());
            ASSERT_EQ(0, gpuInter.size() % sizeof(float));
            const auto *gpuValues    = reinterpret_cast<const float *>(gpuInter.data());
            const auto *planarValues = reinterpret_cast<const float *>(planarInter.data());
            for (size_t j = 0; j < gpuInter.size() / sizeof(float); ++j)
            {
                EXPECT_NEAR(gpuValues[j], planarValues[j], 1e-6f) << "element " << j;
            }
        }
        else
        {
            EXPECT_EQ(gpuInter, planarInter);
        }
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

template<typename T>
static void RunCvtColorVarShapePlanarParity(int width, int height, int numImages, nvcv::ImageFormat planarSrcFmt,
                                            nvcv::ImageFormat interleavedSrcFmt, nvcv::ImageFormat planarDstFmt,
                                            nvcv::ImageFormat interleavedDstFmt, NVCVColorConversionCode code,
                                            bool srcRGBA, bool srcBGR)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    const int srcChannels  = planarSrcFmt.numChannels();
    const int dstChannels  = planarDstFmt.numChannels();
    const int elemSize     = sizeof(T);
    const int srcRowStride = width * srcChannels * elemSize;
    const int dstRowStride = width * dstChannels * elemSize;

    std::vector<nvcv::Image> srcI;
    std::vector<nvcv::Image> dstI;
    std::vector<nvcv::Image> srcP;
    std::vector<nvcv::Image> dstP;
    for (int i = 0; i < numImages; ++i)
    {
        srcI.emplace_back(nvcv::Size2D{width, height}, interleavedSrcFmt);
        dstI.emplace_back(nvcv::Size2D{width, height}, interleavedDstFmt);
        srcP.emplace_back(nvcv::Size2D{width, height}, planarSrcFmt);
        dstP.emplace_back(nvcv::Size2D{width, height}, planarDstFmt);
    }

    nvcv::ImageBatchVarShape batchSrcI(numImages);
    nvcv::ImageBatchVarShape batchDstI(numImages);
    nvcv::ImageBatchVarShape batchSrcP(numImages);
    nvcv::ImageBatchVarShape batchDstP(numImages);
    batchSrcI.pushBack(srcI.begin(), srcI.end());
    batchDstI.pushBack(dstI.begin(), dstI.end());
    batchSrcP.pushBack(srcP.begin(), srcP.end());
    batchDstP.pushBack(dstP.begin(), dstP.end());

    const auto srcHwcBytes
        = GenerateCvtColorPlanarParitySource<T>(width, height, numImages, srcChannels, code, srcRGBA, srcBGR);
    const size_t sampleBytes = static_cast<size_t>(height) * srcRowStride;
    for (int i = 0; i < numImages; ++i)
    {
        const auto           sampleStart = srcHwcBytes.begin() + static_cast<ptrdiff_t>(i * sampleBytes);
        std::vector<uint8_t> hwc(sampleStart, sampleStart + static_cast<ptrdiff_t>(sampleBytes));

        auto idata = srcI[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(idata->plane(0).basePtr, idata->plane(0).rowStride, hwc.data(),
                                            srcRowStride, srcRowStride, height, cudaMemcpyHostToDevice));

        auto      planes     = test::planar::DeinterleaveToPlanes(hwc, width, height, srcChannels, elemSize);
        auto      pdata      = srcP[i].exportData<nvcv::ImageDataStridedCuda>();
        const int planeBytes = width * height * elemSize;
        ASSERT_EQ(pdata->numPlanes(), srcChannels);
        for (int c = 0; c < srcChannels; ++c)
        {
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy2D(pdata->plane(c).basePtr, pdata->plane(c).rowStride, planes.data() + c * planeBytes,
                                   width * elemSize, width * elemSize, height, cudaMemcpyHostToDevice));
        }
    }

    cvcuda::CvtColor op;
    EXPECT_NO_THROW(op(stream, batchSrcI, batchDstI, code));
    EXPECT_NO_THROW(op(stream, batchSrcP, batchDstP, code));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    const int dstPlaneBytes = width * height * elemSize;
    for (int i = 0; i < numImages; ++i)
    {
        SCOPED_TRACE(i);
        std::vector<uint8_t> gpuInter(height * dstRowStride);
        auto                 idata = dstI[i].exportData<nvcv::ImageDataStridedCuda>();
        EXPECT_EQ(cudaSuccess, cudaMemcpy2D(gpuInter.data(), dstRowStride, idata->plane(0).basePtr,
                                            idata->plane(0).rowStride, dstRowStride, height, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> planesOut(width * height * dstChannels * elemSize);
        auto                 pdata = dstP[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_EQ(pdata->numPlanes(), dstChannels);
        for (int c = 0; c < dstChannels; ++c)
        {
            EXPECT_EQ(cudaSuccess,
                      cudaMemcpy2D(planesOut.data() + c * dstPlaneBytes, width * elemSize, pdata->plane(c).basePtr,
                                   pdata->plane(c).rowStride, width * elemSize, height, cudaMemcpyDeviceToHost));
        }
        auto planarInter = test::planar::InterleaveFromPlanes(planesOut, width, height, dstChannels, elemSize);

        EXPECT_EQ(gpuInter, planarInter);
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// clang-format off

NVCV_TEST_SUITE_P(OpCvtColorPlanarTensor,
test::ValueList<int, int, int, int, int, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, SrcC, DstC, Conversion Code,     SrcRGBA, SrcBGR
    { 31, 23, 2,    3,    3,  NVCV_COLOR_RGB2BGR,    false,  false},
    { 29, 17, 1,    3,    4, NVCV_COLOR_RGB2RGBA,    false,  false},
    { 33, 19, 2,    4,    3, NVCV_COLOR_RGBA2RGB,     true,  false},
    { 27, 25, 2,    3,    1, NVCV_COLOR_RGB2GRAY,    false,  false},
    { 35, 21, 1,    1,    3, NVCV_COLOR_GRAY2RGB,    false,  false},
    { 23, 31, 2,    3,    3,  NVCV_COLOR_RGB2HSV,    false,  false},
    { 25, 29, 1,    3,    3,  NVCV_COLOR_HSV2RGB,    false,  false},
    { 29, 25, 2,    3,    3,  NVCV_COLOR_BGR2Lab,    false,   true},
    { 31, 27, 2,    3,    3,  NVCV_COLOR_RGB2Lab,    false,  false},
    { 35, 23, 1,    3,    3,  NVCV_COLOR_Lab2BGR,    false,  false},
    { 33, 25, 1,    3,    3,  NVCV_COLOR_Lab2RGB,    false,  false},
    { 37, 21, 2,    3,    3,  NVCV_COLOR_LBGR2Lab,   false,   true},
    { 39, 19, 1,    3,    3,  NVCV_COLOR_LRGB2Lab,   false,  false},
    { 41, 17, 2,    3,    3,  NVCV_COLOR_Lab2LBGR,   false,  false},
    { 43, 15, 1,    3,    3,  NVCV_COLOR_Lab2LRGB,   false,  false},
    { 37, 27, 2,    3,    3,  NVCV_COLOR_RGB2YUV,    false,  false},
    { 39, 23, 1,    3,    3,  NVCV_COLOR_YUV2RGB,    false,  false},
});

NVCV_TEST_SUITE_P(OpCvtColorPlanarTensorFloat,
test::ValueList<int, int, int, int, int, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, SrcC, DstC, Conversion Code,  SrcRGBA, SrcBGR
    { 21, 15, 2,    3,    1, NVCV_COLOR_RGB2GRAY, false, false},
    { 23, 17, 1,    3,    3,  NVCV_COLOR_RGB2YUV, false, false},
    { 25, 19, 2,    3,    3,  NVCV_COLOR_YUV2RGB, false, false},
    { 27, 21, 1,    3,    3,  NVCV_COLOR_RGB2HSV, false, false},
    { 29, 23, 2,    3,    3,  NVCV_COLOR_HSV2RGB, false, false},
    { 29, 27, 2,    3,    3,  NVCV_COLOR_BGR2Lab, false,  true},
    { 31, 25, 1,    3,    3,  NVCV_COLOR_RGB2Lab, false, false},
    { 35, 29, 1,    3,    3,  NVCV_COLOR_Lab2BGR, false, false},
    { 33, 27, 2,    3,    3,  NVCV_COLOR_Lab2RGB, false, false},
    { 37, 31, 2,    3,    3,  NVCV_COLOR_LBGR2Lab, false, true},
    { 39, 33, 1,    3,    3,  NVCV_COLOR_LRGB2Lab, false, false},
    { 41, 35, 2,    3,    3,  NVCV_COLOR_Lab2LBGR, false, false},
    { 43, 37, 1,    3,    3,  NVCV_COLOR_Lab2LRGB, false, false},
    { 29, 17, 2,    3,    4,  NVCV_COLOR_RGB2RGBA,  false, false},
});

NVCV_TEST_SUITE_P(OpCvtColorPlanarTensorHalf,
test::ValueList<int, int, int, int, int, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, SrcC, DstC, Conversion Code,  SrcRGBA, SrcBGR
    { 29, 27, 2,    3,    3,  NVCV_COLOR_BGR2Lab, false,  true},
    { 31, 25, 1,    3,    3,  NVCV_COLOR_RGB2Lab, false, false},
    { 35, 29, 1,    3,    3,  NVCV_COLOR_Lab2BGR, false, false},
    { 33, 27, 2,    3,    3,  NVCV_COLOR_Lab2RGB, false, false},
    { 37, 31, 2,    3,    3,  NVCV_COLOR_LBGR2Lab, false, true},
    { 39, 33, 1,    3,    3,  NVCV_COLOR_LRGB2Lab, false, false},
    { 41, 35, 2,    3,    3,  NVCV_COLOR_Lab2LBGR, false, false},
    { 43, 37, 1,    3,    3,  NVCV_COLOR_Lab2LRGB, false, false},
    { 31, 25, 2,    3,    4,  NVCV_COLOR_RGB2RGBA, false, false},
});

NVCV_TEST_SUITE_P(OpCvtColorPlanarVarShape,
test::ValueList<int, int, int, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, Planar Src,       Interleaved Src, Planar Dst,        Interleaved Dst, Conversion Code,   SrcRGBA, SrcBGR
    { 31, 23, 2,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,  nvcv::FMT_RGBA8p, nvcv::FMT_RGBA8, NVCV_COLOR_RGB2RGBA,  false,  false},
    { 29, 17, 1, nvcv::FMT_RGBA8p, nvcv::FMT_RGBA8,   nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_RGBA2RGB,   true,  false},
    { 33, 21, 2,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_RGB2BGR,   false, false},
    { 35, 19, 2,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_RGB2HSV,   false, false},
    { 37, 23, 1,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_HSV2RGB,   false, false},
    { 37, 29, 2,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_LAB8p,  nvcv::FMT_LAB8, NVCV_COLOR_BGR2Lab,   false, true },
    { 39, 27, 2,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_LAB8p,  nvcv::FMT_LAB8, NVCV_COLOR_RGB2Lab,   false, false},
    { 43, 27, 1,  nvcv::FMT_LAB8p,  nvcv::FMT_LAB8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_Lab2BGR,   false, false},
    { 41, 25, 1,  nvcv::FMT_LAB8p,  nvcv::FMT_LAB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_Lab2RGB,   false, false},
    { 45, 23, 2,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_LAB8p,  nvcv::FMT_LAB8, NVCV_COLOR_LBGR2Lab,  false, true },
    { 47, 21, 1,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_LAB8p,  nvcv::FMT_LAB8, NVCV_COLOR_LRGB2Lab,  false, false},
    { 49, 19, 2,  nvcv::FMT_LAB8p,  nvcv::FMT_LAB8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_Lab2LBGR,  false, false},
    { 51, 17, 1,  nvcv::FMT_LAB8p,  nvcv::FMT_LAB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_Lab2LRGB,  false, false},
    { 39, 25, 2,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_BGR2HSV_FULL, false, true},
    { 41, 27, 1,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_HSV2BGR_FULL, false, true},
    { 43, 29, 2,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_RGB2YUV,   false, false},
    { 45, 31, 1,  nvcv::FMT_RGB8p,  nvcv::FMT_RGB8,    nvcv::FMT_RGB8p,  nvcv::FMT_RGB8, NVCV_COLOR_YUV2RGB,   false, false},
    { 47, 33, 2,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_BGR2YUV,   false, true},
    { 49, 35, 1,  nvcv::FMT_BGR8p,  nvcv::FMT_BGR8,    nvcv::FMT_BGR8p,  nvcv::FMT_BGR8, NVCV_COLOR_YUV2BGR,   false, true},
});

NVCV_TEST_SUITE_P(OpCvtColorPlanarVarShapeFloat,
test::ValueList<int, int, int, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, Planar Src,          Interleaved Src,    Planar Dst,          Interleaved Dst, Conversion Code,      SrcRGBA, SrcBGR
    { 23, 17, 2, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_RGB2HSV,      false, false},
    { 25, 19, 1, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_HSV2RGB,      false, false},
    { 25, 21, 1, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, NVCV_COLOR_BGR2Lab,      false, true },
    { 27, 23, 2, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, NVCV_COLOR_RGB2Lab,      false, false},
    { 31, 23, 2, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, NVCV_COLOR_Lab2BGR,      false, false},
    { 29, 21, 1, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_Lab2RGB,      false, false},
    { 33, 25, 1, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, NVCV_COLOR_LBGR2Lab,     false, true },
    { 35, 27, 2, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, NVCV_COLOR_LRGB2Lab,     false, false},
    { 37, 29, 1, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, NVCV_COLOR_Lab2LBGR,     false, false},
    { 39, 31, 2, nvcv::FMT_LABf32p,  nvcv::FMT_LABf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_Lab2LRGB,     false, false},
    { 27, 21, 2, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, NVCV_COLOR_BGR2HSV_FULL, false, true },
    { 29, 23, 1, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, nvcv::FMT_BGRf32p,  nvcv::FMT_BGRf32, NVCV_COLOR_HSV2BGR_FULL, false, true },
    { 31, 25, 2, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_RGB2YUV,      false, false},
    { 33, 27, 1, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, NVCV_COLOR_YUV2RGB,      false, false},
    { 35, 29, 2, nvcv::FMT_RGBf32p,  nvcv::FMT_RGBf32, nvcv::FMT_RGBAf32p, nvcv::FMT_RGBAf32, NVCV_COLOR_RGB2RGBA,    false, false},
});

// F16 mirror of the float planar parity rows, plus an alpha-adding pair (newly supported for F16).
NVCV_TEST_SUITE_P(OpCvtColorPlanarVarShapeHalf,
test::ValueList<int, int, int, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, nvcv::ImageFormat, NVCVColorConversionCode, bool, bool>
{
    //  W,  H,  N, Planar Src,          Interleaved Src,    Planar Dst,          Interleaved Dst, Conversion Code,      SrcRGBA, SrcBGR
    { 23, 17, 2, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_RGB2HSV,      false, false},
    { 25, 19, 1, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_HSV2RGB,      false, false},
    { 25, 21, 1, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, NVCV_COLOR_BGR2Lab,      false, true },
    { 27, 23, 2, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, NVCV_COLOR_RGB2Lab,      false, false},
    { 31, 23, 2, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, NVCV_COLOR_Lab2BGR,      false, false},
    { 29, 21, 1, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_Lab2RGB,      false, false},
    { 33, 25, 1, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, NVCV_COLOR_LBGR2Lab,     false, true },
    { 35, 27, 2, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, NVCV_COLOR_LRGB2Lab,     false, false},
    { 37, 29, 1, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, NVCV_COLOR_Lab2LBGR,     false, false},
    { 39, 31, 2, nvcv::FMT_LABf16p,  nvcv::FMT_LABf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_Lab2LRGB,     false, false},
    { 27, 21, 2, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, NVCV_COLOR_BGR2HSV_FULL, false, true },
    { 29, 23, 1, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, nvcv::FMT_BGRf16p,  nvcv::FMT_BGRf16, NVCV_COLOR_HSV2BGR_FULL, false, true },
    { 31, 25, 2, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_RGB2YUV,      false, false},
    { 33, 27, 1, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, NVCV_COLOR_YUV2RGB,      false, false},
    { 35, 29, 2, nvcv::FMT_RGBf16p,  nvcv::FMT_RGBf16, nvcv::FMT_RGBAf16p, nvcv::FMT_RGBAf16, NVCV_COLOR_RGB2RGBA,    false, false},
    { 37, 31, 1, nvcv::FMT_RGBAf16p, nvcv::FMT_RGBAf16, nvcv::FMT_RGBf16p, nvcv::FMT_RGBf16, NVCV_COLOR_RGBA2RGB,     true,  false},
});

// clang-format on

TEST_P(OpCvtColorPlanarTensor, tensor_matches_interleaved_u8)
{
    RunCvtColorTensorPlanarParity<uint8_t>(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(),
                                           GetParamValue<3>(), GetParamValue<4>(), GetParamValue<5>(),
                                           GetParamValue<6>(), GetParamValue<7>());
}

TEST_P(OpCvtColorPlanarTensorFloat, tensor_matches_interleaved_f32)
{
    RunCvtColorTensorPlanarParity<float>(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(), GetParamValue<3>(),
                                         GetParamValue<4>(), GetParamValue<5>(), GetParamValue<6>(),
                                         GetParamValue<7>());
}

TEST_P(OpCvtColorPlanarTensorHalf, tensor_matches_interleaved_f16)
{
    RunCvtColorTensorPlanarParity<__half>(GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(),
                                          GetParamValue<3>(), GetParamValue<4>(), GetParamValue<5>(),
                                          GetParamValue<6>(), GetParamValue<7>());
}

TEST_P(OpCvtColorPlanarVarShape, varshape_matches_interleaved)
{
    RunCvtColorVarShapePlanarParity<uint8_t>(
        GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(), GetParamValue<3>(), GetParamValue<4>(),
        GetParamValue<5>(), GetParamValue<6>(), GetParamValue<7>(), GetParamValue<8>(), GetParamValue<9>());
}

TEST_P(OpCvtColorPlanarVarShapeFloat, varshape_matches_interleaved)
{
    RunCvtColorVarShapePlanarParity<float>(
        GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(), GetParamValue<3>(), GetParamValue<4>(),
        GetParamValue<5>(), GetParamValue<6>(), GetParamValue<7>(), GetParamValue<8>(), GetParamValue<9>());
}

TEST_P(OpCvtColorPlanarVarShapeHalf, varshape_matches_interleaved)
{
    RunCvtColorVarShapePlanarParity<__half>(
        GetParamValue<0>(), GetParamValue<1>(), GetParamValue<2>(), GetParamValue<3>(), GetParamValue<4>(),
        GetParamValue<5>(), GetParamValue<6>(), GetParamValue<7>(), GetParamValue<8>(), GetParamValue<9>());
}

//--------------------------------------------------------------------------------------------------------------------//

#define VEC_EXPECT_NEAR(vec1, vec2, delta, dtype)                                                                    \
    ASSERT_EQ(vec1.size(), vec2.size());                                                                             \
    for (std::size_t idx = 0; idx < vec1.size() / sizeof(dtype); ++idx)                                              \
    {                                                                                                                \
        EXPECT_NEAR(reinterpret_cast<dtype *>(vec1.data())[idx], reinterpret_cast<dtype *>(vec2.data())[idx], delta) \
            << "At index " << idx;                                                                                   \
    }

// clang-format off

NVCV_TEST_SUITE_P(OpCvtColor_circular,
test::ValueList<int, int, int, NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode, NVCVColorConversionCode, double>
{
    //  W,   H,  N,  Input Format,               Output Format,               Convert Code (-->),       Convert Code (<--),   maxDiff
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBA8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGRS8,    NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGBS8,    NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS8,    NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS8,    NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    {  77, 112,  3,  NVCV_IMAGE_FORMAT_RGBS8,    NVCV_IMAGE_FORMAT_BGRS8,    NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS8,   NVCV_IMAGE_FORMAT_BGRAS8,   NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGR16,    NVCV_IMAGE_FORMAT_RGBA16,   NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGB16,    NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBA16,   NVCV_IMAGE_FORMAT_BGRA16,   NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    {  77, 110,  3,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_IMAGE_FORMAT_BGRS16,   NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS16,   NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS16,   NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS16,  NVCV_IMAGE_FORMAT_BGRAS16,  NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_RGBf16,   NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    // F16 alpha add/drop round trips: the source values are copied bit-exactly (the inserted
    // alpha = 1.0 is dropped on the way back).
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRf16,   NVCV_IMAGE_FORMAT_RGBAf16,  NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBf16,   NVCV_IMAGE_FORMAT_BGRAf16,  NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    {  88, 110,  3,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_BGRS32,   NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRS32,   NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBS32,   NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAS32,  NVCV_IMAGE_FORMAT_BGRAS32,  NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    { 176, 113,  1,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    {  77, 177,  3,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    { 336, 432,  2,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  77, 212,  3,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  33,  55,  4,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    { 123, 321,  5,  NVCV_IMAGE_FORMAT_RGBAf64,  NVCV_IMAGE_FORMAT_BGRAf64,  NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    {  23,  21, 63,  NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_GRAY2BGR,      NVCV_COLOR_BGR2GRAY,      0.0},
    { 402, 202,  5,  NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_GRAY2RGB,      NVCV_COLOR_RGB2GRAY,      0.0},
    {  32,  21,  4,  NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_GRAY2BGR,      NVCV_COLOR_BGR2GRAY,      0.0},
    {  54,  66,  5,  NVCV_IMAGE_FORMAT_Y16,      NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_GRAY2RGB,      NVCV_COLOR_RGB2GRAY,      0.0},
    {  64,  21,  3,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_GRAY2BGR,      NVCV_COLOR_BGR2GRAY,     1E-4},
    {  121, 66,  5,  NVCV_IMAGE_FORMAT_Yf32,     NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_GRAY2RGB,      NVCV_COLOR_RGB2GRAY,     1E-4},
    { 129,  61,  4,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_BGR2BGRA,      NVCV_COLOR_BGRA2BGR,      0.0},
    {  55, 110,  3,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_BGR2RGB,       NVCV_COLOR_RGB2BGR,       0.0},
    {  63,  31,  3,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_RGB2RGBA,      NVCV_COLOR_RGBA2RGB,      0.0},
    {  42, 111,  2,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_COLOR_BGR2RGBA,      NVCV_COLOR_RGBA2BGR,      0.0},
    {  21,  72,  2,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_RGB2BGRA,      NVCV_COLOR_BGRA2RGB,      0.0},
    {  23,  31,  3,  NVCV_IMAGE_FORMAT_RGBAf32,  NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_RGBA2BGRA,     NVCV_COLOR_BGRA2RGBA,     0.0},
    // Codes 9 to 39 are not implemented
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV,       NVCV_COLOR_HSV2BGR,       5.0},
    { 366,  14,  5,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV,       NVCV_COLOR_HSV2RGB,       5.0},
    {  55, 257,  4,  NVCV_IMAGE_FORMAT_BGRf32,   NVCV_IMAGE_FORMAT_HSVf32,   NVCV_COLOR_BGR2HSV,       NVCV_COLOR_HSV2BGR,      1E-2},
    { 366,  14,  5,  NVCV_IMAGE_FORMAT_RGBf32,   NVCV_IMAGE_FORMAT_HSVf32,   NVCV_COLOR_RGB2HSV,       NVCV_COLOR_HSV2RGB,      1E-2},
    // Codes 42 to 53 except 44 to 45, 58 to 65, and 68 to 69 are not implemented.
    { 112, 157,  4,  NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV_FULL,  NVCV_COLOR_HSV2BGR_FULL,  8.0},
    { 333,  13,  3,  NVCV_IMAGE_FORMAT_RGB8,     NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_RGB2HSV_FULL,  NVCV_COLOR_HSV2RGB_FULL,  8.0},
    // Codes 72 to 73, 76 to 77, and 80 to 81 are not implemented.
    { 133,  22,  2,  NVCV_IMAGE_FORMAT_YUV8,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR,       NVCV_COLOR_BGR2YUV,     128.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUV8,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB,       NVCV_COLOR_RGB2YUV,     128.0},
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_YUV16,    NVCV_IMAGE_FORMAT_BGR16,    NVCV_COLOR_YUV2RGB,       NVCV_COLOR_RGB2YUV,   32768.0},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUV16,    NVCV_IMAGE_FORMAT_RGB16,    NVCV_COLOR_YUV2RGB,       NVCV_COLOR_RGB2YUV,   32768.0},
    { 133,  21,  3,  NVCV_IMAGE_FORMAT_YUVf32,   NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_YUV2RGB,       NVCV_COLOR_RGB2YUV,      1E-2},
    { 123,  21,  3,  NVCV_IMAGE_FORMAT_YUVf32,   NVCV_IMAGE_FORMAT_RGBf32,   NVCV_COLOR_YUV2RGB,       NVCV_COLOR_RGB2YUV,      1E-2},
    // Codes 86 to 89 are not implemented
    // Codes 90 to 147 dealing with subsampled planes (NV12, etc. formats) are postponed (see comment below)
    //     Codes 109, 110, 113, 114 dealing with VYUY format are not implemented
    //     Codes 135 to 139 dealing edge-aware demosaicing are not implemented

    // NV12, ... makes tensors raise an error:
    // "NVCV_ERROR_NOT_IMPLEMENTED: Batch image format must not have subsampled planes, but it is: X"
    { 120,  20,  2,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_NV12,  NVCV_COLOR_RGB2YUV_NV12,   128.0},
    { 100,  40,  3,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_NV12,  NVCV_COLOR_BGR2YUV_NV12,   128.0},
    {  80, 120,  4,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_NV12, NVCV_COLOR_RGBA2YUV_NV12,  128.0},
    {  60,  60,  5,  NVCV_IMAGE_FORMAT_NV12,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_NV12, NVCV_COLOR_BGRA2YUV_NV12,  128.0},
    { 140,  80,  6,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_NV21,  NVCV_COLOR_RGB2YUV_NV21,   128.0},
    { 160,  60,  5,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR_NV21,  NVCV_COLOR_BGR2YUV_NV21,   128.0},
    {  60, 100,  4,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_RGBA8,    NVCV_COLOR_YUV2RGBA_NV21, NVCV_COLOR_RGBA2YUV_NV21,  128.0},
    {  80,  80,  3,  NVCV_IMAGE_FORMAT_NV21,     NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGRA_NV21, NVCV_COLOR_BGRA2YUV_NV21,  128.0},
/*
    { 120,  40,  2,  NVCV_IMAGE_FORMAT_UYVY,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_UYVY,  NVCV_COLOR_RGB2YUV,        128.0},
    { 120,  40,  2,  NVCV_IMAGE_FORMAT_YUYV,     NVCV_IMAGE_FORMAT_RGB8,     NVCV_COLOR_YUV2RGB_YUYV,  NVCV_COLOR_RGB2YUV,        128.0},
*/

});

// clang-format on

TEST_P(OpCvtColor_circular, varshape_correct_output)
{
    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    int width   = GetParamValue<0>();
    int height  = GetParamValue<1>();
    int batches = GetParamValue<2>();

    nvcv::ImageFormat srcFormat{GetParamValue<3>()};
    nvcv::ImageFormat dstFormat{GetParamValue<4>()};

    // clang-format off
    // Waive the formats that have subsampled planes.
    if (srcFormat.chromaSubsampling() != nvcv::ChromaSubsampling::CSS_444 ||
        dstFormat.chromaSubsampling() != nvcv::ChromaSubsampling::CSS_444)
    {
        GTEST_SKIP() << "Waived the formats that have subsampled planes for OpCvtColor varshape test";
    }
    // clang-format on

    NVCVDataType nvcvDataType;
    ASSERT_EQ(NVCV_SUCCESS, nvcvImageFormatGetPlaneDataType(static_cast<NVCVImageFormat>(srcFormat), 0, &nvcvDataType));

    NVCVColorConversionCode src2dstCode{GetParamValue<5>()};
    NVCVColorConversionCode dst2srcCode{GetParamValue<6>()};

    double maxDiff{GetParamValue<7>()};

    // Create input varshape
    std::default_random_engine    rng; // NOSONAR: test data only.
    std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
    std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));

    std::vector<nvcv::Image> imgSrc;

    std::vector<std::vector<uint8_t>> srcVec(batches);
    std::vector<int>                  srcVecRowStride(batches);

    for (int i = 0; i < batches; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, srcFormat);

        int srcRowStride   = imgSrc[i].size().w * srcFormat.planePixelStrideBytes(0);
        srcVecRowStride[i] = srcRowStride;

        std::uniform_int_distribution<uint8_t> udist(0, 255);

        srcVec[i].resize(imgSrc[i].size().h * srcRowStride);
        switch (nvcvDataType)
        {
        case NVCV_DATA_TYPE_F32:
        case NVCV_DATA_TYPE_2F32:
        case NVCV_DATA_TYPE_3F32:
        case NVCV_DATA_TYPE_4F32:
            generateRandVec(reinterpret_cast<float *>(srcVec[i].data()), srcVec[i].size() / sizeof(float), rng);
            break;
        default:
            generateRandVec(srcVec[i].data(), srcVec[i].size(), rng);
            break;
        }

        auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);

        // Copy input data to the GPU
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy2DAsync(imgData->plane(0).basePtr, imgData->plane(0).rowStride, srcVec[i].data(),
                                    srcRowStride, srcRowStride, imgSrc[i].size().h, cudaMemcpyHostToDevice, stream));
    }

    nvcv::ImageBatchVarShape batchSrc(batches);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    // Create output varshape
    std::vector<nvcv::Image> imgDst;

    for (int i = 0; i < batches; ++i)
    {
        imgDst.emplace_back(imgSrc[i].size(), dstFormat);
    }

    nvcv::ImageBatchVarShape batchDst(batches);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    // run operator
    cvcuda::CvtColor cvtColorOp;

    EXPECT_NO_THROW(cvtColorOp(stream, batchSrc, batchDst, src2dstCode));

    EXPECT_NO_THROW(cvtColorOp(stream, batchDst, batchSrc, dst2srcCode));

    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));

    // Check test data against gold
    for (int i = 0; i < batches; ++i)
    {
        SCOPED_TRACE(i);

        const auto imgData = imgSrc[i].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_NE(imgData, nvcv::NullOpt);
        ASSERT_EQ(imgData->numPlanes(), 1);

        std::vector<uint8_t> testVec(imgSrc[i].size().h * srcVecRowStride[i]);

        // Copy output data to Host
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(testVec.data(), srcVecRowStride[i], imgData->plane(0).basePtr,
                                            imgData->plane(0).rowStride, srcVecRowStride[i], imgSrc[i].size().h,
                                            cudaMemcpyDeviceToHost));

        switch (nvcvDataType)
        {
        case NVCV_DATA_TYPE_F32:
        case NVCV_DATA_TYPE_2F32:
        case NVCV_DATA_TYPE_3F32:
        case NVCV_DATA_TYPE_4F32:
            VEC_EXPECT_NEAR(testVec, srcVec[i], maxDiff, float);
            break;
        default:
            VEC_EXPECT_NEAR(testVec, srcVec[i], maxDiff, uint8_t);
            break;
        }

        if (srcFormat.numChannels() == 3 && dstFormat.numChannels() == 4
            && (nvcvDataType == NVCV_DATA_TYPE_3F32 || nvcvDataType == NVCV_DATA_TYPE_3F64))
        {
            const auto dstData = imgDst[i].exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(dstData, nvcv::NullOpt);

            const size_t dstRowBytes = imgDst[i].size().w * dstFormat.planePixelStrideBytes(0);
            auto         checkAlpha  = [&]<typename T>(T one)
            {
                std::vector<T> pixels(imgDst[i].size().h * dstRowBytes / sizeof(T));
                ASSERT_EQ(cudaSuccess, cudaMemcpy2D(pixels.data(), dstRowBytes, dstData->plane(0).basePtr,
                                                    dstData->plane(0).rowStride, dstRowBytes, imgDst[i].size().h,
                                                    cudaMemcpyDeviceToHost));
                for (size_t j = 3; j < pixels.size(); j += 4) EXPECT_EQ(pixels[j], one) << "At alpha index " << j;
            };

            if (nvcvDataType == NVCV_DATA_TYPE_3F32)
                checkAlpha(1.0f);
            else
                checkAlpha(1.0);
        }
    }
}

TEST(OpCvtColor_negative, create_with_null_handle)
{
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaCvtColorCreate(nullptr));
}

TEST(OpCvtColor_Negative, planar_tensor_batch_exceeds_grid_z_limit)
{
    constexpr int kBatchSize = 65536;

    nvcv::Tensor srcTensor(
        {
            {kBatchSize, 3, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_U8);
    nvcv::Tensor dstTensor(
        {
            {kBatchSize, 4, 1, 1},
            "NCHW"
    },
        nvcv::TYPE_U8);

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_RGB2RGBA); }));
}

TEST(OpCvtColor_Negative, planar_tensor_layout_mismatch)
{
    nvcv::Tensor srcTensor(
        {
            {1, 3, 8, 8},
            "NCHW"
    },
        nvcv::TYPE_U8);
    nvcv::Tensor dstTensor(
        {
            {1, 8, 8, 3},
            "NHWC"
    },
        nvcv::TYPE_U8);

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_RGB2BGR); }));
}

TEST(OpCvtColor_Negative, planar_varshape_layout_mismatch)
{
    std::vector<nvcv::Image> imgSrc;
    imgSrc.emplace_back(nvcv::Size2D{8, 8}, nvcv::FMT_RGB8p);

    nvcv::ImageBatchVarShape batchSrc(1);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    std::vector<nvcv::Image> imgDst;
    imgDst.emplace_back(nvcv::Size2D{8, 8}, nvcv::FMT_RGBA8);

    nvcv::ImageBatchVarShape batchDst(1);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { cvtColorOp(nullptr, batchSrc, batchDst, NVCV_COLOR_RGB2RGBA); }));
}

TEST(OpCvtColor_Negative, planar_varshape_channel_changing_conversions_are_rejected)
{
    std::vector<nvcv::Image> rgbImages;
    rgbImages.emplace_back(nvcv::Size2D{8, 8}, nvcv::FMT_RGB8p);
    nvcv::ImageBatchVarShape rgbBatch(1);
    rgbBatch.pushBack(rgbImages.begin(), rgbImages.end());

    std::vector<nvcv::Image> grayImages;
    grayImages.emplace_back(nvcv::Size2D{8, 8}, nvcv::FMT_U8);
    nvcv::ImageBatchVarShape grayBatch(1);
    grayBatch.pushBack(grayImages.begin(), grayImages.end());

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { cvtColorOp(nullptr, rgbBatch, grayBatch, NVCV_COLOR_RGB2GRAY); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { cvtColorOp(nullptr, grayBatch, rgbBatch, NVCV_COLOR_GRAY2RGB); }));
}

TEST(OpCvtColor_Negative, subsampled_yuv_varshape_requires_u8_output)
{
    struct TestCase
    {
        nvcv::Size2D            srcSize;
        NVCVImageFormat         srcFormat;
        nvcv::Size2D            dstSize;
        NVCVImageFormat         dstFormat;
        NVCVColorConversionCode code;
    };

    const std::array testCases{
        TestCase{{8, 12},   NVCV_IMAGE_FORMAT_Y8,  {8, 8}, NVCV_IMAGE_FORMAT_BGR16, NVCV_COLOR_YUV2BGR_NV12},
        TestCase{ {8, 8}, NVCV_IMAGE_FORMAT_UYVY,  {8, 8}, NVCV_IMAGE_FORMAT_BGR16, NVCV_COLOR_YUV2BGR_UYVY},
        TestCase{ {8, 8}, NVCV_IMAGE_FORMAT_BGR8, {8, 12},   NVCV_IMAGE_FORMAT_Y16, NVCV_COLOR_BGR2YUV_NV12},
    };

    cvcuda::CvtColor cvtColorOp;
    for (const TestCase &testCase : testCases)
    {
        SCOPED_TRACE(static_cast<int>(testCase.code));

        nvcv::Image srcImage(testCase.srcSize, nvcv::ImageFormat{testCase.srcFormat});
        nvcv::Image dstImage(testCase.dstSize, nvcv::ImageFormat{testCase.dstFormat});

        nvcv::ImageBatchVarShape srcBatch(1);
        nvcv::ImageBatchVarShape dstBatch(1);
        srcBatch.pushBack(srcImage);
        dstBatch.pushBack(dstImage);

        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { cvtColorOp(nullptr, srcBatch, dstBatch, testCase.code); }));
    }
}

TEST(OpCvtColor_regression, yuv420_to_gray_varshape_accepts_single_channel_output)
{
    nvcv::Image srcImage(nvcv::Size2D{8, 12}, nvcv::FMT_Y8);
    nvcv::Image dstImage(nvcv::Size2D{8, 8}, nvcv::FMT_Y8);

    nvcv::ImageBatchVarShape srcBatch(1);
    nvcv::ImageBatchVarShape dstBatch(1);
    srcBatch.pushBack(srcImage);
    dstBatch.pushBack(dstImage);

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    cvcuda::CvtColor cvtColorOp;
    EXPECT_NO_THROW(cvtColorOp(stream, srcBatch, dstBatch, NVCV_COLOR_YUV2GRAY_420));
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

TEST(OpCvtColorVarShape, neutral_subsampled_yuv_paths)
{
    const std::vector<nvcv::Size2D> sizes{
        {6, 4},
        {8, 8}
    };
    const nvcv::ImageFormat bgr8{NVCV_IMAGE_FORMAT_BGR8};
    const nvcv::ImageFormat bgra8{NVCV_IMAGE_FORMAT_BGRA8};
    const nvcv::ImageFormat y8{NVCV_IMAGE_FORMAT_Y8};

    auto luma = [](int x, int y, int image)
    {
        return ((x + y + image) & 1) == 0 ? uint8_t{0} : uint8_t{255};
    };
    auto storeBgra = [](std::vector<uint8_t> &dst, size_t offset, uint8_t value)
    {
        dst[offset]     = value;
        dst[offset + 1] = value;
        dst[offset + 2] = value;
        dst[offset + 3] = 255;
    };
    auto upload = [](nvcv::Image &image, const std::vector<uint8_t> &src, size_t rowBytes, int rows)
    {
        auto data = image.exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(data);
        ASSERT_EQ(data->numPlanes(), 1);
        ASSERT_EQ(src.size(), rowBytes * static_cast<size_t>(rows));
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(data->plane(0).basePtr, data->plane(0).rowStride, src.data(), rowBytes,
                                            rowBytes, rows, cudaMemcpyHostToDevice));
    };
    auto expect = [](const nvcv::Image &image, const std::vector<uint8_t> &expected, size_t rowBytes, int rows)
    {
        auto data = image.exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(data);
        ASSERT_EQ(data->numPlanes(), 1);
        ASSERT_EQ(expected.size(), rowBytes * static_cast<size_t>(rows));

        std::vector<uint8_t> actual(expected.size());
        ASSERT_EQ(cudaSuccess, cudaMemcpy2D(actual.data(), rowBytes, data->plane(0).basePtr, data->plane(0).rowStride,
                                            rowBytes, rows, cudaMemcpyDeviceToHost));
        EXPECT_EQ(expected, actual);
    };

    std::vector<nvcv::Image> bgrImages;
    std::vector<nvcv::Image> nv12Images;
    std::vector<nvcv::Image> iyuvImages;
    std::vector<nvcv::Image> nv12BgraImages;
    std::vector<nvcv::Image> iyuvBgraImages;

    std::vector<std::vector<uint8_t>> bgrSources;
    std::vector<std::vector<uint8_t>> yuv420Expected;
    std::vector<std::vector<uint8_t>> bgraExpected;

    for (size_t image = 0; image < sizes.size(); ++image)
    {
        const int  width      = sizes[image].w;
        const int  height     = sizes[image].h;
        const int  yuvHeight  = height * 3 / 2;
        const auto imageIndex = static_cast<int>(image);

        bgrImages.emplace_back(sizes[image], bgr8);
        nv12Images.emplace_back(nvcv::Size2D{width, yuvHeight}, y8);
        iyuvImages.emplace_back(nvcv::Size2D{width, yuvHeight}, y8);
        nv12BgraImages.emplace_back(sizes[image], bgra8);
        iyuvBgraImages.emplace_back(sizes[image], bgra8);

        bgrSources.emplace_back(static_cast<size_t>(width) * height * 3);
        yuv420Expected.emplace_back(static_cast<size_t>(width) * yuvHeight, 128);
        bgraExpected.emplace_back(static_cast<size_t>(width) * height * 4);

        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                const uint8_t value      = luma(x, y, imageIndex);
                const size_t  bgrOffset  = (static_cast<size_t>(y) * width + x) * 3;
                const size_t  yuvOffset  = static_cast<size_t>(y) * width + x;
                const size_t  bgraOffset = (static_cast<size_t>(y) * width + x) * 4;

                bgrSources.back()[bgrOffset]     = value;
                bgrSources.back()[bgrOffset + 1] = value;
                bgrSources.back()[bgrOffset + 2] = value;
                yuv420Expected.back()[yuvOffset] = value == 0 ? uint8_t{16} : uint8_t{235};
                storeBgra(bgraExpected.back(), bgraOffset, value);
            }
        }

        upload(bgrImages.back(), bgrSources.back(), static_cast<size_t>(width) * 3, height);
        upload(nv12Images.back(), yuv420Expected.back(), static_cast<size_t>(width), yuvHeight);
        upload(iyuvImages.back(), yuv420Expected.back(), static_cast<size_t>(width), yuvHeight);
    }

    nvcv::ImageBatchVarShape bgrBatch(2);
    nvcv::ImageBatchVarShape nv12Batch(2);
    nvcv::ImageBatchVarShape iyuvBatch(2);
    nvcv::ImageBatchVarShape nv12BgraBatch(2);
    nvcv::ImageBatchVarShape iyuvBgraBatch(2);
    bgrBatch.pushBack(bgrImages.begin(), bgrImages.end());
    nv12Batch.pushBack(nv12Images.begin(), nv12Images.end());
    iyuvBatch.pushBack(iyuvImages.begin(), iyuvImages.end());
    nv12BgraBatch.pushBack(nv12BgraImages.begin(), nv12BgraImages.end());
    iyuvBgraBatch.pushBack(iyuvBgraImages.begin(), iyuvBgraImages.end());

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    cvcuda::CvtColor op;
    EXPECT_NO_THROW(op(stream, bgrBatch, nv12Batch, NVCV_COLOR_BGR2YUV_NV12));
    EXPECT_NO_THROW(op(stream, bgrBatch, iyuvBatch, NVCV_COLOR_BGR2YUV_IYUV));
    EXPECT_NO_THROW(op(stream, nv12Batch, nv12BgraBatch, NVCV_COLOR_YUV2BGRA_NV12));
    EXPECT_NO_THROW(op(stream, iyuvBatch, iyuvBgraBatch, NVCV_COLOR_YUV2BGRA_IYUV));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    for (size_t image = 0; image < sizes.size(); ++image)
    {
        SCOPED_TRACE(image);
        const int width     = sizes[image].w;
        const int height    = sizes[image].h;
        const int yuvHeight = height * 3 / 2;
        expect(nv12Images[image], yuv420Expected[image], static_cast<size_t>(width), yuvHeight);
        expect(iyuvImages[image], yuv420Expected[image], static_cast<size_t>(width), yuvHeight);
        expect(nv12BgraImages[image], bgraExpected[image], static_cast<size_t>(width) * 4, height);
        expect(iyuvBgraImages[image], bgraExpected[image], static_cast<size_t>(width) * 4, height);
    }

    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

template<typename T>
static T TorchVisionGrayReference(float r, float g, float b)
{
    // TorchVision rounds each add_ to the input dtype; its CUDA add_ uses fused multiply-add.
    // fma with a -0 addend is exactly the singly-rounded product and cannot be contracted.
    float gray = std::fma(r, 0.2989f, -0.0f);
    if constexpr (std::is_same_v<T, __half>)
        gray = static_cast<float>(static_cast<__half>(gray));
    gray = std::fma(g, 0.587f, gray);
    if constexpr (std::is_same_v<T, __half>)
        gray = static_cast<float>(static_cast<__half>(gray));
    return static_cast<T>(std::fma(b, 0.114f, gray));
}

template<typename T>
static nvcv::DataType TorchVisionGrayDataType()
{
    if constexpr (std::is_same_v<T, uint8_t>)
        return nvcv::TYPE_U8;
    else if constexpr (std::is_same_v<T, uint16_t>)
        return nvcv::TYPE_U16;
    else if constexpr (std::is_same_v<T, __half>)
        return nvcv::TYPE_F16;
    else
        return nvcv::TYPE_F32;
}

template<typename T>
static std::vector<T> TorchVisionGrayInput(size_t size, int seed)
{
    std::vector<T> input(size);
    for (size_t i = 0; i < size; ++i)
    {
        auto value = static_cast<float>((i * 37 + seed * 71) % 257);
        // 256 does not fit in uint8_t, and converting it is undefined behavior.
        if constexpr (std::is_same_v<T, uint8_t>)
            value = std::min(value, 255.0f);
        if constexpr (std::is_same_v<T, uint16_t>)
            value *= 250;
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half>)
            value /= 251;
        input[i] = static_cast<T>(value);
    }
    return input;
}

// src points at channel 0 of one pixel; consecutive channels are stride elements apart.
template<typename T>
static void ExpectTorchVisionGray(const T *src, size_t stride, bool bgr, T actual, size_t sample, size_t pixel)
{
    const auto r        = static_cast<float>(src[(bgr ? 2 : 0) * stride]);
    const auto g        = static_cast<float>(src[stride]);
    const auto b        = static_cast<float>(src[(bgr ? 0 : 2) * stride]);
    const T    expected = TorchVisionGrayReference<T>(r, g, b);
    if constexpr (std::is_same_v<T, __half>)
        EXPECT_EQ(__half_as_ushort(expected), __half_as_ushort(actual)) << sample << ":" << pixel;
    else
        EXPECT_EQ(expected, actual) << sample << ":" << pixel;
}

static nvcv::TensorShape TorchVisionGrayShape(int count, int channels, int height, int width, bool planar, bool batched)
{
    if (batched && planar)
        return nvcv::TensorShape{
            {count, channels, height, width},
            "NCHW"
        };
    if (batched)
        return nvcv::TensorShape{
            {count, height, width, channels},
            "NHWC"
        };
    if (planar)
        return nvcv::TensorShape{
            {channels, height, width},
            "CHW"
        };
    return nvcv::TensorShape{
        {height, width, channels},
        "HWC"
    };
}

template<typename T>
static std::vector<T> DownloadTorchVisionGraySample(const nvcv::TensorDataAccessStridedImagePlanar &access, int sample,
                                                    int width, int height, int channels, bool planar)
{
    const auto bytes
        = planar ? test::planar::DownloadPlanarSample(access, sample, width, height, channels, sizeof(T))
                 : test::planar::DownloadInterleavedSample(access, sample, width, height, width * channels * sizeof(T));
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

template<typename T>
static void CheckTorchVisionGray(NVCVColorConversionCode code, int channels, bool bgr, bool planar, bool batched)
{
    constexpr int width  = 19;
    constexpr int height = 7;
    const int     count  = batched ? 2 : 1;
    nvcv::Tensor  src(TorchVisionGrayShape(count, channels, height, width, planar, batched),
                      TorchVisionGrayDataType<T>());
    nvcv::Tensor  dst(TorchVisionGrayShape(count, 1, height, width, planar, batched), TorchVisionGrayDataType<T>());
    auto          srcData = src.exportData<nvcv::TensorDataStridedCuda>();
    auto          dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
    auto          srcAcc  = nvcv::TensorDataAccessStridedImagePlanar::Create(*srcData);
    auto          dstAcc  = nvcv::TensorDataAccessStridedImagePlanar::Create(*dstData);
    ASSERT_TRUE(srcAcc && dstAcc);
    for (int n = 0; n < count; ++n)
    {
        const auto           input = TorchVisionGrayInput<T>(width * height * channels, n);
        std::vector<uint8_t> bytes(input.size() * sizeof(T));
        std::memcpy(bytes.data(), input.data(), bytes.size());
        if (planar)
            test::planar::UploadPlanarSample(
                *srcAcc, n, test::planar::DeinterleaveToPlanes(bytes, width, height, channels, sizeof(T)), width,
                height, channels, sizeof(T));
        else
            test::planar::UploadInterleavedSample(*srcAcc, n, bytes, width, height, width * channels * sizeof(T));
    }
    cvcuda::CvtColor op;
    op(nullptr, src, dst, code);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    const size_t pixels = width * height;
    for (int n = 0; n < count; ++n)
    {
        const auto input  = DownloadTorchVisionGraySample<T>(*srcAcc, n, width, height, channels, planar);
        const auto output = DownloadTorchVisionGraySample<T>(*dstAcc, n, width, height, 1, planar);
        for (size_t i = 0; i < pixels; ++i)
        {
            const T *px = planar ? &input[i] : &input[i * channels];
            ExpectTorchVisionGray(px, planar ? pixels : 1, bgr, output[i], n, i);
        }
    }
}

template<typename Dst, typename Src>
static void CopyImagePlane(Dst *dst, size_t dstStride, const Src *src, size_t srcStride, size_t rowBytes, int rows,
                           cudaMemcpyKind kind)
{
    ASSERT_EQ(cudaSuccess, cudaMemcpy2D(dst, dstStride, src, srcStride, rowBytes, rows, kind));
}

template<typename T>
static void CheckTorchVisionVarShapeGray(NVCVColorConversionCode code, nvcv::ImageFormat srcFormat,
                                         nvcv::ImageFormat dstFormat, bool bgr)
{
    const std::array<nvcv::Size2D, 2> sizes{
        {{19, 7}, {33, 11}}
    };
    const int                channels = srcFormat.numChannels();
    std::vector<nvcv::Image> srcImages;
    std::vector<nvcv::Image> dstImages;
    for (auto size : sizes)
    {
        srcImages.emplace_back(size, srcFormat);
        dstImages.emplace_back(size, dstFormat);
        const auto   input    = TorchVisionGrayInput<T>(size.w * size.h * channels, size.w);
        const size_t rowBytes = size.w * channels * sizeof(T);
        auto         data     = srcImages.back().exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(data);
        CopyImagePlane(data->plane(0).basePtr, data->plane(0).rowStride, input.data(), rowBytes, rowBytes, size.h,
                       cudaMemcpyHostToDevice);
    }
    nvcv::ImageBatchVarShape srcBatch(2);
    nvcv::ImageBatchVarShape dstBatch(2);
    srcBatch.pushBack(srcImages.begin(), srcImages.end());
    dstBatch.pushBack(dstImages.begin(), dstImages.end());
    cvcuda::CvtColor op;
    op(nullptr, srcBatch, dstBatch, code);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    for (size_t n = 0; n < sizes.size(); ++n)
    {
        const auto     size     = sizes[n];
        const size_t   rowBytes = size.w * channels * sizeof(T);
        std::vector<T> input(size.w * size.h * channels);
        std::vector<T> actual(size.w * size.h);
        auto           srcData = srcImages[n].exportData<nvcv::ImageDataStridedCuda>();
        auto           dstData = dstImages[n].exportData<nvcv::ImageDataStridedCuda>();
        ASSERT_TRUE(srcData && dstData);
        CopyImagePlane(input.data(), rowBytes, srcData->plane(0).basePtr, srcData->plane(0).rowStride, rowBytes, size.h,
                       cudaMemcpyDeviceToHost);
        CopyImagePlane(actual.data(), size.w * sizeof(T), dstData->plane(0).basePtr, dstData->plane(0).rowStride,
                       size.w * sizeof(T), size.h, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < actual.size(); ++i) ExpectTorchVisionGray(&input[i * channels], 1, bgr, actual[i], n, i);
    }
}

TEST(OpCvtColorVarShape, torchvision_gray_exact_all_types)
{
    const std::array<NVCVColorConversionCode, 4>          codes{NVCV_COLOR_RGB2GRAY_TV, NVCV_COLOR_BGR2GRAY_TV,
                                                       NVCV_COLOR_RGBA2GRAY_TV, NVCV_COLOR_BGRA2GRAY_TV};
    const std::array<std::array<nvcv::ImageFormat, 4>, 4> srcFormats{
        {
         {nvcv::FMT_RGB8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_RGB16}, nvcv::FMT_RGBf16, nvcv::FMT_RGBf32},
         {nvcv::FMT_BGR8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR16}, nvcv::FMT_BGRf16, nvcv::FMT_BGRf32},
         {nvcv::FMT_RGBA8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_RGBA16}, nvcv::FMT_RGBAf16, nvcv::FMT_RGBAf32},
         {nvcv::FMT_BGRA8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGRA16}, nvcv::FMT_BGRAf16, nvcv::FMT_BGRAf32},
         }
    };
    const std::array<nvcv::ImageFormat, 4> dstFormats{nvcv::FMT_Y8, nvcv::FMT_Y16,
                                                      nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Yf16},
                                                      nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Yf32}};
    for (size_t k = 0; k < codes.size(); ++k)
    {
        SCOPED_TRACE(k);
        const bool bgr = k % 2;
        CheckTorchVisionVarShapeGray<uint8_t>(codes[k], srcFormats[k][0], dstFormats[0], bgr);
        CheckTorchVisionVarShapeGray<uint16_t>(codes[k], srcFormats[k][1], dstFormats[1], bgr);
        CheckTorchVisionVarShapeGray<__half>(codes[k], srcFormats[k][2], dstFormats[2], bgr);
        CheckTorchVisionVarShapeGray<float>(codes[k], srcFormats[k][3], dstFormats[3], bgr);
    }
}

TEST(OpCvtColor, torchvision_gray_exact_all_types_layouts)
{
    const std::array<NVCVColorConversionCode, 4> codes{NVCV_COLOR_RGB2GRAY_TV, NVCV_COLOR_BGR2GRAY_TV,
                                                       NVCV_COLOR_RGBA2GRAY_TV, NVCV_COLOR_BGRA2GRAY_TV};
    for (size_t k = 0; k < codes.size(); ++k)
        for (bool planar : {false, true})
            for (bool batched : {false, true})
            {
                SCOPED_TRACE(k);
                SCOPED_TRACE(planar);
                SCOPED_TRACE(batched);
                const int  channels = k >= 2 ? 4 : 3;
                const bool bgr      = k % 2;
                CheckTorchVisionGray<uint8_t>(codes[k], channels, bgr, planar, batched);
                CheckTorchVisionGray<uint16_t>(codes[k], channels, bgr, planar, batched);
                CheckTorchVisionGray<__half>(codes[k], channels, bgr, planar, batched);
                CheckTorchVisionGray<float>(codes[k], channels, bgr, planar, batched);
            }
}

// Non-square sizes catch chroma offsets computed from the wrong dimension; square images hide them.
TEST(OpCvtColorVarShape, non_square_planar_yuv420_matches_reference)
{
    const std::vector<nvcv::Size2D> sizes{
        {64,   96},
        {96,   64},
        {32, 1024}
    };
    const nvcv::ImageFormat y8{NVCV_IMAGE_FORMAT_Y8};

    for (auto [srcFmt, code] : {
             std::pair{NVCV_IMAGE_FORMAT_BGR8, NVCV_COLOR_BGR2YUV_I420},
             std::pair{NVCV_IMAGE_FORMAT_RGB8, NVCV_COLOR_RGB2YUV_YV12}
    })
    {
        SCOPED_TRACE(code);
        const nvcv::ImageFormat srcFormat{srcFmt};
        const bool              srcBGR = IsBGR(srcFormat.swizzle());

        std::vector<nvcv::Image>          srcImages;
        std::vector<nvcv::Image>          dstImages;
        std::vector<std::vector<uint8_t>> refVectors;
        RandEng                           randEng(0); // NOSONAR: deterministic test data, not security-sensitive.
        for (const nvcv::Size2D &size : sizes)
        {
            const size_t         numPixels = static_cast<size_t>(size.w) * size.h;
            std::vector<uint8_t> srcVector(numPixels * 3);
            refVectors.emplace_back(numPixels * 3 / 2);
            PopulateSource(srcVector, size.w, size.h, 1, 3, numPixels, false, srcBGR, code, randEng);
            ASSERT_TRUE(BuildCvtColorReference(refVectors.back(), srcVector, code, numPixels, size.w, size.h, 1, false,
                                               srcBGR, false, false));

            srcImages.emplace_back(size, srcFormat);
            dstImages.emplace_back(nvcv::Size2D{size.w, size.h * 3 / 2}, y8);
            auto srcData = srcImages.back().exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_TRUE(srcData);
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy2D(srcData->plane(0).basePtr, srcData->plane(0).rowStride, srcVector.data(), size.w * 3,
                                   size.w * 3, size.h, cudaMemcpyHostToDevice));
        }

        nvcv::ImageBatchVarShape srcBatch(static_cast<int32_t>(sizes.size()));
        nvcv::ImageBatchVarShape dstBatch(static_cast<int32_t>(sizes.size()));
        srcBatch.pushBack(srcImages.begin(), srcImages.end());
        dstBatch.pushBack(dstImages.begin(), dstImages.end());

        cvcuda::CvtColor op;
        op(nullptr, srcBatch, dstBatch, code);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

        for (size_t i = 0; i < sizes.size(); ++i)
        {
            SCOPED_TRACE(i);
            const int            w       = sizes[i].w;
            const int            h       = sizes[i].h * 3 / 2;
            auto                 dstData = dstImages[i].exportData<nvcv::ImageDataStridedCuda>();
            std::vector<uint8_t> dstVector(static_cast<size_t>(w) * h);
            ASSERT_TRUE(dstData);
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(dstVector.data(), w, dstData->plane(0).basePtr,
                                                dstData->plane(0).rowStride, w, h, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < dstVector.size(); ++j)
            {
                ASSERT_NEAR(refVectors[i][j], dstVector[j], 1) << "At index " << j;
            }
        }
    }
}

TEST(OpCvtColorVarShape, tensor_planar_gray_and_varshape_float_alpha_paths)
{
    RunCvtColorTensorPlanarParity<uint8_t>(31, 23, 2, 3, 1, NVCV_COLOR_RGB2GRAY, false, false);
    RunCvtColorTensorPlanarParity<float>(29, 21, 1, 3, 1, NVCV_COLOR_BGR2GRAY, false, true);
    RunCvtColorVarShapePlanarParity<float>(25, 17, 2, nvcv::FMT_RGBf32p, nvcv::FMT_RGBf32, nvcv::FMT_RGBAf32p,
                                           nvcv::FMT_RGBAf32, NVCV_COLOR_RGB2RGBA, false, false);
}

TEST(OpCvtColorVarShape, planar_bgr_to_gray_dtype_paths)
{
    // VarShape requires input and output to use the same interleaved/planar layout; gray has one plane,
    // so the public VarShape BGR-to-gray contract is exercised through the interleaved reference path.
    RunCvtColorVarShapeReference<uint8_t>(nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8},
                                          nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Y8}, NVCV_COLOR_BGR2GRAY, 1.0);
    RunCvtColorVarShapeReference<float>(nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGRf32},
                                        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Yf32}, NVCV_COLOR_BGR2GRAY, ERR1_4);

    // Tensor planar images retain the corresponding multi-plane BGR coverage for both scalar types.
    RunCvtColorTensorPlanarParity<uint8_t>(31, 23, 2, 3, 1, NVCV_COLOR_BGR2GRAY, false, true);
    RunCvtColorTensorPlanarParity<float>(29, 21, 1, 3, 1, NVCV_COLOR_BGR2GRAY, false, true);
}

TEST(OpCvtColor_negative, mismatch_shape)
{
    nvcv::Tensor tensorY8   = util::CreateTensor(2, 224, 224, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Y8});
    nvcv::Tensor tensorHSV8 = util::CreateTensor(2, 224, 224, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_HSV8});
    nvcv::Tensor tensorBGR8 = util::CreateTensor(5, 224, 224, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8});
    nvcv::Tensor tensorRGB8 = util::CreateTensor(2, 224, 224, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_RGB8});

    // run operator
    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&cvtColorOp, &tensorY8, &tensorBGR8]
                                { cvtColorOp(nullptr, tensorY8, tensorBGR8, NVCV_COLOR_GRAY2BGR); }));

    // reserved conversion invalid too
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&cvtColorOp, &tensorBGR8, &tensorY8]
                                { cvtColorOp(nullptr, tensorBGR8, tensorY8, NVCV_COLOR_BGR2GRAY); }));

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&cvtColorOp, &tensorHSV8, &tensorBGR8]
                                { cvtColorOp(nullptr, tensorHSV8, tensorBGR8, NVCV_COLOR_HSV2BGR); }));

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&cvtColorOp, &tensorBGR8, &tensorRGB8]
                                { cvtColorOp(nullptr, tensorBGR8, tensorRGB8, NVCV_COLOR_BGR2RGB); }));
}

TEST(OpCvtColor_negative, invalid_shape_BGR_to_YUV420xp)
{
    std::vector<nvcv::Tensor> srcTensors{util::CreateTensor(1, 7, 8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8}),
                                         util::CreateTensor(1, 8, 6, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8}),
                                         util::CreateTensor(1, 8, 8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGRf16}),
                                         util::CreateTensor(1, 16, 16, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8})};

    auto dstTensor = nvcv::Tensor(
        {
            {8, 8, 1},
            "HWC"
    },
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21}.planeDataType(0).channelType(0));

    // run operator
    cvcuda::CvtColor cvtColorOp;
    for (const auto &srcTensor : srcTensors)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&cvtColorOp, &srcTensor, &dstTensor]
                                    { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_BGR2YUV_YV12); }));
    }
}

TEST(OpCvtColor_negative, invalid_shape_YUV420xp_toBGR)
{
    std::vector<nvcv::Tensor> srcTensors{
        nvcv::Tensor({             {9, 8, 2}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({             {7, 8, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({             {9, 8, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({            {12, 8, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({             {9, 8, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21      }
        .planeDataType(0).channelType(0)),
    };
    nvcv::Tensor srcTensor_1 = util::CreateTensor(1, 8, 8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_NV21});

    // height: 8 --> 6
    nvcv::Tensor dstTensor   = util::CreateTensor(1, 8, 6, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8});
    nvcv::Tensor dstTensor_1 = util::CreateTensor(1, 8, 6, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_Y8});

    // run operator
    cvcuda::CvtColor cvtColorOp;
    for (const auto &srcTensor : srcTensors)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&cvtColorOp, &srcTensor, &dstTensor]
                                    { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_YUV2BGR_YV12); }));
    }

    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall(
                                               [&cvtColorOp, &srcTensor_1, &dstTensor_1] {
                                                   cvtColorOp(nullptr, srcTensor_1, dstTensor_1,
                                                              NVCV_COLOR_YUV2BGR_YV12);
                                               })); // incalid output channel
}

TEST(OpCvtColor_negative, invalid_shape_YUV422_to_BGR)
{
    std::vector<nvcv::Tensor> srcTensors = {
        nvcv::Tensor({          {120, 21, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_UYVY      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({          {120, 20, 2}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_UYVY      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({          {120, 24, 1}, "HWC"},
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_UYVY      }
        .planeDataType(0).channelType(0))
    };

    auto dstTensor = nvcv::Tensor(
        {
            {120, 40, 3},
            "HWC"
    },
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8}.planeDataType(0).channelType(0));

    // run operator
    cvcuda::CvtColor cvtColorOp;
    for (const auto &srcTensor : srcTensors)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&cvtColorOp, &srcTensor, &dstTensor]
                                    { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_YUV2BGR_UYVY); }));
    }
}

TEST(OpCvtColor_negative, invalid_shape_YUV422_to_BGR_invalid_out)
{
    auto srcTensor = nvcv::Tensor(
        {
            {120, 20, 1},
            "HWC"
    },
        nvcv::ImageFormat{NVCV_IMAGE_FORMAT_UYVY}.planeDataType(0).channelType(0));

    std::vector<nvcv::Tensor> dstTensors = {
        nvcv::Tensor({            {120, 20, 1}, "HWC"},
        nvcv::ImageFormat{  NVCV_IMAGE_FORMAT_BGR8      }
        .planeDataType(0).channelType(0)),
        nvcv::Tensor({            {120, 20, 3}, "HWC"},
                     nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGRf16      }
        .planeDataType(0).channelType(0))
    };

    // run operator
    cvcuda::CvtColor cvtColorOp;
    for (const auto &dstTensor : dstTensors)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&cvtColorOp, &srcTensor, &dstTensor]
                                    { cvtColorOp(nullptr, srcTensor, dstTensor, NVCV_COLOR_YUV2BGR_UYVY); }));
    }
}

#ifndef ENABLE_SANITIZER
TEST(OpCvtColor_negative, invalid_conversion_code)
{
    nvcv::Tensor srcTensor = util::CreateTensor(1, 8, 8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8});
    nvcv::Tensor dstTensor = util::CreateTensor(1, 8, 8, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_RGB8});

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&] { cvtColorOp(nullptr, srcTensor, dstTensor, static_cast<NVCVColorConversionCode>(1000000)); }));
}
#endif

#ifndef ENABLE_SANITIZER
TEST(OpCvtColor_negative, varshape_invalid_conversion_code)
{
    std::vector<nvcv::Image> imgSrc;
    imgSrc.emplace_back(nvcv::Size2D{8, 8}, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_BGR8});

    nvcv::ImageBatchVarShape batchSrc(1);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    std::vector<nvcv::Image> imgDst;
    imgDst.emplace_back(nvcv::Size2D{8, 8}, nvcv::ImageFormat{NVCV_IMAGE_FORMAT_RGB8});

    nvcv::ImageBatchVarShape batchDst(1);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall(
                  [&] { cvtColorOp(nullptr, batchSrc, batchDst, static_cast<NVCVColorConversionCode>(1000000)); }));
}
#endif

// clang-format off

NVCV_TEST_SUITE_P(OpCvtColor_negative,
test::ValueList<int, int, int, NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode>
{
    //  W,   H,  N,  Input Format,              Output Format,              Conversion Code
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2BGRA}, // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGRAf32,  NVCV_COLOR_BGR2BGRA}, // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGRA8p,   NVCV_COLOR_BGR2BGRA}, // mismatch format
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_BGR2BGRA}, // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_GRAY2BGR}, // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_GRAY2BGR}, // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_GRAY2BGR}, // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRA8,   NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_BGR2GRAY}, // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf32,  NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_BGR2GRAY}, // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2GRAY}, // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf64,  NVCV_IMAGE_FORMAT_Yf64,     NVCV_COLOR_BGR2GRAY}, // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRA8,   NVCV_IMAGE_FORMAT_YUV8,     NVCV_COLOR_BGR2YUV},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf32,  NVCV_IMAGE_FORMAT_YUV8,     NVCV_COLOR_BGR2YUV},  // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2YUV},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf64,  NVCV_IMAGE_FORMAT_YUVf64,   NVCV_COLOR_BGR2YUV},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRA8,   NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_YUV2BGR},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_YUV8,    NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_YUV2BGR},  // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_YUV8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_YUV2BGR},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_YUVf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_YUV2BGR},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRA8,   NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf32,  NVCV_IMAGE_FORMAT_HSV8,     NVCV_COLOR_BGR2HSV},  // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf64,  NVCV_IMAGE_FORMAT_HSVf64,   NVCV_COLOR_BGR2HSV},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGR8,    NVCV_IMAGE_FORMAT_BGRA8,    NVCV_COLOR_BGR2HSV},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRA8,   NVCV_IMAGE_FORMAT_BGR8,     NVCV_COLOR_HSV2BGR},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_HSV8,    NVCV_IMAGE_FORMAT_BGRf32,   NVCV_COLOR_HSV2BGR},  // mismatch data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_HSV8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_HSV2BGR},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_HSVf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_HSV2BGR},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_BGR2Lab},   // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_RGB2Lab},   // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_LAB8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_Lab2BGR},   // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_LAB8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_Lab2RGB},   // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_LBGR2Lab},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_LAB8,     NVCV_COLOR_LRGB2Lab},  // invalid input channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_LAB8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_Lab2LBGR},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_LAB8,    NVCV_IMAGE_FORMAT_Y8,       NVCV_COLOR_Lab2LRGB},  // invalid output channel
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_BGR2Lab},   // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_RGB2Lab},   // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_Lab2BGR},   // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_Lab2RGB},   // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_BGRf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_LBGR2Lab},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_LRGB2Lab},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_BGRf64,   NVCV_COLOR_Lab2LBGR},  // unsupported data type
    {   8,   8,  3,  NVCV_IMAGE_FORMAT_RGBf64,  NVCV_IMAGE_FORMAT_RGBf64,   NVCV_COLOR_Lab2LRGB},  // unsupported data type
    {  16,   8,  1,  NVCV_IMAGE_FORMAT_Y8,      NVCV_IMAGE_FORMAT_NV21,     NVCV_COLOR_BGR2YUV_YV12}, // invalid channel
});

// clang-format on

TEST_P(OpCvtColor_negative, invalid_input)
{
    int width   = GetParamValue<0>();
    int height  = GetParamValue<1>();
    int batches = GetParamValue<2>();

    nvcv::ImageFormat srcFormat{GetParamValue<3>()};
    nvcv::ImageFormat dstFormat{GetParamValue<4>()};

    NVCVColorConversionCode src2dstCode{GetParamValue<5>()};

    nvcv::Tensor srcTensor = util::CreateTensor(batches, width, height, srcFormat);
    nvcv::Tensor dstTensor = util::CreateTensor(batches, width, height, dstFormat);

    // run operator
    cvcuda::CvtColor cvtColorOp;
    EXPECT_ANY_THROW(cvtColorOp(nullptr, srcTensor, dstTensor, src2dstCode));
}

TEST_P(OpCvtColor_negative, varshape_invalid_input)
{
    int width   = GetParamValue<0>();
    int height  = GetParamValue<1>();
    int batches = GetParamValue<2>();

    nvcv::ImageFormat srcFormat{GetParamValue<3>()};
    nvcv::ImageFormat dstFormat{GetParamValue<4>()};

    NVCVColorConversionCode src2dstCode{GetParamValue<5>()};

    // Create input varshape
    std::default_random_engine    rng; // NOSONAR: test data only.
    std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
    std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));

    std::vector<nvcv::Image> imgSrc;

    for (int i = 0; i < batches; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, srcFormat);
    }

    nvcv::ImageBatchVarShape batchSrc(batches);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    // Create output varshape
    std::vector<nvcv::Image> imgDst;

    for (int i = 0; i < batches; ++i)
    {
        imgDst.emplace_back(imgSrc[i].size(), dstFormat);
    }

    nvcv::ImageBatchVarShape batchDst(batches);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    // run operator
    cvcuda::CvtColor cvtColorOp;
    EXPECT_ANY_THROW(cvtColorOp(nullptr, batchSrc, batchDst, src2dstCode));
}

// clang-format off

NVCV_TEST_SUITE_P(OpCvtColor_negative_diff_format, test::ValueList<NVCVImageFormat, NVCVImageFormat, NVCVImageFormat, NVCVImageFormat, NVCVColorConversionCode>
{
    {NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_Y16,       NVCV_IMAGE_FORMAT_BGR8,       NVCV_IMAGE_FORMAT_BGR8,      NVCV_COLOR_GRAY2BGR},
    {NVCV_IMAGE_FORMAT_Y8,       NVCV_IMAGE_FORMAT_Y8,        NVCV_IMAGE_FORMAT_BGR8,       NVCV_IMAGE_FORMAT_BGRf32,    NVCV_COLOR_GRAY2BGR},
    {NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_RGBf32,    NVCV_IMAGE_FORMAT_HSV8,       NVCV_IMAGE_FORMAT_BGR8,      NVCV_COLOR_BGR2HSV},
    {NVCV_IMAGE_FORMAT_BGR8,     NVCV_IMAGE_FORMAT_BGR8,      NVCV_IMAGE_FORMAT_HSV8,       NVCV_IMAGE_FORMAT_BGRf32,    NVCV_COLOR_BGR2HSV},
});
// clang-format on

#undef NVCV_IMAGE_FORMAT_RGBS8
#undef NVCV_IMAGE_FORMAT_BGRS8
#undef NVCV_IMAGE_FORMAT_RGBAS8
#undef NVCV_IMAGE_FORMAT_BGRAS8
#undef NVCV_IMAGE_FORMAT_YS8_ER
#undef NVCV_IMAGE_FORMAT_YS8

#undef NVCV_IMAGE_FORMAT_BGR16
#undef NVCV_IMAGE_FORMAT_RGB16
#undef NVCV_IMAGE_FORMAT_BGRA16
#undef NVCV_IMAGE_FORMAT_RGBA16
#undef NVCV_IMAGE_FORMAT_YUV16
#undef NVCV_IMAGE_FORMAT_YS16
#undef NVCV_IMAGE_FORMAT_BGRS16
#undef NVCV_IMAGE_FORMAT_RGBS16
#undef NVCV_IMAGE_FORMAT_BGRAS16
#undef NVCV_IMAGE_FORMAT_RGBAS16
#undef NVCV_IMAGE_FORMAT_YUVf16

#undef NVCV_IMAGE_FORMAT_YS32
#undef NVCV_IMAGE_FORMAT_BGRS32
#undef NVCV_IMAGE_FORMAT_RGBS32
#undef NVCV_IMAGE_FORMAT_BGRAS32
#undef NVCV_IMAGE_FORMAT_RGBAS32
#undef NVCV_IMAGE_FORMAT_YUVf32
#undef NVCV_IMAGE_FORMAT_Yf32
#undef NVCV_IMAGE_FORMAT_HSVf32

#undef NVCV_IMAGE_FORMAT_HSVf16
#undef NVCV_IMAGE_FORMAT_HSVf64
#undef NVCV_IMAGE_FORMAT_Yf64
#undef NVCV_IMAGE_FORMAT_YUVf64

TEST_P(OpCvtColor_negative_diff_format, varshape_hasDifferentFormat)
{
    nvcv::ImageFormat       srcFormat{GetParamValue<0>()};
    nvcv::ImageFormat       srcExtraFormat{GetParamValue<1>()};
    nvcv::ImageFormat       dstFormat{GetParamValue<2>()};
    nvcv::ImageFormat       dstExtraFormat{GetParamValue<3>()};
    NVCVColorConversionCode src2dstCode{GetParamValue<4>()};

    int batches = 4;
    int width   = 224;
    int height  = 224;

    // Create input varshape
    std::default_random_engine    rng; // NOSONAR: test data only.
    std::uniform_int_distribution udistWidth(ScaledSize(width, 0.8), ScaledSize(width, 1.1));
    std::uniform_int_distribution udistHeight(ScaledSize(height, 0.8), ScaledSize(height, 1.1));

    std::vector<nvcv::Image> imgSrc;
    for (int i = 0; i < batches - 1; ++i)
    {
        imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, srcFormat);
    }
    imgSrc.emplace_back(nvcv::Size2D{udistWidth(rng), udistHeight(rng)}, srcExtraFormat);

    nvcv::ImageBatchVarShape batchSrc(batches);
    batchSrc.pushBack(imgSrc.begin(), imgSrc.end());

    // Create output varshape
    std::vector<nvcv::Image> imgDst;

    for (int i = 0; i < batches - 1; ++i)
    {
        imgDst.emplace_back(imgSrc[i].size(), dstFormat);
    }
    imgDst.emplace_back(imgSrc[batches - 1].size(), dstExtraFormat);

    nvcv::ImageBatchVarShape batchDst(batches);
    batchDst.pushBack(imgDst.begin(), imgDst.end());

    cvcuda::CvtColor cvtColorOp;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&cvtColorOp, &batchSrc, &batchDst, &src2dstCode]
                                { cvtColorOp(nullptr, batchSrc, batchDst, src2dstCode); }));
}

#undef VEC_EXPECT_NEAR

namespace {

NVCVColorConversionCode Bt601Code(int direction)
{
    return static_cast<NVCVColorConversionCode>(NVCV_COLOR_RGB2YCbCr_BT601_LIMITED + direction);
}

nvcv::Tensor Bt601Tensor(const char *layout, int channels, int width, int height, int samples = 1,
                         nvcv::DataType dtype = nvcv::TYPE_U8)
{
    nvcv::TensorLayout   tensorLayout{layout};
    std::vector<int64_t> dimensions;
    for (int axis = 0; axis < tensorLayout.rank(); ++axis)
    {
        char label = tensorLayout[axis];
        dimensions.push_back(label == 'C' ? channels : label == 'W' ? width : label == 'H' ? height : samples);
    }
    return nvcv::Tensor(nvcv::TensorShape(dimensions.data(), dimensions.size(), tensorLayout), dtype);
}

std::vector<uint8_t> Bt601Input(int width, int height, int channels, bool exhaustiveGray = false)
{
    std::vector<uint8_t> input(width * height * channels);
    uint32_t             state = 0x719ab4;
    for (size_t index = 0; index < input.size(); ++index)
    {
        state        = state * 1664525u + 1013904223u;
        input[index] = channels == 1 ? index % 256 : state >> 24;
    }
    const std::array<std::array<uint8_t, 3>, 12> colors{
        {{0, 0, 0},
         {255, 255, 255},
         {255, 0, 0},
         {0, 255, 0},
         {0, 0, 255},
         {0, 255, 255},
         {255, 0, 255},
         {255, 255, 0},
         {0, 32, 36},
         {22, 35, 91},
         {16, 128, 128},
         {235, 128, 128}}
    };
    if (channels == 3)
        for (size_t pixel = 0; pixel < std::min(colors.size(), input.size() / 3); ++pixel)
            std::copy(colors[pixel].begin(), colors[pixel].end(), input.begin() + pixel * 3);
    if (exhaustiveGray)
        for (size_t pixel = 0; pixel < input.size() / 3; ++pixel) input[pixel * 3] = pixel % 256;
    return input;
}

void Bt601UploadTensor(nvcv::Tensor &tensor, const std::vector<uint8_t> &input, int width, int height, int channels,
                       int samples, bool planar)
{
    auto data   = tensor.exportData<nvcv::TensorDataStridedCuda>();
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    for (int sample = 0; sample < samples; ++sample)
    {
        if (planar)
            test::planar::UploadPlanarSample(*access, sample,
                                             test::planar::DeinterleaveToPlanes(input, width, height, channels, 1),
                                             width, height, channels, 1);
        else
            test::planar::UploadInterleavedSample(*access, sample, input, width, height, width * channels);
    }
}

void Bt601CheckTensor(nvcv::Tensor &tensor, const std::vector<uint8_t> &expected, int width, int height, int channels,
                      int samples, bool planar)
{
    auto data   = tensor.exportData<nvcv::TensorDataStridedCuda>();
    auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    for (int sample = 0; sample < samples; ++sample)
    {
        auto actual = planar
                        ? test::planar::InterleaveFromPlanes(
                            test::planar::DownloadPlanarSample(*access, sample, width, height, channels, 1), width,
                            height, channels, 1)
                        : test::planar::DownloadInterleavedSample(*access, sample, width, height, width * channels);
        EXPECT_EQ(expected, actual);
    }
}

nvcv::ImageFormat Bt601Format(int direction, bool output, bool planar)
{
    if ((!output && direction == 4) || (output && direction == 5))
        return nvcv::FMT_Y8_ER;
    if ((!output && direction == 0) || (output && direction == 2))
        return planar ? nvcv::FMT_RGB8p : nvcv::FMT_RGB8;
    if ((!output && direction == 1) || (output && direction == 3))
        return planar ? nvcv::FMT_BGR8p : nvcv::FMT_BGR8;
    return planar ? nvcv::FMT_YUV8p : nvcv::FMT_YUV8;
}

void Bt601ImageTransfer(nvcv::Image &image, std::vector<uint8_t> &values, bool upload)
{
    auto data  = image.exportData<nvcv::ImageDataStridedCuda>();
    int  width = image.size().w, height = image.size().h, channels = image.format().numChannels();
    bool planar   = data->numPlanes() > 1;
    auto buffer   = planar ? test::planar::DeinterleaveToPlanes(values, width, height, channels, 1) : values;
    int  rowBytes = width * (planar ? 1 : channels);
    for (int plane = 0; plane < data->numPlanes(); ++plane)
    {
        auto        host   = buffer.data() + plane * width * height;
        const auto &device = data->plane(plane);
        if (upload)
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(device.basePtr, device.rowStride, host, rowBytes, rowBytes, height,
                                                cudaMemcpyHostToDevice));
        else
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(host, rowBytes, device.basePtr, device.rowStride, rowBytes, height,
                                                cudaMemcpyDeviceToHost));
    }
    if (!upload)
        values = planar ? test::planar::InterleaveFromPlanes(buffer, width, height, channels, 1) : buffer;
}

} // namespace

TEST(OpCvtColorBt601Limited, conversion_enum_compatibility)
{
    EXPECT_EQ(NVCV_COLOR_RGB2YCbCr_BT601_LIMITED, 154);
    EXPECT_EQ(NVCV_COLOR_BGR2YCbCr_BT601_LIMITED, 155);
    EXPECT_EQ(NVCV_COLOR_YCbCr2RGB_BT601_LIMITED, 156);
    EXPECT_EQ(NVCV_COLOR_YCbCr2BGR_BT601_LIMITED, 157);
    EXPECT_EQ(NVCV_COLOR_GRAY2YCbCr_BT601_LIMITED, 158);
    EXPECT_EQ(NVCV_COLOR_YCbCr2GRAY_BT601_LIMITED, 159);
    EXPECT_EQ(NVCV_COLORCVT_MAX, 160);
}

TEST(OpCvtColorBt601Limited, tensor_independent_oracle_all_directions_and_layouts)
{
    cvcuda::CvtColor operation;
    for (int direction = 0; direction < 6; ++direction)
        for (const char *layout : {"HWC", "NHWC", "CHW", "NCHW"})
            for (auto size : {
                     nvcv::Size2D{  1,   1},
                     nvcv::Size2D{  1, 256},
                     nvcv::Size2D{ 17,  19},
                     nvcv::Size2D{ 33,   5},
                     nvcv::Size2D{127, 517},
                     nvcv::Size2D{128, 513},
                     nvcv::Size2D{129, 513}
            })
            {
                SCOPED_TRACE(::testing::Message() << direction << ' ' << layout << ' ' << size.w << 'x' << size.h);
                int  samples       = layout[0] == 'N' ? 3 : 1;
                bool planar        = layout[0] == 'C' || layout[1] == 'C';
                int  inputChannels = direction == 4 ? 1 : 3, outputChannels = direction == 5 ? 1 : 3;
                auto input  = Bt601Tensor(layout, inputChannels, size.w, size.h, samples);
                auto output = Bt601Tensor(layout, outputChannels, size.w, size.h, samples);
                auto values = Bt601Input(size.w, size.h, inputChannels, direction == 5);
                Bt601UploadTensor(input, values, size.w, size.h, inputChannels, samples, planar);
                ASSERT_NO_THROW(operation(nullptr, input, output, Bt601Code(direction)));
                ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
                Bt601CheckTensor(output, bt601reference::Image(values, direction), size.w, size.h, outputChannels,
                                 samples, planar);
            }
}

TEST(OpCvtColorBt601Limited, varshape_independent_oracle_ragged_and_planar)
{
    cvcuda::CvtColor operation;
    for (int direction = 0; direction < 6; ++direction)
        for (bool planar : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << direction << ' ' << planar);
            nvcv::ImageBatchVarShape          input(7), output(7);
            std::vector<std::vector<uint8_t>> expected;
            for (auto size : {
                     nvcv::Size2D{  1,   1},
                     nvcv::Size2D{  1, 256},
                     nvcv::Size2D{ 17,  19},
                     nvcv::Size2D{ 33,   5},
                     nvcv::Size2D{127, 517},
                     nvcv::Size2D{128, 513},
                     nvcv::Size2D{129, 513}
            })
            {
                nvcv::Image source(size, Bt601Format(direction, false, planar));
                nvcv::Image destination(size, Bt601Format(direction, true, planar));
                auto        values = Bt601Input(size.w, size.h, direction == 4 ? 1 : 3);
                Bt601ImageTransfer(source, values, true);
                expected.push_back(bt601reference::Image(values, direction));
                input.pushBack(source);
                output.pushBack(destination);
            }
            ASSERT_NO_THROW(operation(nullptr, input, output, Bt601Code(direction)));
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            for (int sample = 0; sample < input.numImages(); ++sample)
            {
                auto                 destination = output[sample];
                std::vector<uint8_t> actual(expected[sample].size());
                Bt601ImageTransfer(destination, actual, false);
                EXPECT_EQ(expected[sample], actual);
            }
        }
}

TEST(OpCvtColorBt601Limited, exhaustive_u8_rgb_and_ycbcr)
{
    constexpr int        width = 4096, height = 4096;
    cvcuda::CvtColor     operation;
    std::vector<uint8_t> values(width * height * 3);
    for (int pixel = 0; pixel < width * height; ++pixel)
    {
        values[pixel * 3]     = pixel >> 16;
        values[pixel * 3 + 1] = pixel >> 8;
        values[pixel * 3 + 2] = pixel;
    }
    auto input  = Bt601Tensor("HWC", 3, width, height);
    auto output = Bt601Tensor("HWC", 3, width, height);
    Bt601UploadTensor(input, values, width, height, 3, 1, false);
    for (int direction : {0, 1, 2, 3})
    {
        SCOPED_TRACE(direction);
        ASSERT_NO_THROW(operation(nullptr, input, output, Bt601Code(direction)));
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        Bt601CheckTensor(output, bt601reference::Image(values, direction), width, height, 3, 1, false);
    }
}

TEST(OpCvtColorBt601Limited, tensor_negative_contract)
{
    cvcuda::CvtColor operation;
    auto             invalid = [&](nvcv::Tensor &input, nvcv::Tensor &output, int direction)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { operation(nullptr, input, output, Bt601Code(direction)); }));
    };
    for (int direction = 0; direction < 6; ++direction)
    {
        int  inputChannels = direction == 4 ? 1 : 3, outputChannels = direction == 5 ? 1 : 3;
        auto input  = Bt601Tensor("NHWC", inputChannels, 17, 19, 2);
        auto output = Bt601Tensor("NHWC", outputChannels, 17, 19, 2);
        for (auto dtype : {nvcv::TYPE_S8, nvcv::TYPE_U16, nvcv::TYPE_S16, nvcv::TYPE_U32, nvcv::TYPE_S32,
                           nvcv::TYPE_F16, nvcv::TYPE_F32, nvcv::TYPE_F64, nvcv::TYPE_3U8})
        {
            auto badInput  = Bt601Tensor("NHWC", inputChannels, 17, 19, 2, dtype);
            auto badOutput = Bt601Tensor("NHWC", outputChannels, 17, 19, 2, dtype);
            invalid(badInput, output, direction);
            invalid(input, badOutput, direction);
        }
        for (int channels : {1, 2, 3, 4})
        {
            auto badInput  = Bt601Tensor("NHWC", channels, 17, 19, 2);
            auto badOutput = Bt601Tensor("NHWC", channels, 17, 19, 2);
            if (channels != inputChannels)
                invalid(badInput, output, direction);
            if (channels != outputChannels)
                invalid(input, badOutput, direction);
        }
        auto badLayout = Bt601Tensor("NCHW", outputChannels, 17, 19, 2);
        invalid(input, badLayout, direction);
        for (auto size : {
                 nvcv::Size2D{16, 19},
                 nvcv::Size2D{17, 18}
        })
        {
            auto badShape = Bt601Tensor("NHWC", outputChannels, size.w, size.h, 2);
            invalid(input, badShape, direction);
        }
        auto badBatch = Bt601Tensor("NHWC", outputChannels, 17, 19, 1);
        invalid(input, badBatch, direction);
        for (const char *layout : {"HCW", "WHC", "HW"})
        {
            auto badInput  = Bt601Tensor(layout, inputChannels, 17, 19);
            auto badOutput = Bt601Tensor(layout, outputChannels, 17, 19);
            invalid(badInput, badOutput, direction);
        }
        auto largeInput  = Bt601Tensor("NHWC", inputChannels, 1, 1, 65536);
        auto largeOutput = Bt601Tensor("NHWC", outputChannels, 1, 1, 65536);
        invalid(largeInput, largeOutput, direction);
        if (direction < 4)
            invalid(input, input, direction);
    }
}

TEST(OpCvtColorBt601Limited, tensor_rejects_overflowing_storage_extent)
{
    cvcuda::CvtColor operation;
    auto             input       = Bt601Tensor("HWC", 3, 2, 3);
    auto             output      = Bt601Tensor("HWC", 3, 2, 3);
    auto             overflowing = [](const nvcv::Tensor &owner)
    {
        auto data                      = owner.exportData<nvcv::TensorDataStridedCuda>()->cdata();
        data.buffer.strided.strides[0] = std::numeric_limits<int64_t>::max();
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{data});
    };
    auto badInput  = overflowing(input);
    auto badOutput = overflowing(output);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { operation(nullptr, badInput, output, Bt601Code(0)); }));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { operation(nullptr, input, badOutput, Bt601Code(0)); }));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
}

TEST(OpCvtColorBt601Limited, varshape_negative_contract)
{
    cvcuda::CvtColor operation;
    for (int direction = 0; direction < 6; ++direction)
    {
        auto                     source      = nvcv::Image({17, 19}, Bt601Format(direction, false, false));
        auto                     destination = nvcv::Image({17, 19}, Bt601Format(direction, true, false));
        nvcv::ImageBatchVarShape input(2), output(2);
        input.pushBack(source);
        output.pushBack(destination);
        auto invalid = [&]
        {
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { operation(nullptr, input, output, Bt601Code(direction)); }));
        };
        output.clear();
        output.pushBack(nvcv::Image({16, 19}, destination.format()));
        invalid();
        output.clear();
        output.pushBack(nvcv::Image({17, 19}, nvcv::FMT_RGBA8));
        invalid();
        output.clear();
        invalid();
        output.pushBack(destination);
        output.pushBack(destination);
        invalid();
        output.clear();
        output.pushBack(destination);
        input.pushBack(nvcv::Image({17, 19}, nvcv::FMT_RGBA8));
        output.pushBack(nvcv::Image({17, 19}, destination.format()));
        invalid();
        input.clear();
        output.clear();
        if (direction < 4)
        {
            input.pushBack(source);
            output.pushBack(source);
            invalid();
        }
    }
}

TEST(OpCvtColorBt601Limited, varshape_reject_range_dtype_subsampling_and_plane_mismatch)
{
    cvcuda::CvtColor operation;
    for (int direction = 0; direction < 6; ++direction)
    {
        auto invalid = [&](nvcv::ImageFormat inputFormat, nvcv::ImageFormat outputFormat)
        {
            nvcv::ImageBatchVarShape input(1), output(1);
            input.pushBack(nvcv::Image({16, 18}, inputFormat));
            output.pushBack(nvcv::Image({16, 18}, outputFormat));
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { operation(nullptr, input, output, Bt601Code(direction)); }));
        };
        for (auto badFormat : {nvcv::FMT_YUV8p_ER, nvcv::FMT_NV12, nvcv::FMT_RGBA8, nvcv::FMT_RGBf32})
        {
            invalid(badFormat, Bt601Format(direction, true, false));
            invalid(Bt601Format(direction, false, false), badFormat);
        }
        if (direction < 4)
        {
            invalid(Bt601Format(direction, false, true), Bt601Format(direction, true, false));
            invalid(Bt601Format(direction, false, false), Bt601Format(direction, true, true));
        }
    }
}

TEST(OpCvtColorBt601Limited, varshape_shared_read_storage_and_duplicate_writes)
{
    cvcuda::CvtColor operation;
    nvcv::Image      source({17, 19}, nvcv::FMT_RGB8);
    auto             values = Bt601Input(17, 19, 3);
    Bt601ImageTransfer(source, values, true);
    nvcv::ImageBatchVarShape input(2), output(2);
    input.pushBack(source);
    input.pushBack(source);
    nvcv::Image destination({17, 19}, nvcv::FMT_YUV8);
    output.pushBack(destination);
    output.pushBack(nvcv::Image({17, 19}, nvcv::FMT_YUV8));
    ASSERT_NO_THROW(operation(nullptr, input, output, Bt601Code(0)));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    for (auto image : output)
    {
        std::vector<uint8_t> actual(values.size());
        Bt601ImageTransfer(image, actual, false);
        EXPECT_EQ(bt601reference::Image(values, 0), actual);
    }
    output.clear();
    output.pushBack(destination);
    output.pushBack(destination);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { operation(nullptr, input, output, Bt601Code(0)); }));
}

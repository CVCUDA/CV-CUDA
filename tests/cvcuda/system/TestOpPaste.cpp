/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ChannelCopyTestUtils.hpp"
#include "PastePillowFixtures.hpp"
#include "PlanarParityUtils.hpp"

#include <common/ValueTests.hpp>
#include <cvcuda/OpPaste.hpp>
#include <gtest/gtest.h>

#include <array>
#include <numeric>
#include <string>
#include <string_view>
#include <tuple>

namespace {

std::vector<uint8_t> Pattern(int width, int height, int channels, int seed)
{
    std::vector<uint8_t> values(width * height * channels);
    for (size_t index = 0; index < values.size(); ++index) values[index] = static_cast<uint8_t>(index * 31 + seed);
    return values;
}

std::vector<uint8_t> Gold(const std::vector<uint8_t> &background, const std::vector<uint8_t> &source,
                          const std::vector<uint8_t> &mask, int width, int height, int channels, int maskChannels,
                          NVCVRectI box, bool fill)
{
    auto result = background;
    for (int pixel = 0; pixel < width * height; ++pixel)
    {
        const int64_t sourceRow = static_cast<int64_t>(pixel / width) - box.y;
        const int64_t sourceCol = static_cast<int64_t>(pixel % width) - box.x;
        if (sourceRow < 0 || sourceRow >= box.height || sourceCol < 0 || sourceCol >= box.width)
            continue;
        const size_t   sourcePixel = static_cast<size_t>(sourceRow) * box.width + sourceCol;
        const unsigned coverage    = maskChannels ? mask[sourcePixel * maskChannels + maskChannels - 1] : 255;
        for (int channel = 0; channel < channels; ++channel)
        {
            const size_t   index = pixel * channels + channel;
            const unsigned value = fill ? 23 + channel : source[sourcePixel * channels + channel];
            result[index] = static_cast<uint8_t>((background[index] * (255 - coverage) + value * coverage + 127) / 255);
        }
    }
    return result;
}

nvcv::Tensor MakeTensor(std::string_view layout, int channels, int width, int height)
{
    if (layout == "HWC")
        return nvcv::Tensor(
            {
                {height, width, channels},
                "HWC"
        },
            nvcv::TYPE_U8);
    if (layout == "CHW")
        return nvcv::Tensor(
            {
                {channels, height, width},
                "CHW"
        },
            nvcv::TYPE_U8);
    if (layout == "NHWC")
        return nvcv::Tensor(
            {
                {2, height, width, channels},
                "NHWC"
        },
            nvcv::TYPE_U8);
    return nvcv::Tensor(
        {
            {2, channels, height, width},
            "NCHW"
    },
        nvcv::TYPE_U8);
}

std::vector<uint8_t> Transfer(nvcv::Tensor &tensor, const std::vector<uint8_t> &values, bool upload, int sample = 0)
{
    const auto data     = tensor.exportData<nvcv::TensorDataStridedCuda>();
    const auto access   = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    const int  width    = access->numCols();
    const int  height   = access->numRows();
    const int  channels = access->numChannels();
    const bool planar   = tensor.layout() == nvcv::TENSOR_CHW || tensor.layout() == nvcv::TENSOR_NCHW;
    if (upload)
    {
        for (int index = 0; index < access->numSamples(); ++index)
        {
            if (planar)
                nvcv::test::planar::UploadPlanarSample(
                    *access, index, nvcv::test::planar::DeinterleaveToPlanes(values, width, height, channels, 1), width,
                    height, channels, 1);
            else
                nvcv::test::planar::UploadInterleavedSample(*access, index, values, width, height, width * channels);
        }
        return {};
    }
    if (planar)
        return nvcv::test::planar::InterleaveFromPlanes(
            nvcv::test::planar::DownloadPlanarSample(*access, sample, width, height, channels, 1), width, height,
            channels, 1);
    return nvcv::test::planar::DownloadInterleavedSample(*access, sample, width, height, width * channels);
}

std::vector<uint8_t> Transfer(nvcv::Image &image, const std::vector<uint8_t> &values, bool upload)
{
    const auto data     = image.exportData<nvcv::ImageDataStridedCuda>();
    const auto size     = image.size();
    const int  channels = image.format().numChannels();
    auto       result   = values;
    if (!upload)
        result.resize(size.w * size.h * channels);
    for (int plane = 0; plane < data->numPlanes(); ++plane)
    {
        const int            planeChannels = data->numPlanes() == 1 ? channels : 1;
        std::vector<uint8_t> host(size.w * size.h * planeChannels);
        if (upload)
            for (size_t index = 0; index < host.size(); ++index)
            {
                const size_t pixel   = index / planeChannels;
                const size_t channel = planeChannels == 1 ? plane : index % planeChannels;
                host[index]          = values[pixel * channels + channel];
            }
        const auto &buffer = data->plane(plane);
        if (upload)
            EXPECT_EQ(cudaSuccess, cudaMemcpy2D(buffer.basePtr, buffer.rowStride, host.data(), size.w * planeChannels,
                                                size.w * planeChannels, size.h, cudaMemcpyHostToDevice));
        else
        {
            EXPECT_EQ(cudaSuccess, cudaMemcpy2D(host.data(), size.w * planeChannels, buffer.basePtr, buffer.rowStride,
                                                size.w * planeChannels, size.h, cudaMemcpyDeviceToHost));
            for (size_t index = 0; index < host.size(); ++index)
            {
                const size_t pixel                 = index / planeChannels;
                const size_t channel               = planeChannels == 1 ? plane : index % planeChannels;
                result[pixel * channels + channel] = host[index];
            }
        }
    }
    return result;
}

nvcv::ImageFormat Format(int channels, bool planar)
{
    if (channels == 1)
        return nvcv::FMT_U8;
    if (channels == 2)
        return nvcv::ImageFormat(nvcv::ColorModel::RGB, nvcv::CSPEC_UNDEFINED, nvcv::MemLayout::PL,
                                 nvcv::DataKind::UNSIGNED, nvcv::Swizzle::S_XXXY,
                                 planar ? nvcv::Packing::X8 : nvcv::Packing::X8_Y8,
                                 planar ? nvcv::Packing::X8 : nvcv::Packing::NONE, nvcv::Packing::NONE,
                                 nvcv::Packing::NONE, nvcv::AlphaType::UNASSOCIATED);
    if (channels == 3)
        return (planar ? nvcv::FMT_RGB8p : nvcv::FMT_RGB8).alphaType(nvcv::AlphaType::UNASSOCIATED);
    return (planar ? nvcv::FMT_RGBA8p : nvcv::FMT_RGBA8).alphaType(nvcv::AlphaType::UNASSOCIATED);
}

} // namespace

NVCV_TEST_SUITE_P(OpPasteTensor, nvcv::test::Combine(nvcv::test::ValueList<std::string>{"HWC", "NHWC", "CHW", "NCHW"},
                                                     nvcv::test::ValueList<int>{1, 2, 3, 4}));

TEST_P(OpPasteTensor, BitExactPlacementMasksFillAndAlias)
{
    const auto &[layout, channels] = GetParam();
    auto          bg               = MakeTensor(layout, channels, 7, 5);
    auto          src              = MakeTensor(layout, channels, 3, 2);
    auto          dst              = MakeTensor(layout, channels, 7, 5);
    const auto    background       = Pattern(7, 5, channels, 7);
    const auto    source           = Pattern(3, 2, channels, 19);
    cvcuda::Paste op;
    const auto    cases = nvcv::test::Combine(
           nvcv::test::ValueList<NVCVRectI>{
               {        0,         0, 3, 2},
               {       -1,         4, 3, 2},
               {        6,        -1, 3, 2},
               {       30,         0, 3, 2},
               {INT32_MIN, INT32_MIN, 3, 2}
    },
           nvcv::test::ValueList<bool>{false, true}, nvcv::test::ValueList<bool>{false, true});
    for (int maskChannels : {0, 1, 2, 4})
    {
        nvcv::Tensor mask;
        auto         coverage = Pattern(3, 2, maskChannels, 3);
        if (maskChannels)
        {
            coverage[maskChannels - 1]     = 0;
            coverage[2 * maskChannels - 1] = 255;
            mask                           = MakeTensor(layout, maskChannels, 3, 2);
            Transfer(mask, coverage, true);
        }
        Transfer(src, source, true);
        for (const auto &[box, fill, alias] : cases)
        {
            Transfer(bg, background, true);
            auto &out = alias ? bg : dst;
            op(nullptr, bg, fill ? nvcv::Tensor{} : src, mask, out, &box, 1, {23, 24, 25, 26});
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
            const auto expected = Gold(background, source, coverage, 7, 5, channels, maskChannels, box, fill);
            const int  samples  = layout.size() == 4 ? 2 : 1;
            for (int sample = 0; sample < samples; ++sample) EXPECT_EQ(expected, Transfer(out, {}, false, sample));
        }
    }
}

NVCV_TEST_SUITE_P(OpPasteVarShape, nvcv::test::Combine(nvcv::test::ValueList<int>{1, 2, 3, 4},
                                                       nvcv::test::ValueList<bool>{false, true}));

TEST_P(OpPasteVarShape, BitExactMixedSizesMasksFillAndAlias)
{
    const auto [channels, planar] = GetParam();
    cvcuda::Paste op;
    const auto    cases
        = nvcv::test::Combine(nvcv::test::ValueList<int>{0, 1, 2, 4}, nvcv::test::ValueList<bool>{false, true},
                              nvcv::test::ValueList<bool>{false, true});
    for (const auto &[maskChannels, fill, alias] : cases)
    {
        nvcv::ImageBatchVarShape          bg(2);
        nvcv::ImageBatchVarShape          src(2);
        nvcv::ImageBatchVarShape          dst(2);
        nvcv::ImageBatchVarShape          maskBatch(2);
        std::vector<std::vector<uint8_t>> expected;
        const std::array<NVCVRectI, 2>    boxes = {
               {{-1, 2, 2, 3}, {4, -1, 3, 2}}
        };
        for (int sample = 0; sample < 2; ++sample)
        {
            const auto  box = boxes[sample];
            nvcv::Image canvas({5 + sample, 4 + sample}, Format(channels, planar));
            nvcv::Image image({box.width, box.height}, Format(channels, planar));
            nvcv::Image output(canvas.size(), canvas.format());
            const auto  background = Pattern(5 + sample, 4 + sample, channels, 7);
            const auto  source     = Pattern(box.width, box.height, channels, 19);
            const auto  coverage   = Pattern(box.width, box.height, maskChannels, 3);
            Transfer(canvas, background, true);
            Transfer(image, source, true);
            bg.pushBack(canvas);
            src.pushBack(image);
            dst.pushBack(output);
            if (maskChannels)
            {
                nvcv::Image mask(image.size(), Format(maskChannels, planar));
                Transfer(mask, coverage, true);
                maskBatch.pushBack(mask);
            }
            expected.push_back(
                Gold(background, source, coverage, 5 + sample, 4 + sample, channels, maskChannels, box, fill));
        }
        const auto &out = alias ? bg : dst;
        op(nullptr, bg, fill ? nvcv::ImageBatchVarShape{} : src, maskChannels ? maskBatch : nvcv::ImageBatchVarShape{},
           out, boxes.data(), 2, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        for (int sample = 0; sample < 2; ++sample)
        {
            auto image = out[sample];
            EXPECT_EQ(expected[sample], Transfer(image, {}, false));
        }
    }
}

TEST(OpPaste, BitExactSingleChannelGroupedColumnsAndTail)
{
    cvcuda::Paste   op;
    const NVCVRectI box{31, 1, 35, 2};
    const auto      cases
        = nvcv::test::Combine(nvcv::test::ValueList<std::string>{"NHWC", "NCHW"},
                              nvcv::test::ValueList<bool>{false, true}, nvcv::test::ValueList<bool>{false, true});
    for (const auto &[layout, fill, alias] : cases)
    {
        SCOPED_TRACE(::testing::Message() << layout << " fill=" << fill << " alias=" << alias);
        auto       bg         = MakeTensor(layout, 1, 65, 5);
        auto       src        = MakeTensor(layout, 1, box.width, box.height);
        auto       dst        = MakeTensor(layout, 1, 65, 5);
        const auto background = Pattern(65, 5, 1, 7);
        const auto source     = Pattern(box.width, box.height, 1, 19);
        Transfer(bg, background, true);
        Transfer(src, source, true);
        Transfer(dst, Pattern(65, 5, 1, 101), true);
        auto &out = alias ? bg : dst;
        op(nullptr, bg, fill ? nvcv::Tensor{} : src, {}, out, &box, 1, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        const auto expected = Gold(background, source, {}, 65, 5, 1, 0, box, fill);
        for (int sample = 0; sample < 2; ++sample) EXPECT_EQ(expected, Transfer(out, {}, false, sample));
    }
}

TEST(OpPaste, BitExactDefaultTensorBoxesMaskedSourceFillAndAlias)
{
    cvcuda::Paste op;
    const auto    cases
        = nvcv::test::Combine(nvcv::test::ValueList<std::string>{"NHWC", "NCHW"},
                              nvcv::test::ValueList<bool>{false, true}, nvcv::test::ValueList<bool>{false, true});
    for (const auto &[layout, fill, alias] : cases)
    {
        SCOPED_TRACE(::testing::Message() << layout << " fill=" << fill << " alias=" << alias);
        const NVCVRectI box{0, 0, fill ? 7 : 3, fill ? 5 : 2};
        auto            bg         = MakeTensor(layout, 3, 7, 5);
        auto            src        = MakeTensor(layout, 3, 3, 2);
        auto            dst        = MakeTensor(layout, 3, 7, 5);
        auto            mask       = MakeTensor(layout, 1, box.width, box.height);
        const auto      background = Pattern(7, 5, 3, 7);
        const auto      source     = Pattern(3, 2, 3, 19);
        auto            coverage   = Pattern(box.width, box.height, 1, 3);
        coverage[0]                = 0;
        coverage[1]                = 255;
        coverage[2]                = 127;
        Transfer(bg, background, true);
        Transfer(src, source, true);
        Transfer(mask, coverage, true);
        auto &out = alias ? bg : dst;
        op(nullptr, bg, fill ? nvcv::Tensor{} : src, mask, out, nullptr, 0, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        const auto expected = Gold(background, source, coverage, 7, 5, 3, 1, box, fill);
        for (int sample = 0; sample < 2; ++sample) EXPECT_EQ(expected, Transfer(out, {}, false, sample));
    }
}

TEST(OpPaste, BitExactDefaultVarShapeBoxesMaskedSourceFillAndAlias)
{
    cvcuda::Paste op;
    const auto    cases
        = nvcv::test::Combine(nvcv::test::ValueList<bool>{false, true}, nvcv::test::ValueList<bool>{false, true},
                              nvcv::test::ValueList<bool>{false, true});
    for (const auto &[planar, fill, alias] : cases)
    {
        SCOPED_TRACE(::testing::Message() << "planar=" << planar << " fill=" << fill << " alias=" << alias);
        nvcv::ImageBatchVarShape          bg(2);
        nvcv::ImageBatchVarShape          src(2);
        nvcv::ImageBatchVarShape          dst(2);
        nvcv::ImageBatchVarShape          maskBatch(2);
        std::vector<std::vector<uint8_t>> expected;
        for (int sample = 0; sample < 2; ++sample)
        {
            nvcv::Image     canvas({5 + sample, 4 + sample}, Format(3, planar));
            nvcv::Image     image({2 + sample, 3 - sample}, Format(3, planar));
            nvcv::Image     output(canvas.size(), canvas.format());
            const auto      size = fill ? canvas.size() : image.size();
            const NVCVRectI box{0, 0, size.w, size.h};
            nvcv::Image     mask(size, Format(1, planar));
            const auto      background = Pattern(canvas.size().w, canvas.size().h, 3, 7);
            const auto      source     = Pattern(image.size().w, image.size().h, 3, 19);
            auto            coverage   = Pattern(size.w, size.h, 1, 3);
            coverage[0]                = 0;
            coverage[1]                = 255;
            coverage[2]                = 127;
            Transfer(canvas, background, true);
            Transfer(image, source, true);
            Transfer(mask, coverage, true);
            bg.pushBack(canvas);
            src.pushBack(image);
            dst.pushBack(output);
            maskBatch.pushBack(mask);
            expected.push_back(Gold(background, source, coverage, canvas.size().w, canvas.size().h, 3, 1, box, fill));
        }
        const auto &out = alias ? bg : dst;
        op(nullptr, bg, fill ? nvcv::ImageBatchVarShape{} : src, maskBatch, out, nullptr, 0, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        for (int sample = 0; sample < 2; ++sample)
        {
            auto image = out[sample];
            EXPECT_EQ(expected[sample], Transfer(image, {}, false));
        }
    }
}

TEST(OpPaste_Negative, RejectsInvalidInputsAndWritableOverlap)
{
    cvcuda::Paste   op;
    auto            bg  = MakeTensor("NHWC", 4, 7, 5);
    auto            src = MakeTensor("NHWC", 4, 3, 2);
    auto            dst = MakeTensor("NHWC", 4, 7, 5);
    const NVCVRectI good{0, 0, 3, 2};
    const NVCVRectI wrong{0, 0, 4, 2};
    const NVCVRectI negative{0, 0, -1, 2};
    const NVCVRectI overflow{INT32_MAX, 0, 3, 2};
    for (const auto box : {wrong, negative, overflow})
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteSubmit(op.handle(), nullptr, bg.handle(), src.handle(),
                                                                 nullptr, dst.handle(), &box, 1, {}));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaPasteSubmit(op.handle(), nullptr, bg.handle(), bg.handle(), nullptr, bg.handle(), nullptr, 0, {}));
    auto badMask = MakeTensor("NHWC", 3, 3, 2);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteSubmit(op.handle(), nullptr, bg.handle(), src.handle(),
                                                             badMask.handle(), dst.handle(), &good, 1, {}));
    for (auto type : {nvcv::TYPE_S8, nvcv::TYPE_U16, nvcv::TYPE_S16, nvcv::TYPE_U32, nvcv::TYPE_S32, nvcv::TYPE_F16,
                      nvcv::TYPE_F32, nvcv::TYPE_F64})
    {
        nvcv::Tensor input(
            {
                {2, 5, 7, 4},
                "NHWC"
        },
            type);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteSubmit(op.handle(), nullptr, input.handle(), nullptr, nullptr,
                                                                 input.handle(), nullptr, 0, {}));
    }
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteCreate(nullptr));
    nvcv::ImageBatchVarShape invalid(1);
    invalid.pushBack(nvcv::Image({7, 5}, nvcv::FMT_2S16));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteVarShapeSubmit(op.handle(), nullptr, invalid.handle(), nullptr,
                                                                     nullptr, invalid.handle(), nullptr, 0, {}));
    auto overlapBackground = channeltest::Batch({nvcv::Image({7, 5}, nvcv::FMT_RGB8)});
    auto overlapSource     = channeltest::Batch({nvcv::Image({7, 5}, nvcv::FMT_RGB8)});
    auto overlapOutput     = channeltest::Batch({overlapSource[0]});
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaPasteVarShapeSubmit(op.handle(), nullptr, overlapBackground.handle(), overlapSource.handle(),
                                        nullptr, overlapOutput.handle(), nullptr, 0, {}));
}

TEST(OpPaste_Negative, RejectsMalformedPlanarDescriptor)
{
    cvcuda::Paste            op;
    channeltest::ImageBuffer source(nvcv::FMT_RGB8p, 1, 1);
    auto                     descriptor = source.buffer;
    descriptor.numPlanes                = 1;
    auto            malformed           = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda(source.format, descriptor));
    auto            src                 = channeltest::Batch({malformed});
    auto            bg                  = channeltest::Batch({nvcv::Image({1, 1}, source.format)});
    auto            dst                 = channeltest::Batch({nvcv::Image({1, 1}, source.format)});
    const NVCVRectI clipped{2, 2, 1, 1};
    const auto      status = cvcudaPasteVarShapeSubmit(op.handle(), nullptr, bg.handle(), src.handle(), nullptr,
                                                       dst.handle(), &clipped, 1, {});
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, status);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    if (status != NVCV_ERROR_INVALID_ARGUMENT)
        return;
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaPasteVarShapeSubmit(op.handle(), nullptr, src.handle(), nullptr,
                                                                     nullptr, src.handle(), nullptr, 0, {}));
}

TEST(OpPaste, ZeroAreaFillCopiesCanvas)
{
    auto       bg         = MakeTensor("HWC", 4, 7, 5);
    auto       dst        = MakeTensor("HWC", 4, 7, 5);
    const auto background = Pattern(7, 5, 4, 7);
    Transfer(bg, background, true);
    cvcuda::Paste op;
    for (const NVCVRectI box : {
             NVCVRectI{0, 0, 0, 2},
             NVCVRectI{0, 0, 3, 0}
    })
    {
        Transfer(dst, Pattern(7, 5, 4, 101), true);
        op(nullptr, bg, {}, {}, dst, &box, 1, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        EXPECT_EQ(background, Transfer(dst, {}, false));
    }
}

TEST(OpPaste, PillowOracleAndIndependentGoldAgree)
{
    cvcuda::Paste   op;
    const NVCVRectI box{-1, 2, 2, 3};
    for (const auto &fixture : pastefixture::cases)
    {
        auto         bg  = MakeTensor("HWC", fixture.channels, 5, 4);
        auto         src = MakeTensor("HWC", fixture.channels, 2, 3);
        auto         dst = MakeTensor("HWC", fixture.channels, 5, 4);
        nvcv::Tensor mask;
        const auto   background = Pattern(5, 4, fixture.channels, 7);
        const auto   source     = Pattern(2, 3, fixture.channels, 19);
        const auto   coverage   = Pattern(2, 3, fixture.maskChannels, 3);
        EXPECT_EQ(fixture.expected,
                  Gold(background, source, coverage, 5, 4, fixture.channels, fixture.maskChannels, box, fixture.fill));
        Transfer(bg, background, true);
        Transfer(src, source, true);
        if (fixture.maskChannels)
        {
            mask = MakeTensor("HWC", fixture.maskChannels, 2, 3);
            Transfer(mask, coverage, true);
        }
        op(nullptr, bg, fixture.fill ? nvcv::Tensor{} : src, mask, dst, &box, 1, {23, 24, 25, 26});
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        EXPECT_EQ(fixture.expected, Transfer(dst, {}, false));
    }
}

TEST(OpPaste, ExactMaskArithmeticAcrossU8Domain)
{
    for (unsigned weighted = 0; weighted <= 255 * 255; ++weighted)
    {
        const unsigned rounded = weighted + 128;
        ASSERT_EQ((weighted + 127) / 255, (rounded + (rounded >> 8)) >> 8);
    }
}

TEST(OpPaste, PaddedStorageAndPerSampleBoxesPreserveSentinels)
{
    cvcuda::Paste                  op;
    const std::array<NVCVRectI, 2> boxes = {
        {{-1, 2, 3, 2}, {5, -1, 3, 2}}
    };
    channeltest::Stream stream;
    for (const auto layout : {nvcv::TENSOR_HWC, nvcv::TENSOR_NHWC, nvcv::TENSOR_CHW, nvcv::TENSOR_NCHW})
        for (int channels : {1, 2, 3, 4})
        {
            const int            samples = layout.rank() == 4 ? 2 : 1;
            channeltest::Buffer  bg(layout, nvcv::TYPE_U8, samples, 5, 7, channels, 13);
            channeltest::Buffer  src(layout, nvcv::TYPE_U8, samples, 2, 3, channels, 17);
            channeltest::Buffer  mask(layout, nvcv::TYPE_U8, samples, 2, 3, 1, 11);
            channeltest::Buffer  dst(layout, nvcv::TYPE_U8, samples, 5, 7, channels, 19);
            std::vector<uint8_t> background;
            std::vector<uint8_t> source;
            std::vector<uint8_t> coverage;
            std::vector<uint8_t> expected;
            for (int sample = 0; sample < samples; ++sample)
            {
                const auto bgPixels   = Pattern(7, 5, channels, 7 + sample);
                const auto srcPixels  = Pattern(3, 2, channels, 19 + sample);
                const auto maskPixels = Pattern(3, 2, 1, 3 + sample);
                const auto gold       = Gold(bgPixels, srcPixels, maskPixels, 7, 5, channels, 1, boxes[sample], false);
                background.insert(background.end(), bgPixels.begin(), bgPixels.end());
                source.insert(source.end(), srcPixels.begin(), srcPixels.end());
                coverage.insert(coverage.end(), maskPixels.begin(), maskPixels.end());
                expected.insert(expected.end(), gold.begin(), gold.end());
            }
            bg.Put(background, samples, 5, 7, channels);
            src.Put(source, samples, 2, 3, channels);
            mask.Put(coverage, samples, 2, 3, 1);
            dst.Put(expected, samples, 5, 7, channels);
            bg.Upload(stream.handle);
            src.Upload(stream.handle);
            mask.Upload(stream.handle);
            dst.Clear(stream.handle);
            op(stream.handle, bg.tensor, src.tensor, mask.tensor, dst.tensor, boxes.data(), samples);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.handle));
            EXPECT_EQ(dst.host, dst.Download());
            EXPECT_EQ(bg.host, bg.Download());
            EXPECT_EQ(src.host, src.Download());
            EXPECT_EQ(mask.host, mask.Download());
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaPasteSubmit(op.handle(), stream.handle, bg.tensor.handle(), src.tensor.handle(),
                                        mask.tensor.handle(), bg.View(1).handle(), boxes.data(), samples, {}));
        }
    for (bool planar : {false, true})
        for (int channels : {1, 2, 3, 4})
        {
            channeltest::ImageBuffer bg(Format(channels, planar), 7, 5, 1);
            channeltest::ImageBuffer src(Format(channels, planar), 3, 2, 2);
            channeltest::ImageBuffer mask(Format(2, planar), 3, 2, 3);
            channeltest::ImageBuffer dst(Format(channels, planar), 7, 5, 4);
            const auto               background = Pattern(7, 5, channels, 7);
            const auto               source     = Pattern(3, 2, channels, 19);
            const auto               coverage   = Pattern(3, 2, 2, 3);
            bg.Put(background);
            src.Put(source);
            mask.Put(coverage);
            bg.Upload(stream.handle);
            src.Upload(stream.handle);
            mask.Upload(stream.handle);
            dst.Upload(stream.handle);
            dst.Put(Gold(background, source, coverage, 7, 5, channels, 2, boxes[0], false));
            auto bgBatch   = channeltest::Batch({bg.image});
            auto srcBatch  = channeltest::Batch({src.image});
            auto maskBatch = channeltest::Batch({mask.image});
            auto dstBatch  = channeltest::Batch({dst.image});
            op(stream.handle, bgBatch, srcBatch, maskBatch, dstBatch, boxes.data(), 1);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.handle));
            EXPECT_EQ(dst.host, dst.Download());
            EXPECT_EQ(bg.host, bg.Download());
            EXPECT_EQ(src.host, src.Download());
            EXPECT_EQ(mask.host, mask.Download());
        }
}

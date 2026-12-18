/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PlanarParityUtils.hpp"

#include <common/ValueTests.hpp>
#include <cvcuda/OpAlphaComposite.hpp>
#include <cvcuda/OpReformat.hpp>
#include <gtest/gtest.h>

#include <random>
#include <string>
#include <tuple>

namespace {

std::vector<uint8_t> GoldAlphaComposite(const std::vector<uint8_t> &background, const std::vector<uint8_t> &foreground,
                                        int channels)
{
    std::vector<uint8_t> gold(background.size());
    for (size_t pixel = 0; pixel < gold.size(); pixel += channels)
    {
        const uint64_t sourceAlpha = foreground[pixel + channels - 1];
        const uint64_t targetAlpha = background[pixel + channels - 1];
        if (sourceAlpha == 0)
        {
            std::copy_n(background.begin() + pixel, channels, gold.begin() + pixel);
            continue;
        }
        const uint64_t denominator = sourceAlpha * 255 + targetAlpha * (255 - sourceAlpha);
        const uint64_t coefficient = sourceAlpha * 255 * 255 * 128 / denominator;
        for (int channel = 0; channel < channels - 1; ++channel)
        {
            const uint64_t accumulated = foreground[pixel + channel] * coefficient
                                       + background[pixel + channel] * (255 * 128 - coefficient) + 16384;
            gold[pixel + channel] = static_cast<uint8_t>((accumulated + accumulated / 256) / 256 / 128);
        }
        const uint64_t roundedAlpha = denominator + 128;
        gold[pixel + channels - 1]  = static_cast<uint8_t>((roundedAlpha + roundedAlpha / 256) / 256);
    }
    return gold;
}

std::vector<uint8_t> Pattern(int height, int width, int channels, unsigned seed, bool alphaPairs = false)
{
    std::mt19937                  engine(seed); // NOSONAR: deterministic test data, not security-sensitive.
    std::uniform_int_distribution distribution(0, 255);
    std::vector<uint8_t>          values(static_cast<size_t>(height) * width * channels);
    for (auto &value : values) value = static_cast<uint8_t>(distribution(engine));
    for (int pixel = 0; pixel < height * width; ++pixel)
        if (alphaPairs)
            values[pixel * channels + channels - 1] = static_cast<uint8_t>(seed == 17 ? pixel / 256 : pixel % 256);
        else if (pixel % 7 == 0)
            values[pixel * channels + channels - 1] = static_cast<uint8_t>(pixel % 2 == 0 ? 0 : 255);
    return values;
}

nvcv::Tensor MakeTensor(const char *layout, int channels, int width, int height)
{
    const std::string name(layout);
    if (name == "HWC")
        return nvcv::Tensor(
            {
                {height, width, channels},
                "HWC"
        },
            nvcv::TYPE_U8);
    if (name == "CHW")
        return nvcv::Tensor(
            {
                {channels, height, width},
                "CHW"
        },
            nvcv::TYPE_U8);
    if (name == "NHWC")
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

void TransferTensor(nvcv::Tensor &tensor, std::vector<uint8_t> &values, bool upload)
{
    const auto data     = tensor.exportData<nvcv::TensorDataStridedCuda>();
    const auto access   = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    const bool planar   = tensor.layout() == nvcv::TENSOR_CHW || tensor.layout() == nvcv::TENSOR_NCHW;
    const int  channels = access->numChannels();
    const int  height   = access->numRows();
    const int  width    = access->numCols();
    for (int sample = 0; sample < access->numSamples(); ++sample)
    {
        std::vector<uint8_t> previous;
        if (!upload && sample > 0)
            previous = values;
        if (planar)
        {
            if (upload)
            {
                const auto planes = nvcv::test::planar::DeinterleaveToPlanes(values, width, height, channels, 1);
                nvcv::test::planar::UploadPlanarSample(*access, sample, planes, width, height, channels, 1);
            }
            else
            {
                const auto planes
                    = nvcv::test::planar::DownloadPlanarSample(*access, sample, width, height, channels, 1);
                values = nvcv::test::planar::InterleaveFromPlanes(planes, width, height, channels, 1);
            }
        }
        else if (upload)
            nvcv::test::planar::UploadInterleavedSample(*access, sample, values, width, height, width * channels);
        else
            values = nvcv::test::planar::DownloadInterleavedSample(*access, sample, width, height, width * channels);
        if (!upload && sample > 0)
        {
            SCOPED_TRACE(sample);
            EXPECT_EQ(previous, values);
        }
    }
}

void CopyImagePlane(std::vector<uint8_t> &values, std::vector<uint8_t> &host, int channels, int planeChannels,
                    int plane, bool upload)
{
    for (size_t pixel = 0; pixel < host.size() / planeChannels; ++pixel)
        for (int channel = 0; channel < planeChannels; ++channel)
        {
            const size_t hostIndex  = pixel * planeChannels + channel;
            const size_t valueIndex = pixel * channels + (planeChannels == 1 ? plane : channel);
            if (upload)
                host[hostIndex] = values[valueIndex];
            else
                values[valueIndex] = host[hostIndex];
        }
}

void TransferImage(nvcv::Image &image, std::vector<uint8_t> &values, bool upload)
{
    const auto data     = image.exportData<nvcv::ImageDataStridedCuda>();
    const auto format   = image.format();
    const auto size     = image.size();
    const int  channels = format.numChannels();
    for (int plane = 0; plane < format.numPlanes(); ++plane)
    {
        const int            planeChannels = format.numPlanes() == 1 ? channels : 1;
        std::vector<uint8_t> host(size.h * size.w * planeChannels);
        if (upload)
            CopyImagePlane(values, host, channels, planeChannels, plane, true);
        const auto &buffer = data->plane(plane);
        if (upload)
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(buffer.basePtr, buffer.rowStride, host.data(), size.w * planeChannels,
                                                size.w * planeChannels, size.h, cudaMemcpyHostToDevice));
        else
        {
            ASSERT_EQ(cudaSuccess, cudaMemcpy2D(host.data(), size.w * planeChannels, buffer.basePtr, buffer.rowStride,
                                                size.w * planeChannels, size.h, cudaMemcpyDeviceToHost));
            CopyImagePlane(values, host, channels, planeChannels, plane, false);
        }
    }
}

} // namespace

class OpAlphaCompositeTensor : public testing::TestWithParam<std::tuple<std::string, int>>
{
};

INSTANTIATE_TEST_SUITE_P(Layouts, OpAlphaCompositeTensor,
                         testing::Combine(testing::Values(std::string("HWC"), std::string("NHWC"), std::string("CHW"),
                                                          std::string("NCHW")),
                                          testing::Values(2, 4)),
                         [](const testing::TestParamInfo<OpAlphaCompositeTensor::ParamType> &info)
                         { return "u8_" + std::get<0>(info.param) + "_" + std::to_string(std::get<1>(info.param)); });

TEST_P(OpAlphaCompositeTensor, correct_output)
{
    const auto &[layout, channels] = GetParam();
    auto bg                        = MakeTensor(layout.c_str(), channels, 33, 9);
    auto fg                        = MakeTensor(layout.c_str(), channels, 33, 9);
    auto dst                       = MakeTensor(layout.c_str(), channels, 33, 9);
    auto bgValues                  = Pattern(9, 33, channels, 17);
    auto fgValues                  = Pattern(9, 33, channels, 29);
    TransferTensor(bg, bgValues, true);
    TransferTensor(fg, fgValues, true);
    cvcuda::AlphaComposite op;
    op(nullptr, bg, fg, dst);
    std::vector<uint8_t> actual(bgValues.size());
    TransferTensor(dst, actual, false);
    EXPECT_EQ(GoldAlphaComposite(bgValues, fgValues, channels), actual);
}

TEST(OpAlphaComposite, exhaustive_alpha_pairs)
{
    auto bg       = MakeTensor("HWC", 4, 256, 256);
    auto fg       = MakeTensor("HWC", 4, 256, 256);
    auto dst      = MakeTensor("HWC", 4, 256, 256);
    auto bgValues = Pattern(256, 256, 4, 17, true);
    auto fgValues = Pattern(256, 256, 4, 29, true);
    TransferTensor(bg, bgValues, true);
    TransferTensor(fg, fgValues, true);
    cvcuda::AlphaComposite op;
    op(nullptr, bg, fg, dst);
    std::vector<uint8_t> actual(bgValues.size());
    TransferTensor(dst, actual, false);
    EXPECT_EQ(GoldAlphaComposite(bgValues, fgValues, 4), actual);
}

TEST(OpAlphaComposite, planar_matches_interleaved)
{
    for (int channels : {2, 4})
    {
        auto bg          = MakeTensor("NHWC", channels, 33, 9);
        auto fg          = MakeTensor("NHWC", channels, 33, 9);
        auto interleaved = MakeTensor("NHWC", channels, 33, 9);
        auto planarBg    = MakeTensor("NCHW", channels, 33, 9);
        auto planarFg    = MakeTensor("NCHW", channels, 33, 9);
        auto planarDst   = MakeTensor("NCHW", channels, 33, 9);
        auto bgValues    = Pattern(9, 33, channels, 17);
        auto fgValues    = Pattern(9, 33, channels, 29);
        TransferTensor(bg, bgValues, true);
        TransferTensor(fg, fgValues, true);
        cvcuda::Reformat reformat;
        reformat(nullptr, bg, planarBg);
        reformat(nullptr, fg, planarFg);
        cvcuda::AlphaComposite op;
        op(nullptr, bg, fg, interleaved);
        op(nullptr, planarBg, planarFg, planarDst);
        std::vector<uint8_t> expected(bgValues.size());
        std::vector<uint8_t> actual(bgValues.size());
        TransferTensor(interleaved, expected, false);
        TransferTensor(planarDst, actual, false);
        EXPECT_EQ(expected, actual);
    }
}

NVCV_TEST_SUITE_P(OpAlphaCompositeVarShape,
                  nvcv::test::ValueList<nvcv::ImageFormat>{nvcv::FMT_LA8, nvcv::FMT_LA8p,
                                                           nvcv::FMT_RGBA8.alphaType(nvcv::AlphaType::UNASSOCIATED),
                                                           nvcv::FMT_RGBA8p.alphaType(nvcv::AlphaType::UNASSOCIATED),
                                                           nvcv::FMT_BGRA8.alphaType(nvcv::AlphaType::UNASSOCIATED),
                                                           nvcv::FMT_BGRA8p.alphaType(nvcv::AlphaType::UNASSOCIATED)});

TEST_P(OpAlphaCompositeVarShape, correct_output)
{
    const auto                        format   = GetParam();
    const int                         channels = format.numChannels();
    nvcv::ImageBatchVarShape          background(2);
    nvcv::ImageBatchVarShape          foreground(2);
    nvcv::ImageBatchVarShape          output(2);
    std::vector<std::vector<uint8_t>> expected;
    for (const auto &size : {
             nvcv::Size2D{17, 5},
             nvcv::Size2D{33, 9}
    })
    {
        nvcv::Image bg(size, format);
        nvcv::Image fg(size, format);
        nvcv::Image dst(size, format);
        auto        bgValues = Pattern(size.h, size.w, channels, 17);
        auto        fgValues = Pattern(size.h, size.w, channels, 29);
        TransferImage(bg, bgValues, true);
        TransferImage(fg, fgValues, true);
        background.pushBack(bg);
        foreground.pushBack(fg);
        output.pushBack(dst);
        expected.push_back(GoldAlphaComposite(bgValues, fgValues, channels));
    }
    cvcuda::AlphaComposite op;
    op(nullptr, background, foreground, output);
    for (int sample = 0; sample < output.numImages(); ++sample)
    {
        auto                 image = output[sample];
        std::vector<uint8_t> actual(expected[sample].size());
        TransferImage(image, actual, false);
        EXPECT_EQ(expected[sample], actual);
    }
}

TEST(OpAlphaComposite_Negative, rejects_invalid_tensors)
{
    cvcuda::AlphaComposite op;
    nvcv::Tensor           valid(
                  {
                      {2, 9, 17, 4},
                      "NHWC"
    },
                  nvcv::TYPE_U8);
    nvcv::Tensor other(
        {
            {2, 9, 17, 4},
            "NHWC"
    },
        nvcv::TYPE_U8);
    for (const auto &invalid : {
             nvcv::Tensor({{2, 9, 17, 4}, "NHWC"},
             nvcv::TYPE_F32),
             nvcv::Tensor({{2, 9, 17, 3}, "NHWC"},
             nvcv::TYPE_U8), nvcv::Tensor({{2, 9, 17, 4}, "NCHW"},
             nvcv::TYPE_U8),
             nvcv::Tensor({{2, 9, 18, 4}, "NHWC"},
             nvcv::TYPE_U8),
             nvcv::Tensor({{2, 9, 17, 4}, "NWCH"},
             nvcv::TYPE_U8)
    })
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaAlphaCompositeSubmit(op.handle(), nullptr, valid.handle(), invalid.handle(), other.handle()));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaAlphaCompositeSubmit(op.handle(), nullptr, valid.handle(), other.handle(), invalid.handle()));
    }
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaAlphaCompositeSubmit(op.handle(), nullptr, valid.handle(), other.handle(), valid.handle()));
    auto tallBackground = MakeTensor("HWC", 4, 1, 524281);
    auto tallForeground = MakeTensor("HWC", 4, 1, 524281);
    auto tallOutput     = MakeTensor("HWC", 4, 1, 524281);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaAlphaCompositeSubmit(op.handle(), nullptr, tallBackground.handle(),
                                                                      tallForeground.handle(), tallOutput.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaAlphaCompositeCreate(nullptr));
}

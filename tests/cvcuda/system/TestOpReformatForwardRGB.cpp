/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cuda_runtime.h>
#include <cvcuda/OpReformat.hpp>
#include <gtest/gtest.h>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorData.hpp>

#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

constexpr int         kRGBChannels       = 3;
constexpr std::size_t kAllocationGuard   = 64;
constexpr uint8_t     kSourceCanary      = 0xA5;
constexpr uint8_t     kDestinationCanary = 0xD7;

enum class ForwardRGBPattern
{
    AllBytes,
    ChannelDistinct,
    Impulse,
    AlternatingBits
};

struct ForwardRGBCase
{
    bool              batched;
    int               samples;
    int               height;
    int               width;
    int               paddingProfile;
    ForwardRGBPattern pattern;
    bool              tightSource = false;

    constexpr ForwardRGBCase(bool isBatched, int numSamples, int imageHeight, int imageWidth, int profile,
                             ForwardRGBPattern inputPattern, bool isTightSource = false)
        : batched(isBatched)
        , samples(numSamples)
        , height(imageHeight)
        , width(imageWidth)
        , paddingProfile(profile)
        , pattern(inputPattern)
        , tightSource(isTightSource)
    {
    }
};

struct ForwardRGBStrides
{
    int64_t     sourceRow;
    int64_t     destinationRow;
    int64_t     destinationPlane;
    int64_t     sourceSample;
    int64_t     destinationSample;
    std::size_t sourcePrefix;
    std::size_t destinationPrefix;
};

static ForwardRGBStrides MakeForwardRGBStrides(const ForwardRGBCase &testCase)
{
    int sourceRowPadding         = 0;
    int destinationRowPadding    = 0;
    int destinationPlanePadding  = 0;
    int sourceSamplePadding      = 0;
    int destinationSamplePadding = 0;
    int sourceOffset             = 0;
    int destinationOffset        = 0;

    const int alignedSourcePadding      = (16 - testCase.width * kRGBChannels % 16) % 16 + 16;
    const int alignedDestinationPadding = (16 - testCase.width % 16) % 16 + 32;

    switch (testCase.paddingProfile)
    {
    case 1:
        sourceRowPadding         = alignedSourcePadding;
        destinationRowPadding    = alignedDestinationPadding;
        destinationPlanePadding  = 32;
        sourceSamplePadding      = 16;
        destinationSamplePadding = 48;
        break;
    case 2:
        sourceRowPadding         = 5;
        sourceSamplePadding      = 11;
        sourceOffset             = 1;
        destinationRowPadding    = alignedDestinationPadding;
        destinationPlanePadding  = 32;
        destinationSamplePadding = 48;
        break;
    case 3:
        sourceRowPadding         = alignedSourcePadding;
        sourceSamplePadding      = 16;
        destinationRowPadding    = 7;
        destinationPlanePadding  = 13;
        destinationSamplePadding = 17;
        destinationOffset        = 3;
        break;
    case 4:
        sourceRowPadding         = 11;
        destinationRowPadding    = 23;
        destinationPlanePadding  = 19;
        sourceSamplePadding      = 29;
        destinationSamplePadding = 37;
        sourceOffset             = 5;
        destinationOffset        = 11;
        break;
    case 5:
        destinationPlanePadding  = 7;
        sourceSamplePadding      = 5;
        destinationSamplePadding = 11;
        sourceOffset             = 16;
        destinationOffset        = 32;
        break;
    default:
        break;
    }

    const int64_t sourceRow        = testCase.width * kRGBChannels + sourceRowPadding;
    const int64_t destinationRow   = testCase.width + destinationRowPadding;
    const int64_t destinationPlane = destinationRow * testCase.height + destinationPlanePadding;
    return {sourceRow,
            destinationRow,
            destinationPlane,
            sourceRow * testCase.height + sourceSamplePadding,
            destinationPlane * kRGBChannels + destinationSamplePadding,
            testCase.tightSource ? 0 : kAllocationGuard + sourceOffset,
            kAllocationGuard + destinationOffset};
}

static nvcv::Tensor WrapForwardRGBSource(NVCVByte *pointer, const ForwardRGBCase &testCase,
                                         const ForwardRGBStrides &strides)
{
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr = pointer;
    if (testCase.batched)
    {
        buffer.strides[0] = strides.sourceSample;
        buffer.strides[1] = strides.sourceRow;
        buffer.strides[2] = kRGBChannels;
        buffer.strides[3] = 1;
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
            nvcv::TensorShape{{testCase.samples, testCase.height, testCase.width, kRGBChannels}, "NHWC"},
            nvcv::TYPE_U8,
            buffer
        });
    }

    buffer.strides[0] = strides.sourceRow;
    buffer.strides[1] = kRGBChannels;
    buffer.strides[2] = 1;
    return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
        nvcv::TensorShape{{testCase.height, testCase.width, kRGBChannels}, "HWC"},
        nvcv::TYPE_U8, buffer
    });
}

static nvcv::Tensor WrapForwardRGBDestination(NVCVByte *pointer, const ForwardRGBCase &testCase,
                                              const ForwardRGBStrides &strides)
{
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr = pointer;
    if (testCase.batched)
    {
        buffer.strides[0] = strides.destinationSample;
        buffer.strides[1] = strides.destinationPlane;
        buffer.strides[2] = strides.destinationRow;
        buffer.strides[3] = 1;
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
            nvcv::TensorShape{{testCase.samples, kRGBChannels, testCase.height, testCase.width}, "NCHW"},
            nvcv::TYPE_U8,
            buffer
        });
    }

    buffer.strides[0] = strides.destinationPlane;
    buffer.strides[1] = strides.destinationRow;
    buffer.strides[2] = 1;
    return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
        nvcv::TensorShape{{kRGBChannels, testCase.height, testCase.width}, "CHW"},
        nvcv::TYPE_U8, buffer
    });
}

struct ForwardRGBDeviceStorage
{
    NVCVByte    *source{};
    NVCVByte    *destination{};
    cudaStream_t stream{};

    ForwardRGBDeviceStorage()                                           = default;
    ForwardRGBDeviceStorage(const ForwardRGBDeviceStorage &)            = delete;
    ForwardRGBDeviceStorage &operator=(const ForwardRGBDeviceStorage &) = delete;

    ~ForwardRGBDeviceStorage()
    {
        if (stream)
        {
            EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
            EXPECT_EQ(cudaSuccess, cudaStreamDestroy(stream));
        }
        if (destination)
        {
            EXPECT_EQ(cudaSuccess, cudaFree(destination));
        }
        if (source)
        {
            EXPECT_EQ(cudaSuccess, cudaFree(source));
        }
    }
};

static uint8_t ForwardRGBInputByte(const ForwardRGBCase &testCase, int sample, int row, int column, int channel)
{
    switch (testCase.pattern)
    {
    case ForwardRGBPattern::AllBytes:
        return static_cast<uint8_t>(sample * 43 + row * testCase.width + column + channel * 85);
    case ForwardRGBPattern::ChannelDistinct:
        return static_cast<uint8_t>(channel * 64 + (sample * 13 + row * 7 + column) % 64);
    case ForwardRGBPattern::Impulse:
    {
        const std::array<int, kRGBChannels>         impulseColumns = {0, testCase.width / 2, testCase.width - 1};
        const int                                   impulseColumn  = impulseColumns[channel];
        constexpr std::array<uint8_t, kRGBChannels> values         = {0x01, 0x80, 0xFF};
        return sample == channel % testCase.samples && row == channel % testCase.height && column == impulseColumn
                 ? values[channel]
                 : 0;
    }
    case ForwardRGBPattern::AlternatingBits:
    {
        constexpr std::array<uint8_t, 4> values = {0x00, 0x55, 0xAA, 0xFF};
        return values[(sample + row + column + channel) % values.size()];
    }
    }
    return 0;
}

static void FillForwardRGBSourceSample(std::vector<uint8_t> &source, const ForwardRGBCase &testCase,
                                       const ForwardRGBStrides &strides, int sample)
{
    for (int row = 0; row < testCase.height; ++row)
    {
        for (int column = 0; column < testCase.width; ++column)
        {
            for (int channel = 0; channel < kRGBChannels; ++channel)
            {
                const std::size_t sourceIndex = strides.sourcePrefix + sample * strides.sourceSample
                                              + row * strides.sourceRow + column * kRGBChannels + channel;
                source[sourceIndex] = ForwardRGBInputByte(testCase, sample, row, column, channel);
            }
        }
    }
}

static void FillForwardRGBExpectedSample(std::vector<uint8_t> &expected, const std::vector<uint8_t> &source,
                                         const ForwardRGBCase &testCase, const ForwardRGBStrides &strides, int sample)
{
    for (int channel = 0; channel < kRGBChannels; ++channel)
    {
        for (int row = 0; row < testCase.height; ++row)
        {
            for (int column = 0; column < testCase.width; ++column)
            {
                const std::size_t sourceIndex = strides.sourcePrefix + sample * strides.sourceSample
                                              + row * strides.sourceRow + column * kRGBChannels + channel;
                const std::size_t destinationIndex = strides.destinationPrefix + sample * strides.destinationSample
                                                   + channel * strides.destinationPlane + row * strides.destinationRow
                                                   + column;
                expected[destinationIndex] = source[sourceIndex];
            }
        }
    }
}

static void RunForwardRGBCase(const ForwardRGBCase &testCase)
{
    ASSERT_TRUE(testCase.batched || testCase.samples == 1);
    ASSERT_TRUE(!testCase.tightSource || testCase.paddingProfile == 0);
    const ForwardRGBStrides strides    = MakeForwardRGBStrides(testCase);
    const std::size_t       sourceSize = strides.sourcePrefix + testCase.samples * strides.sourceSample
                                 + (testCase.tightSource ? 0 : kAllocationGuard);
    const std::size_t destinationSize
        = strides.destinationPrefix + testCase.samples * strides.destinationSample + kAllocationGuard;
    std::vector<uint8_t> source(sourceSize, kSourceCanary);
    std::vector<uint8_t> expected(destinationSize, kDestinationCanary);

    for (int sample = 0; sample < testCase.samples; ++sample)
    {
        FillForwardRGBSourceSample(source, testCase, strides, sample);
    }
    for (int sample = 0; sample < testCase.samples; ++sample)
    {
        FillForwardRGBExpectedSample(expected, source, testCase, strides, sample);
    }

    if (testCase.tightSource)
    {
        ASSERT_EQ(source.size(),
                  static_cast<std::size_t>(testCase.samples * testCase.height * testCase.width * kRGBChannels));
    }

    ForwardRGBDeviceStorage storage;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&storage.source, sourceSize));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&storage.destination, destinationSize));
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&storage.stream));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(storage.source, source.data(), sourceSize, cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(storage.destination, kDestinationCanary, destinationSize));

    nvcv::Tensor sourceTensor = WrapForwardRGBSource(storage.source + strides.sourcePrefix, testCase, strides);
    nvcv::Tensor destinationTensor
        = WrapForwardRGBDestination(storage.destination + strides.destinationPrefix, testCase, strides);
    cvcuda::Reformat reformat;
    ASSERT_NO_THROW(reformat(storage.stream, sourceTensor, destinationTensor));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(storage.stream));

    std::vector<uint8_t> actual(destinationSize);
    std::vector<uint8_t> sourceAfter(sourceSize);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), storage.destination, destinationSize, cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(sourceAfter.data(), storage.source, sourceSize, cudaMemcpyDeviceToHost));
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(source, sourceAfter);
}

static std::vector<ForwardRGBCase> ForwardRGBCases()
{
    constexpr std::array widths
        = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513};
    constexpr std::array        heights  = {1, 2, 7, 8, 9, 15, 16, 17};
    constexpr std::array        batches  = {1, 2, 3, 7, 8, 9};
    constexpr std::array        patterns = {ForwardRGBPattern::AllBytes, ForwardRGBPattern::ChannelDistinct,
                                            ForwardRGBPattern::Impulse, ForwardRGBPattern::AlternatingBits};
    std::vector<ForwardRGBCase> cases;
    for (bool batched : {false, true})
    {
        for (std::size_t index = 0; index < widths.size(); ++index)
        {
            cases.emplace_back(batched, batched ? batches[index % batches.size()] : 1, heights[index % heights.size()],
                               widths[index], static_cast<int>(index % 6), patterns[index % patterns.size()]);
        }
        for (ForwardRGBPattern pattern : patterns)
        {
            cases.emplace_back(batched, batched ? 2 : 1, 17, 33, 1, pattern);
        }
        for (int paddingProfile = 0; paddingProfile < 6; ++paddingProfile)
        {
            cases.emplace_back(batched, batched ? 3 : 1, 3, 257, paddingProfile, ForwardRGBPattern::AllBytes);
        }
        for (int width : {1, 9, 33, 129})
        {
            cases.emplace_back(batched, batched ? 3 : 1, batched ? 3 : 1, width, 0, ForwardRGBPattern::AlternatingBits,
                               true);
        }
    }
    cases.insert(cases.end(), {
                                  { true,     2, 131070,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     2, 131071,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1, 131070,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1, 131071,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1,   2032,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1,   2033,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1,      1, 16129, 0, ForwardRGBPattern::AllBytes,  true},
                                  {false,     1,      1, 16257, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     1,   2032,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     1,   2033,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     1,      1, 16129, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     1,      1, 16257, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,   127,      1,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,   128,      1,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true, 65535,      1,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true, 65536,      1,     1, 0, ForwardRGBPattern::AllBytes,  true},
                                  { true,     1,   2032,     1, 3, ForwardRGBPattern::AllBytes, false},
                                  { true,     1,   2033,     1, 3, ForwardRGBPattern::AllBytes, false}
    });
    return cases;
}

class OpReformatForwardRGB : public ::testing::TestWithParam<ForwardRGBCase>
{
};

TEST_P(OpReformatForwardRGB, tensor_correct_output_byte_exact_strides_and_canaries)
{
    RunForwardRGBCase(GetParam());
}

static std::string ForwardRGBCaseName(const ::testing::TestParamInfo<ForwardRGBCase> &info)
{
    const ForwardRGBCase &testCase = info.param;
    std::ostringstream    name;
    name << (testCase.batched ? "NHWCToNCHW" : "HWCToCHW") << "_W" << testCase.width << "_H" << testCase.height << "_N"
         << testCase.samples << "_Padding" << testCase.paddingProfile << "_Pattern"
         << static_cast<int>(testCase.pattern) << (testCase.tightSource ? "_TightSource" : "_Guarded");
    return name.str();
}

INSTANTIATE_TEST_SUITE_P(ForwardRGB8, OpReformatForwardRGB, ::testing::ValuesIn(ForwardRGBCases()), ForwardRGBCaseName);

struct PackedForwardCase
{
    ForwardRGBCase tensor;
    bool           tightEnds;
    bool           expectedPacked;

    constexpr PackedForwardCase(ForwardRGBCase testCase, bool isTight, bool isExpectedPacked)
        : tensor(testCase)
        , tightEnds(isTight)
        , expectedPacked(isExpectedPacked)
    {
    }
};

class OpReformatPackedForward : public ::testing::TestWithParam<PackedForwardCase>
{
};

static void AppendDivisibleWidthPackedForwardCases(std::vector<PackedForwardCase> &cases, int width)
{
    for (int direction : {0, 1, 2})
    {
        for (int profile : {0, 1, 4, 6})
        {
            cases.emplace_back(ForwardRGBCase{direction != 0, direction == 2 ? 2 : 1, 2033, width, profile,
                                              ForwardRGBPattern::AllBytes, profile == 0},
                               profile == 0, profile != 4);
        }
    }
    for (bool batched : {false, true})
    {
        for (int profile : {2, 3})
        {
            cases.emplace_back(
                ForwardRGBCase{batched, batched ? 2 : 1, 2033, width, profile, ForwardRGBPattern::AllBytes}, false,
                false);
        }
    }
}

static void AppendNonDivisibleWidthPackedForwardCases(std::vector<PackedForwardCase> &cases)
{
    for (int width : {3, 5, 7, 67, 225})
    {
        for (bool batched : {false, true})
        {
            for (int profile : {0, 1})
            {
                cases.emplace_back(ForwardRGBCase{batched, batched ? 2 : 1, 2033, width, profile,
                                                  ForwardRGBPattern::AllBytes, profile == 0},
                                   profile == 0, false);
            }
        }
    }
}

static void AppendPackedGridBoundaryCases(std::vector<PackedForwardCase> &cases)
{
    for (int samples : {127, 128, 65535, 65536})
    {
        cases.emplace_back(ForwardRGBCase{true, samples, 1, 4, 0, ForwardRGBPattern::AllBytes, true}, true,
                           samples != 127);
    }
    for (int height : {524280, 524281})
    {
        for (bool batched : {false, true})
        {
            cases.emplace_back(
                ForwardRGBCase{batched, batched ? 2 : 1, height, 4, 0, ForwardRGBPattern::AllBytes, true}, true, true);
        }
    }
}

static std::vector<PackedForwardCase> PackedForwardCases()
{
    std::vector<PackedForwardCase> cases;
    for (int width : {4, 8, 128, 224})
    {
        AppendDivisibleWidthPackedForwardCases(cases, width);
    }
    AppendNonDivisibleWidthPackedForwardCases(cases);
    AppendPackedGridBoundaryCases(cases);
    return cases;
}

static ForwardRGBStrides PackedForwardStrides(const PackedForwardCase &packed)
{
    const ForwardRGBCase &tensor  = packed.tensor;
    ForwardRGBStrides     strides = MakeForwardRGBStrides(tensor);
    if (tensor.paddingProfile == 6)
    {
        strides.sourceRow         = static_cast<int64_t>(tensor.width) * kRGBChannels + 4;
        strides.destinationRow    = tensor.width + 12;
        strides.destinationPlane  = strides.destinationRow * tensor.height + 20;
        strides.sourceSample      = strides.sourceRow * tensor.height + 28;
        strides.destinationSample = strides.destinationPlane * kRGBChannels + 36;
        strides.sourcePrefix      = kAllocationGuard + 4;
        strides.destinationPrefix = kAllocationGuard + 8;
    }
    if (packed.tightEnds)
    {
        strides.sourcePrefix      = 0;
        strides.destinationPrefix = 0;
    }
    return strides;
}

TEST_P(OpReformatPackedForward, exact_cpu_oracle_independent_strides_tight_ends_canaries)
{
    const PackedForwardCase &packed  = GetParam();
    const ForwardRGBCase    &tensor  = packed.tensor;
    const ForwardRGBStrides  strides = PackedForwardStrides(packed);
    const std::size_t        sourceSize
        = strides.sourcePrefix + tensor.samples * strides.sourceSample + (packed.tightEnds ? 0 : kAllocationGuard);
    const std::size_t destinationSize = strides.destinationPrefix + tensor.samples * strides.destinationSample
                                      + (packed.tightEnds ? 0 : kAllocationGuard);
    if (packed.tightEnds)
    {
        const std::size_t logical
            = static_cast<std::size_t>(tensor.samples) * tensor.height * tensor.width * kRGBChannels;
        ASSERT_EQ(sourceSize, logical);
        ASSERT_EQ(destinationSize, logical);
    }
    std::vector<uint8_t> source(sourceSize, kSourceCanary);
    std::vector<uint8_t> expected(destinationSize, kDestinationCanary);
    for (int sample = 0; sample < tensor.samples; ++sample)
    {
        FillForwardRGBSourceSample(source, tensor, strides, sample);
        FillForwardRGBExpectedSample(expected, source, tensor, strides, sample);
    }
    ForwardRGBDeviceStorage storage;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&storage.source, sourceSize));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&storage.destination, destinationSize));
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&storage.stream));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(storage.source, source.data(), sourceSize, cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(storage.destination, kDestinationCanary, destinationSize));
    const auto    sourceAddress      = reinterpret_cast<uintptr_t>(storage.source + strides.sourcePrefix);
    const auto    destinationAddress = reinterpret_cast<uintptr_t>(storage.destination + strides.destinationPrefix);
    const int64_t oldGridX           = (static_cast<int64_t>(tensor.width) + 127) / 128;
    const int64_t oldGridY           = (static_cast<int64_t>(tensor.height) + 15) / 16;
    const bool    tiny = oldGridX > 0 && oldGridY > 0 && tensor.samples > 0 && oldGridX < 128 && oldGridY < 128
                   && tensor.samples < 128 && oldGridX * oldGridY * tensor.samples < 128;
    const bool eligible = !tiny && tensor.width % 4 == 0 && sourceAddress % 4 == 0 && destinationAddress % 4 == 0
                       && strides.sourceRow % 4 == 0 && strides.sourceSample % 4 == 0 && strides.destinationRow % 4 == 0
                       && strides.destinationPlane % 4 == 0 && strides.destinationSample % 4 == 0;
    ASSERT_EQ(eligible, packed.expectedPacked);
    RecordProperty("expected_prospective_packed", eligible ? "true" : "false");
    RecordProperty("tight_both_allocation_ends", packed.tightEnds ? "true" : "false");
    RecordProperty("source_row_bytes", std::to_string(strides.sourceRow));
    RecordProperty("source_sample_bytes", std::to_string(strides.sourceSample));
    RecordProperty("destination_row_bytes", std::to_string(strides.destinationRow));
    RecordProperty("destination_plane_bytes", std::to_string(strides.destinationPlane));
    RecordProperty("destination_sample_bytes", std::to_string(strides.destinationSample));
    RecordProperty("source_base_offset", std::to_string(strides.sourcePrefix));
    RecordProperty("destination_base_offset", std::to_string(strides.destinationPrefix));
    nvcv::Tensor sourceTensor = WrapForwardRGBSource(storage.source + strides.sourcePrefix, tensor, strides);
    nvcv::Tensor destinationTensor
        = WrapForwardRGBDestination(storage.destination + strides.destinationPrefix, tensor, strides);
    cvcuda::Reformat reformat;
    ASSERT_NO_THROW(reformat(storage.stream, sourceTensor, destinationTensor));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(storage.stream));
    std::vector<uint8_t> actual(destinationSize);
    std::vector<uint8_t> sourceAfter(sourceSize);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), storage.destination, destinationSize, cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(sourceAfter.data(), storage.source, sourceSize, cudaMemcpyDeviceToHost));
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(source, sourceAfter);
}

static std::string PackedForwardName(const ::testing::TestParamInfo<PackedForwardCase> &info)
{
    std::ostringstream name;
    name << ForwardRGBCaseName({info.param.tensor, info.index})
         << (info.param.tightEnds ? "_TightBothEnds" : "_IndependentCanaries")
         << (info.param.expectedPacked ? "_ExpectedPacked" : "_ExpectedFallback");
    return name.str();
}

INSTANTIATE_TEST_SUITE_P(ForwardPackingBoundary, OpReformatPackedForward, ::testing::ValuesIn(PackedForwardCases()),
                         PackedForwardName);

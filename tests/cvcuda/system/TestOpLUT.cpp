/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Definitions.hpp"
#include "LUTPillowFixtures.hpp"

#include <common/ValueTests.hpp>
#include <cvcuda/OpLUT.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorData.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace test = nvcv::test;

namespace {

void CheckCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw nvcv::Exception(nvcv::Status::ERROR_INTERNAL, cudaGetErrorString(status));
}

class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t bytes)
        : size(bytes)
    {
        CheckCuda(cudaMalloc(&data, size));
    }

    ~DeviceBuffer()
    {
        cudaFree(data);
    }

    DeviceBuffer(const DeviceBuffer &)            = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void upload(const std::vector<uint8_t> &host) const
    {
        CheckCuda(cudaMemcpy(data, host.data(), size, cudaMemcpyHostToDevice));
        // Pageable uploads may return after staging; the operator uses a nonblocking stream.
        CheckCuda(cudaStreamSynchronize(nullptr));
    }

    std::vector<uint8_t> download() const
    {
        std::vector<uint8_t> host(size);
        CheckCuda(cudaMemcpy(host.data(), data, size, cudaMemcpyDeviceToHost));
        return host;
    }

    NVCVByte *data{};
    size_t    size;
};

class Stream
{
public:
    Stream()
    {
        CheckCuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking));
    }

    ~Stream()
    {
        cudaStreamSynchronize(value);
        cudaStreamDestroy(value);
    }

    Stream(const Stream &)            = delete;
    Stream &operator=(const Stream &) = delete;

    cudaStream_t value{};
};

std::vector<uint8_t> MakeTable(int channels, bool perChannel)
{
    std::vector<uint8_t> table(256 * (perChannel ? channels : 1));
    for (size_t index = 0; index < table.size(); ++index)
        table[index] = static_cast<uint8_t>(((index % 256) * 73 + (index / 256) * 41 + 19) ^ 165);
    return table;
}

std::vector<uint8_t> LUTGold(const std::vector<uint8_t> &source, int channels, const std::vector<uint8_t> &table)
{
    std::vector<uint8_t> result(source.size());
    for (size_t index = 0; index < source.size(); ++index)
    {
        const size_t channel = table.size() == 256 ? 0 : index % channels;
        result[index]        = table[channel * 256 + source[index]];
    }
    return result;
}

struct Storage
{
    int     width;
    int     height;
    int     channels;
    int     samples;
    bool    planar;
    int64_t base;
    int64_t row;
    int64_t plane;
    int64_t sample;

    size_t bytes() const
    {
        return base + samples * sample + 32;
    }

    size_t offset(int batch, int pixel, int channel) const
    {
        return base + batch * sample + (pixel / width) * row
             + (planar ? channel * plane + pixel % width : (pixel % width) * channels + channel);
    }
};

Storage MakeStorage(int width, int height, int channels, int samples, bool planar, bool pitched, int base = 1)
{
    const int64_t row    = width * (planar ? 1 : channels) + (pitched ? 7 : 0);
    const int64_t plane  = height * row + (pitched ? 9 : 0);
    const int64_t sample = plane * (planar ? channels : 1) + (pitched ? 11 : 0);
    return {width, height, channels, samples, planar, base, row, plane, sample};
}

void AdjustStorageStrides(Storage &storage, int variant, bool pitched, bool output)
{
    if (!pitched && variant < 4)
    {
        storage.row    = (storage.row + 15) / 16 * 16;
        storage.plane  = storage.height * storage.row;
        storage.sample = storage.plane * (storage.planar ? storage.channels : 1);
    }
    if (!pitched && variant == 5 && storage.channels == 3)
    {
        storage.plane  = (storage.plane + 15) / 16 * 16;
        storage.sample = storage.plane * storage.channels;
    }
    if (pitched && output)
    {
        storage.row += 4;
        storage.plane  = storage.height * storage.row + 13;
        storage.sample = storage.plane * (storage.planar ? storage.channels : 1) + 15;
    }
}

nvcv::Tensor WrapTensor(const Storage &storage, NVCVByte *data, bool batched)
{
    const char *layout = batched ? "NHWC" : "HWC";
    if (storage.planar)
        layout = batched ? "NCHW" : "CHW";
    std::vector<int64_t>                dimensions;
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr = data + storage.base;
    for (const char *label = layout; *label; ++label)
    {
        const size_t axis = dimensions.size();
        switch (*label)
        {
        case 'N':
            dimensions.push_back(storage.samples);
            buffer.strides[axis] = storage.sample;
            break;
        case 'C':
            dimensions.push_back(storage.channels);
            buffer.strides[axis] = storage.planar ? storage.plane : 1;
            break;
        case 'H':
            dimensions.push_back(storage.height);
            buffer.strides[axis] = storage.row;
            break;
        case 'W':
            dimensions.push_back(storage.width);
            buffer.strides[axis] = storage.planar ? 1 : storage.channels;
            break;
        default:
            throw std::invalid_argument("Unknown LUT tensor axis");
        }
    }
    const nvcv::TensorShape shape(dimensions.data(), static_cast<int32_t>(dimensions.size()), layout);
    return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
}

nvcv::ImageFormat ByteFormat(int channels, bool planar)
{
    const std::array<nvcv::ImageFormat, 4> interleaved{nvcv::FMT_U8, nvcv::FMT_LA8, nvcv::FMT_RGB8, nvcv::FMT_RGBA8};
    const std::array<nvcv::ImageFormat, 4> planes{nvcv::FMT_U8, nvcv::FMT_LA8p, nvcv::FMT_RGB8p, nvcv::FMT_RGBA8p};
    return (planar ? planes : interleaved).at(channels - 1);
}

nvcv::Image WrapImage(const Storage &storage, NVCVByte *data)
{
    nvcv::ImageDataStridedCuda::Buffer buffer{};
    buffer.numPlanes = storage.planar ? storage.channels : 1;
    for (int plane = 0; plane < buffer.numPlanes; ++plane)
    {
        buffer.planes[plane].basePtr   = data + storage.base + plane * storage.plane;
        buffer.planes[plane].width     = storage.width;
        buffer.planes[plane].height    = storage.height;
        buffer.planes[plane].rowStride = static_cast<int32_t>(storage.row);
    }
    return nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{ByteFormat(storage.channels, storage.planar), buffer});
}

nvcv::Tensor WrapTable(NVCVByte *data, int length, int stride = 1, const char *label = "X")
{
    nvcv::TensorDataStridedCuda::Buffer buffer{};
    buffer.basePtr    = data;
    buffer.strides[0] = stride;
    return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{
        nvcv::TensorShape{{length}, label},
        nvcv::TYPE_U8, buffer
    });
}

std::vector<uint8_t> MakeSource(const Storage &view, int globalSample)
{
    std::vector<uint8_t> dense(view.width * view.height * view.channels);
    for (int pixel = 0; pixel < view.width * view.height; ++pixel)
        for (int channel = 0; channel < view.channels; ++channel)
            dense[pixel * view.channels + channel] = static_cast<uint8_t>(pixel + 43 * globalSample + 67 * channel);
    return dense;
}

class LUTData
{
public:
    LUTData(int variant, int channels, bool pitched = true, int width = 17, int height = 17, bool output = false,
            int batch = 2)
        : variant(variant)
        , channels(channels)
    {
        const bool                        planar  = variant == 2 || variant == 3 || variant == 5;
        const bool                        batched = variant == 1 || variant == 3;
        const int                         count   = variant >= 4 ? 4 : 1;
        const std::array<nvcv::Size2D, 4> sizes{
            {{width, height}, {33, 9}, {1, 257}, {257, 1}}
        };
        for (int image = 0; image < count; ++image)
        {
            const auto &size    = sizes[image];
            const int   padding = 1 + 2 * image + (output ? 2 : 0);
            storage.push_back(
                MakeStorage(size.w, size.h, channels, batched ? batch : 1, planar, pitched, pitched ? padding : 0));
            AdjustStorageStrides(storage.back(), variant, pitched, output);
            buffers.push_back(std::make_unique<DeviceBuffer>(storage.back().bytes()));
            if (variant >= 4)
                images.pushBack(WrapImage(storage.back(), buffers.back()->data));
            else
                tensor = WrapTensor(storage.back(), buffers.back()->data, batched);
        }
    }

    std::vector<std::vector<uint8_t>> source() const
    {
        std::vector<std::vector<uint8_t>> result;
        int                               globalSample = 0;
        for (const Storage &view : storage)
        {
            for (int sample = 0; sample < view.samples; ++sample, ++globalSample)
            {
                result.push_back(MakeSource(view, globalSample));
            }
        }
        return result;
    }

    std::vector<uint8_t> pack(size_t image, const std::vector<std::vector<uint8_t>> &dense, uint8_t sentinel) const
    {
        const Storage       &view = storage[image];
        std::vector<uint8_t> raw(view.bytes(), sentinel);
        for (int sample = 0; sample < view.samples; ++sample)
        {
            const size_t denseIndex = variant >= 4 ? image : sample;
            for (int pixel = 0; pixel < view.width * view.height; ++pixel)
                for (int channel = 0; channel < channels; ++channel)
                    raw[view.offset(sample, pixel, channel)] = dense[denseIndex][pixel * channels + channel];
        }
        return raw;
    }

    void upload(const std::vector<std::vector<uint8_t>> &dense, uint8_t sentinel) const
    {
        for (size_t image = 0; image < buffers.size(); ++image) buffers[image]->upload(pack(image, dense, sentinel));
    }

    void clear(uint8_t sentinel) const
    {
        for (const auto &buffer : buffers) buffer->upload(std::vector<uint8_t>(buffer->size, sentinel));
    }

    void expect(const std::vector<std::vector<uint8_t>> &dense, uint8_t sentinel) const
    {
        for (size_t image = 0; image < buffers.size(); ++image)
        {
            SCOPED_TRACE(image);
            EXPECT_EQ(pack(image, dense, sentinel), buffers[image]->download());
        }
    }

    void invoke(const cvcuda::LUT &op, cudaStream_t stream, const LUTData &destination, const nvcv::Tensor &table) const
    {
        if (variant >= 4)
            op(stream, images, destination.images, table);
        else
            op(stream, tensor, destination.tensor, table);
    }

    int                                        variant;
    int                                        channels;
    std::vector<Storage>                       storage;
    std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    nvcv::Tensor                               tensor;
    nvcv::ImageBatchVarShape                   images{4};
};

void RunGold(int variant, int channels, bool perChannel, bool pitched = true, int width = 17, int height = 17,
             int batch = 2)
{
    SCOPED_TRACE(::testing::Message() << "variant=" << variant << " channels=" << channels
                                      << " perChannel=" << perChannel << " pitched=" << pitched << " width=" << width
                                      << " height=" << height << " batch=" << batch);
    Stream      stream;
    cvcuda::LUT op;
    LUTData     source(variant, channels, pitched, width, height, false, batch);
    LUTData     destination(variant, channels, pitched, width, height, true, batch);
    if (!pitched && variant < 4)
    {
        for (const LUTData *data : {&source, &destination})
        {
            const Storage &view = data->storage[0];
            ASSERT_EQ(0U, reinterpret_cast<uintptr_t>(data->buffers[0]->data + view.base) % 16);
            ASSERT_EQ(0, view.row % 16);
            ASSERT_EQ(0, view.plane % 16);
            ASSERT_EQ(0, view.sample % 16);
        }
    }
    const auto           input     = source.source();
    auto                 hostTable = MakeTable(channels, perChannel);
    DeviceBuffer         tableMemory(hostTable.size() + 2);
    std::vector<uint8_t> tableBytes(tableMemory.size, 0xE7);
    std::ranges::copy(hostTable, tableBytes.begin() + 1);
    tableMemory.upload(tableBytes);
    const auto table = WrapTable(tableMemory.data + 1, static_cast<int>(hostTable.size()));

    std::vector<std::vector<uint8_t>> expected;
    for (const auto &image : input) expected.push_back(LUTGold(image, channels, hostTable));
    source.upload(input, 0xA5);
    destination.clear(0xCD);
    ASSERT_NO_THROW(source.invoke(op, stream.value, destination, table));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    ASSERT_NO_FATAL_FAILURE(destination.expect(expected, 0xCD));
    ASSERT_NO_FATAL_FAILURE(source.expect(input, 0xA5));
    EXPECT_EQ(tableBytes, tableMemory.download());

    // Reuse the operator and table address with new values to catch stale per-block table state.
    for (size_t index = 0; index < hostTable.size(); ++index)
    {
        hostTable[index]      = std::to_integer<uint8_t>(std::byte{hostTable[index]} ^ std::byte{0x5A});
        tableBytes[index + 1] = hostTable[index];
    }
    tableMemory.upload(tableBytes);
    expected.clear();
    for (const auto &image : input) expected.push_back(LUTGold(image, channels, hostTable));

    ASSERT_NO_THROW(source.invoke(op, stream.value, source, table));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    ASSERT_NO_FATAL_FAILURE(source.expect(expected, 0xA5));
    EXPECT_EQ(tableBytes, tableMemory.download());
}

int ContainerLayout(const std::string &name)
{
    const std::array<std::string, 6> variants{"HWC", "NHWC", "CHW", "NCHW", "VarShapeHWC", "VarShapeCHW"};
    const auto                       found = std::ranges::find(variants, name);
    if (found == variants.end())
        throw std::invalid_argument("Unknown LUT container/layout");
    return static_cast<int>(found - variants.begin());
}

void RunGoldModes(int channels, int firstVariant, int lastVariant)
{
    for (int variant = firstVariant; variant <= lastVariant; ++variant)
    {
        SCOPED_TRACE(variant);
        for (bool perChannel : {false, true})
        {
            if (channels == 1 && perChannel)
                continue;
            SCOPED_TRACE(perChannel);
            ASSERT_NO_FATAL_FAILURE(RunGold(variant, channels, perChannel));
        }
    }
}

void RunGoldStorageModes(int variant, int channels, bool perChannel, int width)
{
    ASSERT_NO_FATAL_FAILURE(RunGold(variant, channels, perChannel, false, width, 3, 1));
    ASSERT_NO_FATAL_FAILURE(RunGold(variant, channels, perChannel, true, width, 3, 1));
}

void RunGoldWidths(int variant, int channels, bool perChannel)
{
    for (int width : {1, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097})
    {
        ASSERT_NO_FATAL_FAILURE(RunGoldStorageModes(variant, channels, perChannel, width));
    }
}

void RunGoldTableModes(int variant, int channels)
{
    ASSERT_NO_FATAL_FAILURE(RunGoldWidths(variant, channels, false));
    if (channels > 1)
    {
        ASSERT_NO_FATAL_FAILURE(RunGoldWidths(variant, channels, true));
    }
}

} // namespace

NVCV_TEST_SUITE_P(OpLUTMatrix, test::ValueList<int>{1, 2, 3, 4});

TEST_P(OpLUTMatrix, tensor_nhwc_u8_bit_exact_and_in_place)
{
    ASSERT_NO_FATAL_FAILURE(RunGoldModes(GetParam(), 0, 1));
}

TEST_P(OpLUTMatrix, tensor_nchw_u8_bit_exact_and_in_place)
{
    ASSERT_NO_FATAL_FAILURE(RunGoldModes(GetParam(), 2, 3));
}

TEST_P(OpLUTMatrix, varshape_correct_output_nhwc_u8_bit_exact_and_in_place)
{
    ASSERT_NO_FATAL_FAILURE(RunGoldModes(GetParam(), 4, 4));
}

TEST_P(OpLUTMatrix, varshape_correct_output_nchw_u8_bit_exact_and_in_place)
{
    ASSERT_NO_FATAL_FAILURE(RunGoldModes(GetParam(), 5, 5));
}

NVCV_TEST_SUITE_P(OpLUTTails, test::ValueList<std::string, int, int, int, bool>{
                                  {        "HWC", 1,   1,       1,  true},
                                  {       "NHWC", 4,  32,       8,  true},
                                  {       "NHWC", 2,  17,      17,  true},
                                  {       "NHWC", 3,  17,      17,  true},
                                  {        "HWC", 3,  17,      17, false},
                                  {        "CHW", 3,  17,      17,  true},
                                  {        "HWC", 2, 257,       1,  true},
                                  {        "HWC", 3, 257,       1,  true},
                                  {        "CHW", 2,   1,     257,  true},
                                  {"VarShapeHWC", 4,   1,       1,  true},
                                  {"VarShapeHWC", 2, 513,      17,  true},
                                  {"VarShapeCHW", 2, 513,      17,  true},
                                  {"VarShapeHWC", 1,   1,  524281, false},
                                  {"VarShapeHWC", 2,   1, 1048561,  true},
                                  {"VarShapeCHW", 2,   1, 1048561,  true},
                                  {"VarShapeHWC", 3, 257,       1,  true},
                                  {"VarShapeCHW", 3, 257,       1,  true}
});

TEST_P(OpLUTTails, packed_rows_and_tiny_geometry)
{
    ASSERT_NO_FATAL_FAILURE(RunGold(ContainerLayout(GetParamValue<0>()), GetParamValue<1>(), GetParamValue<4>(), false,
                                    GetParamValue<2>(), GetParamValue<3>()));
}

TEST(OpLUT, byte_stream_small_and_medium_tensor_gold)
{
    const std::array<std::array<int, 3>, 5> shapes{
        {{1, 224, 224}, {8, 224, 224}, {32, 224, 224}, {1, 720, 1280}, {1, 1080, 1920}}
    };
    for (int variant : {1, 3})
    {
        for (bool perChannel : {false, true})
        {
            for (const auto &shape : shapes)
            {
                ASSERT_NO_FATAL_FAILURE(RunGold(variant, 3, perChannel, false, shape[2], shape[1], shape[0]));
            }
        }
    }
}

TEST(OpLUT, byte_stream_channel_tables_tails_and_padding)
{
    for (int channels : {1, 2, 3, 4})
    {
        for (int variant : {0, 1, 2, 3})
        {
            ASSERT_NO_FATAL_FAILURE(RunGoldTableModes(variant, channels));
        }
    }
}

TEST(OpLUT, varshape_planar_c4_vector_body_tails_and_padding)
{
    // These dimensions reach aligned rows in every plane and leave ten-byte scalar tails.
    // The wider case also reaches the second packed group and the next block in X.
    for (int width : {26, 1050})
    {
        for (bool perChannel : {false, true})
        {
            for (bool pitched : {false, true})
            {
                ASSERT_NO_FATAL_FAILURE(RunGold(5, 4, perChannel, pitched, width, 17));
            }
        }
    }
}

TEST(OpLUT, shared_per_channel_tensor_varshape_planar_matches_interleaved)
{
    Stream      stream;
    cvcuda::LUT op;
    for (int channels = 1; channels <= 4; ++channels)
    {
        SCOPED_TRACE(channels);
        const auto           shared = MakeTable(channels, false);
        std::vector<uint8_t> repeated;
        for (int channel = 0; channel < channels; ++channel)
            repeated.insert(repeated.end(), shared.begin(), shared.end());
        DeviceBuffer sharedMemory(shared.size());
        DeviceBuffer repeatedMemory(repeated.size());
        sharedMemory.upload(shared);
        repeatedMemory.upload(repeated);
        const auto sharedTable   = WrapTable(sharedMemory.data, static_cast<int>(shared.size()), 1, "");
        const auto repeatedTable = WrapTable(repeatedMemory.data, static_cast<int>(repeated.size()), 1, "N");
        LUTData    reference(0, channels);
        const auto input = reference.source();
        reference.upload(input, 0xCD);
        reference.invoke(op, stream.value, reference, sharedTable);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        const auto actualReference = reference.buffers[0]->download();
        auto       expected        = input;
        for (int pixel = 0; pixel < 17 * 17; ++pixel)
            for (int channel = 0; channel < channels; ++channel)
                expected[0][pixel * channels + channel]
                    = actualReference[reference.storage[0].offset(0, pixel, channel)];
        for (int variant = 0; variant < 6; ++variant)
        {
            SCOPED_TRACE(variant);
            LUTData data(variant, channels);
            auto    source = data.source();
            auto    gold   = source;
            for (size_t sample = 0; sample < source.size(); ++sample)
            {
                std::ranges::generate(source[sample], [&input, index = size_t{0}]() mutable
                                      { return input[0][index++ % input[0].size()]; });
                std::ranges::generate(gold[sample], [&expected, index = size_t{0}]() mutable
                                      { return expected[0][index++ % expected[0].size()]; });
            }
            data.upload(source, 0xCD);
            data.invoke(op, stream.value, data, repeatedTable);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            ASSERT_NO_FATAL_FAILURE(data.expect(gold, 0xCD));
        }
    }
}

TEST(OpLUT, cpu_gold_matches_pinned_pillow_12_3_0_point)
{
    for (const auto &fixture : lut_pillow::kFixtures)
    {
        const size_t               count = 8 * fixture.channels;
        const std::vector<uint8_t> input(fixture.source.begin(), fixture.source.begin() + count);
        const std::vector<uint8_t> expected(fixture.expected.begin(), fixture.expected.begin() + count);
        EXPECT_EQ(expected, LUTGold(input, fixture.channels, MakeTable(fixture.channels, fixture.perChannel)));
    }
}

TEST(OpLUTDtype_Negative, tensor_input_and_output)
{
    cvcuda::LUT             op;
    const nvcv::TensorShape shape{
        {1, 3, 17, 1},
        "NHWC"
    };
    nvcv::Tensor             good(shape, nvcv::TYPE_U8);
    nvcv::Tensor             table({{256}, "X"}, nvcv::TYPE_U8);
    nvcv::ImageBatchVarShape goodImages(1);
    goodImages.pushBack(nvcv::Image({17, 3}, nvcv::FMT_U8));
    for (const auto &dtype : {nvcv::TYPE_S8, nvcv::TYPE_U16, nvcv::TYPE_S16, nvcv::TYPE_U32, nvcv::TYPE_S32,
                              nvcv::TYPE_F16, nvcv::TYPE_F32, nvcv::TYPE_F64, nvcv::TYPE_2U8})
    {
        SCOPED_TRACE(dtype);
        nvcv::Tensor bad(shape, dtype);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, bad, good, table); }));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, good, bad, table); }));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, bad, bad, table); }));
        if (dtype.numChannels() == 1)
        {
            const nvcv::ImageFormat  format{nvcv::MemLayout::PL, dtype.dataKind(), nvcv::Swizzle::S_X000,
                                           dtype.packing()};
            nvcv::ImageBatchVarShape badImages(1);
            badImages.pushBack(nvcv::Image({17, 3}, format));
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { op(nullptr, badImages, goodImages, table); }));
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { op(nullptr, goodImages, badImages, table); }));
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { op(nullptr, badImages, badImages, table); }));
        }
    }
}

TEST(OpLUTTensor_Negative, shape_layout_and_channels)
{
    cvcuda::LUT             op;
    const nvcv::TensorShape shape{
        {2, 3, 17, 3},
        "NHWC"
    };
    const std::array<nvcv::TensorShape, 10> invalidShapes{
        nvcv::TensorShape{   {1, 3, 17, 3},  "NHWC"},
        nvcv::TensorShape{   {2, 4, 17, 3},  "NHWC"},
        nvcv::TensorShape{   {2, 3, 18, 3},  "NHWC"},
        nvcv::TensorShape{   {2, 3, 17, 4},  "NHWC"},
        nvcv::TensorShape{   {2, 3, 3, 17},  "NCHW"},
        nvcv::TensorShape{         {3, 17},    "HW"},
        nvcv::TensorShape{{2, 1, 3, 17, 3}, "NDHWC"},
        nvcv::TensorShape{   {2, 17, 3, 3},  "NWCH"},
        nvcv::TensorShape{   {2, 3, 17, 5},  "NHWC"},
        nvcv::TensorShape{   {2, 5, 3, 17},  "NCHW"}
    };
    nvcv::Tensor table({{256}, "X"}, nvcv::TYPE_U8);
    for (size_t index = 0; index < invalidShapes.size(); ++index)
    {
        SCOPED_TRACE(index);
        nvcv::Tensor destination(invalidShapes[index], nvcv::TYPE_U8);
        nvcv::Tensor source = index < 5 ? nvcv::Tensor(shape, nvcv::TYPE_U8) : destination;
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
    }
}

TEST(OpLUTTableLength_Negative, not_shared_or_channel_major)
{
    cvcuda::LUT op;
    LUTData     source(1, 3);
    LUTData     destination(1, 3);
    LUTData     images(4, 3);
    LUTData     outputs(4, 3);
    for (int length : {1, 255, 257, 512, 767, 769, 1024})
    {
        SCOPED_TRACE(length);
        nvcv::Tensor table({{length}, "X"}, nvcv::TYPE_U8);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall([&] { source.invoke(op, nullptr, destination, table); }));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { images.invoke(op, nullptr, outputs, table); }));
    }
}

TEST(OpLUTTable_Negative, rank_and_dtype)
{
    cvcuda::LUT op;
    for (int variant : {0, 5})
    {
        SCOPED_TRACE(variant);
        LUTData source(variant, 3);
        LUTData destination(variant, 3);
        for (const auto &dtype : {nvcv::TYPE_U8, nvcv::TYPE_S8, nvcv::TYPE_U16, nvcv::TYPE_F32, nvcv::TYPE_2U8})
        {
            SCOPED_TRACE(dtype);
            const nvcv::Tensor table = dtype == nvcv::TYPE_U8 ? nvcv::Tensor(
                                           nvcv::TensorShape{
                                               {1, 256},
                                               "NC"
            },
                                           dtype)
                                                              : nvcv::Tensor({{256}, "X"}, dtype);
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      nvcv::ProtectCall([&] { source.invoke(op, nullptr, destination, table); }));
        }
    }
}

TEST(OpLUTTable_Negative, noncontiguous_shared_and_channel_major_tables)
{
    cvcuda::LUT op;
    for (int variant : {0, 5})
    {
        SCOPED_TRACE(variant);
        LUTData source(variant, 3);
        LUTData destination(variant, 3);
        for (int length : {256, 768})
        {
            SCOPED_TRACE(length);
            DeviceBuffer memory(length * 2);
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall(
                                                       [&]
                                                       {
                                                           const auto table = WrapTable(memory.data, length, 2);
                                                           source.invoke(op, nullptr, destination, table);
                                                       }));
        }
    }
}

NVCV_TEST_SUITE_P(OpLUTVarShape_Negative, test::ValueList<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});

TEST_P(OpLUTVarShape_Negative, count_geometry_format_and_dtype)
{
    cvcuda::LUT              op;
    nvcv::ImageBatchVarShape source(2);
    nvcv::ImageBatchVarShape destination(2);
    nvcv::Tensor             table({{256}, "X"}, nvcv::TYPE_U8);
    const int                bad = GetParam();
    if (bad >= 10)
    {
        DeviceBuffer         memory(4096);
        std::vector<uint8_t> bytes(memory.size, 0);
        for (int value = 0; value < 256; ++value) bytes[value] = static_cast<uint8_t>(value);
        memory.upload(bytes);
        table = WrapTable(memory.data, 256);
        nvcv::ImageDataStridedCuda::Buffer buffer{};
        buffer.numPlanes = 1;
        for (int plane = 0; plane < 3; ++plane)
        {
            buffer.planes[plane].basePtr   = memory.data + 512 + plane * 128;
            buffer.planes[plane].width     = 1;
            buffer.planes[plane].height    = bad == 11 ? 32769 : 3;
            buffer.planes[plane].rowStride = bad == 11 ? 65536 : 1;
        }
        if (bad == 10)
        {
            for (int invalidSide = 0; invalidSide < 2; ++invalidSide)
            {
                SCOPED_TRACE(invalidSide);
                buffer.numPlanes = invalidSide == 0 ? 1 : 3;
                source.pushBack(nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{nvcv::FMT_RGB8p, buffer}));
                buffer.numPlanes = invalidSide == 1 ? 1 : 3;
                destination.pushBack(nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{nvcv::FMT_RGB8p, buffer}));
                EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                          nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
                source.clear();
                destination.clear();
            }
            return;
        }
        const auto image = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{nvcv::FMT_U8, buffer});
        source.pushBack(image);
        destination.pushBack(image);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
        return;
    }
    for (int image = 0; image < 2; ++image)
    {
        nvcv::ImageFormat inputFormat = nvcv::FMT_RGB8;
        if (bad == 6)
            inputFormat = nvcv::FMT_U16;
        if (bad == 7)
            inputFormat = nvcv::FMT_F32;
        if (bad == 9)
            inputFormat = nvcv::ImageFormat{NVCV_DETAIL_MAKE_NONCOLOR_FMT2(PL, UNSIGNED, XYZ0, ASSOCIATED, X8, X8_Y8)};
        if (bad == 4 && image == 1)
            inputFormat = nvcv::FMT_BGR8;
        nvcv::ImageFormat outputFormat = inputFormat;
        if (bad == 3)
            outputFormat = nvcv::FMT_RGB8p;
        if (bad == 5 && image == 1)
            outputFormat = nvcv::FMT_BGR8;
        if (bad == 8)
            outputFormat = nvcv::FMT_RGBA8;
        source.pushBack(nvcv::Image({17, 3}, inputFormat));
        if (bad != 0 || image == 0)
            destination.pushBack(nvcv::Image(
                {17 + (bad == 1 && image == 1 ? 1 : 0), 3 + (bad == 2 && image == 1 ? 1 : 0)}, outputFormat));
    }
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
}

NVCV_TEST_SUITE_P(OpLUTAlias_Negative, test::ValueList<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

TEST_P(OpLUTAlias_Negative, partial_cross_image_and_table_dst_overlap)
{
    cvcuda::LUT  op;
    DeviceBuffer memory(8192);
    DeviceBuffer tableMemory(256);
    auto         table  = WrapTable(tableMemory.data, 256);
    Storage      input  = MakeStorage(17, 17, 1, 1, false, true, 512);
    Storage      output = input;
    const int    bad    = GetParam();
    if (bad <= 3)
    {
        if (bad == 0)
            ++output.base;
        if (bad == 1)
            --output.base;
        if (bad == 2)
            ++output.row;
        if (bad == 3)
        {
            output.base = 4096;
            table       = WrapTable(memory.data + output.base, 256);
        }
        const auto source      = WrapTensor(input, memory.data, false);
        const auto destination = WrapTensor(output, memory.data, false);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
    }
    else
    {
        nvcv::ImageBatchVarShape source(2);
        nvcv::ImageBatchVarShape destination(2);
        source.pushBack(WrapImage(input, memory.data));
        input.base = 2048;
        source.pushBack(WrapImage(input, memory.data));
        output.base = 4096;
        destination.pushBack(WrapImage(output, memory.data));
        if (bad == 4)
            ++output.base;
        if (bad == 5)
            output.base = 512;
        if (bad == 7)
            output.base = 2049;
        if (bad == 8)
            output.base = 2047;
        if (bad == 6)
        {
            table       = WrapTable(memory.data + output.base, 256);
            output.base = 6144;
        }
        destination.pushBack(WrapImage(output, memory.data));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
    }
}

TEST(OpLUT, disjoint_views_and_source_table_alias_are_valid)
{
    Stream               stream;
    cvcuda::LUT          op;
    DeviceBuffer         memory(1024);
    const auto           hostTable = MakeTable(1, false);
    std::vector<uint8_t> raw(memory.size, 0xCD);
    std::ranges::copy(hostTable, raw.begin());
    memory.upload(raw);
    const auto    table       = WrapTable(memory.data, 256);
    const Storage input       = MakeStorage(16, 16, 1, 1, false, false, 0);
    const Storage output      = MakeStorage(16, 16, 1, 1, false, false, 512);
    const auto    source      = WrapTensor(input, memory.data, false);
    const auto    destination = WrapTensor(output, memory.data, false);
    ASSERT_NO_THROW(op(stream.value, source, destination, table));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    const auto gold = LUTGold(hostTable, 1, hostTable);
    std::ranges::copy(gold, raw.begin() + 512);
    EXPECT_EQ(raw, memory.download());
}

TEST(OpLUT_Negative, imported_tensor_storage_and_launch_limits)
{
    cvcuda::LUT               op;
    std::array<NVCVByte, 256> tableBytes{};
    const auto                table = WrapTable(tableBytes.data(), 256);
    for (const auto &[samples, height, columnStride] : test::ValueList<int, int, int64_t>{
             {65536,              1, 1},
             {    1, 65535 * 32 + 1, 1},
             {    1,              1, 2}
    })
    {
        SCOPED_TRACE(testing::Message() << samples << ", " << height << ", " << columnStride);
        std::vector<NVCVByte>               memory(static_cast<size_t>(samples) * height * columnStride);
        nvcv::TensorDataStridedCuda::Buffer buffer{};
        buffer.basePtr    = memory.data();
        buffer.strides[0] = height * columnStride;
        buffer.strides[1] = columnStride;
        buffer.strides[2] = columnStride;
        buffer.strides[3] = 1;
        const nvcv::TensorShape shape{
            {samples, height, 1, 1},
            "NHWC"
        };
        const auto tensor = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, nvcv::TYPE_U8, buffer});
        ASSERT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, tensor, tensor, table); }));
        std::array<char, 256> message{};
        ASSERT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcvGetLastErrorMessage(message.data(), message.size()));
        EXPECT_STREQ(columnStride == 2
                         ? "Image pixels must have packed channels and columns"
                         : "Images require a nonempty batch up to 65535, positive sizes, and 1-4 channels",
                     message.data());
    }
}

TEST(OpLUT_Negative, empty_varshape)
{
    cvcuda::LUT              op;
    nvcv::ImageBatchVarShape empty(1);
    nvcv::Tensor             table({{256}, "X"}, nvcv::TYPE_U8);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, empty, empty, table); }));
}

TEST(OpLUT_Negative, overlapping_output_planes)
{
    cvcuda::LUT              op;
    DeviceBuffer             sourceMemory(4096);
    DeviceBuffer             destinationMemory(4096);
    Storage                  view = MakeStorage(17, 17, 2, 1, true, true);
    nvcv::ImageBatchVarShape source(1);
    nvcv::ImageBatchVarShape destination(1);
    source.pushBack(WrapImage(view, sourceMemory.data));
    view.plane = 1;
    destination.pushBack(WrapImage(view, destinationMemory.data));
    nvcv::Tensor table({{512}, "X"}, nvcv::TYPE_U8);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, nvcv::ProtectCall([&] { op(nullptr, source, destination, table); }));
}

TEST(OpLUT_Negative, null_handles)
{
    cvcuda::LUT             op;
    const nvcv::TensorShape shape{
        {3, 17, 1},
        "HWC"
    };
    nvcv::Tensor source(shape, nvcv::TYPE_U8);
    nvcv::Tensor destination(shape, nvcv::TYPE_U8);
    nvcv::Tensor table({{256}, "X"}, nvcv::TYPE_U8);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaLUTCreate(nullptr));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTSubmit(nullptr, nullptr, source.handle(), destination.handle(), table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTSubmit(op.handle(), nullptr, nullptr, destination.handle(), table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTSubmit(op.handle(), nullptr, source.handle(), nullptr, table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTSubmit(op.handle(), nullptr, source.handle(), destination.handle(), nullptr));
    nvcv::ImageBatchVarShape inputImages(1);
    nvcv::ImageBatchVarShape outputImages(1);
    inputImages.pushBack(nvcv::Image({17, 3}, nvcv::FMT_U8));
    outputImages.pushBack(nvcv::Image({17, 3}, nvcv::FMT_U8));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTVarShapeSubmit(nullptr, nullptr, inputImages.handle(), outputImages.handle(), table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTVarShapeSubmit(op.handle(), nullptr, nullptr, outputImages.handle(), table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTVarShapeSubmit(op.handle(), nullptr, inputImages.handle(), nullptr, table.handle()));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaLUTVarShapeSubmit(op.handle(), nullptr, inputImages.handle(), outputImages.handle(), nullptr));
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ChannelCopyTestUtils.hpp"

#include <cvcuda/OpDebayer.hpp>
#include <cvcuda/OpReformat.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <random>

namespace {

nvcv::ImageFormat RgbFormat(nvcv::DataType dtype, bool planar)
{
    if (dtype == nvcv::TYPE_U8)
        return planar ? nvcv::FMT_RGB8p : nvcv::FMT_RGB8;
    return {nvcv::ColorModel::RGB,
            nvcv::CSPEC_UNDEFINED,
            nvcv::MemLayout::PITCH_LINEAR,
            nvcv::DataKind::UNSIGNED,
            nvcv::Swizzle::S_XYZ0,
            planar ? nvcv::Packing::X16 : nvcv::Packing::X16_Y16_Z16,
            planar ? nvcv::Packing::X16 : nvcv::Packing::NONE,
            planar ? nvcv::Packing::X16 : nvcv::Packing::NONE};
}

int ReflectedCoordinate(int coordinate, int extent)
{
    const int period  = 2 * (extent - 1);
    const int wrapped = (coordinate % period + period) % period;
    return std::min(wrapped, period - wrapped);
}

template<typename Signal>
int BilinearChroma(const Signal &signal, int row, int column, int color)
{
    int convolution = 0;
    for (int deltaRow = -1; deltaRow <= 1; ++deltaRow)
        for (int deltaColumn = -1; deltaColumn <= 1; ++deltaColumn)
            convolution += signal(row + deltaRow, column + deltaColumn, color) * (deltaRow == 0 ? 2 : 1)
                         * (deltaColumn == 0 ? 2 : 1);
    return convolution / 4;
}

template<typename Signal>
int SeparableChroma(const Signal &signal, int row, int column, int missing)
{
    const int firstAxis = row % 2;
    int       separable = 0;
    for (int outer = -1; outer <= 1; outer += 2)
    {
        int pair = 0;
        for (int inner = -1; inner <= 1; inner += 2)
            pair += signal(row + (firstAxis ? outer : inner), column + (firstAxis ? inner : outer), missing);
        separable += pair / 2;
    }
    return separable / 2;
}

template<typename Value, typename Signal>
std::array<int, 3> CpuGoldPixel(const Signal &signal, int row, int column, int base)
{
    std::array<int, 3> interpolated{};
    for (const int color : {0, 2}) interpolated[color] = BilinearChroma(signal, row, column, color);
    const int greenLeft  = signal(row, column - 1, 1);
    const int greenRight = signal(row, column + 1, 1);
    const int greenAbove = signal(row - 1, column, 1);
    const int greenBelow = signal(row + 1, column, 1);
    interpolated[1]      = (greenLeft + greenRight + greenAbove + greenBelow + 4 * signal(row, column, 1)) / 4;
    if (base != 1)
    {
        const int  center = signal(row, column, base);
        const auto differenceX
            = static_cast<Value>((signal(row, column - 2, base) + signal(row, column + 2, base)) / 2 - center);
        const auto differenceY
            = static_cast<Value>((signal(row - 2, column, base) + signal(row + 2, column, base)) / 2 - center);
        interpolated[1] = ((greenLeft + greenRight) / 2 + (greenAbove + greenBelow) / 2) / 2;
        if (differenceX < differenceY)
            interpolated[1] = (greenLeft + greenRight) / 2;
        else if (differenceY < differenceX)
            interpolated[1] = (greenAbove + greenBelow) / 2;
        const int missing     = 2 - base;
        interpolated[missing] = SeparableChroma(signal, row, column, missing);
    }
    return interpolated;
}

template<typename Value>
void CpuGoldSample(const std::vector<Value> &mosaic, std::vector<Value> &result, int sample, int rows, int columns,
                   int blueRow, int blueColumn)
{
    const auto sensor = [blueRow, blueColumn](int row, int column)
    {
        if ((row & 1) == blueRow && (column & 1) == blueColumn)
            return 2;
        if ((row & 1) != blueRow && (column & 1) != blueColumn)
            return 0;
        return 1;
    };
    const auto signal = [&mosaic, sample, rows, columns, &sensor](int row, int column, int color)
    {
        row    = ReflectedCoordinate(row, rows);
        column = ReflectedCoordinate(column, columns);
        return sensor(row, column) == color ? static_cast<int>(mosaic[(sample * rows + row) * columns + column]) : 0;
    };
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column)
        {
            const int  base         = sensor(row, column);
            const auto interpolated = CpuGoldPixel<Value>(signal, row, column, base);
            const int  pixel        = (sample * rows + row) * columns + column;
            for (int color = 0; color < 3; ++color) result[3 * pixel + color] = interpolated[color];
        }
}

template<typename Value>
std::vector<uint8_t> Bytes(const std::vector<Value> &values)
{
    std::vector<uint8_t> result(values.size() * sizeof(Value));
    std::memcpy(result.data(), values.data(), result.size());
    return result;
}

template<typename Value>
std::vector<uint8_t> CpuGold(const std::vector<Value> &mosaic, int samples, int rows, int columns,
                             const int32_t *positions, int count)
{
    std::vector<Value> result(mosaic.size() * 3);
    for (int sample = 0; sample < samples; ++sample)
    {
        const int pattern    = count == 1 ? 0 : sample;
        const int blueRow    = positions[2 * pattern] ^ 1;
        const int blueColumn = positions[2 * pattern + 1] ^ 1;
        CpuGoldSample(mosaic, result, sample, rows, columns, blueRow, blueColumn);
    }
    return Bytes(result);
}

template<typename Value>
std::vector<Value> Mosaic(int pixels, int mode)
{
    std::mt19937       generator(373); // NOSONAR: deterministic non-security pixel data for regression tests.
    std::vector<Value> result(pixels);
    for (int index = 0; index < pixels; ++index)
    {
        switch (mode)
        {
        case 0:
            result[index] = generator();
            break;
        case 1:
            result[index] = std::numeric_limits<Value>::max();
            break;
        case 2:
            result[index] = index % 2 ? 0 : std::numeric_limits<Value>::max();
            break;
        case 3:
            result[index] = index * 19;
            break;
        default:
            result[index] = index == pixels / 2 ? std::numeric_limits<Value>::max() : 0;
            break;
        }
    }
    return result;
}

template<typename Value>
void TestTensorLayoutPair(nvcv::DataType dtype, nvcv::TensorLayout inputLayout, nvcv::TensorLayout outputLayout,
                          channeltest::Stream &stream, cvcuda::Debayer &op)
{
    const int samples = inputLayout.rank() == 4 ? 3 : 1;
    for (const auto size : {
             nvcv::Size2D{  2,  2},
             nvcv::Size2D{  6,  2},
             nvcv::Size2D{  2,  6},
             nvcv::Size2D{  4,  4},
             nvcv::Size2D{ 34, 10},
             nvcv::Size2D{258,  8}
    })
        for (int mode = 0; mode < 5; ++mode)
        {
            channeltest::Buffer input(inputLayout, dtype, samples, size.h, size.w, 1);
            channeltest::Buffer output(outputLayout, dtype, samples, size.h, size.w, 3);
            input.CompactSingletonStrides();
            const auto mosaic = Mosaic<Value>(samples * size.h * size.w, mode);
            input.Put(Bytes(mosaic), samples, size.h, size.w, 1);
            input.Upload(stream.handle);
            for (int pattern = 0; pattern < 4; ++pattern)
            {
                const int32_t position[]{pattern / 2, pattern % 2};
                output.Clear(stream.handle);
                output.Put(CpuGold(mosaic, samples, size.h, size.w, position, 1), samples, size.h, size.w, 3);
                op(stream.handle, input.tensor, output.tensor, position);
                NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
                EXPECT_EQ(output.Download(), output.host)
                    << inputLayout << " -> " << outputLayout << " pattern=" << pattern << " mode=" << mode;
                EXPECT_EQ(input.Download(), input.host);
            }
            if (samples > 1)
            {
                const int32_t positions[]{0, 1, 1, 0, 1, 1};
                output.Clear(stream.handle);
                output.Put(CpuGold(mosaic, samples, size.h, size.w, positions, samples), samples, size.h, size.w, 3);
                op(stream.handle, input.tensor, output.tensor, positions, samples);
                NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
                EXPECT_EQ(output.Download(), output.host);
            }
        }
}

template<typename Value>
void TestTensors(nvcv::DataType dtype)
{
    channeltest::Stream                     stream;
    cvcuda::Debayer                         op;
    const std::array<nvcv::TensorLayout, 4> layouts{nvcv::TENSOR_HWC, nvcv::TENSOR_CHW, nvcv::TENSOR_NHWC,
                                                    nvcv::TENSOR_NCHW};
    for (const auto inputLayout : layouts)
        for (const auto outputLayout : layouts)
        {
            if (inputLayout.rank() != outputLayout.rank())
                continue;
            TestTensorLayoutPair<Value>(dtype, inputLayout, outputLayout, stream, op);
        }
}

template<typename Value>
void TestBatchLayoutMode(nvcv::DataType dtype, bool planar, int mode, channeltest::Stream &stream, cvcuda::Debayer &op)
{
    nvcv::ImageBatchVarShape              inputBatch(4);
    nvcv::ImageBatchVarShape              outputBatch(4);
    std::vector<channeltest::ImageBuffer> inputs;
    std::vector<channeltest::ImageBuffer> outputs;
    std::vector<std::vector<Value>>       mosaics;
    const std::array<nvcv::Size2D, 4>     sizes{
        {{2, 2}, {6, 2}, {2, 6}, {66, 34}}
    };
    for (int sample = 0; sample < 4; ++sample)
    {
        inputs.emplace_back(channeltest::ImageFormat(dtype, 1, false), sizes[sample].w, sizes[sample].h, sample);
        outputs.emplace_back(RgbFormat(dtype, planar), sizes[sample].w, sizes[sample].h, sample + 3);
        mosaics.push_back(Mosaic<Value>(sizes[sample].w * sizes[sample].h, mode));
        inputs.back().Put(Bytes(mosaics.back()));
        inputs.back().Upload(stream.handle);
        inputBatch.pushBack(inputs.back().image);
        outputBatch.pushBack(outputs.back().image);
    }
    const int32_t positions[]{0, 0, 0, 1, 1, 0, 1, 1};
    for (int configuration = 0; configuration < 5; ++configuration)
    {
        const bool  mixed    = configuration == 4;
        const auto *patterns = mixed ? positions : positions + 2 * configuration;
        for (int sample = 0; sample < 4; ++sample)
        {
            for (size_t plane = 0; plane < outputs[sample].storage.size(); ++plane)
                NVCV_CHECK_THROW(cudaMemsetAsync(outputs[sample].storage[plane].get(), 0xA5,
                                                 outputs[sample].host[plane].size(), stream.handle));
            outputs[sample].Put(CpuGold(mosaics[sample], 1, sizes[sample].h, sizes[sample].w,
                                        mixed ? positions + 2 * sample : patterns, 1));
        }
        op(stream.handle, inputBatch, outputBatch, patterns, mixed ? 4 : 1);
        NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
        for (int sample = 0; sample < 4; ++sample)
        {
            EXPECT_EQ(outputs[sample].Download(), outputs[sample].host);
            EXPECT_EQ(inputs[sample].Download(), inputs[sample].host);
        }
    }
}

template<typename Value>
void TestBatches(nvcv::DataType dtype)
{
    channeltest::Stream stream;
    cvcuda::Debayer     op;
    for (const bool planar : {false, true})
        for (int mode = 0; mode < 5; ++mode) TestBatchLayoutMode<Value>(dtype, planar, mode, stream, op);
}
} // namespace

NVCV_TEST_SUITE_P(OpDebayerTyped, nvcv::test::ValueList<nvcv::DataType>{nvcv::TYPE_U8, nvcv::TYPE_U16});

TEST_P(OpDebayerTyped, tensor_matches_interleaved_cpu_gold_and_preserves_padding)
{
    const auto dtype = GetParam();
    if (dtype == nvcv::TYPE_U8)
        TestTensors<uint8_t>(dtype);
    else
        TestTensors<uint16_t>(dtype);
}

NVCV_TEST_SUITE_P(OpDebayerVarShape, nvcv::test::ValueList<nvcv::DataType>{nvcv::TYPE_U8, nvcv::TYPE_U16});

TEST_P(OpDebayerVarShape, varshape_correct_output_matches_interleaved_cpu_gold_and_preserves_padding)
{
    const auto dtype = GetParam();
    if (dtype == nvcv::TYPE_U8)
        TestBatches<uint8_t>(dtype);
    else
        TestBatches<uint16_t>(dtype);
}

TEST(OpDebayer, planar_matches_interleaved_reformat_bit_exact)
{
    channeltest::Stream stream;
    cvcuda::Debayer     op;
    cvcuda::Reformat    reformat;
    const int32_t       patterns[]{0, 0, 0, 1, 1, 0, 1, 1};
    for (const auto dtype : {nvcv::TYPE_U8, nvcv::TYPE_U16})
    {
        channeltest::Buffer input(nvcv::TENSOR_NCHW, dtype, 4, 6, 10, 1);
        input.Put(channeltest::Patterns(240, dtype.strideBytes(), 0), 4, 6, 10, 1);
        input.Upload(stream.handle);
        nvcv::Tensor interInput(
            {
                {4, 6, 10, 1},
                "NHWC"
        },
            dtype);
        nvcv::Tensor interOutput(
            {
                {4, 6, 10, 3},
                "NHWC"
        },
            dtype);
        nvcv::Tensor planar(
            {
                {4, 3, 6, 10},
                "NCHW"
        },
            dtype);
        channeltest::Buffer actual(nvcv::TENSOR_NHWC, dtype, 4, 6, 10, 3);
        channeltest::Buffer expected(nvcv::TENSOR_NHWC, dtype, 4, 6, 10, 3);
        actual.Clear(stream.handle);
        expected.Clear(stream.handle);
        reformat(stream.handle, input.tensor, interInput);
        op(stream.handle, interInput, interOutput, patterns, 4);
        op(stream.handle, input.tensor, planar, patterns, 4);
        reformat(stream.handle, planar, actual.tensor);
        reformat(stream.handle, interOutput, expected.tensor);
        NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
        EXPECT_EQ(actual.Download(), expected.Download());
    }
}

TEST(OpDebayer, tiny_known_rgb_and_pattern_origin)
{
    channeltest::Stream stream;
    cvcuda::Debayer     op;
    channeltest::Buffer input(nvcv::TENSOR_HWC, nvcv::TYPE_U8, 1, 2, 2, 1);
    channeltest::Buffer output(nvcv::TENSOR_HWC, nvcv::TYPE_U8, 1, 2, 2, 3);
    input.Put({10, 20, 30, 40}, 1, 2, 2, 1);
    input.Upload(stream.handle);
    output.Clear(stream.handle);
    output.Put({10, 25, 40, 10, 20, 40, 10, 30, 40, 10, 25, 40}, 1, 2, 2, 3);
    const int32_t position[]{0, 0};
    op(stream.handle, input.tensor, output.tensor, position);
    NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
    EXPECT_EQ(output.Download(), output.host);
}

TEST(OpDebayer, tall_images_cross_cuda_grid_boundary)
{
    channeltest::Stream stream;
    cvcuda::Debayer     op;
    const int           rows    = 524282;
    const int           columns = 2;
    const int32_t       position[]{1, 0};
    for (const auto dtype : {nvcv::TYPE_U8, nvcv::TYPE_U16})
    {
        const int                  laneBytes = dtype.strideBytes();
        const std::vector<uint8_t> mosaic(rows * columns * laneBytes, 7);
        const std::vector<uint8_t> rgb(mosaic.size() * 3, 7);
        channeltest::Buffer        input(nvcv::TENSOR_HWC, dtype, 1, rows, columns, 1);
        channeltest::Buffer        output(nvcv::TENSOR_CHW, dtype, 1, rows, columns, 3);
        input.Put(mosaic, 1, rows, columns, 1);
        input.Upload(stream.handle);
        output.Clear(stream.handle);
        output.Put(rgb, 1, rows, columns, 3);
        op(stream.handle, input.tensor, output.tensor, position);
        NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
        EXPECT_EQ(output.Download(), output.host);
        channeltest::ImageBuffer batchInput(channeltest::ImageFormat(dtype, 1, false), columns, rows);
        channeltest::ImageBuffer batchOutput(RgbFormat(dtype, true), columns, rows);
        batchInput.Put(mosaic);
        batchInput.Upload(stream.handle);
        batchOutput.Upload(stream.handle);
        batchOutput.Put(rgb);
        nvcv::ImageBatchVarShape source(1);
        nvcv::ImageBatchVarShape destination(1);
        source.pushBack(batchInput.image);
        destination.pushBack(batchOutput.image);
        op(stream.handle, source, destination, position);
        NVCV_CHECK_THROW(cudaStreamSynchronize(stream.handle));
        EXPECT_EQ(batchOutput.Download(), batchOutput.host);
    }
}

TEST(OpDebayer_Negative, tensor_contract)
{
    cvcuda::Debayer op;
    const int32_t   position[]{0, 0};
    nvcv::Tensor    input(
           {
               {2, 6, 8, 1},
               "NHWC"
    },
           nvcv::TYPE_U8);
    nvcv::Tensor output(
        {
            {2, 6, 8, 3},
            "NHWC"
    },
        nvcv::TYPE_U8);
    const auto submit = [&op, &input, &output](const int32_t *positions, int count)
    {
        return cvcudaDebayerSubmit(op.handle(), nullptr, input.handle(), output.handle(), positions, count);
    };
    EXPECT_EQ(submit(nullptr, 1), NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(submit(position, 0), NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(submit(position, -1), NVCV_ERROR_INVALID_ARGUMENT);
    const int32_t invalid[]{0, 0, 2, 0};
    EXPECT_EQ(submit(invalid, 2), NVCV_ERROR_INVALID_ARGUMENT);
    const int32_t invalidNegative[]{-1, 0};
    EXPECT_EQ(submit(invalidNegative, 1), NVCV_ERROR_INVALID_ARGUMENT);
    const int32_t three[]{0, 0, 0, 1, 1, 0};
    EXPECT_EQ(submit(three, 3), NVCV_ERROR_INVALID_ARGUMENT);
    for (const auto dtype : {nvcv::TYPE_S8, nvcv::TYPE_S16, nvcv::TYPE_U32, nvcv::TYPE_S32, nvcv::TYPE_F16,
                             nvcv::TYPE_F32, nvcv::TYPE_F64})
    {
        nvcv::Tensor unsupported(
            {
                {2, 6, 8, 1},
                "NHWC"
        },
            dtype);
        EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, unsupported.handle(), output.handle(), position, 1),
                  NVCV_ERROR_INVALID_ARGUMENT);
    }
    for (const auto &shape : {
             nvcv::TensorShape{{2, 5, 8, 1}, "NHWC"},
             nvcv::TensorShape{{2, 6, 7, 1}, "NHWC"},
             nvcv::TensorShape{{2, 6, 8, 2}, "NHWC"},
             nvcv::TensorShape{     {2, 48},   "NC"}
    })
    {
        nvcv::Tensor invalidInput(shape, nvcv::TYPE_U8);
        EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, invalidInput.handle(), output.handle(), position, 1),
                  NVCV_ERROR_INVALID_ARGUMENT);
    }
    for (const auto &shape : {
             nvcv::TensorShape{{2, 6, 8, 1}, "NHWC"},
             nvcv::TensorShape{{2, 6, 8, 4}, "NHWC"},
             nvcv::TensorShape{{1, 6, 8, 3}, "NHWC"},
             nvcv::TensorShape{{2, 8, 8, 3}, "NHWC"},
             nvcv::TensorShape{   {6, 8, 3},  "HWC"}
    })
    {
        nvcv::Tensor invalidOutput(shape, nvcv::TYPE_U8);
        EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, input.handle(), invalidOutput.handle(), position, 1),
                  NVCV_ERROR_INVALID_ARGUMENT);
    }
    nvcv::Tensor wrongDtype(output.shape(), nvcv::TYPE_U16);
    EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, input.handle(), wrongDtype.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    nvcv::TensorDataStridedCuda::Buffer aliasData{};
    const auto                          outputData = output.exportData<nvcv::TensorDataStridedCuda>();
    for (int axis = 0; axis < outputData->rank(); ++axis) aliasData.strides[axis] = outputData->stride(axis);
    aliasData.basePtr = reinterpret_cast<NVCVByte *>(input.exportData<nvcv::TensorDataStridedCuda>()->basePtr());
    auto alias        = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(output.shape(), output.dtype(), aliasData));
    EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, input.handle(), alias.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerCreate(nullptr), NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerSubmit(nullptr, nullptr, input.handle(), output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, nullptr, output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerSubmit(op.handle(), nullptr, input.handle(), nullptr, position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
}

TEST(OpDebayer_Negative, varshape_contract)
{
    cvcuda::Debayer         op;
    const int32_t           position[]{0, 0};
    const nvcv::ImageFormat rgb16 = RgbFormat(nvcv::TYPE_U16, false);
    for (const auto format : {nvcv::FMT_U16, nvcv::FMT_RGBA8, nvcv::FMT_BGR8, rgb16})
    {
        nvcv::ImageBatchVarShape input(1);
        nvcv::ImageBatchVarShape output(1);
        input.pushBack(nvcv::Image({8, 6}, nvcv::FMT_U8));
        output.pushBack(nvcv::Image({8, 6}, format));
        EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), output.handle(), position, 1),
                  NVCV_ERROR_INVALID_ARGUMENT);
    }
    nvcv::ImageBatchVarShape input(2);
    nvcv::ImageBatchVarShape output(2);
    input.pushBack(nvcv::Image({8, 6}, nvcv::FMT_U8));
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    output.pushBack(nvcv::Image({10, 6}, nvcv::FMT_RGB8));
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    input.pushBack(nvcv::Image({8, 6}, nvcv::FMT_U16));
    output.pushBack(nvcv::Image({8, 6}, nvcv::FMT_RGB8));
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, nullptr, output.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), nullptr, position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
}

TEST(OpDebayer_Negative, varshape_odd_sizes_and_duplicate_outputs)
{
    cvcuda::Debayer op;
    const int32_t   position[]{0, 0};
    for (const auto size : {
             nvcv::Size2D{8, 5},
             nvcv::Size2D{7, 6}
    })
    {
        nvcv::ImageBatchVarShape source(1);
        nvcv::ImageBatchVarShape destination(1);
        source.pushBack(nvcv::Image(size, nvcv::FMT_U8));
        destination.pushBack(nvcv::Image(size, nvcv::FMT_RGB8));
        EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, source.handle(), destination.handle(), position, 1),
                  NVCV_ERROR_INVALID_ARGUMENT);
    }
    nvcv::ImageBatchVarShape source(2);
    nvcv::ImageBatchVarShape destination(2);
    const nvcv::Image        image({8, 6}, nvcv::FMT_RGB8p);
    for (int sample = 0; sample < 2; ++sample)
    {
        source.pushBack(nvcv::Image({8, 6}, nvcv::FMT_U8));
        destination.pushBack(image);
    }
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, source.handle(), destination.handle(), position, 1),
              NVCV_ERROR_INVALID_ARGUMENT);
}

TEST(OpDebayer, empty_varshape)
{
    cvcuda::Debayer          op;
    nvcv::ImageBatchVarShape input(1);
    nvcv::ImageBatchVarShape output(1);
    const int32_t            position[]{0, 0};
    EXPECT_EQ(cvcudaDebayerVarShapeSubmit(op.handle(), nullptr, input.handle(), output.handle(), position, 1),
              NVCV_SUCCESS);
}

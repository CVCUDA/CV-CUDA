/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../CppBenchUtils.hpp"
#include "ops/generated/BenchDebayerConfig.hpp"

#include <cvcuda/OpDebayer.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<int32_t> Patterns(const std::string &pattern, int samples)
{
    const std::array<std::string, 4> names{"BGGR", "GBRG", "GRBG", "RGGB"};
    const auto                       found = std::find(names.begin(), names.end(), pattern);
    if (pattern != "MIXED" && found == names.end())
        throw std::invalid_argument("Invalid Bayer pattern");
    std::vector<int32_t> result;
    for (int index = 0; index < (pattern == "MIXED" ? samples : 1); ++index)
    {
        const int value = pattern == "MIXED" ? index % 4 : static_cast<int>(found - names.begin());
        result.push_back(value / 2);
        result.push_back(value % 2);
    }
    return result;
}

template<typename Value>
nvcv::ImageFormat RgbFormat(bool planar)
{
    if constexpr (sizeof(Value) == 1)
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
} // namespace

template<typename Value>
void debayer(nvbench::state &state, nvbench::type_list<Value>)
try
{
    const auto shape     = benchutils::GetShape<3, int3>(state.get_string("shape"));
    const auto layout    = state.get_string("layout");
    const auto kind      = benchutils::GetInputKind(state.get_string("inputKind"));
    const auto positions = Patterns(state.get_string("pattern"), shape.x);
    const int  count     = positions.size() / 2;
    const bool planar    = layout == "NCHW";
    const bool fake      = layout == "NCHW_FAKE";
    if ((layout != "NHWC" && !planar && !fake) || (fake && kind != benchutils::InputKind::Tensor))
    {
        state.skip("Unsupported Debayer benchmark layout/container combination");
        return;
    }
    const int64_t bytes = static_cast<int64_t>(shape.x) * shape.y * shape.z * sizeof(Value);
    state.add_global_memory_reads(fake ? 5 * bytes : bytes);
    state.add_global_memory_writes(fake ? 7 * bytes : 3 * bytes);
    cvcuda::Debayer op;
    if (kind == benchutils::InputKind::Tensor)
    {
        const auto dtype = benchutils::GetDataType<Value>();
        const nvcv::TensorShape sourceShape = planar || fake ? nvcv::TensorShape{{shape.x, 1, shape.y, shape.z}, "NCHW"}
                                                            : nvcv::TensorShape{{shape.x, shape.y, shape.z, 1}, "NHWC"};
        const nvcv::TensorShape outputShape = planar || fake ? nvcv::TensorShape{{shape.x, 3, shape.y, shape.z}, "NCHW"}
                                                            : nvcv::TensorShape{{shape.x, shape.y, shape.z, 3}, "NHWC"};
        nvcv::Tensor source(sourceShape, dtype);
        nvcv::Tensor destination(outputShape, dtype);
        benchutils::FillTensor<Value>(source, benchutils::CheckerboardValues<Value>());
        if (fake)
        {
            nvcv::Tensor interSource(
                {
                    {shape.x, shape.y, shape.z, 1},
                    "NHWC"
            },
                dtype);
            nvcv::Tensor interDestination(
                {
                    {shape.x, shape.y, shape.z, 3},
                    "NHWC"
            },
                dtype);
            cvcuda::Reformat reformat;
            benchutils::warmup_and_exec(state, BENCH_DEBAYER_WARMUP_ITERATIONS,
                                        [&op, &reformat, &source, &destination, &interSource, &interDestination,
                                         &positions, count](cudaStream_t stream)
                                        {
                                            reformat(stream, source, interSource);
                                            op(stream, interSource, interDestination, positions.data(), count);
                                            reformat(stream, interDestination, destination);
                                        });
        }
        else
            benchutils::warmup_and_exec(state, BENCH_DEBAYER_WARMUP_ITERATIONS,
                                        [&op, &source, &destination, &positions, count](cudaStream_t stream)
                                        { op(stream, source, destination, positions.data(), count); });
    }
    else
    {
        nvcv::ImageBatchVarShape source(shape.x);
        nvcv::ImageBatchVarShape destination(shape.x);
        benchutils::FillImageBatch<Value>(source, long2{shape.z, shape.y}, long2{0, 0},
                                          benchutils::CheckerboardValues<Value>());
        for (int index = 0; index < shape.x; ++index)
            destination.pushBack(nvcv::Image({shape.z, shape.y}, RgbFormat<Value>(planar)));
        benchutils::warmup_and_exec(state, BENCH_DEBAYER_WARMUP_ITERATIONS,
                                    [&op, &source, &destination, &positions, count](cudaStream_t stream)
                                    { op(stream, source, destination, positions.data(), count); });
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

NVBENCH_BENCH_TYPES(debayer, NVBENCH_TYPE_AXES(BENCH_DEBAYER_TYPES))
BENCH_DEBAYER_AXES;

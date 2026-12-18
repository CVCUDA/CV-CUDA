/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../CppBenchUtils.hpp"
#include "ops/generated/BenchPasteConfig.hpp"

#include <cvcuda/OpPaste.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <array>
#include <string_view>

inline void PasteTensor(nvbench::state &state, const int3 &shape, int channels, std::string_view layout,
                        std::string_view mode)
{
    const bool    planar = layout == "NCHW";
    const bool    fake   = layout == "NCHW_FAKE";
    const bool    masked = mode == "masked";
    const bool    fill   = mode == "fill";
    cvcuda::Paste op;
    const auto    nativeLayout = planar ? nvcv::TENSOR_NCHW : nvcv::TENSOR_NHWC;
    const nvcv::TensorShape imageShape = planar
        ? nvcv::TensorShape{{shape.x, channels, shape.y, shape.z}, nativeLayout}
        : nvcv::TensorShape{{shape.x, shape.y, shape.z, channels}, nativeLayout};
    const nvcv::TensorShape maskShape = planar
        ? nvcv::TensorShape{{shape.x, 1, shape.y, shape.z}, nativeLayout}
        : nvcv::TensorShape{{shape.x, shape.y, shape.z, 1}, nativeLayout};
    nvcv::Tensor background(imageShape, nvcv::TYPE_U8);
    nvcv::Tensor source;
    nvcv::Tensor out(imageShape, nvcv::TYPE_U8);
    nvcv::Tensor mask;
    benchutils::FillTensor<uint8_t>(background, benchutils::CheckerboardValues<uint8_t>());
    if (!fill)
    {
        source = nvcv::Tensor(imageShape, nvcv::TYPE_U8);
        benchutils::FillTensor<uint8_t>(source, benchutils::CheckerboardValues<uint8_t>());
    }
    if (masked)
    {
        mask = nvcv::Tensor(maskShape, nvcv::TYPE_U8);
        benchutils::FillTensor<uint8_t>(mask, benchutils::LcgValues<uint8_t>());
    }
    if (fake)
    {
        nvcv::Tensor planarBg(
            {
                {shape.x, channels, shape.y, shape.z},
                "NCHW"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor planarSrc(planarBg.shape(), nvcv::TYPE_U8);
        nvcv::Tensor planarOut(planarBg.shape(), nvcv::TYPE_U8);
        nvcv::Tensor planarMask(
            {
                {shape.x, 1, shape.y, shape.z},
                "NCHW"
        },
            nvcv::TYPE_U8);
        benchutils::FillTensor<uint8_t>(planarBg, benchutils::CheckerboardValues<uint8_t>());
        benchutils::FillTensor<uint8_t>(planarSrc, benchutils::CheckerboardValues<uint8_t>());
        benchutils::FillTensor<uint8_t>(planarMask, benchutils::LcgValues<uint8_t>());
        cvcuda::Reformat reformat;
        benchutils::warmup_and_exec(state, BENCH_PASTE_WARMUP_ITERATIONS,
                                    [&reformat, &planarBg, &background, &planarSrc, &source, &planarMask, &mask, &op,
                                     &out, &planarOut](cudaStream_t stream)
                                    {
                                        reformat(stream, planarBg, background);
                                        reformat(stream, planarSrc, source);
                                        reformat(stream, planarMask, mask);
                                        op(stream, background, source, mask, out);
                                        reformat(stream, out, planarOut);
                                    });
    }
    else
        benchutils::warmup_and_exec(state, BENCH_PASTE_WARMUP_ITERATIONS,
                                    [&op, &background, fill, &source, masked, &mask, &out](cudaStream_t stream)
                                    {
                                        op(stream, background, fill ? nvcv::Tensor{} : source,
                                           masked ? mask : nvcv::Tensor{}, out, nullptr, 0, {23, 24, 25, 26});
                                    });
}

inline void PasteVarShape(nvbench::state &state, const int3 &shape, int channels, bool planar)
{
    cvcuda::Paste            op;
    nvcv::ImageBatchVarShape background(shape.x);
    nvcv::ImageBatchVarShape source(shape.x);
    nvcv::ImageBatchVarShape mask(shape.x);
    nvcv::ImageBatchVarShape out(shape.x);
    const auto               rgbaFormat = planar ? nvcv::FMT_RGBA8p : nvcv::FMT_RGBA8;
    const auto               rgbFormat  = planar ? nvcv::FMT_RGB8p : nvcv::FMT_RGB8;
    const auto               format = (channels == 4 ? rgbaFormat : rgbFormat).alphaType(nvcv::AlphaType::UNASSOCIATED);
    const std::array<nvcv::ImageBatchVarShape *, 3> batches  = {&background, &source, &out};
    constexpr std::array<int, 3>                    values   = {17, 201, 0};
    const int                                       rowBytes = shape.z * (planar ? 1 : channels);
    for (int sample = 0; sample < shape.x; ++sample)
    {
        for (int operand = 0; operand < 3; ++operand)
        {
            nvcv::Image image({shape.z, shape.y}, format);
            const auto  data = image.exportData<nvcv::ImageDataStridedCuda>();
            for (int plane = 0; plane < data->numPlanes(); ++plane)
            {
                const auto &buffer = data->plane(plane);
                CUDA_CHECK_ERROR(cudaMemset2D(buffer.basePtr, buffer.rowStride, values[operand], rowBytes, shape.y));
            }
            batches[operand]->pushBack(image);
        }
    }
    benchutils::FillImageBatch<uint8_t>(mask, {shape.z, shape.y}, {0, 0}, benchutils::LcgValues<uint8_t>(),
                                        nvcv::FMT_U8);
    benchutils::warmup_and_exec(state, BENCH_PASTE_WARMUP_ITERATIONS,
                                [&op, &background, &source, &mask, &out](cudaStream_t stream)
                                { op(stream, background, source, mask, out); });
}

template<class T>
inline void paste(nvbench::state &state, nvbench::type_list<T>)
try
{
    const int3    shape    = benchutils::GetShape<3, int3>(state.get_string("shape"));
    const auto    layout   = state.get_string("layout");
    const auto    mode     = state.get_string("mode");
    const bool    planar   = layout == "NCHW";
    const bool    fake     = layout == "NCHW_FAKE";
    const bool    masked   = mode == "masked";
    const bool    fill     = mode == "fill";
    const auto    kind     = benchutils::GetInputKind(state.get_string("inputKind"));
    constexpr int channels = nvcv::cuda::NumElements<T>;
    const int64_t bytes    = static_cast<int64_t>(shape.x) * shape.y * shape.z * channels;
    state.add_global_memory_reads(bytes * (fill ? 1 : 2) + (masked ? bytes / channels : 0)
                                  + (fake ? bytes * 3 + bytes / channels : 0));
    state.add_global_memory_writes(bytes * (fake ? 4 : 1) + (fake ? bytes / channels : 0));
    if (kind == benchutils::InputKind::Tensor)
    {
        PasteTensor(state, shape, channels, layout, mode);
    }
    else
    {
        PasteVarShape(state, shape, channels, planar);
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

NVBENCH_BENCH_TYPES(paste, NVBENCH_TYPE_AXES(BENCH_PASTE_TYPES))
BENCH_PASTE_AXES;

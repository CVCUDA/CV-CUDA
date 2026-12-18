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

#include "../CppBenchUtils.hpp"
#include "ops/generated/BenchLUTConfig.hpp"

#include <cvcuda/OpLUT.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <cstdint>
#include <type_traits>

template<typename T>
inline void lut(nvbench::state &state, nvbench::type_list<T>)
try
{
    int3                        shape     = benchutils::GetShape<3, int3>(state.get_string("shape"));
    auto                        layout    = benchutils::GetStringParam(state, "layout", "NHWC");
    const benchutils::InputKind inputKind = benchutils::GetInputKind(state.get_string("inputKind"));
    auto                        tableKind = benchutils::GetStringParam(state, "tableKind", "SHARED");

    const bool isPlanar     = layout == "NCHW";
    const bool isFakePlanar = layout == "NCHW_FAKE";
    if (layout != "NHWC" && !isPlanar && !isFakePlanar)
    {
        state.skip("LUT benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts");
        return;
    }
    if (isFakePlanar && inputKind == benchutils::InputKind::VarShape)
    {
        state.skip("Fake-planar (NCHW_FAKE) LUT benchmark is tensor-only");
        return;
    }
    if (tableKind != "SHARED" && tableKind != "PER_CHANNEL")
    {
        state.skip("LUT benchmark supports only SHARED and PER_CHANNEL tables");
        return;
    }

    using BT = typename nvcv::cuda::BaseType<T>;
    static_assert(std::is_same_v<BT, uint8_t>);
    constexpr int channels = nvcv::cuda::NumElements<T>;

    const int64_t bytes = static_cast<int64_t>(shape.x) * shape.y * shape.z * sizeof(T);
    state.add_global_memory_reads((isFakePlanar ? 3 : 1) * bytes);
    state.add_global_memory_writes((isFakePlanar ? 3 : 1) * bytes);

    cvcuda::LUT  op;
    const int    tableSize = (tableKind == "SHARED" ? 1 : channels) * 256;
    nvcv::Tensor table({{tableSize}, "N"}, nvcv::TYPE_U8);
    benchutils::FillTensor<uint8_t>(table, [](const long4_16a &coord)
                                    { return static_cast<uint8_t>((37 * coord.x + 17 * (coord.x / 256) + 13) & 255); });

    if (isFakePlanar)
    {
        nvcv::Tensor src(
            {
                {shape.x, channels, shape.y, shape.z},
                "NCHW"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor interSrc(
            {
                {shape.x, shape.y, shape.z, channels},
                "NHWC"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor interDst(
            {
                {shape.x, shape.y, shape.z, channels},
                "NHWC"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor dst(
            {
                {shape.x, channels, shape.y, shape.z},
                "NCHW"
        },
            nvcv::TYPE_U8);

        benchutils::FillTensor<BT>(src, benchutils::LcgValues<BT>());
        cvcuda::Reformat reformatOp;

        benchutils::warmup_and_exec(state, BENCH_LUT_WARMUP_ITERATIONS,
                                    [&op, &reformatOp, &src, &interSrc, &interDst, &dst, &table](cudaStream_t stream)
                                    {
                                        reformatOp(stream, src, interSrc);
                                        op(stream, interSrc, interDst, table);
                                        reformatOp(stream, interDst, dst);
                                    });
    }
    else if (inputKind == benchutils::InputKind::Tensor)
    {
        nvcv::Tensor src = isPlanar ? nvcv::Tensor(
                               {
                                   {shape.x, channels, shape.y, shape.z},
                                   "NCHW"
        },
                               nvcv::TYPE_U8)
                                    : nvcv::Tensor({{shape.x, shape.y, shape.z, channels}, "NHWC"}, nvcv::TYPE_U8);
        nvcv::Tensor dst = isPlanar ? nvcv::Tensor(
                               {
                                   {shape.x, channels, shape.y, shape.z},
                                   "NCHW"
        },
                               nvcv::TYPE_U8)
                                    : nvcv::Tensor({{shape.x, shape.y, shape.z, channels}, "NHWC"}, nvcv::TYPE_U8);

        benchutils::FillTensor<BT>(src, benchutils::LcgValues<BT>());
        benchutils::warmup_and_exec(state, BENCH_LUT_WARMUP_ITERATIONS,
                                    [&op, &src, &dst, &table](cudaStream_t stream) { op(stream, src, dst, table); });
    }
    else
    {
        nvcv::ImageBatchVarShape src(shape.x);
        nvcv::ImageBatchVarShape dst(shape.x);

        if (isPlanar && channels > 1)
        {
            benchutils::FillPlanarImageBatchLcg<T>(src, long2{shape.z, shape.y}, long2{0, 0});
            benchutils::FillPlanarImageBatchLike<T>(dst, src);
        }
        else
        {
            benchutils::FillImageBatch<T>(src, long2{shape.z, shape.y}, long2{0, 0}, benchutils::LcgValues<T>());
            benchutils::FillImageBatchLike<T>(dst, src, [](const long4_16a &) { return T{0}; });
        }

        benchutils::warmup_and_exec(state, BENCH_LUT_WARMUP_ITERATIONS,
                                    [&op, &src, &dst, &table](cudaStream_t stream) { op(stream, src, dst, table); });
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

NVBENCH_BENCH_TYPES(lut, NVBENCH_TYPE_AXES(BENCH_LUT_TYPES))
BENCH_LUT_AXES;

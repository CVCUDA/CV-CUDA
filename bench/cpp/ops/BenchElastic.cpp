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
#include "ops/generated/BenchElasticConfig.hpp"

#include <cvcuda/OpElastic.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <cmath>
#include <vector>

// Smooth (1, H, W, 2) field of about +-4 pixels, the scale torchvision's ElasticTransform defaults
// (alpha=50, sigma=5) produce, so the gather stays as local as in real use.
inline nvcv::Tensor MakeDisplacement(int H, int W)
{
    nvcv::Tensor disp(
        {
            {1, H, W, 2},
            "NHWC"
    },
        nvcv::TYPE_F32);
    auto               data = disp.exportData<nvcv::TensorDataStridedCuda>();
    std::vector<float> host(static_cast<size_t>(H) * W * 2);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            host[(static_cast<size_t>(y) * W + x) * 2 + 0]
                = 8.f / static_cast<float>(W)
                * std::sin(0.031f * static_cast<float>(y) + 0.017f * static_cast<float>(x));
            host[(static_cast<size_t>(y) * W + x) * 2 + 1]
                = 8.f / static_cast<float>(H)
                * std::cos(0.023f * static_cast<float>(x) - 0.029f * static_cast<float>(y));
        }
    CUDA_CHECK_ERROR(cudaMemcpy(data->basePtr(), host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    return disp;
}

template<typename T>
inline void elastic(nvbench::state &state, nvbench::type_list<T>)
try
{
    int3                        shape     = benchutils::GetShape<3, int3>(state.get_string("shape"));
    auto                        layout    = benchutils::GetStringParam(state, "layout", "NHWC");
    const benchutils::InputKind inputKind = benchutils::GetInputKind(state.get_string("inputKind"));
    const NVCVInterpolationType interp    = benchutils::GetInterpolationType(state.get_string("interp"));
    const bool                  hasFill   = state.get_string("fill") == "CONSTANT";

    const bool isPlanar     = layout == "NCHW";
    const bool isFakePlanar = layout == "NCHW_FAKE";
    if (layout != "NHWC" && !isPlanar && !isFakePlanar)
    {
        state.skip("Elastic benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts");
        return;
    }
    // NCHW_FAKE times reformat -> interleaved elastic -> reformat, the pipeline the native planar
    // path replaces.
    if (isFakePlanar && inputKind == benchutils::InputKind::VarShape)
    {
        state.skip("Fake-planar (NCHW_FAKE) elastic benchmark is tensor-only");
        return;
    }

    using BT = typename nvcv::cuda::BaseType<T>;

    int ch = nvcv::cuda::NumElements<T>;

    const long bytes     = static_cast<long>(shape.x) * shape.y * shape.z * sizeof(T);
    const long dispBytes = static_cast<long>(shape.y) * shape.z * 2 * sizeof(float);
    const int  passes    = isFakePlanar ? 3 : 1;
    state.add_global_memory_reads(passes * bytes + dispBytes);
    state.add_global_memory_writes(passes * bytes);

    cvcuda::Elastic op;
    nvcv::Tensor    disp = MakeDisplacement(shape.y, shape.z);
    const float4    fill{7.f, 7.f, 7.f, 7.f};

    // clang-format off
    if (isFakePlanar)
    {
        nvcv::Tensor src     ({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>());
        nvcv::Tensor interSrc({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());
        nvcv::Tensor interDst({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());
        nvcv::Tensor dst     ({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>());

        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>());

        cvcuda::Reformat reformatOp;

        benchutils::warmup_and_exec(state, BENCH_ELASTIC_WARMUP_ITERATIONS,
            [&op, &reformatOp, &src, &interSrc, &interDst, &dst, &disp, &interp, &hasFill, &fill](cudaStream_t s) {
                reformatOp(s, src, interSrc);
                op(s, interSrc, interDst, disp, interp, hasFill, fill);
                reformatOp(s, interDst, dst);
            });
    }
    else if (inputKind == benchutils::InputKind::Tensor)
    {
        nvcv::Tensor src = isPlanar
                             ? nvcv::Tensor({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>())
                             : nvcv::Tensor({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());
        nvcv::Tensor dst = isPlanar
                             ? nvcv::Tensor({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>())
                             : nvcv::Tensor({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());

        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>());

        benchutils::warmup_and_exec(state, BENCH_ELASTIC_WARMUP_ITERATIONS,
            [&op, &src, &dst, &disp, &interp, &hasFill, &fill](cudaStream_t s) { op(s, src, dst, disp, interp, hasFill, fill); });
    }
    else
    {
        nvcv::ImageBatchVarShape src(shape.x);
        nvcv::ImageBatchVarShape dst(shape.x);

        if (isPlanar)
        {
            benchutils::FillPlanarImageBatch<T>(src, long2{shape.z, shape.y}, long2{0, 0});
            benchutils::FillPlanarImageBatch<T>(dst, long2{shape.z, shape.y}, long2{0, 0});
        }
        else
        {
            benchutils::FillImageBatch<T>(src, long2{shape.z, shape.y}, long2{0, 0},
                                          benchutils::CheckerboardValues<T>());
            benchutils::FillImageBatchLike<T>(dst, src, [](const long4_16a &) { return T{0}; });
        }

        benchutils::warmup_and_exec(state, BENCH_ELASTIC_WARMUP_ITERATIONS,
            [&op, &src, &dst, &disp, &interp, &hasFill, &fill](cudaStream_t s) { op(s, src, dst, disp, interp, hasFill, fill); });
    }
    // clang-format on
}
CVCUDA_BENCH_SKIP_ERRORS(state)

// Use auto-generated type list from bench_params.json

NVBENCH_BENCH_TYPES(elastic, NVBENCH_TYPE_AXES(BENCH_ELASTIC_TYPES))
BENCH_ELASTIC_AXES;

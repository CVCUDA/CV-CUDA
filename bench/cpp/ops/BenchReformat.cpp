/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "ops/generated/BenchReformatConfig.hpp"

#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <cmath>
#include <cstdlib>

namespace {

template<typename Func>
inline void execReformatWithoutSync(nvbench::state &state, Func &&func)
{
    benchutils::verifyExpectedSmClock();
    const char *rawExpected = std::getenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ");
    if (const int expected = rawExpected ? std::stoi(rawExpected) : 0; expected > 0)
    {
        const auto  &device         = state.get_device();
        const double nominalClockHz = device ? static_cast<double>(device->get_sm_default_clock_rate()) : 0.0;
        if (!std::isfinite(nominalClockHz) || nominalClockHz <= 0)
        {
            std::cerr << "SM clock verification error: invalid nominal SM clock for async benchmark" << std::endl;
            std::_Exit(EXIT_FAILURE);
        }

        const auto originalFraction = state.get_throttle_threshold();
        if (!std::isfinite(originalFraction) || originalFraction < 0)
        {
            std::cerr << "SM clock verification error: invalid native throttle fraction for async benchmark"
                      << std::endl;
            std::_Exit(EXIT_FAILURE);
        }

        const auto normalizedFraction = static_cast<nvbench::float32_t>(
            static_cast<double>(originalFraction) * static_cast<double>(expected) * 1e6 / nominalClockHz);
        state.set_throttle_threshold(normalizedFraction);
        std::cout << "Native SM clock reference: verified requested " << expected << " MHz, nominal "
                  << nominalClockHz / 1e6 << " MHz, reference fraction " << originalFraction << ", native fraction "
                  << normalizedFraction << std::endl;
    }
    state.exec(std::forward<Func>(func));
}

} // namespace

template<typename T>
inline void reformat(nvbench::state &state, nvbench::type_list<T>)
try
{
    int3                        shape        = benchutils::GetShape<3, int3>(state.get_string("shape"));
    const benchutils::InputKind inputKind    = benchutils::GetInputKind(state.get_string("inputKind"));
    const int                   rowAlignment = benchutils::GetIntParam<int>(state, "rowAlignment");
    const std::string           direction    = benchutils::GetStringParam(state, "direction", "NCHW_TO_NHWC");

    if (rowAlignment < 0)
    {
        throw std::invalid_argument("rowAlignment must be non-negative");
    }

    if (direction != "NHWC_TO_NCHW" && direction != "NCHW_TO_NHWC" && direction != "HWC_TO_CHW"
        && direction != "CHW_TO_HWC")
    {
        throw std::invalid_argument("Unsupported Reformat benchmark direction = " + direction);
    }

    const bool unbatched = direction == "HWC_TO_CHW" || direction == "CHW_TO_HWC";
    if (unbatched && shape.x != 1)
    {
        throw std::invalid_argument("Unbatched Reformat benchmarks require a batch size of one");
    }

    state.add_global_memory_reads(shape.x * shape.y * shape.z * sizeof(T));
    state.add_global_memory_writes(shape.x * shape.y * shape.z * sizeof(T));

    cvcuda::Reformat op;

    // clang-format off

    if (inputKind == benchutils::InputKind::Tensor)
    {
        using BT = typename nvcv::cuda::BaseType<T>;
        int  ch  = nvcv::cuda::NumElements<T>;

        nvcv::MemAlignment bufferAlignment;
        bufferAlignment.rowAddr(rowAlignment);

        const bool toPlanar = direction == "NHWC_TO_NCHW" || direction == "HWC_TO_CHW";
        nvcv::TensorShape interleavedShape = unbatched
            ? nvcv::TensorShape({shape.y, shape.z, ch}, "HWC")
            : nvcv::TensorShape({shape.x, shape.y, shape.z, ch}, "NHWC");
        nvcv::TensorShape planarShape = unbatched
            ? nvcv::TensorShape({ch, shape.y, shape.z}, "CHW")
            : nvcv::TensorShape({shape.x, ch, shape.y, shape.z}, "NCHW");

        nvcv::Tensor src(toPlanar ? interleavedShape : planarShape, benchutils::GetDataType<BT>(), bufferAlignment);
        nvcv::Tensor dst(toPlanar ? planarShape : interleavedShape, benchutils::GetDataType<BT>(), bufferAlignment);

        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>());

        auto submit = [&op, &src, &dst](cudaStream_t stream) { op(stream, src, dst); };
        if (direction == "NCHW_TO_NHWC")
        {
            benchutils::warmup_and_exec(state, BENCH_REFORMAT_WARMUP_ITERATIONS, submit);
        }
        else
        {
            benchutils::warmup(BENCH_REFORMAT_WARMUP_ITERATIONS, submit);
            execReformatWithoutSync(state, [&submit](nvbench::launch &launch) { submit(launch.get_stream()); });
        }
    }
    else
    {
        throw std::invalid_argument("ImageBatchVarShape not implemented for this operator");
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

// clang-format on

// Use auto-generated type list from bench_params.json

NVBENCH_BENCH_TYPES(reformat, NVBENCH_TYPE_AXES(BENCH_REFORMAT_TYPES))
BENCH_REFORMAT_AXES;

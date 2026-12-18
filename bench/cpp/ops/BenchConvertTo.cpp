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
#include "ops/generated/BenchConvertToConfig.hpp"

#include <cvcuda/OpConvertTo.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <limits>

inline nvcv::DataType GetConvertToDataType(const std::string &dtype)
{
    if (dtype == "uint8")
    {
        return nvcv::TYPE_U8;
    }
    else if (dtype == "uint16")
    {
        return nvcv::TYPE_U16;
    }
    else if (dtype == "int16")
    {
        return nvcv::TYPE_S16;
    }
    else if (dtype == "int32")
    {
        return nvcv::TYPE_S32;
    }
    else if (dtype == "float16")
    {
        return nvcv::TYPE_F16;
    }
    else if (dtype == "float32")
    {
        return nvcv::TYPE_F32;
    }
    else if (dtype == "float64")
    {
        return nvcv::TYPE_F64;
    }

    throw std::invalid_argument("Invalid outDataType = " + dtype);
}

inline long GetConvertToTypeSize(const std::string &dtype)
{
    if (dtype == "uint8")
    {
        return 1;
    }
    else if (dtype == "uint16" || dtype == "int16" || dtype == "float16")
    {
        return 2;
    }
    else if (dtype == "int32" || dtype == "float32")
    {
        return 4;
    }
    else if (dtype == "float64")
    {
        return 8;
    }

    throw std::invalid_argument("Invalid outDataType = " + dtype);
}

inline std::pair<double, double> GetConvertToScale(const std::string &scaleMode)
{
    if (scaleMode == "affine")
    {
        return {0.123, 0.456};
    }
    else if (scaleMode == "identity")
    {
        return {1.0, 0.0};
    }
    else if (scaleMode == "limited_range")
    {
        return {219.0 / 255.0, 16.0};
    }
    else if (scaleMode == "scale255")
    {
        return {1.0 / 255.0, 0.0};
    }

    throw std::invalid_argument("Invalid scaleMode = " + scaleMode);
}

inline bool IsConvertToPreprocessingSizeValid(const int3 &shape)
{
    // The expanded RGB F32 output must fit the operator's signed 32-bit allocation span.
    return shape.x > 0 && shape.y > 0 && shape.z > 0
        && shape.x <= std::numeric_limits<int32_t>::max() / int64_t{3 * sizeof(float)} / shape.y / shape.z;
}

template<typename T>
inline bool ValidateConvertToBenchmark(nvbench::state &state, const int3 &shape, const std::string &layout,
                                       const std::string &storage, const std::string &execution,
                                       benchutils::InputKind inputKind, const std::string &outDataType)
{
    using BT                = typename nvcv::cuda::BaseType<T>;
    const int  ch           = nvcv::cuda::NumElements<T>;
    const bool isPlanar     = layout == "NCHW";
    const bool isFakePlanar = layout == "NCHW_FAKE";
    if (layout != "NHWC" && layout != "NCHW" && layout != "NCHW_FAKE")
    {
        state.skip("ConvertTo benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts");
        return false;
    }
    // ConvertTo is tensor-only; the native planar (NCHW) and fake-planar (NCHW_FAKE) paths are too.
    if ((isPlanar || isFakePlanar) && inputKind != benchutils::InputKind::Tensor)
    {
        state.skip("Planar ConvertTo benchmark is tensor-only");
        return false;
    }

    if (storage != "Native" && storage != "Contiguous")
    {
        state.skip("ConvertTo benchmark supports only Native and Contiguous storage");
        return false;
    }
    if (storage == "Contiguous"
        && (!isPlanar || inputKind != benchutils::InputKind::Tensor || ch != 3
            || benchutils::GetDataType<BT>() != nvcv::TYPE_U8 || outDataType != "float32"))
    {
        state.skip("Contiguous storage requires NCHW RGB U8-to-F32 Tensor");
        return false;
    }

    if (execution != "Sync" && execution != "BlockedCold")
    {
        state.skip("ConvertTo benchmark supports Sync and BlockedCold execution");
        return false;
    }
    if (const bool validSize = IsConvertToPreprocessingSizeValid(shape);
        execution == "BlockedCold"
        && (!validSize || storage != "Contiguous" || !isPlanar || inputKind != benchutils::InputKind::Tensor
            || !std::is_same_v<T, uchar3> || outDataType != "float32"))
    {
        state.skip("BlockedCold requires the contiguous planar RGB U8-to-F32 preprocessing cases");
        return false;
    }

    return true;
}

template<typename T>
inline void convertto(nvbench::state &state, nvbench::type_list<T>)
try
{
    int3                        shape       = benchutils::GetShape<3, int3>(state.get_string("shape"));
    auto                        outDataType = state.get_string("outDataType");
    auto                        scaleMode   = state.get_string("scaleMode");
    auto                        layout      = benchutils::GetStringParam(state, "layout", "NHWC");
    auto                        storage     = benchutils::GetStringParam(state, "storage", "Native");
    auto                        execution   = benchutils::GetStringParam(state, "execution", "Sync");
    const benchutils::InputKind inputKind   = benchutils::GetInputKind(state.get_string("inputKind"));

    // Not a structured binding: Clang < 16 cannot capture those in the lambdas below.
    const std::pair<double, double> scale = GetConvertToScale(scaleMode);
    const double                    alpha = scale.first;
    const double                    beta  = scale.second;

    using BT = typename nvcv::cuda::BaseType<T>;

    int ch = nvcv::cuda::NumElements<T>;

    const bool isPlanar     = layout == "NCHW";
    const bool isFakePlanar = layout == "NCHW_FAKE";
    if (!ValidateConvertToBenchmark<T>(state, shape, layout, storage, execution, inputKind, outDataType))
    {
        return;
    }

    const long srcBytes = shape.x * shape.y * shape.z * sizeof(T);
    const long dstBytes = static_cast<long>(shape.x) * shape.y * shape.z * ch * GetConvertToTypeSize(outDataType);
    if (isFakePlanar)
    {
        // reformat(NCHW→NHWC) + convert + reformat(NHWC→NCHW): reads src twice + dst once,
        // writes the interleaved src once + dst twice.
        state.add_global_memory_reads(2 * srcBytes + dstBytes);
        state.add_global_memory_writes(srcBytes + 2 * dstBytes);
    }
    else
    {
        state.add_global_memory_reads(srcBytes);
        state.add_global_memory_writes(dstBytes);
    }

    cvcuda::ConvertTo op;

    // clang-format off

    if (isFakePlanar) // tensor-only: planar→interleaved→convert→interleaved→planar
    {
        nvcv::Tensor src     ({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>());
        nvcv::Tensor interSrc({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());
        nvcv::Tensor interDst({{shape.x, shape.y, shape.z, ch}, "NHWC"}, GetConvertToDataType(outDataType));
        nvcv::Tensor dst     ({{shape.x, ch, shape.y, shape.z}, "NCHW"}, GetConvertToDataType(outDataType));

        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>());

        cvcuda::Reformat reformatOp;

        benchutils::warmup_and_exec(state, BENCH_CONVERTTO_WARMUP_ITERATIONS,
            [&op, &reformatOp, &src, &interSrc, &interDst, &dst, &alpha, &beta](cudaStream_t s) {
                reformatOp(s, src, interSrc);       // NCHW → NHWC
                op(s, interSrc, interDst, alpha, beta); // interleaved convert
                reformatOp(s, interDst, dst);       // NHWC → NCHW
            });
    }
    else if (inputKind == benchutils::InputKind::Tensor)
    {
        const auto alignment = storage == "Contiguous" ? nvcv::MemAlignment{}.rowAddr(1) : nvcv::MemAlignment{};
        nvcv::Tensor src = isPlanar
                             ? nvcv::Tensor({{shape.x, ch, shape.y, shape.z}, "NCHW"}, benchutils::GetDataType<BT>(), alignment)
                             : nvcv::Tensor({{shape.x, shape.y, shape.z, ch}, "NHWC"}, benchutils::GetDataType<BT>());
        nvcv::Tensor dst = isPlanar
                             ? nvcv::Tensor({{shape.x, ch, shape.y, shape.z}, "NCHW"}, GetConvertToDataType(outDataType), alignment)
                             : nvcv::Tensor({{shape.x, shape.y, shape.z, ch}, "NHWC"}, GetConvertToDataType(outDataType));

        if (storage == "Contiguous")
        {
            const auto srcData = src.exportData<nvcv::TensorDataStridedCuda>();
            const auto dstData = dst.exportData<nvcv::TensorDataStridedCuda>();
            const int64_t plane = static_cast<int64_t>(shape.y) * shape.z;
            if (!srcData || !dstData || srcData->stride(3) != 1 || dstData->stride(3) != 4
                || srcData->stride(2) != shape.z || dstData->stride(2) != int64_t{shape.z} * 4
                || srcData->stride(1) != plane || dstData->stride(1) != plane * 4
                || srcData->stride(0) != plane * ch || dstData->stride(0) != plane * ch * 4)
            {
                throw benchutils::InvalidBenchmarkDataError("Contiguous storage is not actually packed");
            }
        }
        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>());

        auto run = [&op, &src, &dst, &alpha, &beta](cudaStream_t stream) {
            op(stream, src, dst, alpha, beta);
        };
        if (execution == "BlockedCold")
            benchutils::warmup_and_exec(state, BENCH_CONVERTTO_WARMUP_ITERATIONS, run, nvbench::exec_tag::no_batch);
        else
            benchutils::warmup_and_exec(state, BENCH_CONVERTTO_WARMUP_ITERATIONS, run);
    }
    else // zero and positive var shape means use ImageBatchVarShape
    {
        throw std::invalid_argument("ImageBatchVarShape not implemented for this operator");
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

// clang-format on

// Use auto-generated type list from bench_params.json

NVBENCH_BENCH_TYPES(convertto, NVBENCH_TYPE_AXES(BENCH_CONVERTTO_TYPES))
BENCH_CONVERTTO_AXES;

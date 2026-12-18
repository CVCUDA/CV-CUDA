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
#include "ops/generated/BenchPillowResizeConfig.hpp"

#include <cvcuda/OpPillowResize.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <array>
#include <string_view>

inline NVCVPillowImageMode PillowMode(std::string_view mode)
{
    constexpr std::array<std::string_view, 20> modes
        = {"1",    "L",     "LA",  "La",  "P", "PA", "RGB", "RGBX", "RGBA", "RGBa",
           "CMYK", "YCbCr", "LAB", "HSV", "I", "F",  "I16", "I16L", "I16B", "I16N"};
    for (size_t index = 0; index < modes.size(); ++index)
        if (modes[index] == mode)
            return static_cast<NVCVPillowImageMode>(index);
    throw std::invalid_argument("Unknown PillowResize benchmark mode");
}

inline NVCVPillowResizeParams PillowParams(std::string_view mode, std::string_view box, std::string_view gap,
                                           NVCVInterpolationType interpolation, nvcv::Size2D size, int sample)
{
    NVCVPillowResizeParams params{};
    params.structSize    = sizeof(params);
    params.mode          = PillowMode(mode);
    params.interpolation = interpolation;
    params.reducingGap   = gap == "NONE" ? 0 : std::stod(std::string(gap));
    if (box != "FULL")
    {
        if (box != "FRACTIONAL" && box != "PER_IMAGE")
            throw std::invalid_argument("Unknown PillowResize benchmark box");
        double inset  = 0.1 + (box == "PER_IMAGE" ? (sample % 4) * 0.01 : 0);
        params.hasBox = 1;
        params.box[0] = size.w * inset + 0.25;
        params.box[1] = size.h * inset + 0.25;
        params.box[2] = size.w * (1 - inset) - 0.25;
        params.box[3] = size.h * (1 - inset) - 0.25;
    }
    return params;
}

inline std::vector<NVCVPillowResizeParams> PillowBatchParams(std::vector<nvcv::Size2D> &inputSizes,
                                                             std::string_view mode, std::string_view box,
                                                             std::string_view gap, NVCVInterpolationType interpolation,
                                                             int variation, int &numParams)
{
    std::vector<NVCVPillowResizeParams> params;
    const auto                          batchSize = static_cast<long>(inputSizes.size());
    numParams                                     = box == "PER_IMAGE" ? static_cast<int>(batchSize) : 1;
    if (mode != "LEGACY")
        for (int sample = 0; sample < batchSize; ++sample)
        {
            auto offset
                = static_cast<int>(sample < batchSize / 2 ? sample * variation : -(sample - batchSize / 2) * variation);
            inputSizes[sample] = nvcv::Size2D{inputSizes[sample].w + offset, inputSizes[sample].h + offset};
            params.push_back(PillowParams(mode, box, gap, interpolation, inputSizes[sample], sample));
        }
    return params;
}

inline nvcv::Tensor PillowTensor(const nvcv::TensorShape &shape, nvcv::DataType dtype, std::string_view storage,
                                 nvcv::Tensor &owner)
{
    if (storage == "Native")
        return nvcv::Tensor(shape, dtype);
    if (storage != "Padded")
        throw std::invalid_argument("Unknown PillowResize benchmark storage");
    std::array<int64_t, 4> padded{shape[0], shape[1], shape[2], shape[3]};
    int                    widthAxis = shape.layout() == nvcv::TENSOR_NCHW ? 3 : 2;
    padded[widthAxis] += 16;
    owner       = nvcv::Tensor(nvcv::TensorShape{padded.data(), 4, shape.layout()}, dtype);
    auto data   = owner.exportData<nvcv::TensorDataStridedCuda>();
    auto buffer = data->cdata().buffer.strided;
    buffer.basePtr += buffer.strides[widthAxis];
    return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda{shape, dtype, buffer});
}

inline nvcv::TensorShape PillowTensorShape(long3 shape, int channels, bool planar)
{
    return planar ? nvcv::TensorShape{{shape.x, channels, shape.y, shape.z}, "NCHW"}
                  : nvcv::TensorShape{{shape.x, shape.y, shape.z, channels}, "NHWC"};
}

template<typename Value>
inline Value PillowRangeMax(bool extended, std::string_view mode)
{
    Value high = benchutils::DefaultRangeMax<Value>();
    if (extended && std::is_same_v<Value, uint8_t> && mode != "1")
        high = static_cast<Value>(128);
    if (extended && std::is_same_v<Value, int32_t>)
        high = static_cast<Value>(1024);
    return high;
}

template<typename Value>
inline void PillowFillImages(nvcv::ImageBatchVarShape &batch, long2 size, int variation, nvcv::ImageFormat format,
                             Value high, nvcv::Tensor *owner = nullptr)
{
    bool                                planar = format.numPlanes() > 1;
    nvcv::TensorDataStridedCuda::Buffer tensorBuffer{};
    if (owner)
    {
        *owner = nvcv::Tensor(PillowTensorShape(long3{batch.capacity(), size.y, size.x}, format.numChannels(), planar),
                              benchutils::GetDataType<Value>());
        tensorBuffer = owner->exportData<nvcv::TensorDataStridedCuda>()->cdata().buffer.strided;
    }
    for (int sample = 0; sample < batch.capacity(); ++sample)
    {
        int offset = sample < batch.capacity() / 2 ? sample * variation : -(sample - batch.capacity() / 2) * variation;
        nvcv::Image image;
        if (owner)
        {
            nvcv::ImageDataStridedCuda::Buffer buffer{};
            buffer.numPlanes = format.numPlanes();
            for (int plane = 0; plane < buffer.numPlanes; ++plane)
            {
                auto &pixels     = buffer.planes[plane];
                pixels.width     = static_cast<int32_t>(size.x);
                pixels.height    = static_cast<int32_t>(size.y);
                pixels.rowStride = static_cast<int32_t>(tensorBuffer.strides[planar ? 2 : 1]);
                pixels.basePtr   = tensorBuffer.basePtr + sample * tensorBuffer.strides[0]
                               + (planar ? plane * tensorBuffer.strides[1] : 0);
            }
            image = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{format, buffer});
        }
        else
            image = nvcv::Image({static_cast<int>(size.x) + offset, static_cast<int>(size.y) + offset}, format);
        auto data = image.exportData<nvcv::ImageDataStridedCuda>();
        for (int plane = 0; plane < data->numPlanes(); ++plane)
        {
            auto pixels = data->plane(plane);
            benchutils::launchCheckerboardImageTyped<Value>(
                reinterpret_cast<Value *>(pixels.basePtr), pixels.rowStride * pixels.height / sizeof(Value),
                pixels.rowStride / sizeof(Value), format.planeNumChannels(plane), high, Value{0}, nullptr);
        }
        batch.pushBack(image);
    }
    CUDA_CHECK_ERROR(cudaStreamSynchronize(nullptr));
}

template<typename T>
inline void PillowFillSourceImages(nvcv::ImageBatchVarShape &src, long2 size, int variation, nvcv::ImageFormat format,
                                   nvcv::cuda::BaseType<T> high, bool extended, bool planar,
                                   nvcv::Tensor *owner = nullptr)
{
    using BT = typename nvcv::cuda::BaseType<T>;
    if (extended)
    {
        PillowFillImages<BT>(src, size, variation, format, high, owner);
    }
    else if (planar)
    {
        benchutils::FillPlanarImageBatch<T>(src, size, long2{0, 0}, /*checker*/ true);
    }
    else
    {
        benchutils::FillImageBatch<T>(src, size, long2{0, 0}, benchutils::CheckerboardValues<T>());
    }
}

template<typename T>
inline void PillowFillDestinationImages(nvcv::ImageBatchVarShape &dst, long2 size, nvcv::ImageFormat format,
                                        bool extended, bool planar, nvcv::Tensor *owner = nullptr)
{
    using BT = typename nvcv::cuda::BaseType<T>;
    if (extended)
    {
        PillowFillImages<BT>(dst, size, 0, format, BT{0}, owner);
    }
    else if (planar)
    {
        benchutils::FillPlanarImageBatch<T>(dst, size, long2{0, 0}, /*checker*/ false);
    }
    else
    {
        benchutils::FillImageBatch<T>(dst, size, long2{0, 0}, [](const long4_16a &) { return T{0}; });
    }
}

inline std::array<nvcv::Tensor *, 2> PillowBatchOwners(nvcv::Tensor &sourceOwner, nvcv::Tensor &destinationOwner,
                                                       bool extended, nvcv::ImageFormat format, int variation,
                                                       std::string_view box)
{
    bool uniform = extended && format.numPlanes() == 3 && variation == 0 && box != "PER_IMAGE";
    return {uniform ? &sourceOwner : nullptr, uniform ? &destinationOwner : nullptr};
}

template<typename T>
inline void pillowresize(nvbench::state &state, nvbench::type_list<T>)
try
{
    long3                       srcShape  = benchutils::GetShape<3>(state.get_string("shape"));
    auto                        layout    = benchutils::GetStringParam(state, "layout", "NHWC");
    const benchutils::InputKind inputKind = benchutils::GetInputKind(state.get_string("inputKind"));

    const auto            mode          = benchutils::GetStringParam(state, "mode", "LEGACY");
    const auto            box           = benchutils::GetStringParam(state, "box", "FULL");
    const auto            gap           = benchutils::GetStringParam(state, "reducingGap", "NONE");
    const auto            storage       = benchutils::GetStringParam(state, "storage", "Native");
    int                   variation     = std::stoi(benchutils::GetStringParam(state, "sizeVariation", "0"));
    const bool            extended      = mode != "LEGACY";
    const auto            interpolation = state.get_string("interpolation");
    NVCVInterpolationType interpType    = interpolation == "DEFAULT" ? static_cast<NVCVInterpolationType>(-1)
                                                                     : benchutils::GetInterpolationType(interpolation);

    const bool isPlanar     = layout == "NCHW";
    const bool isFakePlanar = layout == "NCHW_FAKE";
    if (layout != "NHWC" && layout != "NCHW" && layout != "NCHW_FAKE")
    {
        state.skip("PillowResize benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts");
        return;
    }
    // NCHW_FAKE ("fake planar") is a tensor-only comparison path: planar data is
    // reformatted to interleaved, resized with the interleaved kernel, and reformatted
    // back to planar — all timed together — so the native planar path (NCHW) can be
    // shown to be faster than this naive convert->resize->convert pipeline.
    if (isFakePlanar && inputKind != benchutils::InputKind::Tensor)
    {
        state.skip("Fake-planar (NCHW_FAKE) PillowResize benchmark is tensor-only");
        return;
    }

    const std::string resizeType = state.get_string("resizeType");
    long3             dstShape   = benchutils::GetResizeOutputShape(srcShape, resizeType);

    nvcv::Size2D srcSize{static_cast<int>(srcShape.z), static_cast<int>(srcShape.y)};
    nvcv::Size2D dstSize{static_cast<int>(dstShape.z), static_cast<int>(dstShape.y)};

    using BT     = typename nvcv::cuda::BaseType<T>;
    const int ch = nvcv::cuda::NumElements<T>;

    // Planar (NCHW) profiles use a packed T whose planar image format carries one plane per channel;
    // interleaved (NHWC) profiles use the matching interleaved format for T (single-channel U8/F32,
    // RGB uchar3/float3, or RGBA uchar4/float4). Either way the per-channel scalar type is BT.
    nvcv::DataType    scalarDType{benchutils::GetDataType<BT>()};
    nvcv::ImageFormat fmt  = isPlanar && ch > 1 ? benchutils::GetPlanarFormat<T>() : benchutils::GetFormat<T>();
    BT                high = PillowRangeMax<BT>(extended, mode);

    const long srcBytes = srcShape.x * srcShape.y * srcShape.z * static_cast<long>(sizeof(T));
    const long dstBytes = dstShape.x * dstShape.y * dstShape.z * static_cast<long>(sizeof(T));
    if (isFakePlanar)
    {
        // reformat(NCHW->NHWC) + resize + reformat(NHWC->NCHW): reads src twice + dst once,
        // writes the interleaved src once + dst twice.
        state.add_global_memory_reads(2 * srcBytes + dstBytes);
        state.add_global_memory_writes(srcBytes + 2 * dstBytes);
    }
    else
    {
        state.add_global_memory_reads(srcBytes);
        state.add_global_memory_writes(dstBytes);
    }

    cvcuda::PillowResize      op;
    std::vector<nvcv::Size2D> inputSizes(srcShape.x, srcSize);
    std::vector<nvcv::Size2D> outputSizes(srcShape.x, dstSize);
    int                       numParams = 1;
    auto                      params = PillowBatchParams(inputSizes, mode, box, gap, interpType, variation, numParams);
    auto requirements = extended ? op.getWorkspaceRequirements(static_cast<int32_t>(srcShape.x), inputSizes.data(),
                                                               outputSizes.data(), params.data(), numParams)
                                 : op.getWorkspaceRequirements(static_cast<int32_t>(srcShape.x), srcSize, dstSize, fmt);
    cvcuda::UniqueWorkspace ws;
    if (!extended)
        ws = cvcuda::AllocateWorkspace(requirements);
    auto submit = [&](cudaStream_t stream, const auto &input, const auto &output)
    {
        if (extended)
            op(stream, ws.get(), input, output, params.data(), numParams);
        else
            op(stream, ws.get(), input, output, interpType);
    };

    // clang-format off

    if (isFakePlanar) // tensor-only: planar->interleaved->resize->interleaved->planar
    {
        nvcv::Tensor src     ({{srcShape.x, ch, srcShape.y, srcShape.z}, "NCHW"}, scalarDType);
        nvcv::Tensor interSrc({{srcShape.x, srcShape.y, srcShape.z, ch}, "NHWC"}, scalarDType);
        nvcv::Tensor interDst({{dstShape.x, dstShape.y, dstShape.z, ch}, "NHWC"}, scalarDType);
        nvcv::Tensor dst     ({{dstShape.x, ch, dstShape.y, dstShape.z}, "NCHW"}, scalarDType);

        benchutils::FillTensor<BT>(src, benchutils::CheckerboardValues<BT>(high));
        if (extended)
            ws = cvcuda::AllocateWorkspace(requirements);

        cvcuda::Reformat reformatOp;

        benchutils::warmup_and_exec(state, BENCH_PILLOWRESIZE_WARMUP_ITERATIONS,
            [&submit, &reformatOp, &src, &interSrc, &interDst, &dst](cudaStream_t s) {
                reformatOp(s, src, interSrc);                    // NCHW -> NHWC
                submit(s, interSrc, interDst);
                reformatOp(s, interDst, dst);                    // NHWC -> NCHW
            });
    }
    else if (inputKind == benchutils::InputKind::Tensor)
    {
        nvcv::Tensor srcOwner;
        nvcv::Tensor dstOwner;
        nvcv::Tensor src = PillowTensor(PillowTensorShape(srcShape, ch, isPlanar), scalarDType, storage, srcOwner);
        nvcv::Tensor dst = PillowTensor(PillowTensorShape(dstShape, ch, isPlanar), scalarDType, storage, dstOwner);

        benchutils::FillTensor<BT>(storage == "Padded" ? srcOwner : src, benchutils::CheckerboardValues<BT>(high));
        if (extended)
            ws = cvcuda::AllocateWorkspace(requirements);

        benchutils::warmup_and_exec(state, BENCH_PILLOWRESIZE_WARMUP_ITERATIONS,
            [&submit, &src, &dst](cudaStream_t s) { submit(s, src, dst); });
    }
    else // ImageBatchVarShape
    {
        nvcv::Tensor srcOwner;
        nvcv::Tensor dstOwner;
        nvcv::ImageBatchVarShape src(static_cast<int32_t>(srcShape.x));
        nvcv::ImageBatchVarShape dst(static_cast<int32_t>(dstShape.x));

        auto owners = PillowBatchOwners(srcOwner, dstOwner, extended, fmt, variation, box);
        PillowFillSourceImages<T>(src, long2{srcShape.z, srcShape.y}, variation, fmt, high, extended, isPlanar,
                                  owners[0]);
        PillowFillDestinationImages<T>(dst, long2{dstShape.z, dstShape.y}, fmt, extended, isPlanar,
                                       owners[1]);
        if (extended)
            ws = cvcuda::AllocateWorkspace(requirements);

        benchutils::warmup_and_exec(state, BENCH_PILLOWRESIZE_WARMUP_ITERATIONS,
            [&submit, &src, &dst](cudaStream_t s) { submit(s, src, dst); });
    }
}
CVCUDA_BENCH_SKIP_ERRORS(state)

// clang-format on

// Use auto-generated type list from bench_params.json

NVBENCH_BENCH_TYPES(pillowresize, NVBENCH_TYPE_AXES(BENCH_PILLOWRESIZE_TYPES))
BENCH_PILLOWRESIZE_AXES;

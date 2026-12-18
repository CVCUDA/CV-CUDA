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
#include "ops/generated/BenchAlphaCompositeConfig.hpp"

#include <cvcuda/OpAlphaComposite.hpp>
#include <cvcuda/OpReformat.hpp>

#include <nvbench/nvbench.cuh>

#include <cstddef>

namespace {

template<int Channels>
uint8_t InputValue(uint64_t pixel, int channel, bool foreground)
{
    if (channel == Channels - 1)
        return static_cast<uint8_t>(foreground ? pixel * 73 + 19 : (pixel >> 8) * 151 + 47);
    return static_cast<uint8_t>(pixel * 37 + channel * 61 + (foreground ? 109 : 23));
}

void SetAlphaEndpoints(std::byte *alpha, int64_t pixelStride)
{
    CUDA_CHECK_ERROR(cudaMemset(alpha, 0, 1));
    CUDA_CHECK_ERROR(cudaMemset(alpha + pixelStride, 255, 1));
}

template<int Channels>
void FillTensor(const nvcv::Tensor &tensor, int3 shape, bool planar, bool foreground)
{
    benchutils::FillTensor<uint8_t>(tensor,
                                    [shape, planar, foreground](const long4_16a &coord)
                                    {
                                        const auto row     = planar ? coord.z : coord.y;
                                        const auto col     = planar ? coord.w : coord.z;
                                        const auto channel = static_cast<int>(planar ? coord.y : coord.w);
                                        const auto pixel
                                            = (static_cast<uint64_t>(coord.x) * shape.y + row) * shape.z + col;
                                        return InputValue<Channels>(pixel, channel, foreground);
                                    });
}

template<int Channels>
void BenchmarkTensor(nvbench::state &state, int3 shape, bool planar, bool fakePlanar)
{
    cvcuda::AlphaComposite op;
    const nvcv::TensorShape tensorShape = planar
            ? nvcv::TensorShape{{shape.x, Channels, shape.y, shape.z}, "NCHW"}
            : nvcv::TensorShape{{shape.x, shape.y, shape.z, Channels}, "NHWC"};
    nvcv::Tensor background(tensorShape, nvcv::TYPE_U8);
    nvcv::Tensor foreground(tensorShape, nvcv::TYPE_U8);
    nvcv::Tensor dst(tensorShape, nvcv::TYPE_U8);
    FillTensor<Channels>(background, shape, planar, false);
    FillTensor<Channels>(foreground, shape, planar, true);
    auto foregroundData = foreground.exportData<nvcv::TensorDataStridedCuda>();
    CVCUDA_CHECK_DATA(foregroundData);
    SetAlphaEndpoints(reinterpret_cast<std::byte *>(foregroundData->basePtr())
                          + (Channels - 1) * foregroundData->stride(planar ? 1 : 3),
                      foregroundData->stride(planar ? 3 : 2));

    nvcv::Tensor     interBackground;
    nvcv::Tensor     interForeground;
    nvcv::Tensor     interDst;
    cvcuda::Reformat reformat;
    if (fakePlanar)
    {
        const nvcv::TensorShape interShape{
            {shape.x, shape.y, shape.z, Channels},
            "NHWC"
        };
        interBackground = nvcv::Tensor(interShape, nvcv::TYPE_U8);
        interForeground = nvcv::Tensor(interShape, nvcv::TYPE_U8);
        interDst        = nvcv::Tensor(interShape, nvcv::TYPE_U8);
    }

    benchutils::warmup_and_exec(state, BENCH_ALPHACOMPOSITE_WARMUP_ITERATIONS,
                                [fakePlanar, &reformat, &op, &background, &foreground, &dst, &interBackground,
                                 &interForeground, &interDst](cudaStream_t stream)
                                {
                                    if (fakePlanar)
                                    {
                                        reformat(stream, background, interBackground);
                                        reformat(stream, foreground, interForeground);
                                    }
                                    op(stream, fakePlanar ? interBackground : background,
                                       fakePlanar ? interForeground : foreground, fakePlanar ? interDst : dst);
                                    if (fakePlanar)
                                        reformat(stream, interDst, dst);
                                });
}

template<int Channels>
void FillImage(const nvcv::Image &image, int3 shape, int sample, bool planar, bool foreground)
{
    auto data = image.exportData<nvcv::ImageDataStridedCuda>();
    CVCUDA_CHECK_DATA(data);
    const int planeChannels = planar ? 1 : Channels;
    for (int plane = 0; plane < image.format().numPlanes(); ++plane)
    {
        const auto          &planeData = data->plane(plane);
        std::vector<uint8_t> values(static_cast<size_t>(planeData.rowStride) * planeData.height);
        for (int row = 0; row < shape.y; ++row)
            for (int element = 0; element < shape.z * planeChannels; ++element)
            {
                const int  col     = element / planeChannels;
                const int  channel = planar ? plane : element % planeChannels;
                const auto pixel   = (static_cast<uint64_t>(sample) * shape.y + row) * shape.z + col;
                values[static_cast<size_t>(row) * planeData.rowStride + element]
                    = InputValue<Channels>(pixel, channel, foreground);
            }
        CUDA_CHECK_ERROR(cudaMemcpy2D(planeData.basePtr, planeData.rowStride, values.data(), planeData.rowStride,
                                      shape.z * planeChannels, planeData.height, cudaMemcpyHostToDevice));
    }
}

template<int Channels>
void BenchmarkVarShape(nvbench::state &state, int3 shape, bool planar)
{
    cvcuda::AlphaComposite op;
    auto                   format = Channels == 2 ? nvcv::FMT_LA8 : nvcv::FMT_RGBA8;
    if (planar)
        format = Channels == 2 ? nvcv::FMT_LA8p : nvcv::FMT_RGBA8p;
    format = format.alphaType(nvcv::AlphaType::UNASSOCIATED);
    nvcv::ImageBatchVarShape background(shape.x);
    nvcv::ImageBatchVarShape foreground(shape.x);
    nvcv::ImageBatchVarShape dst(shape.x);
    for (int sample = 0; sample < shape.x; ++sample)
    {
        nvcv::Image bgImage({shape.z, shape.y}, format);
        nvcv::Image fgImage({shape.z, shape.y}, format);
        FillImage<Channels>(bgImage, shape, sample, planar, false);
        FillImage<Channels>(fgImage, shape, sample, planar, true);
        if (sample == 0)
        {
            auto data = fgImage.exportData<nvcv::ImageDataStridedCuda>();
            CVCUDA_CHECK_DATA(data);
            SetAlphaEndpoints(reinterpret_cast<std::byte *>(data->plane(planar ? Channels - 1 : 0).basePtr)
                                  + (planar ? 0 : Channels - 1),
                              planar ? 1 : Channels);
        }
        background.pushBack(bgImage);
        foreground.pushBack(fgImage);
        dst.pushBack(nvcv::Image({shape.z, shape.y}, format));
    }
    CUDA_CHECK_ERROR(cudaStreamSynchronize(nullptr));

    benchutils::warmup_and_exec(state, BENCH_ALPHACOMPOSITE_WARMUP_ITERATIONS,
                                [&op, &background, &foreground, &dst](cudaStream_t stream)
                                { op(stream, background, foreground, dst); });
}

} // namespace

template<typename T>
inline void alphacomposite(nvbench::state &state, nvbench::type_list<T>)
try
{
    const int3    shape      = benchutils::GetShape<3, int3>(state.get_string("shape"));
    const auto    layout     = benchutils::GetStringParam(state, "layout", "NHWC");
    const auto    inputKind  = benchutils::GetInputKind(state.get_string("inputKind"));
    constexpr int channels   = nvcv::cuda::NumElements<T>;
    const bool    fakePlanar = layout == "NCHW_FAKE";

    static_assert(std::is_same_v<nvcv::cuda::BaseType<T>, uint8_t> && (channels == 2 || channels == 4));
    if (layout != "NHWC" && layout != "NCHW" && !fakePlanar)
    {
        state.skip("AlphaComposite benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts");
        return;
    }
    if (fakePlanar && inputKind != benchutils::InputKind::Tensor)
    {
        state.skip("Fake-planar AlphaComposite benchmark is tensor-only");
        return;
    }

    const long bytes = static_cast<long>(shape.x) * shape.y * shape.z * sizeof(T);
    state.add_global_memory_reads((fakePlanar ? 5 : 2) * bytes);
    state.add_global_memory_writes((fakePlanar ? 4 : 1) * bytes);
    if (inputKind == benchutils::InputKind::Tensor)
        BenchmarkTensor<channels>(state, shape, layout != "NHWC", fakePlanar);
    else
        BenchmarkVarShape<channels>(state, shape, layout == "NCHW");
}
CVCUDA_BENCH_SKIP_ERRORS(state)

NVBENCH_BENCH_TYPES(alphacomposite, NVBENCH_TYPE_AXES(BENCH_ALPHACOMPOSITE_TYPES))
BENCH_ALPHACOMPOSITE_AXES;

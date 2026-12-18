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

#include "NativeBinding.hpp"
#include "NativeVarShapeUtils.hpp"
#include "Operators.hpp"

#include <common/PyUtil.hpp>
#include <common/String.hpp>
#include <cuda_fp16.h>
#include <cvcuda/OpElastic.hpp>

#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace cvcudapy {

namespace {
using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

using FillArg = std::optional<std::variant<double, std::vector<double>>>;

// torchvision accepts a scalar fill or one value per channel. A float16 image rounds the Python float
// straight to half, which a detour through float could double-round.
float4 ToFill(const FillArg &fill, bool isHalf, int channels)
{
    const std::vector<double> v = std::holds_alternative<double>(*fill) ? std::vector<double>{std::get<double>(*fill)}
                                                                        : std::get<std::vector<double>>(*fill);
    if (v.size() != 1 && static_cast<int>(v.size()) != channels)
    {
        throw std::invalid_argument("border_value must be a scalar or have one value per channel");
    }
    std::array<float, 4> f;
    for (int i = 0; i < 4; ++i)
    {
        const double d = v[v.size() == 1 || i >= static_cast<int>(v.size()) ? 0 : i];
        f[i]           = isHalf ? __half2float(__double2half(d)) : static_cast<float>(d);
    }
    return {f[0], f[1], f[2], f[3]};
}

template<class Container>
Container &ElasticInto(Container &dst, Container &src, Tensor &displacement, NVCVInterpolationType interp,
                       const FillArg &fill, bool isHalf, int channels, std::optional<Stream *> pstream)
{
    Stream &stream  = native::GetStream(pstream);
    float4  fillVal = fill ? ToFill(fill, isHalf, channels) : float4{0.f, 0.f, 0.f, 0.f};
    bool    hasFill = fill.has_value();

    auto op = CreateOperator<cvcuda::Elastic>();

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {src, displacement});
    guard.add(LockMode::LOCK_MODE_WRITE, {dst});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});

    guard.run([&op, &stream, &src, &dst, &displacement, &interp, &hasFill, &fillVal]()
              { op->submit(stream.handle(), src.impl(), dst.impl(), displacement.impl(), interp, hasFill, fillVal); });

    return dst;
}

Tensor &TensorElasticInto(Tensor &dst, Tensor &src, Tensor &displacement, NVCVInterpolationType interp,
                          const FillArg &fill, std::optional<Stream *> pstream)
{
    const nvcv::TensorShape &shape = src.impl().shape();
    const int                cIdx  = shape.layout().find('C');
    const int                ch    = cIdx >= 0 ? static_cast<int>(shape[cIdx]) : 1;
    return ElasticInto(dst, src, displacement, interp, fill, src.dtype() == nvcv::TYPE_F16, ch, pstream);
}

std::shared_ptr<Tensor> TensorElastic(Tensor &src, Tensor &displacement, NVCVInterpolationType interp,
                                      const FillArg &fill, std::optional<Stream *> pstream)
{
    auto dst = Tensor::Create(nvcvpy::CreateShape(src.impl().shape()), src.dtype(), src.impl().shape().layout(), 0);
    TensorElasticInto(*dst, src, displacement, interp, fill, pstream);
    return dst;
}

ImageBatchVarShape &VarShapeElasticInto(ImageBatchVarShape &dst, ImageBatchVarShape &src, Tensor &displacement,
                                        NVCVInterpolationType interp, const FillArg &fill,
                                        std::optional<Stream *> pstream)
{
    const std::optional<nvcv::ImageFormat> fmt    = GetUniqueFormat(src);
    const bool                             isHalf = fmt && fmt->planeDataType(0).channelType(0) == nvcv::TYPE_F16;
    return ElasticInto(dst, src, displacement, interp, fill, isHalf, fmt ? fmt->numChannels() : 1, pstream);
}

std::shared_ptr<ImageBatchVarShape> VarShapeElastic(ImageBatchVarShape &src, Tensor &displacement,
                                                    NVCVInterpolationType interp, const FillArg &fill,
                                                    std::optional<Stream *> pstream)
{
    auto stream = native::GetStream(pstream).sharedStream();
    auto dst    = CreateSameShapeImageBatch(src, *stream);
    VarShapeElasticInto(*dst, src, displacement, interp, fill, stream.get());
    return dst;
}

} // namespace

void ExportOpElastic(py::module_ &m)
{
    using namespace nanobind::literals;

    constexpr const char *kArgs = R"pbdoc(
            displacement (nvcv.Tensor): Normalized displacement field with NHWC layout, float32 or float16, shape
                (1, H, W, 2) shared by every sample or (N, H, W, 2) per sample. Channel 0 is the x offset, channel 1
                the y offset; an offset of 2 / W moves the sample by one pixel. For an image batch the shape is
                (1 or N, maxH, maxW, 2) and image n reads the top-left H_n x W_n window of its sample.
            interp (cvcuda.Interp, optional): cvcuda.Interp.NEAREST or cvcuda.Interp.LINEAR (default), matching
                torchvision's NEAREST and BILINEAR.
            border_value (float or sequence of float, optional): torchvision's ``fill``. None (default) reads zero
                outside the image; a scalar or 1-4 per-channel values blend outside samples toward the fill.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.)pbdoc";

    static const std::string brief = R"pbdoc(
        Executes the Elastic operation on the given cuda stream.

        Bit-exact equivalent of ``torchvision.transforms.v2.functional.elastic`` on CUDA: each output pixel samples
        the input at the identity grid plus the displacement, with ``grid_sample(align_corners=False,
        padding_mode="zeros")``. Supports uint8, float16 and float32 images with 1, 3 or 4 channels in interleaved
        (HWC/NHWC) or planar (CHW/NCHW) layout. uint8 results are rounded and saturated, so a fill outside [0, 255]
        saturates where torchvision would wrap.

        See also:
            Refer to the CV-CUDA C API reference for the Elastic operator for more details.

        Args:
)pbdoc";

    static const std::string tensorDoc = brief + "            src (nvcv.Tensor): Input tensor." + kArgs + R"pbdoc(

        Returns:
            nvcv.Tensor: The output tensor, with the shape, layout and data type of ``src``.
)pbdoc";
    static const std::string tensorIntoDoc
        = brief + "            dst (nvcv.Tensor): Output tensor, same shape, layout and data type as ``src``.\n"
        + "            src (nvcv.Tensor): Input tensor." + kArgs + R"pbdoc(

        Returns:
            nvcv.Tensor: ``dst``.
)pbdoc";
    static const std::string vsDoc
        = brief + "            src (nvcv.ImageBatchVarShape): Input image batch." + kArgs + R"pbdoc(

        Returns:
            nvcv.ImageBatchVarShape: The output batch, one image per input with the same size and format.
)pbdoc";
    static const std::string vsIntoDoc
        = brief + "            dst (nvcv.ImageBatchVarShape): Output batch matching ``src``.\n"
        + "            src (nvcv.ImageBatchVarShape): Input image batch." + kArgs + R"pbdoc(

        Returns:
            nvcv.ImageBatchVarShape: ``dst``.
)pbdoc";

    m.def("elastic", NvtxTrace("cvcuda.elastic", &TensorElastic), "src"_a, "displacement"_a,
          "interp"_a = NVCV_INTERP_LINEAR, "border_value"_a.none() = py::none(), py::kw_only(), "stream"_a = nullptr,
          tensorDoc.c_str());
    m.def("elastic_into", NvtxTrace("cvcuda.elastic_into", &TensorElasticInto), "dst"_a, "src"_a, "displacement"_a,
          "interp"_a = NVCV_INTERP_LINEAR, "border_value"_a.none() = py::none(), py::kw_only(), "stream"_a = nullptr,
          py::return_value_policy::reference, tensorIntoDoc.c_str());
    m.def("elastic", NvtxTrace("cvcuda.elastic", &VarShapeElastic), "src"_a, "displacement"_a,
          "interp"_a = NVCV_INTERP_LINEAR, "border_value"_a.none() = py::none(), py::kw_only(), "stream"_a = nullptr,
          vsDoc.c_str());
    m.def("elastic_into", NvtxTrace("cvcuda.elastic_into", &VarShapeElasticInto), "dst"_a, "src"_a, "displacement"_a,
          "interp"_a = NVCV_INTERP_LINEAR, "border_value"_a.none() = py::none(), py::kw_only(), "stream"_a = nullptr,
          py::return_value_policy::reference, vsIntoDoc.c_str());
}

} // namespace cvcudapy

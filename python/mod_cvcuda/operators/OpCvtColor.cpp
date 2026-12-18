/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "../CvtColorUtil.hpp"
#include "NativeBinding.hpp"
#include "NativeVarShapeUtils.hpp"
#include "Operators.hpp"

#include <common/Binding.hpp>
#include <common/PyUtil.hpp>
#include <common/String.hpp>
#include <cvcuda/OpCvtColor.hpp>
#include <cvcuda/Types.h>
#include <cvcuda/cuda_tools/TypeTraits.hpp>

#include <map>
#include <stdexcept>

namespace cvcudapy {

namespace {

using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

class CvtColorOpError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

template<class Container>
Container &SubmitCvtColor(Container &output, Container &input, NVCVColorConversionCode code,
                          std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);

    auto cvtColor = CreateOperator<cvcuda::CvtColor>();

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*cvtColor});

    guard.run([&cvtColor, &stream, &input, &output, &code]()
              { cvtColor->submit(stream.handle(), input.impl(), output.impl(), code); });

    return output;
}

Tensor &CvtColorInto(Tensor &output, Tensor &input, NVCVColorConversionCode code, std::optional<Stream *> pstream)
{
    return SubmitCvtColor(output, input, code, pstream);
}

std::shared_ptr<Tensor> CvtColor(Tensor &input, NVCVColorConversionCode code, std::optional<Stream *> pstream)
{
    nvcv::ImageFormat outputFormat = GetOutputFormat(input.dtype(), code);
    nvcv::TensorShape outputShape  = GetOutputTensorShape(input.impl().shape(), outputFormat, code);
    nvcv::DataType    outputDType  = outputFormat.planeDataType(0).channelType(0);

#ifndef NDEBUG
    assert(outputFormat.numPlanes() == 1);
    nvcv::DataType channelDType = outputFormat.planeDataType(0).channelType(0);
    for (int c = 1; c < outputFormat.planeDataType(0).numChannels(); ++c)
    {
        assert(channelDType == outputFormat.planeDataType(0).channelType(c));
    }
#endif

    auto output = native::CreateTensor(outputShape, outputDType);

    CvtColorInto(*output, input, code, pstream);
    return output;
}

bool IsPlanarVarShapeFormat(nvcv::ImageFormat format)
{
    return format.numPlanes() > 1 && format.numPlanes() == format.numChannels();
}

nvcv::ImageFormat PlanarRGBOutputFormat(nvcv::ImageFormat outputFormat)
{
    const nvcv::DataType channelType = outputFormat.planeDataType(0).channelType(0);

    switch (outputFormat.swizzle())
    {
    case nvcv::Swizzle::S_XYZ1:
    case nvcv::Swizzle::S_XYZ0:
        if (channelType == nvcv::TYPE_U8)
            return nvcv::FMT_RGB8p;
        if (channelType == nvcv::TYPE_F16)
            return nvcv::FMT_RGBf16p;
        if (channelType == nvcv::TYPE_F32)
            return nvcv::FMT_RGBf32p;
        break;
    case nvcv::Swizzle::S_ZYX1:
    case nvcv::Swizzle::S_ZYX0:
        if (channelType == nvcv::TYPE_U8)
            return nvcv::FMT_BGR8p;
        if (channelType == nvcv::TYPE_F16)
            return nvcv::FMT_BGRf16p;
        if (channelType == nvcv::TYPE_F32)
            return nvcv::FMT_BGRf32p;
        break;
    case nvcv::Swizzle::S_XYZW:
        if (channelType == nvcv::TYPE_U8)
            return nvcv::FMT_RGBA8p;
        if (channelType == nvcv::TYPE_F16)
            return nvcv::FMT_RGBAf16p;
        if (channelType == nvcv::TYPE_F32)
            return nvcv::FMT_RGBAf32p;
        break;
    case nvcv::Swizzle::S_ZYXW:
        if (channelType == nvcv::TYPE_U8)
            return nvcv::FMT_BGRA8p;
        if (channelType == nvcv::TYPE_F16)
            return nvcv::FMT_BGRAf16p;
        if (channelType == nvcv::TYPE_F32)
            return nvcv::FMT_BGRAf32p;
        break;
    default:
        return outputFormat;
    }

    throw CvtColorOpError{"Unsupported planar var-shape CvtColor RGB output data type"};
}

nvcv::ImageFormat PlanarLabOutputFormat(nvcv::ImageFormat outputFormat)
{
    const nvcv::DataType channelType = outputFormat.planeDataType(0).channelType(0);
    if (channelType == nvcv::TYPE_U8)
        return nvcv::FMT_LAB8p;
    if (channelType == nvcv::TYPE_F16)
        return nvcv::FMT_LABf16p;
    if (channelType == nvcv::TYPE_F32)
        return nvcv::FMT_LABf32p;

    throw CvtColorOpError{"Unsupported planar var-shape CvtColor Lab output data type"};
}

nvcv::ImageFormat PreservePlanarVarShapeOutput(nvcv::ImageFormat inputFormat, nvcv::ImageFormat outputFormat)
{
    if (!IsPlanarVarShapeFormat(inputFormat))
    {
        return outputFormat;
    }

    if (outputFormat.numPlanes() != 1)
    {
        return outputFormat;
    }

    if (outputFormat.colorModel() == nvcv::ColorModel::RGB)
    {
        return PlanarRGBOutputFormat(outputFormat);
    }

    if (outputFormat.colorModel() == nvcv::ColorModel::LAB)
    {
        return PlanarLabOutputFormat(outputFormat);
    }

    if (outputFormat.colorModel() == nvcv::ColorModel::YCbCr
        && outputFormat.chromaSubsampling() == nvcv::ChromaSubsampling::NONE && outputFormat.numChannels() == 3)
    {
        if (nvcv::DataType channelType = outputFormat.planeDataType(0).channelType(0); channelType == nvcv::TYPE_U8)
        {
            return nvcv::ImageFormat{NVCV_IMAGE_FORMAT_YUV8p};
        }
        throw CvtColorOpError{"Unsupported planar var-shape CvtColor YUV output data type"};
    }

    return outputFormat;
}

ImageBatchVarShape &CvtColorVarShapeInto(ImageBatchVarShape &output, ImageBatchVarShape &input,
                                         NVCVColorConversionCode code, std::optional<Stream *> pstream)
{
    return SubmitCvtColor(output, input, code, pstream);
}

std::shared_ptr<ImageBatchVarShape> CvtColorVarShape(ImageBatchVarShape &input, NVCVColorConversionCode code,
                                                     std::optional<Stream *> pstream)
{
    auto inFormat = GetUniqueFormat(input);
    if (!inFormat)
    {
        throw CvtColorOpError("All images in input must have the same format");
    }
    nvcv::ImageFormat outFormat;
    if (code == NVCV_COLOR_RGBA2mRGBA || code == NVCV_COLOR_mRGBA2RGBA || code == NVCV_COLOR_LA2mLA
        || code == NVCV_COLOR_mLA2LA)
    {
        const bool premultiply = code == NVCV_COLOR_RGBA2mRGBA || code == NVCV_COLOR_LA2mLA;
        outFormat = inFormat->alphaType(premultiply ? nvcv::AlphaType::ASSOCIATED : nvcv::AlphaType::UNASSOCIATED);
    }
    else
    {
        outFormat = GetOutputFormat(inFormat->planeDataType(0), code);
        outFormat = PreservePlanarVarShapeOutput(*inFormat, outFormat);
    }

    auto output = CreateSameShapeImageBatch(input, outFormat);

    CvtColorVarShapeInto(*output, input, code, pstream);
    return output;
}

} // namespace

void ExportOpCvtColor(py::module_ &m)
{
    using namespace nanobind::literals;

    m.def("cvtcolor", NvtxTrace("cvcuda.cvtcolor", &CvtColor), "src"_a, "code"_a, py::kw_only(), "stream"_a = nullptr,
          R"pbdoc(
        Executes the CVT Color operation on the given cuda stream.

        U8 alpha conversions RGBA2mRGBA/BGRA2mBGRA, mRGBA2RGBA/mBGRA2BGRA,
        LA2mLA and mLA2LA match Pillow 12.3.0. Premultiplication rounds to nearest;
        unpremultiplication truncates and saturates, preserving stored color at alpha zero.
        Alpha is last and unchanged. Conversions are lossy; storage must not overlap.

        Args:
            src (cvcuda.Tensor): Input tensor containing one or more images.
            code (cvcuda.ColorConversion): Code describing the desired color conversion.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.Tensor: The output tensor.

        Notes:
            Codes ending in ``_BT601_LIMITED`` support U8 RGB/BGR/GRAY and YCbCr
            conversions, using DALI v2.4.0 GPU float32 arithmetic and nearest-even
            saturation. YCbCr is limited-range Y/Cb/Cr, not OpenCV Y/Cr/Cb.
            The output preserves HWC/NHWC/CHW/NCHW layout and spatial dimensions.

    )pbdoc");

    m.def("cvtcolor_into", NvtxTrace("cvcuda.cvtcolor_into", &CvtColorInto), "dst"_a, "src"_a, "code"_a, py::kw_only(),
          "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(
        Executes the CVT Color operation on the given cuda stream.

        For alpha conversion semantics, see cvtcolor. Output shape must match the
        selected conversion, layout must match the input, and storage must not overlap.

        Args:
            dst (cvcuda.Tensor): Output tensor to store the result of the operation.
            src (cvcuda.Tensor): Input tensor containing one or more images.
            code (cvcuda.ColorConversion): Code describing the desired color conversion.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.Tensor: The output tensor (same as dst).

        Notes:
            ``_BT601_LIMITED`` conversions require U8, matching image layouts and
            spatial dimensions, with one or three channels according to the code.
            Positive padded strides are supported. Source/destination storage must
            not overlap. Numerical compatibility targets DALI GPU, not CPU rounding.
    )pbdoc");

    m.def("cvtcolor", NvtxTrace("cvcuda.cvtcolor", &CvtColorVarShape), "src"_a, "code"_a, py::kw_only(),
          "stream"_a = nullptr, R"pbdoc(
        Executes the CVT Color operation on the given cuda stream.

        For alpha conversion semantics, see the tensor cvtcolor overload. Packed and
        planar outputs preserve channel order and set associated alpha
        for premultiplication or unassociated alpha for unpremultiplication.

        Args:
            src (cvcuda.ImageBatchVarShape): Input image batch containing one or more images.
            code (cvcuda.ColorConversion): Code describing the desired color conversion.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.ImageBatchVarShape: The output image batch.

        Notes:
            ``_BT601_LIMITED`` conversions preserve image sizes and packed/planar
            organization for 3-to-3 conversions. YCbCr outputs use YUV8/YUV8p;
            grayscale uses full-range Y8_ER. Gray expansion defaults to packed YUV8;
            use cvtcolor_into for planar YUV8p output. Batches must be uniform-format.

    )pbdoc");

    m.def("cvtcolor_into", NvtxTrace("cvcuda.cvtcolor_into", &CvtColorVarShapeInto), "dst"_a, "src"_a, "code"_a,
          py::kw_only(), "stream"_a = nullptr, py::return_value_policy::reference,
          R"pbdoc(
        Executes the CVT Color operation on the given cuda stream.

        For alpha conversion semantics, see cvtcolor. Paired images must match size,
        plane organization and channel order; storage must not overlap.
        Destination alpha metadata is not changed; supply the intended alpha format.

        Args:
            src (cvcuda.ImageBatchVarShape): Input image batch containing one or more images.
            dst (cvcuda.ImageBatchVarShape): Output image batch containing the result of the operation.
            code (cvcuda.ColorConversion): Code describing the desired color conversion.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.ImageBatchVarShape: The output image batch (same as dst).

        Notes:
            ``_BT601_LIMITED`` conversions require matching image sizes and U8
            RGB8/RGB8p, BGR8/BGR8p, limited-range YUV8/YUV8p or full-range Y8_ER.
            Gray expansion permits packed or planar output. Other three-channel
            conversions preserve plane organization. Storage must not overlap.
    )pbdoc");
}

} // namespace cvcudapy

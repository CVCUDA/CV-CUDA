/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "NativeBinding.hpp"
#include "NativeVarShapeUtils.hpp"
#include "Operators.hpp"

#include <common/PyUtil.hpp>
#include <cvcuda/OpDebayer.hpp>

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace cvcudapy {
namespace {
using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

std::vector<int32_t> Patterns(py::sequence positions)
{
    std::vector<int32_t> result;
    int32_t              first = 0;
    if (py::len(positions) == 2 && py::try_cast<int32_t>(positions[0], first))
    {
        result = {first, py::cast<int32_t>(positions[1])};
    }
    else
    {
        for (py::handle position : positions)
        {
            const auto pair = py::cast<std::array<int32_t, 2>>(position);
            result.insert(result.end(), pair.begin(), pair.end());
        }
    }
    if (result.empty() || result.size() / 2 > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw py::value_error("blue_position must be a pair or a nonempty sequence of pairs");
    for (int32_t coordinate : result)
        if (coordinate != 0 && coordinate != 1)
            throw py::value_error("Blue row and column must each be 0 or 1");
    return result;
}

nvcv::TensorShape OutputShape(const Tensor &input, const std::optional<std::string> &requested)
{
    const auto &shape        = input.impl().shape();
    const auto  sourceLayout = shape.layout();
    const auto  layout       = requested ? nvcv::TensorLayout(requested->c_str()) : sourceLayout;
    const auto  imageLayout  = [](nvcv::TensorLayout value)
    {
        return value == nvcv::TENSOR_HWC || value == nvcv::TENSOR_NHWC || value == nvcv::TENSOR_CHW
            || value == nvcv::TENSOR_NCHW;
    };
    if (!imageLayout(sourceLayout) || !imageLayout(layout) || sourceLayout.rank() != layout.rank())
        throw py::value_error("Expected HWC, NHWC, CHW or NCHW layouts of equal rank");
    if (input.dtype() != nvcv::TYPE_U8 && input.dtype() != nvcv::TYPE_U16)
        throw py::value_error("Debayer supports U8 and U16");
    std::array<int64_t, 4> dimensions{};
    for (int axis = 0; axis < layout.rank(); ++axis)
    {
        for (int sourceAxis = 0; sourceAxis < sourceLayout.rank(); ++sourceAxis)
            if (sourceLayout[sourceAxis] == layout[axis])
                dimensions[axis] = shape[sourceAxis];
        if (layout[axis] == 'C')
        {
            if (dimensions[axis] != 1)
                throw py::value_error("Input must have one channel");
            dimensions[axis] = 3;
        }
        if (dimensions[axis] <= 0 || ((layout[axis] == 'H' || layout[axis] == 'W') && dimensions[axis] % 2 != 0))
            throw py::value_error("Dimensions must be positive and image height and width even");
    }
    return nvcv::TensorShape(dimensions.data(), layout.rank(), layout);
}

Tensor &DebayerInto(Tensor &output, Tensor &input, py::sequence bluePosition, std::optional<Stream *> pstream)
{
    const auto    positions = Patterns(bluePosition);
    Stream       &stream    = native::GetStream(pstream);
    auto          op        = CreateOperator<cvcuda::Debayer>();
    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});
    guard.run([&op, &stream, &input, &output, &positions]
              { op->submit(stream.handle(), input.impl(), output.impl(), positions.data(), positions.size() / 2); });
    return output;
}

std::shared_ptr<Tensor> Debayer(Tensor &input, py::sequence bluePosition, const std::optional<std::string> &layout,
                                std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);
    auto    output
        = Tensor::CreateFromReqs(nvcv::Tensor::CalcRequirements(OutputShape(input, layout), input.dtype()), &stream);
    DebayerInto(*output, input, bluePosition, pstream);
    return output;
}

ImageBatchVarShape &DebayerVarShapeInto(ImageBatchVarShape &output, ImageBatchVarShape &input,
                                        py::sequence bluePosition, std::optional<Stream *> pstream)
{
    const auto    positions = Patterns(bluePosition);
    Stream       &stream    = native::GetStream(pstream);
    auto          op        = CreateOperator<cvcuda::Debayer>();
    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});
    guard.run([&op, &stream, &input, &output, &positions]
              { op->submit(stream.handle(), input.impl(), output.impl(), positions.data(), positions.size() / 2); });
    return output;
}

std::shared_ptr<ImageBatchVarShape> DebayerVarShape(ImageBatchVarShape &input, py::sequence bluePosition,
                                                    const std::optional<std::string> &layout,
                                                    std::optional<Stream *>           pstream)
{
    const std::string outputLayout = layout.value_or("HWC");
    if (outputLayout != "HWC" && outputLayout != "CHW")
        throw py::value_error("Variable-shape output layout must be HWC or CHW");
    const auto sourceFormat = GetUniqueFormat(input);
    if (!sourceFormat || sourceFormat->numChannels() != 1 || sourceFormat->numPlanes() != 1)
        throw py::value_error("Input batch must have a unique single-channel U8 or U16 format");
    const auto dtype = sourceFormat->planeDataType(0);
    if (dtype != nvcv::TYPE_U8 && dtype != nvcv::TYPE_U16)
        throw py::value_error("Debayer supports U8 and U16");
    const bool              planar  = outputLayout == "CHW";
    const auto              packing = dtype == nvcv::TYPE_U8 ? nvcv::Packing::X8 : nvcv::Packing::X16;
    const auto              packed  = dtype == nvcv::TYPE_U8 ? nvcv::Packing::X8_Y8_Z8 : nvcv::Packing::X16_Y16_Z16;
    const nvcv::ImageFormat format(nvcv::ColorModel::RGB, nvcv::CSPEC_UNDEFINED, nvcv::MemLayout::PITCH_LINEAR,
                                   nvcv::DataKind::UNSIGNED, planar ? nvcv::Swizzle::S_XYZ0 : nvcv::Swizzle::S_XYZ1,
                                   planar ? packing : packed, planar ? packing : nvcv::Packing::NONE,
                                   planar ? packing : nvcv::Packing::NONE);
    Stream                 &stream = native::GetStream(pstream);
    std::vector<ImageBatchVarShape::OutputImage> images;
    for (const auto &image : input)
    {
        if (image->width() <= 0 || image->height() <= 0 || image->width() % 2 || image->height() % 2)
            throw py::value_error("Image height and width must be positive and even");
        images.push_back({image->size(), format});
    }
    auto output = ImageBatchVarShape::CreateForOutput(input.capacity(), images, stream);
    DebayerVarShapeInto(*output, input, bluePosition, pstream);
    return output;
}
} // namespace

void ExportOpDebayer(py::module_ &m)
{
    using namespace nanobind::literals;
    const char *tensorDoc = R"pbdoc(
        Reconstruct RGB from a U8 or U16 single-channel Bayer tensor.

        Matches CUDA 12.9 NPP 12.4.1.87 on dimensions of at least four: staged bilinear
        red/blue averages and unsigned modular chroma-correlated green, with reflect-101
        borders and truncating integer averages. Dimensions of two use safe repeated
        reflection. Height and width must be positive and even. Supports HWC, NHWC, CHW
        and NCHW, including cross-layout output.

        Args:
            src (cvcuda.Tensor): Single-channel Bayer image or batch.
            blue_position (Sequence): (row, column) in the tile starting at image (1,1),
                or one such pair per sample. Each coordinate is 0 or 1. DALI/OpenCV
                BGGR, GBRG, GRBG, RGGB correspond to (0,0), (0,1), (1,0), (1,1).
            layout (str, optional): Output layout; defaults to the input layout.
            stream (cvcuda.Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            cvcuda.Tensor: RGB tensor with the source dtype and three channels.
    )pbdoc";
    m.def("debayer", NvtxTrace("cvcuda.debayer", &Debayer), "src"_a, "blue_position"_a, py::kw_only(),
          "layout"_a = py::none(), "stream"_a = nullptr, tensorDoc);
    m.def("debayer_into", NvtxTrace("cvcuda.debayer_into", &DebayerInto), "dst"_a, "src"_a, "blue_position"_a,
          py::kw_only(), "stream"_a = nullptr, py::rv_policy::reference, R"pbdoc(
        Reconstruct Bayer data into an existing RGB tensor, returning dst itself.

        Args:
            dst (cvcuda.Tensor): Three-channel output, matching src dtype, sample count,
                height and width. May use a different image layout of the same rank.
            src (cvcuda.Tensor): Single-channel U8 or U16 Bayer input.
            blue_position (Sequence): DALI/OpenCV (row,column) pair or per-sample pairs.
            stream (cvcuda.Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            cvcuda.Tensor: dst. Submission is asynchronous. Storage must not overlap.
            See debayer for reconstruction, dimension and pattern restrictions.
    )pbdoc");
    m.def("debayer", NvtxTrace("cvcuda.debayer", &DebayerVarShape), "src"_a, "blue_position"_a, py::kw_only(),
          "layout"_a = py::none(), "stream"_a = nullptr, R"pbdoc(
        Reconstruct single-channel U8/U16 variable-shape images into RGB.

        Args:
            src (cvcuda.ImageBatchVarShape): Unique-format input batch, positive even sizes.
            blue_position (Sequence): DALI/OpenCV (row,column) pair or one pair per image.
            layout (str, optional): HWC (default) or CHW output.
            stream (cvcuda.Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            cvcuda.ImageBatchVarShape: Same sizes and capacity, packed or planar RGB,
                preserving channel dtype. Numerical semantics match tensor debayer.
    )pbdoc");
    m.def("debayer_into", NvtxTrace("cvcuda.debayer_into", &DebayerVarShapeInto), "dst"_a, "src"_a, "blue_position"_a,
          py::kw_only(), "stream"_a = nullptr, py::rv_policy::reference, R"pbdoc(
        Reconstruct Bayer images into an existing RGB batch, returning dst itself.

        Args:
            dst (cvcuda.ImageBatchVarShape): Unique-format packed/planar RGB output.
            src (cvcuda.ImageBatchVarShape): Unique-format, single-channel U8/U16 input.
            blue_position (Sequence): DALI/OpenCV (row,column) pair or per-image pairs.
            stream (cvcuda.Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            cvcuda.ImageBatchVarShape: dst. Submission is asynchronous. Corresponding
                images must have equal positive even sizes and dtype, and storage must
                not overlap. See debayer for numerical semantics.
    )pbdoc");
}
} // namespace cvcudapy

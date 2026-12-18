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

#include "../WorkspaceCache.hpp"
#include "NativeBinding.hpp"
#include "Operators.hpp"

#include <common/Binding.hpp>
#include <common/PyUtil.hpp>
#include <common/String.hpp>
#include <cvcuda/OpPillowResize.hpp>
#include <cvcuda/Types.h>
#include <cvcuda/cuda_tools/TypeTraits.hpp>
#include <cvcuda/priv/PillowResizeMode.hpp>
#include <cvcuda/priv/TensorAccessValidation.hpp>
#include <nvcv/TensorDataAccess.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace cvcudapy {

namespace {

using native::Image;
using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

class PillowResizeError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class PillowResizeWithWorkspace
{
public:
    void operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out, nvcv::ImageFormat format,
                    NVCVInterpolationType interpolation) const
    {
        int          batch_size = getBatchSize(in);
        nvcv::Size2D in_size    = imageSize(in);
        nvcv::Size2D out_size   = imageSize(out);

        auto req = m_op.getWorkspaceRequirements(batch_size, in_size, out_size, format);
        auto ws  = WorkspaceCache::instance().get(req, stream);
        m_op(stream, ws.get(), in, out, interpolation);
    }

    static int getBatchSize(const nvcv::Tensor &tensor)
    {
        auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(tensor.exportData());
        if (!access)
            throw PillowResizeError("Incompatible tensor layout");

        return static_cast<int>(access->numSamples());
    }

    static nvcv::Size2D imageSize(const nvcv::Tensor &tensor)
    {
        auto access = nvcv::TensorDataAccessStridedImagePlanar::Create(tensor.exportData());
        if (!access)
            throw PillowResizeError("Incompatible tensor layout");

        return access->size();
    }

    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                    const NVCVInterpolationType interpolation) const
    {
        assert(in.numImages() == out.numImages());
        auto in_sizes  = imageSizes(in);
        auto out_sizes = imageSizes(out);
        auto N         = static_cast<int>(in_sizes.size());
        auto req       = m_op.getWorkspaceRequirements(N, in_sizes.data(), out_sizes.data(), in.uniqueFormat());
        auto ws        = WorkspaceCache::instance().get(req, stream);
        m_op(stream, ws.get(), in, out, interpolation);
    }

    static std::vector<nvcv::Size2D> imageSizes(const nvcv::ImageBatchVarShape &batch)
    {
        std::vector<nvcv::Size2D> sizes(batch.numImages());

        for (size_t i = 0; i < sizes.size(); i++) sizes[i] = batch[i].size();

        return sizes;
    }

    static std::vector<nvcv::Size2D> imageSizes(const ImageBatchVarShape &batch)
    {
        std::vector<nvcv::Size2D> sizes;
        sizes.reserve(batch.numImages());
        for (const auto &image : batch) sizes.push_back(image->impl().size());
        return sizes;
    }

    void operator()(cudaStream_t stream, const nvcv::Tensor &input, const nvcv::Tensor &output,
                    const nvcv::TensorDataAccessStridedImagePlanar &inputAccess,
                    const nvcv::TensorDataAccessStridedImagePlanar &outputAccess,
                    const std::vector<NVCVPillowResizeParams>      &params) const
    {
        auto                      count = static_cast<int32_t>(inputAccess.numSamples());
        std::vector<nvcv::Size2D> inputs(count, inputAccess.size());
        std::vector<nvcv::Size2D> outputs(count, outputAccess.size());
        auto requirements = m_op.getWorkspaceRequirements(count, inputs.data(), outputs.data(), params.data(),
                                                          static_cast<int32_t>(params.size()));
        auto workspace    = WorkspaceCache::instance().get(requirements, stream);
        m_op(stream, workspace.get(), input, output, params.data(), static_cast<int32_t>(params.size()));
    }

    void operator()(cudaStream_t stream, const ImageBatchVarShape &input, const ImageBatchVarShape &output,
                    const std::vector<NVCVPillowResizeParams> &params) const
    {
        if (input.numImages() != output.numImages())
            throw PillowResizeError("PillowResize batch sizes differ");
        auto inputs  = imageSizes(input);
        auto outputs = imageSizes(output);
        auto requirements
            = m_op.getWorkspaceRequirements(static_cast<int32_t>(inputs.size()), inputs.data(), outputs.data(),
                                            params.data(), static_cast<int32_t>(params.size()));
        auto workspace = WorkspaceCache::instance().get(requirements, stream);
        m_op(stream, workspace.get(), input.impl(), output.impl(), params.data(), static_cast<int32_t>(params.size()));
    }

private:
    cvcuda::PillowResize m_op;
};

std::vector<NVCVPillowResizeParams> PillowParams(std::optional<std::string>           mode,
                                                 std::optional<NVCVInterpolationType> interp, const py::object &box,
                                                 std::optional<double> gap, int count,
                                                 std::optional<NVCVPillowImageMode> inferredMode)
{
    if (!mode && box.is_none() && !gap.has_value() && interp.has_value() && *interp != NVCV_INTERP_NEAREST)
        return {};
    if (!mode && !inferredMode)
    {
        if (!box.is_none() || gap.has_value())
            throw py::value_error("box and reducing_gap require a Pillow-representable image format");
        return {};
    }
    const std::array<const char *, 20> modes
        = {"1",    "L",     "LA",  "La",  "P", "PA", "RGB",  "RGBX",  "RGBA",  "RGBa",
           "CMYK", "YCbCr", "LAB", "HSV", "I", "F",  "I;16", "I;16L", "I;16B", "I;16N"};
    if (mode)
    {
        auto found = std::find(modes.begin(), modes.end(), *mode);
        if (found == modes.end())
            throw py::value_error("Unsupported Pillow mode");
        inferredMode = static_cast<NVCVPillowImageMode>(found - modes.begin());
    }
    if (gap.has_value() && *gap < 1.0)
        throw py::value_error("reducing_gap must be at least 1.0");
    NVCVPillowResizeParams value{};
    value.structSize    = sizeof(value);
    value.mode          = *inferredMode;
    value.interpolation = interp.value_or(static_cast<NVCVInterpolationType>(-1));
    value.reducingGap   = gap.value_or(0);
    if (box.is_none())
        return {value};
    py::sequence boxes  = py::cast<py::sequence>(box);
    bool         shared = py::len(boxes) == 4 && !py::isinstance<py::sequence>(boxes[0]);
    if (!shared && py::len(boxes) != static_cast<size_t>(count))
        throw py::value_error("box must be four coordinates or one box per image");
    std::vector<NVCVPillowResizeParams> params(shared ? 1 : count, value);
    for (size_t index = 0; index < params.size(); ++index)
    {
        auto coordinates     = py::cast<std::array<double, 4>>(shared ? box : boxes[index]);
        params[index].hasBox = 1;
        std::copy(coordinates.begin(), coordinates.end(), params[index].box);
    }
    return params;
}

Tensor &PillowResizeInto(Tensor &output, Tensor &input, nvcv::ImageFormat format,
                         std::optional<NVCVInterpolationType> interp, std::optional<Stream *> pstream,
                         const std::optional<std::string> &mode, py::object box, std::optional<double> reducingGap)
{
    Stream &stream     = native::GetStream(pstream);
    auto    in_access  = nvcv::TensorDataAccessStridedImagePlanar::Create(input.impl().exportData());
    auto    out_access = nvcv::TensorDataAccessStridedImagePlanar::Create(output.impl().exportData());
    if (!in_access || !out_access)
    {
        throw PillowResizeError("Incompatible input/output tensor layout");
    }

    auto pillowResize = CreateOperator<PillowResizeWithWorkspace>();

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*pillowResize});

    auto params = PillowParams(
        mode, interp, box, reducingGap, static_cast<int32_t>(in_access->numSamples()),
        cvcuda::priv::pillow::InferMode(input.impl().dtype(), in_access->numChannels(), format.alphaType()));
    guard.run(
        [&params, &pillowResize, &stream, &input, &output, &format, &interp, &in_access, &out_access]()
        {
            if (!params.empty())
                pillowResize->submit(stream.handle(), input.impl(), output.impl(), *in_access, *out_access, params);
            else
                pillowResize->submit(stream.handle(), input.impl(), output.impl(), format,
                                     interp.value_or(NVCV_INTERP_CUBIC));
        });

    return output;
}

std::shared_ptr<Tensor> PillowResize(Tensor &input, const Shape &out_shape, nvcv::ImageFormat format,
                                     std::optional<NVCVInterpolationType> interp, std::optional<Stream *> pstream,
                                     const std::optional<std::string> &mode, py::object box,
                                     std::optional<double> reducingGap)
{
    auto stream = native::GetStream(pstream).sharedStream();
    auto output = Tensor::Create(out_shape, input.dtype(), input.layout(), 0, stream.get());
    PillowResizeInto(*output, input, format, interp, stream.get(), mode, box, reducingGap);
    return output;
}

ImageBatchVarShape &VarShapePillowResizeInto(ImageBatchVarShape &output, ImageBatchVarShape &input,
                                             std::optional<NVCVInterpolationType> interpolation,
                                             std::optional<Stream *> pstream, const std::optional<std::string> &mode,
                                             py::object box, std::optional<double> reducingGap)
{
    Stream &stream = native::GetStream(pstream);

    auto pillowResize = CreateOperator<PillowResizeWithWorkspace>();

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*pillowResize});

    std::optional<NVCVPillowImageMode> inferredMode;
    if (!mode)
    {
        auto format = input.impl().uniqueFormat();
        if (format)
            inferredMode = cvcuda::priv::pillow::InferMode(format);
        else
        {
            int sample = 0;
            while (!inferredMode && sample < input.numImages())
            {
                inferredMode = cvcuda::priv::pillow::InferMode(input.impl()[sample].format());
                ++sample;
            }
        }
    }
    auto params = PillowParams(mode, interpolation, box, reducingGap, input.numImages(), inferredMode);
    if (!mode && !params.empty() && input.impl().uniqueFormat() == nvcv::FMT_NONE)
    {
        if (params.size() == 1)
            params.resize(input.numImages(), params.front());
        for (int sample = 0; sample < input.numImages(); ++sample)
        {
            auto inferred = cvcuda::priv::pillow::InferMode(input.impl()[sample].format());
            if (!inferred)
                throw py::value_error("Mixed batches require Pillow-representable image formats");
            params[sample].mode = *inferred;
        }
    }
    guard.run(
        [&params, &pillowResize, &stream, &input, &output, &interpolation]()
        {
            if (!params.empty())
                pillowResize->submit(stream.handle(), input, output, params);
            else
                pillowResize->submit(stream.handle(), input.impl(), output.impl(),
                                     interpolation.value_or(NVCV_INTERP_CUBIC));
        });

    return output;
}

std::shared_ptr<ImageBatchVarShape> VarShapePillowResize(ImageBatchVarShape                      &input,
                                                         const std::vector<std::tuple<int, int>> &outSizes,
                                                         std::optional<NVCVInterpolationType>     interpolation,
                                                         std::optional<Stream *>                  pstream,
                                                         const std::optional<std::string> &mode, py::object box,
                                                         std::optional<double> reducingGap)
{
    if (static_cast<int32_t>(outSizes.size()) != input.numImages())
    {
        throw PillowResizeError("Invalid outSizes passed");
    }

    std::vector<ImageBatchVarShape::OutputImage> images;
    images.reserve(outSizes.size());
    auto image = input.begin();
    for (const auto &[width, height] : outSizes)
    {
        images.push_back({
            {width, height},
            (*image)->format()
        });
        ++image;
    }

    auto stream = native::GetStream(pstream).sharedStream();
    auto output = ImageBatchVarShape::CreateForOutput(input.capacity(), images, *stream);
    VarShapePillowResizeInto(*output, input, interpolation, stream.get(), mode, box, reducingGap);
    return output;
}

} // namespace

void ExportOpPillowResize(py::module_ &m)
{
    using namespace nanobind::literals;

    m.def("pillowresize", NvtxTrace("cvcuda.pillowresize", &PillowResize), "src"_a, "shape"_a, "format"_a,
          "interp"_a = py::none(), py::kw_only(), "stream"_a = nullptr, "mode"_a = py::none(), "box"_a = py::none(),
          "reducing_gap"_a = py::none(), R"pbdoc(
        Executes the Pillow Resize operation on the given cuda stream.

        Single-band F32/native-U16 use F64 coefficient normalization and F32/FMA sums
        for windows up to 32 taps; longer windows and reduction sums use F64.
        U8 and single-band S32 retain Pillow reference arithmetic.
        I16B/I16N retain F64 for byte-order-dependent rounding.
        Pillow comparisons allow 2 U16 levels or, for finite F32 inputs,
        8 * float32 epsilon * max(abs(src)); U8/S32 comparisons remain exact.

        Args:
            src (cvcuda.Tensor): Input tensor containing one or more images.
            shape (tuple): Shape of the output image.
            format (cvcuda.Format): Format of the input and output images.
            interp (cvcuda.Interp, optional): CUBIC by default.
                Modes 1 and P force NEAREST. All six Pillow filters are supported.
            mode (str, optional): Pillow 12.3.0 pixel interpretation, inferred from format when omitted.
                Supports 1, L, LA, La, P, PA, RGB, RGBX, RGBA, RGBa, CMYK, YCbCr,
                LAB, HSV, I, F, I;16, I;16L, I;16B, and I;16N. Palettes remain caller-owned.
            box (sequence, optional): Fractional (left, top, right, bottom) source box,
                or one box per image. None uses each complete source.
            reducing_gap (float, optional): Pre-reduction gap, at least 1.0.
                None disables reduction; follows Pillow's alpha/nearest bypass rules.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.Tensor: The output tensor.

    )pbdoc");

    m.def("pillowresize_into", NvtxTrace("cvcuda.pillowresize_into", &PillowResizeInto), "dst"_a, "src"_a, "format"_a,
          "interp"_a = py::none(), py::kw_only(), "stream"_a = nullptr, "mode"_a = py::none(), "box"_a = py::none(),
          "reducing_gap"_a = py::none(), py::return_value_policy::reference, R"pbdoc(
        Resize src into dst, using dst's shape and layout. Returns dst.

        Args:
            dst (cvcuda.Tensor): Non-overlapping output tensor.
            src (cvcuda.Tensor): Input tensor containing one or more images.
            format (cvcuda.Format): Input/output storage format.

        interp, mode, box, reducing_gap, and stream have the same semantics as
        :py:func:`cvcuda.pillowresize`.
    )pbdoc");

    m.def("pillowresize", NvtxTrace("cvcuda.pillowresize", &VarShapePillowResize), "src"_a, "sizes"_a,
          "interp"_a = py::none(), py::kw_only(), "stream"_a = nullptr, "mode"_a = py::none(), "box"_a = py::none(),
          "reducing_gap"_a = py::none(), R"pbdoc(
        Executes the Pillow Resize operation on the given cuda stream.

        Single-band F32/native-U16 use F64 coefficient normalization and F32/FMA sums
        for windows up to 32 taps; longer windows and reduction sums use F64.
        U8 and single-band S32 retain Pillow reference arithmetic.
        I16B/I16N retain F64 for byte-order-dependent rounding.
        Pillow comparisons allow 2 U16 levels or, for finite F32 inputs,
        8 * float32 epsilon * max(abs(src)); U8/S32 comparisons remain exact.

        Args:
            src (cvcuda.ImageBatchVarShape): Input image batch containing one or more images.
            sizes (Tuple[int]): Shapes of output images.
            interp (cvcuda.Interp, optional): CUBIC by default.
                Modes 1 and P force NEAREST. All six Pillow filters are supported.
            mode (str, optional): Pillow 12.3.0 pixel interpretation,
                inferred from each image's format when omitted.
                Supports 1, L, LA, La, P, PA, RGB, RGBX, RGBA, RGBa, CMYK, YCbCr,
                LAB, HSV, I, F, I;16, I;16L, I;16B, and I;16N. Palettes remain caller-owned.
            box (sequence, optional): Fractional (left, top, right, bottom) source box,
                or one box per image. None uses each complete source.
            reducing_gap (float, optional): Pre-reduction gap, at least 1.0.
                None disables reduction; follows Pillow's alpha/nearest bypass rules.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.ImageBatchVarShape: The output image batch.

    )pbdoc");

    m.def("pillowresize_into", NvtxTrace("cvcuda.pillowresize_into", &VarShapePillowResizeInto), "dst"_a, "src"_a,
          "interp"_a = py::none(), py::kw_only(), "stream"_a = nullptr, "mode"_a = py::none(), "box"_a = py::none(),
          "reducing_gap"_a = py::none(), py::return_value_policy::reference, R"pbdoc(
        Resize src into dst, using each destination image's size. Returns dst.

        Args:
            dst (cvcuda.ImageBatchVarShape): Non-overlapping output image batch.
            src (cvcuda.ImageBatchVarShape): Input image batch.

        interp, mode, box, reducing_gap, and stream have the same semantics as
        :py:func:`cvcuda.pillowresize`.
    )pbdoc");
}

} // namespace cvcudapy

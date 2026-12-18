/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "NativeBinding.hpp"
#include "NativeVarShapeUtils.hpp"
#include "Operators.hpp"

#include <cvcuda/OpAlphaComposite.hpp>

namespace cvcudapy {
namespace {

using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

template<class Container>
Container &AlphaCompositeInto(Container &output, Container &background, Container &foreground,
                              std::optional<Stream *> pstream)
{
    auto         &stream = native::GetStream(pstream);
    auto          op     = CreateOperator<cvcuda::AlphaComposite>();
    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {background, foreground});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});
    guard.run([&op, &stream, &background, &foreground, &output]
              { op->submit(stream.handle(), background.impl(), foreground.impl(), output.impl()); });
    return output;
}

std::shared_ptr<Tensor> AlphaComposite(Tensor &background, Tensor &foreground, std::optional<Stream *> pstream)
{
    auto output = native::CreateTensor(background.impl().shape(), background.impl().dtype());
    AlphaCompositeInto(*output, background, foreground, pstream);
    return output;
}

std::shared_ptr<ImageBatchVarShape> AlphaCompositeVarShape(ImageBatchVarShape     &background,
                                                           ImageBatchVarShape     &foreground,
                                                           std::optional<Stream *> pstream)
{
    auto &stream = native::GetStream(pstream);
    auto  output = CreateSameShapeImageBatch(background, stream);
    AlphaCompositeInto(*output, background, foreground, pstream);
    return output;
}

} // namespace

void ExportOpAlphaComposite(py::module_ &m)
{
    using namespace nanobind::literals;
    constexpr const char *allocateDoc = R"pbdoc(
        Composites a foreground over a background using Pillow 12.3.0 integer rounding.

        Args:
            background (Tensor or ImageBatchVarShape): Straight-alpha U8 LA, RGBA or BGRA images.
            foreground (Tensor or ImageBatchVarShape): Matching full-image foreground.
            stream (Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            Tensor or ImageBatchVarShape: New straight-alpha output, preserving background shape and format.

        Tensor layouts: HWC, NHWC, CHW and NCHW; alpha is the final channel.
        Image heights must not exceed 524280.
        VarShape requires one matching uniform UNASSOCIATED format across all batches.
        Use Format.with_alpha_type only to label bytes that are already straight-alpha;
        it does not convert pixels. Offsets, masks and broadcasting are not supported.
        A transparent foreground preserves the complete background pixel.
    )pbdoc";
    constexpr const char *intoDoc     = R"pbdoc(
        Writes alpha_composite(background, foreground) into dst without allocating.

        Args:
            dst (Tensor or ImageBatchVarShape): Matching output with disjoint storage.
            background (Tensor or ImageBatchVarShape): Straight-alpha background.
            foreground (Tensor or ImageBatchVarShape): Straight-alpha foreground.
            stream (Stream, optional): CUDA stream; defaults to the current stream.

        Returns:
            Tensor or ImageBatchVarShape: dst. Its format is not changed.

        The same restrictions as alpha_composite apply. Output storage must not
        overlap either input or any other output plane/sample; read-only inputs may overlap.
        Overlap checks use enclosing byte ranges, including stride gaps.
    )pbdoc";
    m.def("alpha_composite", NvtxTrace("cvcuda.alpha_composite", &AlphaComposite), "background"_a, "foreground"_a,
          py::kw_only(), "stream"_a = nullptr, allocateDoc);
    m.def("alpha_composite", NvtxTrace("cvcuda.alpha_composite", &AlphaCompositeVarShape), "background"_a,
          "foreground"_a, py::kw_only(), "stream"_a = nullptr, allocateDoc);
    m.def("alpha_composite_into", NvtxTrace("cvcuda.alpha_composite_into", &AlphaCompositeInto<Tensor>), "dst"_a,
          "background"_a, "foreground"_a, py::kw_only(), "stream"_a = nullptr, py::return_value_policy::reference,
          intoDoc);
    m.def("alpha_composite_into", NvtxTrace("cvcuda.alpha_composite_into", &AlphaCompositeInto<ImageBatchVarShape>),
          "dst"_a, "background"_a, "foreground"_a, py::kw_only(), "stream"_a = nullptr,
          py::return_value_policy::reference, intoDoc);
}

} // namespace cvcudapy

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
#include <cvcuda/OpLUT.hpp>

#include <memory>
#include <optional>

namespace cvcudapy {

namespace {
using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

template<class Container>
Container &LUTInto(Container &output, Container &input, Tensor &table, std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);
    auto    op     = CreateOperator<cvcuda::LUT>();

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input, table});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});

    guard.run([&op, &stream, &input, &output, &table]()
              { op->submit(stream.handle(), input.impl(), output.impl(), table.impl()); });

    return output;
}

std::shared_ptr<Tensor> LUT(Tensor &input, Tensor &table, std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);
    auto output = Tensor::CreateFromReqs(nvcv::Tensor::CalcRequirements(input.impl().shape(), input.dtype()), &stream);

    LUTInto(*output, input, table, pstream);
    return output;
}

std::shared_ptr<ImageBatchVarShape> LUTVarShape(ImageBatchVarShape &input, Tensor &table,
                                                std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);
    auto    output = CreateSameShapeImageBatch(input, stream);

    LUTInto(*output, input, table, pstream);
    return output;
}

} // namespace

void ExportOpLUT(py::module_ &m)
{
    using namespace nanobind::literals;

    m.def("lut", NvtxTrace("cvcuda.lut", &LUT), "src"_a, "table"_a, py::kw_only(), "stream"_a = nullptr, R"pbdoc(

        Maps U8 components asynchronously: ``table[v]`` or channel-major ``table[c * 256 + v]``.
        One table serves all samples. Alpha is mapped normally; an identity alpha table preserves it.
        For numeric Pillow tables, round entries (ties to even), clip to [0, 255],
        and upload a contiguous U8 table before calling this operator.

        Args:
            src (cvcuda.Tensor): U8 input with 1--4 channels in HWC, NHWC, CHW or NCHW layout.
            table (cvcuda.Tensor): CUDA-accessible contiguous rank-one U8, 256 or C * 256
                entries, with any axis label.
            stream (cvcuda.Stream, optional): CUDA stream. Defaults to the current stream.

        Returns:
            cvcuda.Tensor: New output with the same shape, dtype and layout as src.

        Caution:
            Pixels must be packed; pitched, unaligned rows are supported. No copies,
            callables or conversion. See the LUT C API for storage and size limitations.
    )pbdoc");

    m.def("lut_into", NvtxTrace("cvcuda.lut_into", &LUTInto<Tensor>), "dst"_a, "src"_a, "table"_a, py::kw_only(),
          "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(

        Maps U8 image components through a lookup table into dst asynchronously.

        Args:
            dst (cvcuda.Tensor): Output matching src's shape, dtype and layout.
            src (cvcuda.Tensor): U8 input with 1--4 channels in HWC, NHWC, CHW or NCHW layout.
            table (cvcuda.Tensor): CUDA-accessible contiguous rank-one U8, 256 shared
                or C * 256 channel-major entries, with any axis label.
            stream (cvcuda.Stream, optional): CUDA stream. Defaults to the current stream.

        Returns:
            cvcuda.Tensor: The dst object.

        Caution:
            Exact in-place operation is supported; other src/dst overlap and table/dst
            overlap are prohibited, including padding within bounding byte extents.
            See lut and the LUT C API for the full contract.
    )pbdoc");

    m.def("lut", NvtxTrace("cvcuda.lut", &LUTVarShape), "src"_a, "table"_a, py::kw_only(), "stream"_a = nullptr,
          R"pbdoc(

        Maps U8 image components asynchronously using shared or channel-major tables.
        One table serves all images. Alpha is mapped normally; an identity alpha table preserves it.

        Args:
            src (cvcuda.ImageBatchVarShape): Uniform-format U8 batch, 1--4 channels,
                interleaved or full-resolution planar storage. Image sizes may differ.
            table (cvcuda.Tensor): CUDA-accessible contiguous rank-one U8, 256 or C * 256
                entries, with any axis label.
            stream (cvcuda.Stream, optional): CUDA stream. Defaults to the current stream.

        Returns:
            cvcuda.ImageBatchVarShape: New batch matching src's capacity, image count,
                image sizes and format.

        Caution:
            Pixels must be packed; pitched, unaligned rows are supported. No copies,
            callables or conversion. See the LUT C API for storage and size limitations.
    )pbdoc");

    m.def("lut_into", NvtxTrace("cvcuda.lut_into", &LUTInto<ImageBatchVarShape>), "dst"_a, "src"_a, "table"_a,
          py::kw_only(), "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(

        Maps U8 image components through a lookup table into dst asynchronously.

        Args:
            dst (cvcuda.ImageBatchVarShape): Output matching src's image count, sizes and format.
            src (cvcuda.ImageBatchVarShape): Uniform-format U8 batch, 1--4 channels,
                interleaved or full-resolution planar storage.
            table (cvcuda.Tensor): CUDA-accessible contiguous rank-one U8, 256 shared
                or C * 256 channel-major entries, with any axis label.
            stream (cvcuda.Stream, optional): CUDA stream. Defaults to the current stream.

        Returns:
            cvcuda.ImageBatchVarShape: The dst object.

        Caution:
            Exact in-place operation is supported; other src/dst overlap and table/dst
            overlap are prohibited, including padding within bounding byte extents.
            See lut and the LUT C API for the full contract.
    )pbdoc");
}

} // namespace cvcudapy

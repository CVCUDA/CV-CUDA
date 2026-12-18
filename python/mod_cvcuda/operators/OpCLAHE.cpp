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

#include <common/Binding.hpp>
#include <common/PyUtil.hpp>
#include <cvcuda/OpCLAHE.hpp>

#include <stdexcept>

namespace cvcudapy {

namespace {

using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

class CLAHEError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

Tensor &CLAHEInto(Tensor &output, Tensor &input, float clipLimit, const std::tuple<int32_t, int32_t> &tileGridSize,
                  bool lumaOnly, std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);

    // HWC inputs (rank 3) have no N dim, so shape[0] is H — fall back to 1.
    const nvcv::TensorShape &inputShape = input.impl().shape();
    int32_t                  batchSize  = inputShape.rank() == 4 ? static_cast<int32_t>(inputShape[0]) : 1;
    auto                     tx         = std::get<0>(tileGridSize);
    auto                     ty         = std::get<1>(tileGridSize);
    auto                     op         = CreateOperator<cvcuda::CLAHE>(batchSize, tx, ty);

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_READWRITE, {*op});

    guard.run([&op, &stream, &input, &output, &clipLimit, &lumaOnly]()
              { op->submit(stream.handle(), input.impl(), output.impl(), clipLimit, lumaOnly); });
    return output;
}

std::shared_ptr<Tensor> CLAHE(Tensor &input, float clipLimit, const std::tuple<int32_t, int32_t> &tileGridSize,
                              bool lumaOnly, std::optional<Stream *> pstream)
{
    auto output = native::CreateTensor(input.impl().shape(), input.dtype());
    CLAHEInto(*output, input, clipLimit, tileGridSize, lumaOnly, pstream);
    return output;
}

ImageBatchVarShape &CLAHEVarShapeInto(ImageBatchVarShape &output, ImageBatchVarShape &input, float clipLimit,
                                      const std::tuple<int32_t, int32_t> &tileGridSize, bool lumaOnly,
                                      std::optional<Stream *> pstream)
{
    Stream &stream = native::GetStream(pstream);

    auto tx = std::get<0>(tileGridSize);
    auto ty = std::get<1>(tileGridSize);
    auto op = CreateOperator<cvcuda::CLAHE>(input.capacity(), tx, ty);

    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {input});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_READWRITE, {*op});

    guard.run([&op, &stream, &input, &output, &clipLimit, &lumaOnly]()
              { op->submit(stream.handle(), input.impl(), output.impl(), clipLimit, lumaOnly); });
    return output;
}

std::shared_ptr<ImageBatchVarShape> CLAHEVarShape(ImageBatchVarShape &input, float clipLimit,
                                                  const std::tuple<int32_t, int32_t> &tileGridSize, bool lumaOnly,
                                                  std::optional<Stream *> pstream)
{
    auto format = GetUniqueFormat(input);
    if (!format)
    {
        throw CLAHEError("All images in input must have the same format.");
    }

    auto output = CreateSameShapeImageBatch(input, *format, input.numImages());

    CLAHEVarShapeInto(*output, input, clipLimit, tileGridSize, lumaOnly, pstream);
    return output;
}

} // namespace

void ExportOpCLAHE(py::module_ &m)
{
    using namespace nanobind::literals;

    m.def("clahe", NvtxTrace("cvcuda.clahe", &CLAHE), "src"_a, "clip_limit"_a = 40.0,
          "tile_grid_size"_a = std::tuple<int32_t, int32_t>{8, 8}, py::kw_only(), "luma_only"_a = true,
          "stream"_a = nullptr, R"pbdoc(
        Executes the Contrast Limited Adaptive Histogram Equalization (CLAHE) operation on the given cuda stream.


        Args:
            src (cvcuda.Tensor): U8 grayscale or RGB images in HWC, NHWC, CHW, or NCHW layout.
            clip_limit (float, optional): Finite positive clip limit (default: 40.0).
            tile_grid_size (Tuple[int, int], optional): The tile grid size for the CLAHE operation (default: (8, 8)).
            luma_only (bool, optional): True enhances quantized CIE Lab lightness and preserves chroma;
                False equalizes RGB channels independently. Input color order is sRGB RGB.
                Grayscale is unchanged by this option. Histograms always have 256 bins.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.Tensor: The output tensor containing the result of the CLAHE operation.

    )pbdoc");

    m.def("clahe_into", NvtxTrace("cvcuda.clahe_into", &CLAHEInto), "dst"_a, "src"_a, "clip_limit"_a = 40.0,
          "tile_grid_size"_a = std::tuple<int32_t, int32_t>{8, 8}, py::kw_only(), "luma_only"_a = true,
          "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(
        Executes the Contrast Limited Adaptive Histogram Equalization (CLAHE) operation on the given cuda stream.


        Args:
            dst (cvcuda.Tensor): Output tensor containing the result of the operation.
            src (cvcuda.Tensor): U8 grayscale or RGB images in HWC, NHWC, CHW, or NCHW layout.
            clip_limit (float, optional): Finite positive clip limit (default: 40.0).
            tile_grid_size (Tuple[int, int], optional): The tile grid size for the CLAHE operation (default: (8, 8)).
            luma_only (bool, optional): True enhances quantized CIE Lab lightness and preserves chroma;
                False equalizes RGB channels independently. Input color order is sRGB RGB.
                Grayscale is unchanged by this option. Histograms always have 256 bins.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.Tensor: The output tensor ``dst``.

    )pbdoc");

    m.def("clahe", NvtxTrace("cvcuda.clahe", &CLAHEVarShape), "src"_a, "clip_limit"_a = 40.0,
          "tile_grid_size"_a = std::tuple<int32_t, int32_t>{8, 8}, py::kw_only(), "luma_only"_a = true,
          "stream"_a = nullptr, R"pbdoc(
        Executes the Contrast Limited Adaptive Histogram Equalization (CLAHE) operation on the given cuda stream.


        Args:
            src (cvcuda.ImageBatchVarShape): Grayscale U8, RGB8, or planar RGB8p images with uniform
                channel count and plane count; image sizes may differ.
            clip_limit (float, optional): Finite positive clip limit (default: 40.0).
            tile_grid_size (Tuple[int, int], optional): The tile grid size for the CLAHE operation (default: (8, 8)).
            luma_only (bool, optional): True enhances quantized CIE Lab lightness and preserves chroma;
                False equalizes RGB channels independently. Input color order is sRGB RGB.
                Grayscale is unchanged by this option. Histograms always have 256 bins.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.ImageBatchVarShape: The output image batch containing the result of the CLAHE operation.

    )pbdoc");

    m.def("clahe_into", NvtxTrace("cvcuda.clahe_into", &CLAHEVarShapeInto), "dst"_a, "src"_a, "clip_limit"_a = 40.0,
          "tile_grid_size"_a = std::tuple<int32_t, int32_t>{8, 8}, py::kw_only(), "luma_only"_a = true,
          "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(
        Executes the Contrast Limited Adaptive Histogram Equalization (CLAHE) operation on the given cuda stream.


        Args:
            dst (cvcuda.ImageBatchVarShape): Output image batch containing the result of the operation.
            src (cvcuda.ImageBatchVarShape): Grayscale U8, RGB8, or planar RGB8p images with uniform
                channel count and plane count; image sizes may differ.
            clip_limit (float, optional): Finite positive clip limit (default: 40.0).
            tile_grid_size (Tuple[int, int], optional): The tile grid size for the CLAHE operation (default: (8, 8)).
            luma_only (bool, optional): True enhances quantized CIE Lab lightness and preserves chroma;
                False equalizes RGB channels independently. Input color order is sRGB RGB.
                Grayscale is unchanged by this option. Histograms always have 256 bins.
            stream (cvcuda.Stream, optional): CUDA Stream on which to perform the operation.

        Returns:
            cvcuda.ImageBatchVarShape: The output image batch ``dst``.

    )pbdoc");
}

} // namespace cvcudapy

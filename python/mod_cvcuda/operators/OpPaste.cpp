/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "NativeBinding.hpp"
#include "NativeVarShapeUtils.hpp"
#include "Operators.hpp"

#include <cvcuda/OpPaste.hpp>
#include <nvcv/TensorLayoutInfo.hpp>
#include <nvcv/TensorShapeInfo.hpp>

#include <array>

namespace cvcudapy {
namespace {

using native::ImageBatchVarShape;
using native::Stream;
using native::Tensor;

uchar4 ParseColor(py::handle value, int channels)
{
    if (channels < 1 || channels > 4)
        throw py::value_error("Paste supports one through four stored channels");
    std::vector<int> values;
    if (py::isinstance<py::int_>(value))
    {
        if (channels != 1)
            throw py::value_error("A scalar fill is supported only for single-channel images");
        values.push_back(py::cast<int>(value));
    }
    else
        values = py::cast<std::vector<int>>(value);
    if (static_cast<int>(values.size()) != channels)
        throw py::value_error("Fill color must have one U8 integer per stored channel");
    std::array<uint8_t, 4> color{};
    for (int channel = 0; channel < channels; ++channel)
    {
        if (values[channel] < 0 || values[channel] > 255)
            throw py::value_error("Fill color values must lie in [0,255]");
        color[channel] = static_cast<uint8_t>(values[channel]);
    }
    return {color[0], color[1], color[2], color[3]};
}

NVCVRectI ParseBox(const std::vector<int64_t> &box, nvcv::Size2D size)
{
    if (box.size() != 2 && box.size() != 4)
        throw py::value_error("Box must contain two or four integer coordinates");
    for (auto coordinate : box)
        if (coordinate < INT32_MIN || coordinate > INT32_MAX)
            throw py::value_error("Box coordinates must fit int32");
    const int64_t width  = box.size() == 2 ? size.w : box[2] - box[0];
    const int64_t height = box.size() == 2 ? size.h : box[3] - box[1];
    if (width < 0 || height < 0 || width > INT32_MAX || height > INT32_MAX)
        throw py::value_error("Box sizes must fit nonnegative int32");
    return {static_cast<int>(box[0]), static_cast<int>(box[1]), static_cast<int>(width), static_cast<int>(height)};
}

std::vector<NVCVRectI> ParseBoxes(py::handle value, const std::vector<nvcv::Size2D> &sizes)
{
    if (value.is_none())
        return {};
    const auto                        sequence = py::borrow<py::sequence>(value);
    const bool                        shared   = py::len(sequence) && py::isinstance<py::int_>(sequence[0]);
    std::vector<std::vector<int64_t>> coordinates;
    if (shared)
        coordinates.push_back(py::cast<std::vector<int64_t>>(sequence));
    else
        coordinates = py::cast<std::vector<std::vector<int64_t>>>(sequence);
    if (!shared && coordinates.size() != sizes.size())
        throw py::value_error("Per-image boxes must match the batch size");
    std::vector<NVCVRectI> boxes;
    if (sizes.empty())
        return boxes;
    for (size_t index = 0; index < coordinates.size(); ++index)
    {
        const auto &box = coordinates[index];
        const bool  varying
            = shared && box.size() == 2
           && !std::all_of(sizes.begin(), sizes.end(), [&sizes](const auto &size) { return size == sizes[0]; });
        const auto   parsed = ParseBox(box, sizes[shared ? 0 : index]);
        const size_t count  = varying ? sizes.size() : 1;
        for (size_t sample = 0; sample < count; ++sample)
        {
            auto rectangle = parsed;
            if (varying)
            {
                rectangle.width  = sizes[sample].w;
                rectangle.height = sizes[sample].h;
            }
            boxes.push_back(rectangle);
        }
    }
    if (!boxes.empty()
        && std::all_of(boxes.begin(), boxes.end(),
                       [&boxes](const auto &box) {
                           return box.x == boxes[0].x && box.y == boxes[0].y && box.width == boxes[0].width
                               && box.height == boxes[0].height;
                       }))
        boxes.resize(1);
    return boxes;
}

Tensor &PasteInto(Tensor &output, Tensor &background, py::object source, py::object box,
                  const std::shared_ptr<Tensor> &mask, std::optional<Stream *> pstream)
{
    const auto shapeInfo = nvcv::TensorShapeInfoImage::Create(background.impl().shape());
    if (!shapeInfo)
        throw py::value_error("Background must have an image layout");
    const auto src = py::isinstance<Tensor>(source) ? py::cast<std::shared_ptr<Tensor>>(source) : nullptr;
    uchar4     color{};
    if (!src)
        color = ParseColor(source, shapeInfo->numChannels());
    const auto *geometry = &background.impl();
    if (mask)
        geometry = &mask->impl();
    if (src)
        geometry = &src->impl();
    const auto geometryInfo = nvcv::TensorShapeInfoImage::Create(geometry->shape());
    if (!geometryInfo)
        throw py::value_error("Source/mask must have an image layout");
    const nvcv::Size2D size{static_cast<int>(geometryInfo->numCols()), static_cast<int>(geometryInfo->numRows())};
    const auto         samples = shapeInfo->numSamples();
    auto boxes = box.is_none() ? std::vector<NVCVRectI>{} : ParseBoxes(box, std::vector<nvcv::Size2D>(samples, size));
    if (box.is_none() && !src && mask)
        boxes.push_back({0, 0, size.w, size.h});
    Stream       &stream = native::GetStream(pstream);
    auto          op     = CreateOperator<cvcuda::Paste>();
    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {background});
    if (src)
        guard.add(LockMode::LOCK_MODE_READ, {*src});
    if (mask)
        guard.add(LockMode::LOCK_MODE_READ, {*mask});
    guard.add(LockMode::LOCK_MODE_WRITE, {output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});
    guard.run(
        [&op, &stream, &background, &src, &mask, &output, &boxes, color]
        {
            op->submit(stream.handle(), background.impl(), src ? src->impl() : nvcv::Tensor{},
                       mask ? mask->impl() : nvcv::Tensor{}, output.impl(), boxes.empty() ? nullptr : boxes.data(),
                       static_cast<int32_t>(boxes.size()), color);
        });
    return output;
}

std::shared_ptr<Tensor> Paste(Tensor &background, py::object source, py::object box,
                              const std::shared_ptr<Tensor> &mask, std::optional<Stream *> pstream)
{
    auto stream = native::GetStream(pstream).sharedStream();
    auto output = Tensor::CreateFromReqs(nvcv::Tensor::CalcRequirements(background.impl().shape(), background.dtype()),
                                         stream.get());
    PasteInto(*output, background, source, box, mask, stream.get());
    return output;
}

ImageBatchVarShape &PasteVarShapeInto(const std::shared_ptr<ImageBatchVarShape> &output,
                                      const std::shared_ptr<ImageBatchVarShape> &background, py::object source,
                                      py::object box, const std::shared_ptr<ImageBatchVarShape> &mask,
                                      std::optional<Stream *> pstream)
{
    if (!output || !background)
        throw py::type_error("Background and destination cannot be None");
    const auto src
        = py::isinstance<ImageBatchVarShape>(source) ? py::cast<std::shared_ptr<ImageBatchVarShape>>(source) : nullptr;
#ifdef NB_FREE_THREADED
    std::vector<nvcvpy::priv::BatchMutex *> mutexes{&output->batchMutex(), &background->batchMutex()};
    if (src)
        mutexes.push_back(&src->batchMutex());
    if (mask)
        mutexes.push_back(&mask->batchMutex());
    nvcvpy::priv::BatchLockScope scope(mutexes.data(), mutexes.size());
#endif
    const auto format = GetUniqueFormat(*background);
    if (!format && background->numImages())
        throw py::value_error("Background must have a uniform format");
    const uchar4 color       = src || !format ? uchar4{} : ParseColor(source, format->numChannels());
    const auto  *boxGeometry = background.get();
    if (mask)
        boxGeometry = mask.get();
    if (src)
        boxGeometry = src.get();
    std::vector<NVCVRectI> boxes;
    if (!box.is_none())
    {
        std::vector<nvcv::Size2D> sizes;
        for (const auto &image : *boxGeometry) sizes.emplace_back(image->size().width, image->size().height);
        boxes = ParseBoxes(box, sizes);
    }
    if (box.is_none() && !src && mask)
        for (const auto &image : *boxGeometry) boxes.push_back({0, 0, image->size().width, image->size().height});
    Stream       &stream = native::GetStream(pstream);
    auto          op     = CreateOperator<cvcuda::Paste>();
    ResourceGuard guard(stream);
    guard.add(LockMode::LOCK_MODE_READ, {*background});
    if (src)
        guard.add(LockMode::LOCK_MODE_READ, {*src});
    if (mask)
        guard.add(LockMode::LOCK_MODE_READ, {*mask});
    guard.add(LockMode::LOCK_MODE_WRITE, {*output});
    guard.add(LockMode::LOCK_MODE_NONE, {*op});
    guard.run(
        [&op, &stream, &background, &src, &mask, &output, &boxes, color]
        {
            op->submit(stream.handle(), background->impl(), src ? src->impl() : nvcv::ImageBatchVarShape{},
                       mask ? mask->impl() : nvcv::ImageBatchVarShape{}, output->impl(),
                       boxes.empty() ? nullptr : boxes.data(), static_cast<int32_t>(boxes.size()), color);
        });
    return *output;
}

std::shared_ptr<ImageBatchVarShape> PasteVarShape(const std::shared_ptr<ImageBatchVarShape> &background,
                                                  py::object source, py::object box,
                                                  const std::shared_ptr<ImageBatchVarShape> &mask,
                                                  std::optional<Stream *>                    pstream)
{
    if (!background)
        throw py::type_error("Background cannot be None");
    auto                                stream = native::GetStream(pstream).sharedStream();
    std::shared_ptr<ImageBatchVarShape> output;
    {
#ifdef NB_FREE_THREADED
        nvcvpy::priv::BatchMutex    *mutexes[] = {&background->batchMutex()};
        nvcvpy::priv::BatchLockScope scope(mutexes, std::size(mutexes));
#endif
        output = CreateSameShapeImageBatch(*background, background->capacity());
    }
    PasteVarShapeInto(output, background, source, box, mask, stream.get());
    return output;
}

} // namespace

void ExportOpPaste(py::module_ &m)
{
    using namespace py::literals;
    m.def("paste", NvtxTrace("cvcuda.paste", &Paste), "background"_a, "source"_a, py::kw_only(), "box"_a = py::none(),
          "mask"_a = nullptr, "stream"_a = nullptr, R"pbdoc(
        Pastes an image or fills a rectangle in a new background-sized tensor.

        Args:
            background (cvcuda.Tensor): U8 L/LA/RGB/RGBA canvas in HWC/NHWC/CHW/NCHW.
            source (cvcuda.Tensor or int or tuple): Matching image; fill is a scalar int for L,
                otherwise one integer in [0,255] per stored channel.
            box (tuple or list, optional): (x,y) or (left,top,right,bottom), shared or exactly one per sample.
                Rectangle dimensions must match the source image and any mask.
            mask (cvcuda.Tensor, optional): U8 mask with 1, 2 or 4 channels; its final channel is coverage.
            stream (cvcuda.Stream, optional): Execution stream.

        Returns:
            cvcuda.Tensor: Independent output. Stored alpha is blended like every other channel.

        Uses Pillow 12.3.0 paste arithmetic for the supported U8 subset, without mode conversion.
        No mask means replacement, not alpha compositing. Placement clips to the canvas.
        A fill without box covers the canvas (or mask size); unlike Pillow, it need not specify a box.
        LA masks also support fills via their alpha band; Pillow requires L or RGBA masks for fills.
    )pbdoc");
    m.def("paste_into", NvtxTrace("cvcuda.paste_into", &PasteInto), "dst"_a, "background"_a, "source"_a, py::kw_only(),
          "box"_a = py::none(), "mask"_a = nullptr, "stream"_a = nullptr, py::return_value_policy::reference, R"pbdoc(
        Equivalent to paste, writing and returning dst. Exact dst/background aliasing is allowed.
        Other writable overlap, including source/mask overlap with dst, is rejected.
    )pbdoc");
    m.def("paste", NvtxTrace("cvcuda.paste", &PasteVarShape), "background"_a, "source"_a, py::kw_only(),
          "box"_a = py::none(), "mask"_a = nullptr, "stream"_a = nullptr, R"pbdoc(
        VarShape equivalent of paste. Supports packed/full-resolution planar U8 L, LA, RGB/BGR
        and unassociated RGBA/BGRA. Each operand has a uniform format and matching batch count.
        Image and box sizes may differ between samples. Returns independent canvases.
    )pbdoc");
    m.def("paste_into", NvtxTrace("cvcuda.paste_into", &PasteVarShapeInto), "dst"_a, "background"_a, "source"_a,
          py::kw_only(), "box"_a = py::none(), "mask"_a = nullptr, "stream"_a = nullptr,
          py::return_value_policy::reference, R"pbdoc(
        VarShape equivalent of paste_into, returning dst. Exact background alias is allowed;
        output planes must otherwise be disjoint from all readable and writable storage.
    )pbdoc");
}

} // namespace cvcudapy

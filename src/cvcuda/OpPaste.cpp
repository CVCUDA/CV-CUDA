/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "priv/OpPaste.hpp"

#include "priv/Nvtx.hpp"
#include "priv/SymbolVersioning.hpp"

namespace priv = cvcuda::priv;

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaPasteCreate, (NVCVOperatorHandle * handle))
{
    return nvcv::ProtectCall(
        [handle]
        {
            if (!handle)
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Operator handle pointer must not be NULL");
            *handle = priv::CreateOperatorHandle<priv::Paste>();
        });
}

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaPasteSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle background, NVCVTensorHandle source,
                   NVCVTensorHandle mask, NVCVTensorHandle out, const NVCVRectI *boxes, int32_t boxCount, uchar4 color))
{
    CVCUDA_NVTX_RANGE("cvcudaPasteSubmit");
    return nvcv::ProtectCall(
        [handle, stream, background, source, mask, out, boxes, boxCount, color]
        {
            nvcv::TensorWrapHandle bg(background);
            nvcv::TensorWrapHandle dst(out);
            nvcv::Tensor           src      = source ? nvcv::TensorWrapHandle(source).resource() : nvcv::Tensor{};
            nvcv::Tensor           coverage = mask ? nvcv::TensorWrapHandle(mask).resource() : nvcv::Tensor{};
            priv::ToDynamicRef<priv::Paste>(handle)(stream, bg.resource(), src, coverage, dst.resource(), boxes,
                                                    boxCount, color);
        });
}

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaPasteVarShapeSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVImageBatchHandle background,
                   NVCVImageBatchHandle source, NVCVImageBatchHandle mask, NVCVImageBatchHandle out,
                   const NVCVRectI *boxes, int32_t boxCount, uchar4 color))
{
    CVCUDA_NVTX_RANGE("cvcudaPasteVarShapeSubmit");
    return nvcv::ProtectCall(
        [handle, stream, background, source, mask, out, boxes, boxCount, color]
        {
            nvcv::ImageBatchVarShapeWrapHandle bg(background);
            nvcv::ImageBatchVarShapeWrapHandle dst(out);
            nvcv::ImageBatchVarShape           src
                = source ? nvcv::ImageBatchVarShapeWrapHandle(source).resource() : nvcv::ImageBatchVarShape{};
            nvcv::ImageBatchVarShape coverage
                = mask ? nvcv::ImageBatchVarShapeWrapHandle(mask).resource() : nvcv::ImageBatchVarShape{};
            priv::ToDynamicRef<priv::Paste>(handle)(stream, bg.resource(), src, coverage, dst.resource(), boxes,
                                                    boxCount, color);
        });
}

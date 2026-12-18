/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PASTE_HPP
#define CVCUDA_PASTE_HPP

#include "IOperator.hpp"
#include "OpPaste.h"

#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace cvcuda {

/** C++ interface to @ref NVCV_C_ALGORITHM__PASTE.
 * @defgroup NVCV_CPP_ALGORITHM__PASTE Paste
 * @{
 */
class Paste final : public IOperator
{
public:
    Paste()
    {
        NVCVOperatorHandle handle = nullptr;
        nvcv::detail::CheckThrow(cvcudaPasteCreate(&handle));
        m_handle = detail::OperatorHandle{handle};
    }

    /** Submits image paste or constant fill; nullable source/mask denote fill/no mask. */
    void operator()(cudaStream_t stream, const nvcv::Tensor &background, const nvcv::Tensor &source,
                    const nvcv::Tensor &mask, const nvcv::Tensor &out, const NVCVRectI *boxes = nullptr,
                    int32_t boxCount = 0, uchar4 color = {}) const
    {
        nvcv::detail::CheckThrow(cvcudaPasteSubmit(handle(), stream, background.handle(), source.handle(),
                                                   mask.handle(), out.handle(), boxes, boxCount, color));
    }

    /** Submits the equivalent operation on variable-shape image batches. */
    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                    const nvcv::ImageBatchVarShape &source, const nvcv::ImageBatchVarShape &mask,
                    const nvcv::ImageBatchVarShape &out, const NVCVRectI *boxes = nullptr, int32_t boxCount = 0,
                    uchar4 color = {}) const
    {
        nvcv::detail::CheckThrow(cvcudaPasteVarShapeSubmit(handle(), stream, background.handle(), source.handle(),
                                                           mask.handle(), out.handle(), boxes, boxCount, color));
    }

    NVCVOperatorHandle handle() const noexcept override
    {
        return m_handle.get();
    }

private:
    detail::OperatorHandle m_handle;
};

} // namespace cvcuda

/** @} */
#endif

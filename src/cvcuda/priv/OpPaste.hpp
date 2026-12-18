/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_PASTE_HPP
#define CVCUDA_PRIV_PASTE_HPP

#include "IOperator.hpp"

#include <cvcuda/OpPaste.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace cvcuda::priv {

class Paste final : public IOperator
{
public:
    void operator()(cudaStream_t stream, const nvcv::Tensor &background, const nvcv::Tensor &source,
                    const nvcv::Tensor &mask, const nvcv::Tensor &out, const NVCVRectI *boxes, int32_t boxCount,
                    uchar4 color) const;
    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                    const nvcv::ImageBatchVarShape &source, const nvcv::ImageBatchVarShape &mask,
                    const nvcv::ImageBatchVarShape &out, const NVCVRectI *boxes, int32_t boxCount, uchar4 color) const;
};

} // namespace cvcuda::priv
#endif

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file OpDebayer.hpp
 * @brief C++ wrapper for Bayer demosaicing to RGB.
 * @defgroup NVCV_CPP_ALGORITHM_DEBAYER Debayer
 * @{
 */
#ifndef CVCUDA_DEBAYER_HPP
#define CVCUDA_DEBAYER_HPP
#include "IOperator.hpp"
#include "OpDebayer.h"

#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace cvcuda {
class Debayer final : public IOperator
{
public:
    Debayer()
    {
        NVCVOperatorHandle handle = nullptr;
        nvcv::detail::CheckThrow(cvcudaDebayerCreate(&handle));
        m_handle = detail::OperatorHandle{handle};
    }

    void operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out, const int32_t *bluePositions,
                    int32_t numPatterns = 1) const
    {
        nvcv::detail::CheckThrow(
            cvcudaDebayerSubmit(handle(), stream, in.handle(), out.handle(), bluePositions, numPatterns));
    }

    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                    const int32_t *bluePositions, int32_t numPatterns = 1) const
    {
        nvcv::detail::CheckThrow(
            cvcudaDebayerVarShapeSubmit(handle(), stream, in.handle(), out.handle(), bluePositions, numPatterns));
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

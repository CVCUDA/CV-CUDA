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

/**
 * @file OpPillowResize.hpp
 *
 * @brief Defines the public C++ Class for the pillow resize operation.
 * @defgroup NVCV_CPP_ALGORITHM_PILLOW_RESIZE Pillow Resize
 * @{
 */

#ifndef CVCUDA_PILLOW_RESIZE_HPP
#define CVCUDA_PILLOW_RESIZE_HPP

#include "IOperator.hpp"
#include "OpPillowResize.h"
#include "Workspace.hpp"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/ImageFormat.hpp>
#include <nvcv/Size.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/alloc/Requirements.hpp>

#include <cassert>

namespace cvcuda {

/** C++ interface to the PillowResize workspace and submission APIs. */
class PillowResize final : public IOperator
{
public:
    /** Constructs the operator; @see cvcudaPillowResizeCreate. */
    PillowResize();

    /** Queries per-image workspace; @see cvcudaPillowResizeVarShapeGetWorkspaceRequirements. */
    WorkspaceRequirements getWorkspaceRequirements(int batchSize, const nvcv::Size2D *in_sizes,
                                                   const nvcv::Size2D *out_sizes, nvcv::ImageFormat fmt) const;

    /** Queries bounded workspace; @see cvcudaPillowResizeGetWorkspaceRequirements. */
    WorkspaceRequirements getWorkspaceRequirements(int maxBatchSize, nvcv::Size2D maxInSize, nvcv::Size2D maxOutSize,
                                                   nvcv::ImageFormat fmt) const;

    /** Submits inferred tensor resizing asynchronously; @see cvcudaPillowResizeSubmit. */
    void operator()(cudaStream_t stream, const Workspace &ws, const nvcv::Tensor &in, const nvcv::Tensor &out,
                    const NVCVInterpolationType interpolation) const;

    /** Submits inferred image-batch resizing asynchronously; @see cvcudaPillowResizeVarShapeSubmit. */
    void operator()(cudaStream_t stream, const Workspace &ws, const nvcv::ImageBatchVarShape &in,
                    const nvcv::ImageBatchVarShape &out, const NVCVInterpolationType interpolation) const;

    /** Returns the underlying operator handle without transferring ownership. */
    NVCVOperatorHandle handle() const noexcept override;

    /** Queries parameterized workspace; @see cvcudaPillowResizeGetWorkspaceRequirementsEx. */
    WorkspaceRequirements getWorkspaceRequirements(int batchSize, const nvcv::Size2D *inputSizes,
                                                   const nvcv::Size2D           *outputSizes,
                                                   const NVCVPillowResizeParams *params, int numParams) const
    {
        WorkspaceRequirements requirements{};
        nvcv::detail::CheckThrow(cvcudaPillowResizeGetWorkspaceRequirementsEx(
            handle(), batchSize, inputSizes, outputSizes, params, numParams, &requirements));
        return requirements;
    }

    /** Submits parameterized tensor resizing asynchronously; @see cvcudaPillowResizeSubmitEx. */
    void operator()(cudaStream_t stream, const Workspace &workspace, const nvcv::Tensor &input,
                    const nvcv::Tensor &output, const NVCVPillowResizeParams *params, int numParams) const
    {
        nvcv::detail::CheckThrow(cvcudaPillowResizeSubmitEx(handle(), stream, &workspace, input.handle(),
                                                            output.handle(), params, numParams));
    }

    /** Submits parameterized image-batch resizing asynchronously; @see cvcudaPillowResizeVarShapeSubmitEx. */
    void operator()(cudaStream_t stream, const Workspace &workspace, const nvcv::ImageBatchVarShape &input,
                    const nvcv::ImageBatchVarShape &output, const NVCVPillowResizeParams *params, int numParams) const
    {
        nvcv::detail::CheckThrow(cvcudaPillowResizeVarShapeSubmitEx(handle(), stream, &workspace, input.handle(),
                                                                    output.handle(), params, numParams));
    }

private:
    detail::OperatorHandle m_handle;
};

inline PillowResize::PillowResize()
{
    NVCVOperatorHandle h = nullptr;
    nvcv::detail::CheckThrow(cvcudaPillowResizeCreate(&h));
    assert(h);
    m_handle = detail::OperatorHandle{h};
}

inline WorkspaceRequirements PillowResize::getWorkspaceRequirements(int batchSize, const nvcv::Size2D *in_sizes,
                                                                    const nvcv::Size2D *out_sizes,
                                                                    nvcv::ImageFormat   fmt) const
{
    WorkspaceRequirements req{};
    nvcv::detail::CheckThrow(cvcudaPillowResizeVarShapeGetWorkspaceRequirements(m_handle.get(), batchSize, in_sizes,
                                                                                out_sizes, fmt.cvalue(), &req));
    return req;
}

inline WorkspaceRequirements PillowResize::getWorkspaceRequirements(int maxBatchSize, nvcv::Size2D maxInSize,
                                                                    nvcv::Size2D      maxOutSize,
                                                                    nvcv::ImageFormat fmt) const
{
    WorkspaceRequirements req{};
    nvcv::detail::CheckThrow(cvcudaPillowResizeGetWorkspaceRequirements(
        m_handle.get(), maxBatchSize, maxInSize.w, maxInSize.h, maxOutSize.w, maxOutSize.h, fmt.cvalue(), &req));
    return req;
}

inline void PillowResize::operator()(cudaStream_t stream, const Workspace &ws, const nvcv::Tensor &in,
                                     const nvcv::Tensor &out, const NVCVInterpolationType interpolation) const
{
    nvcv::detail::CheckThrow(
        cvcudaPillowResizeSubmit(m_handle.get(), stream, &ws, in.handle(), out.handle(), interpolation));
}

inline void PillowResize::operator()(cudaStream_t stream, const Workspace &ws, const nvcv::ImageBatchVarShape &in,
                                     const nvcv::ImageBatchVarShape &out,
                                     const NVCVInterpolationType     interpolation) const
{
    nvcv::detail::CheckThrow(
        cvcudaPillowResizeVarShapeSubmit(m_handle.get(), stream, &ws, in.handle(), out.handle(), interpolation));
}

inline NVCVOperatorHandle PillowResize::handle() const noexcept
{
    return m_handle.get();
}

} // namespace cvcuda

/** @} */

#endif // CVCUDA_PILLOW_RESIZE_HPP

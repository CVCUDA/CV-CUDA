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

/**
 * @file OpAlphaComposite.hpp
 *
 * @brief Defines the public C++ Class for the AlphaComposite operation.
 * @defgroup NVCV_CPP_ALGORITHM__ALPHA_COMPOSITE AlphaComposite
 * @{
 */

#ifndef CVCUDA__ALPHA_COMPOSITE_HPP
#define CVCUDA__ALPHA_COMPOSITE_HPP

#include "IOperator.hpp"
#include "OpAlphaComposite.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace cvcuda {

/** @ingroup NVCV_CPP_ALGORITHM__ALPHA_COMPOSITE */
class AlphaComposite final : public IOperator
{
public:
    explicit AlphaComposite();

    /** Submits full-image foreground-over-background compositing asynchronously.
     * @see cvcudaAlphaCompositeSubmit for the Tensor submission contract.
     */
    void operator()(cudaStream_t stream, const nvcv::Tensor &background, const nvcv::Tensor &foreground,
                    const nvcv::Tensor &out) const;

    /** Submits full-image foreground-over-background compositing asynchronously.
     * @see cvcudaAlphaCompositeVarShapeSubmit for the VarShape submission contract.
     */
    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                    const nvcv::ImageBatchVarShape &foreground, const nvcv::ImageBatchVarShape &out) const;

    NVCVOperatorHandle handle() const noexcept override;

private:
    detail::OperatorHandle m_handle;
};

inline AlphaComposite::AlphaComposite()
{
    NVCVOperatorHandle h = nullptr;
    nvcv::detail::CheckThrow(cvcudaAlphaCompositeCreate(&h));
    assert(h);
    m_handle = detail::OperatorHandle{h};
}

inline void AlphaComposite::operator()(cudaStream_t stream, const nvcv::Tensor &background,
                                       const nvcv::Tensor &foreground, const nvcv::Tensor &out) const
{
    nvcv::detail::CheckThrow(
        cvcudaAlphaCompositeSubmit(m_handle.get(), stream, background.handle(), foreground.handle(), out.handle()));
}

inline void AlphaComposite::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &background,
                                       const nvcv::ImageBatchVarShape &foreground,
                                       const nvcv::ImageBatchVarShape &out) const
{
    nvcv::detail::CheckThrow(cvcudaAlphaCompositeVarShapeSubmit(m_handle.get(), stream, background.handle(),
                                                                foreground.handle(), out.handle()));
}

inline NVCVOperatorHandle AlphaComposite::handle() const noexcept
{
    return m_handle.get();
}

} // namespace cvcuda

/** @} */
#endif // CVCUDA__ALPHA_COMPOSITE_HPP

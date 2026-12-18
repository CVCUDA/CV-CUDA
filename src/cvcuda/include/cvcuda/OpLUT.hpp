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
 * @file OpLUT.hpp
 *
 * @brief Defines the public C++ Class for the LUT operation.
 * @defgroup NVCV_CPP_ALGORITHM__L_U_T LUT
 * @{
 */

#ifndef CVCUDA__L_U_T_HPP
#define CVCUDA__L_U_T_HPP

#include "IOperator.hpp"
#include "OpLUT.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

#include <cassert>

namespace cvcuda {

class LUT final : public IOperator
{
public:
    explicit LUT();

    void operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                    const nvcv::Tensor &table) const;

    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                    const nvcv::Tensor &table) const;

    NVCVOperatorHandle handle() const noexcept override;

private:
    detail::OperatorHandle m_handle;
};

inline LUT::LUT()
{
    NVCVOperatorHandle handle = nullptr;
    nvcv::detail::CheckThrow(cvcudaLUTCreate(&handle));
    assert(handle);
    m_handle = detail::OperatorHandle{handle};
}

inline void LUT::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                            const nvcv::Tensor &table) const
{
    nvcv::detail::CheckThrow(cvcudaLUTSubmit(m_handle.get(), stream, in.handle(), out.handle(), table.handle()));
}

inline void LUT::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in,
                            const nvcv::ImageBatchVarShape &out, const nvcv::Tensor &table) const
{
    nvcv::detail::CheckThrow(
        cvcudaLUTVarShapeSubmit(m_handle.get(), stream, in.handle(), out.handle(), table.handle()));
}

inline NVCVOperatorHandle LUT::handle() const noexcept
{
    return m_handle.get();
}

} // namespace cvcuda

/** @} */

#endif // CVCUDA__L_U_T_HPP

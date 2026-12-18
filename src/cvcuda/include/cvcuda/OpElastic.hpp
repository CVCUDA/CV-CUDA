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
 * @file OpElastic.hpp
 *
 * @brief Defines the public C++ Class for the Elastic operation.
 * @defgroup NVCV_CPP_ALGORITHM__ELASTIC Elastic
 * @{
 */

#ifndef CVCUDA__ELASTIC_HPP
#define CVCUDA__ELASTIC_HPP

#include "IOperator.hpp"
#include "OpElastic.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/alloc/Requirements.hpp>

namespace cvcuda {

class Elastic final : public IOperator
{
public:
    explicit Elastic();

    void operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                    const nvcv::Tensor &displacement, NVCVInterpolationType interp, bool hasFill, float4 fill) const;

    void operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                    const nvcv::Tensor &displacement, NVCVInterpolationType interp, bool hasFill, float4 fill) const;

    NVCVOperatorHandle handle() const noexcept override;

private:
    detail::OperatorHandle m_handle;
};

inline Elastic::Elastic()
{
    NVCVOperatorHandle h = nullptr;
    nvcv::detail::CheckThrow(cvcudaElasticCreate(&h));
    assert(h);
    m_handle = detail::OperatorHandle{h};
}

inline void Elastic::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                                const nvcv::Tensor &displacement, NVCVInterpolationType interp, bool hasFill,
                                float4 fill) const
{
    nvcv::detail::CheckThrow(cvcudaElasticSubmit(m_handle.get(), stream, in.handle(), out.handle(),
                                                 displacement.handle(), interp, static_cast<int8_t>(hasFill), fill));
}

inline void Elastic::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in,
                                const nvcv::ImageBatchVarShape &out, const nvcv::Tensor &displacement,
                                NVCVInterpolationType interp, bool hasFill, float4 fill) const
{
    nvcv::detail::CheckThrow(cvcudaElasticVarShapeSubmit(m_handle.get(), stream, in.handle(), out.handle(),
                                                         displacement.handle(), interp, static_cast<int8_t>(hasFill),
                                                         fill));
}

inline NVCVOperatorHandle Elastic::handle() const noexcept
{
    return m_handle.get();
}

} // namespace cvcuda

/** @} */

#endif // CVCUDA__ELASTIC_HPP

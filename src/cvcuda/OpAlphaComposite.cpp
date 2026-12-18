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

#include "priv/OpAlphaComposite.hpp"

#include "priv/Nvtx.hpp"
#include "priv/SymbolVersioning.hpp"

#include <cvcuda/OpAlphaComposite.h>
#include <nvcv/Exception.hpp>
#include <nvcv/Tensor.hpp>

namespace priv = cvcuda::priv;

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaAlphaCompositeCreate, (NVCVOperatorHandle * handle))
{
    return nvcv::ProtectCall(
        [handle]
        {
            if (handle == nullptr)
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Pointer to NVCVOperator handle must not be NULL");
            }

            // Ownership of the operator is transferred to the C handle and released by
            // cvcudaOperatorDestroy; this matches every other operator's Create entry point.
            *handle = reinterpret_cast<NVCVOperatorHandle>(new priv::AlphaComposite()); // NOSONAR
        });
}

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaAlphaCompositeSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle background,
                   NVCVTensorHandle foreground, NVCVTensorHandle out))
{
    CVCUDA_NVTX_RANGE("cvcudaAlphaCompositeSubmit");
    return nvcv::ProtectCall(
        [handle, stream, background, foreground, out]
        {
            nvcv::TensorWrapHandle bg(background);
            nvcv::TensorWrapHandle fg(foreground);
            nvcv::TensorWrapHandle output(out);
            priv::ToDynamicRef<priv::AlphaComposite>(handle)(stream, bg.resource(), fg.resource(), output.resource());
        });
}

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaAlphaCompositeVarShapeSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVImageBatchHandle background,
                   NVCVImageBatchHandle foreground, NVCVImageBatchHandle out))
{
    CVCUDA_NVTX_RANGE("cvcudaAlphaCompositeVarShapeSubmit");
    return nvcv::ProtectCall(
        [handle, stream, background, foreground, out]
        {
            nvcv::ImageBatchVarShapeWrapHandle bg(background);
            nvcv::ImageBatchVarShapeWrapHandle fg(foreground);
            nvcv::ImageBatchVarShapeWrapHandle output(out);
            priv::ToDynamicRef<priv::AlphaComposite>(handle)(stream, bg.resource(), fg.resource(), output.resource());
        });
}

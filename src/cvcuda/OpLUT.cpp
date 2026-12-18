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

#include "cvcuda/OpLUT.h"

#include "priv/Nvtx.hpp"
#include "priv/OpLUT.hpp"
#include "priv/SymbolVersioning.hpp"

#include <nvcv/Exception.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace priv = cvcuda::priv;

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaLUTCreate, (NVCVOperatorHandle * handle))
{
    return nvcv::ProtectCall(
        [handle]
        {
            if (handle == nullptr)
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Pointer to NVCVOperator handle must not be NULL");
            }

            *handle = priv::CreateOperatorHandle<priv::LUT>();
        });
}

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaLUTSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in, NVCVTensorHandle out,
                   NVCVTensorHandle table))
{
    CVCUDA_NVTX_RANGE("cvcudaLUTSubmit");
    return nvcv::ProtectCall(
        [handle, stream, in, out, table]
        {
            if (!in || !out || !table)
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Input, output and lookup table must not be null");
            nvcv::TensorWrapHandle input(in);
            nvcv::TensorWrapHandle output(out);
            nvcv::TensorWrapHandle lookup(table);
            priv::ToDynamicRef<priv::LUT>(handle)(stream, input.resource(), output.resource(), lookup.resource());
        });
}

CVCUDA_DEFINE_API(0, 20, NVCVStatus, cvcudaLUTVarShapeSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                   NVCVTensorHandle table))
{
    CVCUDA_NVTX_RANGE("cvcudaLUTVarShapeSubmit");
    return nvcv::ProtectCall(
        [handle, stream, in, out, table]
        {
            if (!in || !out || !table)
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Input, output and lookup table must not be null");
            nvcv::ImageBatchVarShapeWrapHandle input(in);
            nvcv::ImageBatchVarShapeWrapHandle output(out);
            nvcv::TensorWrapHandle             lookup(table);
            priv::ToDynamicRef<priv::LUT>(handle)(stream, input.resource(), output.resource(), lookup.resource());
        });
}

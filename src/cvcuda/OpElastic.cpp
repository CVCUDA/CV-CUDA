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

#include "priv/OpElastic.hpp"

#include "priv/EnumArg.hpp"
#include "priv/Nvtx.hpp"
#include "priv/SymbolVersioning.hpp"

#include <nvcv/Exception.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>

namespace priv = cvcuda::priv;

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaElasticCreate, (NVCVOperatorHandle * handle))
{
    return nvcv::ProtectCall(
        [handle]
        {
            if (handle == nullptr)
            {
                throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                                      "Pointer to NVCVOperator handle must not be NULL");
            }

            *handle = priv::CreateOperatorHandle<priv::Elastic>();
        });
}

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaElasticSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in, NVCVTensorHandle out,
                   NVCVTensorHandle displacement, NVCVInterpolationType interp, int8_t hasFill, float4 fill))
{
    CVCUDA_NVTX_RANGE("cvcudaElasticSubmit");
    return nvcv::ProtectCall(
        [handle, stream, in, out, displacement, interp, hasFill, fill]
        {
            priv::CheckEnumArg(interp, NVCV_INTERP_BOX, "interpolation type");
            nvcv::TensorWrapHandle input(in);
            nvcv::TensorWrapHandle output(out);
            nvcv::TensorWrapHandle disp(displacement);
            priv::ToDynamicRef<priv::Elastic>(handle)(stream, input.resource(), output.resource(), disp.resource(),
                                                      interp, hasFill != 0, fill);
        });
}

CVCUDA_DEFINE_API(0, 0, NVCVStatus, cvcudaElasticVarShapeSubmit,
                  (NVCVOperatorHandle handle, cudaStream_t stream, NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                   NVCVTensorHandle displacement, NVCVInterpolationType interp, int8_t hasFill, float4 fill))
{
    CVCUDA_NVTX_RANGE("cvcudaElasticVarShapeSubmit");
    return nvcv::ProtectCall(
        [handle, stream, in, out, displacement, interp, hasFill, fill]
        {
            priv::CheckEnumArg(interp, NVCV_INTERP_BOX, "interpolation type");
            nvcv::ImageBatchVarShapeWrapHandle input(in);
            nvcv::ImageBatchVarShapeWrapHandle output(out);
            nvcv::TensorWrapHandle             disp(displacement);
            priv::ToDynamicRef<priv::Elastic>(handle)(stream, input.resource(), output.resource(), disp.resource(),
                                                      interp, hasFill != 0, fill);
        });
}

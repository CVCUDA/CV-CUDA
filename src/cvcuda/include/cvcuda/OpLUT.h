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
 * @file OpLUT.h
 *
 * @brief Maps U8 image components through a shared or channel-major lookup table, without conversion.
 * Reference: Pillow 12.3.0 Image.point(), https://github.com/python-pillow/Pillow/blob/12.3.0/src/PIL/Image.py
 * and https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/Point.c
 * @defgroup NVCV_C_ALGORITHM__L_U_T LUT
 * @{
 */

#ifndef CVCUDA__L_U_T_H
#define CVCUDA__L_U_T_H

#include "Operator.h"
#include "detail/Export.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.h>
#include <nvcv/Status.h>
#include <nvcv/Tensor.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** Constructs an instance of the LUT operator.
 *
 * @param [out] handle Where the operator instance handle will be written to.
 *                     + Must not be NULL.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null.
 * @retval #NVCV_ERROR_OUT_OF_MEMORY    Not enough memory to create the operator.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaLUTCreate(NVCVOperatorHandle *handle);

/** Maps each input component value v in physical storage channel c to table[v]
 *  for a shared table, or table[c * 256 + v] for a channel-major table.
 *  The same table is used for every sample. Alpha is mapped like any other
 *  channel; supply an identity alpha table to preserve it. Channel order, color
 *  models, swizzles and alpha metadata are not interpreted. No host copies,
 *  table caching, callable evaluation or mode conversion are performed.
 *  For numeric Pillow tables, callers first round entries to the nearest
 *  integer (ties to even), clip to [0, 255], and upload a contiguous U8 table.
 *
 *  Submission is asynchronous and does not wait for completion. The operator,
 *  tensors and their backing storage must remain alive until completion; input
 *  and table must not be modified by the caller while the operation is pending.
 *
 *  Limitations:
 *
 *  Input:
 *       Data Layout:    [HWC, NHWC, CHW, NCHW]
 *       Channels:       [1, 2, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | No
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | No
 *       32bit Float    | No
 *       64bit Float    | No
 *
 *  Output:
 *       Data Layout:    [HWC, NHWC, CHW, NCHW]
 *       Channels:       [1, 2, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | No
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | No
 *       32bit Float    | No
 *       64bit Float    | No
 *
 *  Table:
 *       CUDA-accessible, contiguous rank-one U8 tensor with byte stride 1.
 *       Shape [256] shares one table across channels; shape [C * 256] stores
 *       one table per channel in channel-major order. Any rank-one axis label
 *       is accepted. Per-sample tables are not supported.
 *
 *  Input/Output dependency
 *
 *       Property      |  Input == Output
 *      -------------- | -------------
 *       Data Layout   | Yes
 *       Data Type     | Yes
 *       Number        | Yes
 *       Channels      | Yes
 *       Width         | Yes
 *       Height        | Yes
 *
 *  Batch size is 1--65535; image width and height must be positive, and height
 *  must not exceed 65535 * 32. CUDA-accessible, pitch-linear input and output
 *  storage is required.
 *  Interleaved pixels are packed (column stride C bytes, channel stride 1);
 *  planar pixels have column stride 1 byte. Rows, planes and samples may be
 *  pitched, and base addresses and row starts need not be aligned. Arbitrary
 *  pixel gaps are not supported. Padding is not written.
 *  Exact in-place operation (matching base address, shape and strides) is
 *  supported. Any other input/output overlap, and all table/output overlap,
 *  are prohibited. Overlap checks use bounding byte extents of active elements
 *  and may reject overlap involving padding within those extents.
 *  No resizing, layout change or type conversion occurs.
 *
 * @param [in] handle Handle to the operator.
 *                    + Must not be NULL.
 * @param [in] stream Handle to a valid CUDA stream.
 *
 * @param [in] in Input tensor, not null.
 *
 * @param [out] out Output tensor matching input shape, layout and U8 type, not null.
 * @param [in] table Lookup table tensor, not null.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Some parameter is outside valid range.
 * @retval #NVCV_ERROR_INTERNAL         Internal error in the operator.
 * @retval #NVCV_SUCCESS                Work successfully submitted.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaLUTSubmit(NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in,
                                         NVCVTensorHandle out, NVCVTensorHandle table);

/** Maps each component in a variable-shape image batch through a U8 lookup table.
 *  Table indexing, alpha handling, asynchronous lifetime requirements and
 *  overlap restrictions are the same as for cvcudaLUTSubmit.
 *
 *  Limitations:
 *
 *  ImageBatchVarShape input and output:
 *       Data Layout: interleaved or planar with one channel per plane.
 *       Channels: [1, 2, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | No
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | No
 *       32bit Float    | No
 *       64bit Float    | No
 *
 *  Each batch must have a uniform supported format. Input and output have
 *  the same image count and format, and each output image matches its input
 *  image's size. Image sizes may differ within a batch. Batch size is 1--65535;
 *  every image has positive width and height, with height at most 65535 * 32.
 *  CUDA-accessible, pitch-linear storage with packed pixels is required; rows may be pitched
 *  and unaligned, but arbitrary pixel gaps are unsupported. Planar formats
 *  have one U8 channel per plane; every plane has the full image size, without subsampling.
 *  The last addressed byte in each input/output plane must be within INT32_MAX
 *  bytes of that plane's base pointer.
 *  Exact in-place images are supported; all other input/output overlap and
 *  all table/output overlap are prohibited. Output image/plane extents must
 *  be pairwise disjoint. Bounding byte extents include
 *  padding between active rows, so overlap through that padding may be rejected.
 *  Padding is not written.
 *  Table: contiguous rank-one U8, shape [256] or [C * 256], any axis label;
 *  one shared or channel-major table is applied to every image in the batch.
 *  Images, batch descriptors and backing storage must remain alive and must
 *  not be mutated by the caller until stream completion.
 *
 * @param [in] handle LUT operator handle, not null.
 * @param [in] stream CUDA stream, including the default stream.
 * @param [in] in Input variable-shape image batch, not null.
 * @param [out] out Output variable-shape image batch matching input, not null.
 * @param [in] table Lookup table tensor, not null.
 * @retval #NVCV_SUCCESS Work successfully submitted.
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Invalid metadata, unsupported storage or prohibited overlap.
 * @retval #NVCV_ERROR_INTERNAL Internal error in the operator.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaLUTVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                 NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                                                 NVCVTensorHandle table);

#ifdef __cplusplus
}
#endif

/** @} */

#endif /* CVCUDA__L_U_T_H */

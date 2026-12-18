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
 * @file OpElastic.h
 *
 * @brief Elastic transform: resamples each image at its identity grid plus a per-pixel displacement field.
 *
 * For every output pixel (x, y) of a W x H image the operator builds the normalized sampling position
 * @f$ g = (lin_W(x) + d_x(y, x),\ lin_H(y) + d_y(y, x)) @f$, where @f$ lin_S @f$ is
 * `torch.linspace((1 - S) / S, (S - 1) / S, S)` and @f$ d @f$ is the displacement field, and samples the
 * input there as `torch.nn.functional.grid_sample(mode, padding_mode="zeros", align_corners=False)`.
 * Positions are therefore in normalized [-1, 1] units: a displacement of 2 / W moves the sample one pixel.
 * Samples falling outside the image read zero, or, when a fill value is given, are blended toward it with
 * torchvision's coverage mask (`(out - fill) * mask + fill` for linear, `mask < 0.5 ? fill : out` for nearest).
 * The grid is computed in the image data type for floating-point images and in float32 for uint8 images,
 * and every rounding step follows torchvision, so results are bit-exact. Integer results are rounded half
 * to even and saturated.
 *
 * Reference: torchvision.transforms.v2.functional.elastic_image (v0.28 and v0.29), bit-exact on CUDA.
 *
 * @defgroup NVCV_C_ALGORITHM__ELASTIC Elastic
 * @{
 */

#ifndef CVCUDA__ELASTIC_H
#define CVCUDA__ELASTIC_H

#include "Operator.h"
#include "Types.h"
#include "detail/Export.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.h>
#include <nvcv/Status.h>
#include <nvcv/Tensor.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** Constructs an instance of the Elastic operator.
 *
 * @param [out] handle Where the image instance handle will be written to.
 *                     + Must not be NULL.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null.
 * @retval #NVCV_ERROR_OUT_OF_MEMORY    Not enough memory to create the operator.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaElasticCreate(NVCVOperatorHandle *handle);

/** Executes the Elastic operation on the given cuda stream. This operation does not
 *  wait for completion.
 *
 *  Limitations:
 *
 *  Input:
 *       Data Layout:    [NVCV_TENSOR_NHWC, NVCV_TENSOR_HWC, NVCV_TENSOR_NCHW, NVCV_TENSOR_CHW]
 *       Channels:       [1, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | No
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | Yes
 *       32bit Float    | Yes
 *       64bit Float    | No
 *
 *  Output:
 *       Data Layout:    [NVCV_TENSOR_NHWC, NVCV_TENSOR_HWC, NVCV_TENSOR_NCHW, NVCV_TENSOR_CHW]
 *       Channels:       [1, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | No
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | Yes
 *       32bit Float    | Yes
 *       64bit Float    | No
 *
 *  Displacement:
 *       Data Layout:    [NVCV_TENSOR_NHWC]
 *       Channels:       [2]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       16bit Float    | Yes
 *       32bit Float    | Yes
 *       Others         | No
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
 *  Input/Displacement dependency
 *
 *       Property      |  Input == Displacement
 *      -------------- | -------------
 *       Width         | Yes
 *       Height        | Yes
 *       Samples       | Yes or 1
 *
 *  Planar (NCHW/CHW) and interleaved (NHWC/HWC) tensors produce identical results.
 *  A uint8 fill outside [0, 255] saturates the blended result (torchvision wraps it instead).
 *
 * @param [in] handle Handle to the operator.
 *                    + Must not be NULL.
 * @param [in] stream Handle to a valid CUDA stream.
 *
 * @param [in] in Input tensor.
 *
 * @param [out] out Output tensor, same shape, layout and data type as @p in.
 *
 * @param [in] displacement Normalized displacement field, shape (1, H, W, 2) shared by every sample or
 *                          (N, H, W, 2) per sample; channel 0 is the x offset and channel 1 the y offset.
 *                          A 16-bit field is widened exactly; the field is rounded to the grid data type
 *                          (the image type for floating-point images, float32 otherwise).
 *
 * @param [in] interp Interpolation: NVCV_INTERP_NEAREST (round half to even, like torch "nearest") or
 *                    NVCV_INTERP_LINEAR (torch "bilinear").
 *
 * @param [in] hasFill Zero for torchvision fill=None (outside samples read zero, no mask). Non-zero to
 *                     blend outside samples toward @p fill.
 *
 * @param [in] fill Per-channel fill value, used only when @p hasFill is non-zero; rounded to the grid data type.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Some parameter is outside valid range.
 * @retval #NVCV_ERROR_INTERNAL         Internal error in the operator, invalid types passed in.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaElasticSubmit(NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in,
                                             NVCVTensorHandle out, NVCVTensorHandle displacement,
                                             NVCVInterpolationType interp, int8_t hasFill, float4 fill);

/** Executes the Elastic operation on a batch of images of varying sizes.
 *
 * Every image is transformed independently on its own W x H grid, exactly as @ref cvcudaElasticSubmit
 * would transform it alone. Supported image formats are the 1/3/4-channel U8, F16 and F32 interleaved
 * formats and their planar (one channel per plane) variants, e.g. NVCV_IMAGE_FORMAT_RGB8 and
 * NVCV_IMAGE_FORMAT_RGB8p. All images must share one format, and the output batch must match the input
 * format, image count and per-image sizes.
 *
 * @param [in] in Input image batch.
 * @param [out] out Output image batch.
 * @param [in] displacement NHWC tensor of shape (N or 1, maxHeight, maxWidth, 2), maxHeight/maxWidth being
 *                          the largest input image height/width. Image n reads the top-left H_n x W_n window
 *                          of sample n (or of sample 0 when N is 1).
 *
 * The other parameters are the same as @ref cvcudaElasticSubmit.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaElasticVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                     NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                                                     NVCVTensorHandle displacement, NVCVInterpolationType interp,
                                                     int8_t hasFill, float4 fill);

#ifdef __cplusplus
}
#endif

/** @} */

#endif /* CVCUDA__ELASTIC_H */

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
 * @file OpPillowResize.h
 *
 * @brief Defines types and functions to handle the pillow resize operation.
 * @defgroup NVCV_C_ALGORITHM_PILLOW_RESIZE Pillow Resize
 * @{
 */

#ifndef CVCUDA_PILLOW_RESIZE_H
#define CVCUDA_PILLOW_RESIZE_H

#include "Operator.h"
#include "Types.h"
#include "Workspace.h"
#include "detail/Export.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.h>
#include <nvcv/Size.h>
#include <nvcv/Status.h>
#include <nvcv/Tensor.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** Constructs an instance of the pillow resize operator.
 *
 * @param [out] handle Where the image instance handle will be written to.
 *                     + Must not be NULL.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null.
 * @retval #NVCV_ERROR_OUT_OF_MEMORY    Not enough memory to create the operator.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeCreate(NVCVOperatorHandle *handle);

/** Pillow 12.3.0 image interpretation, independent of physical channel layout. */
typedef enum
{
    NVCV_PILLOW_MODE_1,
    NVCV_PILLOW_MODE_L,
    NVCV_PILLOW_MODE_LA,
    NVCV_PILLOW_MODE_La,
    NVCV_PILLOW_MODE_P,
    NVCV_PILLOW_MODE_PA,
    NVCV_PILLOW_MODE_RGB,
    NVCV_PILLOW_MODE_RGBX,
    NVCV_PILLOW_MODE_RGBA,
    NVCV_PILLOW_MODE_RGBa,
    NVCV_PILLOW_MODE_CMYK,
    NVCV_PILLOW_MODE_YCbCr,
    NVCV_PILLOW_MODE_LAB,
    NVCV_PILLOW_MODE_HSV,
    NVCV_PILLOW_MODE_I,
    NVCV_PILLOW_MODE_F,
    NVCV_PILLOW_MODE_I16,
    NVCV_PILLOW_MODE_I16L,
    NVCV_PILLOW_MODE_I16B,
    NVCV_PILLOW_MODE_I16N
} NVCVPillowImageMode;

/** Image interpretation and geometry for the Pillow 12.3.0 Image.resize contract.
 * Set structSize to sizeof(NVCVPillowResizeParams). Interpolation -1 selects
 * Pillow's default; all six resize filters are supported. hasBox=0 uses the
 * complete image; otherwise box contains left, top, right, bottom coordinates.
 * reducingGap=0 means None; other values follow Pillow's reducing_gap contract.
 * Mode 1 uses expanded U8 0/255 pixels. P/PA contain indices, not palette colors.
 * I16 modes use native U16 numerical storage, not serialized big-endian bytes;
 * I16B/I16N filtering retains Pillow's byte-order-dependent arithmetic.
 * Palette and other Python image metadata remain the caller's responsibility.
 */
typedef struct NVCVPillowResizeParamsRec
{
    uint32_t              structSize;
    NVCVPillowImageMode   mode;
    NVCVInterpolationType interpolation;
    int32_t               hasBox;
    double                box[4];
    double                reducingGap;
} NVCVPillowResizeParams;

/** Requirements for parameterized resize. Sizes and parameters are host arrays.
 * numParams must be one (broadcast) or batchSize. No image pixels are read.
 *
 * @param[in] handle Operator returned by cvcudaPillowResizeCreate.
 * @param[in] batchSize Positive number of images described by both size arrays.
 * @param[in] inputSizes Source sizes in width/height order; zero extents are allowed.
 * @param[in] outputSizes Destination sizes in width/height order.
 * @param[in] params Versioned Pillow parameters, consumed during this call.
 * @param[in] numParams One broadcasts; batchSize selects independent parameters.
 * @param[out] requirements Workspace requirements for these arguments.
 * @retval NVCV_SUCCESS Requirements were computed without reading image pixels.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Invalid geometry, mode, filter, or arguments.
 * @retval NVCV_ERROR_OUT_OF_MEMORY Host planning allocation failed.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeGetWorkspaceRequirementsEx(
    NVCVOperatorHandle handle, int32_t batchSize, const NVCVSize2D *inputSizes, const NVCVSize2D *outputSizes,
    const NVCVPillowResizeParams *params, int32_t numParams, NVCVWorkspaceRequirements *requirements);

/** Resize with explicit image interpretation, source boxes, and optional pre-reduction.
 * Reference: Pillow 12.3.0 Image.Image.resize, Resample.c, Reduce.c, Convert.c.
 * Tensor layouts: HWC, NHWC, CHW, NCHW; identical input/output layout and channels.
 * U8 supports the declared 1/2/3/4-band modes; I is single-channel S32, F is
 * single-channel F32, I16 modes are single-channel U16. Input/output dtype agrees.
 * Filters and coefficient normalization use F64; F32/native-U16 coefficients and sums
 * use F32 with fused multiply-add for windows up to 32 taps. Longer windows
 * and reduction sums retain F64. U8/S32 retain Pillow's reference arithmetic.
 * I16B/I16N retain F64 to preserve byte-order-dependent rounding.
 * Pillow comparison tolerance is 2 levels for U16 and, for finite F32 inputs,
 * 8 * float32 epsilon * max(abs(input)); U8/S32 comparisons remain exact.
 * Positive packed pixel strides and padded rows/samples/planes are supported.
 * Source/destination storage must not overlap. Parameters are consumed during
 * submission. Workspace storage must remain alive until stream completion.
 * An identity resize still copies. No CPU pixel fallback or color conversion.
 * All six filters are accepted. The default (-1) is CUBIC, while 1/P force NEAREST.
 * LA/RGBA use straight-alpha filtering; La/RGBa are already premultiplied.
 * I16 modes reject reducingGap only if a reduction would actually be performed.
 * Nonfinite geometry and reference integer-overflow domains are rejected.
 * NaN payloads and undefined CPU overflow/conversion results are not guaranteed.
 *
 * Limitations (extended API only):
 *   Data Layout: [kNHWC, kHWC, kNCHW, kCHW]
 *   Channels: [1, 2, 3, 4], selected by mode, for both interleaved and planar.
 *   Scalar types: U8 for byte modes; S32 for I; F32 for F; U16 for I16 modes.
 *
 * @param[in] handle Operator returned by cvcudaPillowResizeCreate.
 * @param[in] stream CUDA stream receiving all image-pixel work.
 * @param[in] workspace Workspace queried with the same sizes and parameters.
 * @param[in] input Source tensor with the mode's scalar dtype and band count.
 * @param[out] output Non-overlapping destination with matching layout and bands.
 * @param[in] params Host parameters; need not remain alive after submission.
 * @param[in] numParams One or the tensor sample count.
 * @retval NVCV_SUCCESS Work submitted; synchronize the stream before host access.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Invalid parameters, storage, or workspace.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeSubmitEx(NVCVOperatorHandle handle, cudaStream_t stream,
                                                    const NVCVWorkspace *workspace, NVCVTensorHandle input,
                                                    NVCVTensorHandle output, const NVCVPillowResizeParams *params,
                                                    int32_t numParams);

/** VarShape equivalent of cvcudaPillowResizeSubmitEx. Formats must match per image
 * and have full-resolution packed or planar bands; subsampled formats are rejected.
 * Parameters may vary by image. All validation precedes pixel-kernel submission.
 *
 * @param[in] handle Operator returned by cvcudaPillowResizeCreate.
 * @param[in] stream CUDA stream receiving all image-pixel work.
 * @param[in] workspace Workspace queried with the same sizes and parameters.
 * @param[in] input Source image batch with full-resolution bands.
 * @param[out] output Batch with matching image count and per-image formats.
 * @param[in] params Host parameters; one record can broadcast across the batch.
 * @param[in] numParams One or the image count.
 * @retval NVCV_SUCCESS Work submitted; synchronize before host access.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Invalid parameters, storage, or workspace.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeVarShapeSubmitEx(NVCVOperatorHandle handle, cudaStream_t stream,
                                                            const NVCVWorkspace *workspace, NVCVImageBatchHandle input,
                                                            NVCVImageBatchHandle          output,
                                                            const NVCVPillowResizeParams *params, int32_t numParams);

/** Calculates the upper bounds of buffer sizes required to run the operator
 *
 * @param [in] handle Operator returned by cvcudaPillowResizeCreate.
 *                     + Must not be NULL.
 * @param [in] maxBatchSize Maximum batchsize used in this operator.
 * @param [in] maxInWidth Maximum input image width.
 * @param [in] maxInHeight Maximum input image height.
 * @param [in] maxOutWidth Maximum output image width.
 * @param [in] maxOutHeight Maximum output image height.
 * @param [in] fmt Image format
 * @param [out] reqOut Requirements for the operator's workspace
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null or one of the arguments is out of range.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeGetWorkspaceRequirements(NVCVOperatorHandle handle, int maxBatchSize,
                                                                    int32_t maxInWidth, int32_t maxInHeight,
                                                                    int32_t maxOutWidth, int32_t maxOutHeight,
                                                                    NVCVImageFormat            fmt,
                                                                    NVCVWorkspaceRequirements *reqOut);

/** Calculates the buffer sizes required to run the operator
 *
 * @param [in] handle Operator returned by cvcudaPillowResizeCreate.
 *                     + Must not be NULL.
 * @param [in] batchSize The number of images
 * @param [in] inputSizesWH The sizes of the input images.
 *                          + Must not be NULL.
 *                          + Must contain at least @p batchSize elements.
 * @param [in] outputSizesWH The sizes of the output images.
 *                           + Must not be NULL.
 *                           + Must contain at least @p batchSize elements.
 * @param [in] fmt Image format
 * @param [out] reqOut Requirements for the operator's workspace
 *                      + Must not be NULL.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null or one of the arguments is out of range.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeVarShapeGetWorkspaceRequirements(NVCVOperatorHandle handle, int batchSize,
                                                                            const NVCVSize2D          *inputSizesWH,
                                                                            const NVCVSize2D          *outputSizesWH,
                                                                            NVCVImageFormat            fmt,
                                                                            NVCVWorkspaceRequirements *reqOut);

/** Executes the pillow resize operation on the given cuda stream. This operation does not
 *  wait for completion.
 *  Resizes channels independently. U8 and single-band S32 use Pillow reference arithmetic;
 *  single-band U16/F32 use F64 coefficient normalization and F32/FMA sums
 *  for windows up to 32 taps, retaining F64 for longer windows.
 *  Use cvcudaPillowResizeSubmitEx or
 *  cvcudaPillowResizeVarShapeSubmitEx for modes, NEAREST, source boxes, and reducing_gap.
 *  Existing APIs retain snapshot semantics for overlapping storage;
 *  parameterized APIs require disjoint source/destination storage.
 *
 *  Limitations:
 *
 *  Input:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [1, 2, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | Yes
 *       16bit Unsigned | Yes
 *       16bit Signed   | Yes
 *       32bit Unsigned | No
 *       32bit Signed   | Yes
 *       16bit Float    | No
 *       32bit Float    | Yes
 *       64bit Float    | No
 *
 *  Output:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [1, 2, 3, 4]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | Yes
 *       16bit Unsigned | Yes
 *       16bit Signed   | Yes
 *       32bit Unsigned | No
 *       32bit Signed   | Yes
 *       16bit Float    | No
 *       32bit Float    | Yes
 *       64bit Float    | No
 *
 *  Input/Output dependency
 *
 *       Property      |  Input == Output
 *      -------------- | -------------
 *       Data Layout   | Yes
 *       Data Type     | Yes
 *       Number        | Yes
 *       Channels      | Yes
 *       Width         | No
 *       Height        | No
 *
 * @param [in] handle Handle to the operator.
 *                    + Must not be NULL.
 * @param [in] stream Handle to a valid CUDA stream.
 * @param [in] workspace Workspace allocated from the corresponding requirements query.
 *
 * @param [in] in input tensor / image batch.
 *
 * @param [out] out output tensor / image batch.
 *
 * @param [in] interpolation Interpolation method to be used, see \ref NVCVInterpolationType for more details.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Some parameter is outside valid range.
 * @retval #NVCV_ERROR_INTERNAL         Internal error in the operator, invalid types passed in.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
/** @{ */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                  const NVCVWorkspace *workspace, NVCVTensorHandle in,
                                                  NVCVTensorHandle out, NVCVInterpolationType interpolation);

/** @copydoc cvcudaPillowResizeSubmit */
CVCUDA_PUBLIC NVCVStatus cvcudaPillowResizeVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                          const NVCVWorkspace *workspace, NVCVImageBatchHandle in,
                                                          NVCVImageBatchHandle  out,
                                                          NVCVInterpolationType interpolation);
/** @} */
#ifdef __cplusplus
}
#endif

/** @} */

#endif /* CVCUDA_PILLOW_RESIZE_H */

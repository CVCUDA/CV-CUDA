/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file OpAlphaComposite.h
 * @brief Composites a straight-alpha foreground over a straight-alpha background.
 *
 * Reference: Pillow 12.3.0 Image.alpha_composite, including its 7-bit fixed-point
 * color coefficients and rounded U8 output. A transparent foreground preserves
 * the entire background pixel, including hidden colors.
 * https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/AlphaComposite.c
 *
 * @defgroup NVCV_C_ALGORITHM__ALPHA_COMPOSITE AlphaComposite
 * @{
 */

#ifndef CVCUDA__ALPHA_COMPOSITE_H
#define CVCUDA__ALPHA_COMPOSITE_H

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

/** Constructs an AlphaComposite operator.
 * @param[out] handle Receives the operator handle; must not be NULL.
 * @retval NVCV_SUCCESS Success.
 * @retval NVCV_ERROR_INVALID_ARGUMENT NULL handle pointer.
 * @retval NVCV_ERROR_OUT_OF_MEMORY Allocation failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaAlphaCompositeCreate(NVCVOperatorHandle *handle);

/** Submits full-image foreground-over-background compositing without waiting.
 *
 * Returns before GPU completion.
 *
 * Limitations:
 *
 * Property                 | Supported
 * ------------------------ | --------------------------------------------
 * Planar image layouts     | CHW, NCHW (native)
 * Batch size               | 1 through 65535
 * Image height             | 1 through 524280
 * Input/output dependency  | Identical shape, layout, dtype and channel interpretation
 * Strides                  | Positive, non-overlapping elements; padding allowed
 * Alpha representation     | Straight (unassociated), including output
 * Aliasing                 | Output must not overlap either input or itself
 *
 * Data Layout: [HWC, NHWC, CHW, NCHW]
 * Channels: [2, 4] (LA, RGBA or BGRA; alpha is last)
 *
 * Data Type      | Allowed
 * -------------- | -------
 * 8bit Unsigned  | Yes
 * 8bit Signed    | No
 * 16bit Unsigned | No
 * 16bit Signed   | No
 * 32bit Unsigned | No
 * 32bit Signed   | No
 * 16bit Float    | No
 * 32bit Float    | No
 * 64bit Float    | No
 *
 * Overlap checks use enclosing byte ranges, including stride gaps.
 * Read-only inputs may overlap. Tensor channel interpretation is supplied by
 * the caller. No color conversion, broadcasting, offsets or external masks.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream Execution stream.
 * @param[in] background Background tensor.
 * @param[in] foreground Foreground tensor.
 * @param[out] out Output tensor.
 * @retval NVCV_SUCCESS Submission succeeded.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Unsupported or mismatched inputs or output.
 * @retval NVCV_ERROR_INTERNAL CUDA submission failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaAlphaCompositeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                    NVCVTensorHandle background, NVCVTensorHandle foreground,
                                                    NVCVTensorHandle out);

/** VarShape equivalent of @ref cvcudaAlphaCompositeSubmit.
 *
 * All three batches must have equal counts (0 through 65535), matching
 * per-image sizes and one identical uniform format. Formats must be U8 LA,
 * RGBA or BGRA with UNASSOCIATED alpha and no extra channels, either packed
 * or full-resolution one-channel-per-plane. Image heights must not exceed
 * 524280 pixels. Empty batches are a no-op.
 * All output planes, including across samples, must be disjoint from one
 * another and every input plane. Padding is left untouched.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream Execution stream.
 * @param[in] background Background batch.
 * @param[in] foreground Foreground batch.
 * @param[out] out Output batch.
 * @retval NVCV_SUCCESS Submission succeeded.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Unsupported or mismatched inputs or output.
 * @retval NVCV_ERROR_INTERNAL CUDA submission failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaAlphaCompositeVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                            NVCVImageBatchHandle background,
                                                            NVCVImageBatchHandle foreground, NVCVImageBatchHandle out);

#ifdef __cplusplus
}
#endif

/** @} */
#endif

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file OpDebayer.h
 * @brief Bayer demosaicing to RGB with chroma-correlated green interpolation.
 * @defgroup NVCV_C_ALGORITHM_DEBAYER Debayer
 * @{
 */
#ifndef CVCUDA_DEBAYER_H
#define CVCUDA_DEBAYER_H

#include "Operator.h"
#include "detail/Export.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.h>
#include <nvcv/Tensor.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** Constructs a stateless Debayer operator.
 * @param[out] handle Receives the operator handle; must not be NULL.
 * @retval NVCV_SUCCESS Success.
 * @retval NVCV_ERROR_INVALID_ARGUMENT NULL handle pointer.
 * @retval NVCV_ERROR_OUT_OF_MEMORY Allocation failed.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaDebayerCreate(NVCVOperatorHandle *handle);

/** Reconstructs RGB from a single-channel Bayer mosaic asynchronously on @p stream.
 *
 * Reference: NVIDIA DALI fn.debayer, GPU default_npp algorithm, commit
 * 45832cad118ec928b69a2c838f58a3a8108619c4; dali/kernels/imgproc/color_manipulation/debayer/
 * npp_debayer_call.h calls nppiCFAToRGB_{8u,16u}_C1C3R_Ctx with NPPI_INTER_UNDEFINED.
 * See https://docs.nvidia.com/cuda/npp/group__image__color__debayer.html.
 * Measured channels are unchanged. Missing red/blue at green sites use two-neighbor averages.
 * At red/blue sites, the opposite color uses staged diagonal averages: vertical pairs first
 * on even rows, horizontal pairs first on odd rows. Green uses the axis with the smaller
 * unsigned, dtype-width modular difference (distance-two same-color average minus center).
 * Ties average the horizontal and vertical two-green-neighbor averages. All divisions
 * truncate toward zero. Borders use reflect-101, repeated for dimensions of two.
 * Numerical parity was verified against CUDA 12.9 NPP 12.4.1.87 for dimensions of at least four.
 * NPP accesses outside the source allocation for some two-pixel dimensions; this operator
 * instead defines these sizes safely using repeated reflection and does not reproduce
 * NPP's undefined memory accesses.
 *
 * Limitations:
 *
 * Input:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [1]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | Yes
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | No
 *       32bit Float    | No
 *       64bit Float    | No
 *
 * Output:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [3]
 *
 *       Data Type      | Allowed
 *       -------------- | -------------
 *       8bit  Unsigned | Yes
 *       8bit  Signed   | No
 *       16bit Unsigned | Yes
 *       16bit Signed   | No
 *       32bit Unsigned | No
 *       32bit Signed   | No
 *       16bit Float    | No
 *       32bit Float    | No
 *       64bit Float    | No
 *
 * Input and output must have identical scalar dtype, sample count, height and width.
 * Layouts may differ but must have the same rank. Height and width must be positive and even
 * (including 2x2). Samples must be positive. Input dimensions must not exceed INT32_MAX-2.
 * Strided pitch-linear CUDA tensors are supported with 64-bit storage offsets.
 * Input and output storage must not overlap. Output channel order is R, G, B.
 * No CPU algorithms, grayscale output or configurable border mode are provided.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream CUDA stream; this call does not wait for device completion.
 * @param[in] in Input tensor.
 * @param[out] out Output tensor.
 * @param[in] bluePositions Host array of @p numPatterns (row,column) pairs. Entries are 0 or 1.
 * The tile starts at image coordinate (1,1), following DALI/OpenCV conventions:
 * (0,0)=BGGR, (0,1)=GBRG, (1,0)=GRBG, (1,1)=RGGB. Thus (0,0) has RED at image (0,0).
 * All pairs are read during submission; the array can be released after this call returns.
 * @param[in] numPatterns 1 to broadcast, or the number of input samples for per-image patterns.
 * @retval NVCV_SUCCESS Operation submitted.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Unsupported dtype, layout, shape, strides or patterns.
 * @retval NVCV_ERROR_INTERNAL Internal or CUDA error.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaDebayerSubmit(NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in,
                                             NVCVTensorHandle out, const int32_t *bluePositions, int32_t numPatterns);

/** Reconstructs RGB for a variable-shape batch asynchronously on @p stream.
 * Numerical semantics and blue-position conventions are identical to cvcudaDebayerSubmit.
 *
 * Limitations:
 * Input: single-plane U8 or U16, one channel, pitch-linear.
 * Output: RGB with three equal-width unsigned 8-bit or 16-bit channels, either packed in one
 * plane or planar in three planes (HWC/CHW image equivalents). RGB swizzle must be XYZ0 or XYZ1.
 * Each batch must have a unique format, and corresponding images must have equal positive
 * even sizes and dtype. Batch lengths must match. Empty batches are accepted with numPatterns=1.
 * Input/output storage must not overlap, including between different batch members.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream CUDA stream.
 * @param[in] in Input batch.
 * @param[out] out Output batch.
 * @param[in] bluePositions Host array of (row,column) pairs, as in cvcudaDebayerSubmit.
 * @param[in] numPatterns 1 to broadcast or the batch length.
 * @retval NVCV_SUCCESS Operation submitted.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Invalid images, batches or patterns.
 * @retval NVCV_ERROR_INTERNAL Internal or CUDA error.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaDebayerVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                     NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                                                     const int32_t *bluePositions, int32_t numPatterns);

#ifdef __cplusplus
}
#endif
/** @} */
#endif

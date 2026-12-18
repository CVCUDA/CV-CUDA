/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file OpPaste.h
 * @brief Copies an image or fills a rectangle, optionally blending every channel with a coverage mask.
 * Reference: Pillow 12.3.0 Image.Image.paste and libImaging/Paste.c.
 * https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/Paste.c
 * @defgroup NVCV_C_ALGORITHM__PASTE Paste
 * @{
 */

#ifndef CVCUDA_PASTE_H
#define CVCUDA_PASTE_H

#include "Operator.h"
#include "detail/Export.h"

#include <cuda_runtime.h>
#include <nvcv/ImageBatch.h>
#include <nvcv/Rect.h>
#include <nvcv/Tensor.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** Creates a Paste operator.
 * @param[out] handle Receives the operator handle; must not be NULL.
 * @retval NVCV_SUCCESS Success.
 * @retval NVCV_ERROR_INVALID_ARGUMENT NULL handle pointer.
 * @retval NVCV_ERROR_OUT_OF_MEMORY Allocation failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPasteCreate(NVCVOperatorHandle *handle);

/** Submits Paste asynchronously on the supplied stream.
 *
 * Without a mask, source pixels replace background pixels, including alpha.
 * With a mask, each channel is round((background*(255-mask)+source*mask)/255).
 * A two- or four-channel mask uses its last channel; its color channels are ignored.
 * Pixels outside the rectangle's intersection with the canvas copy the background.
 * No color conversion, resizing, broadcasting, or implicit use of source alpha occurs.
 *
 * Limitations:
 *
 * Property             | Supported
 * -------------------- | -----------------------------------------------------------
 * Planar image layouts | CHW, NCHW (native)
 * Batch size           | 1 through 65535
 * Background/output height | 1 through 524280
 * Input/output dependency | Background/output shape and layout match; source/mask match background layout and sample count; source channels match background
 * Strides              | Positive, non-overlapping elements; row/sample/plane padding allowed
 * Alpha representation | Straight (unassociated); no premultiplied-mask arithmetic
 * Aliasing             | Exact output/background alias allowed; all other writable overlap rejected
 *
 * Data Layout: [HWC, NHWC, CHW, NCHW]
 * Channels: [1, 2, 3, 4] (L, LA, RGB, RGBA; mask: 1, 2 or 4)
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
 * 32bit Float   | No
 * 64bit Float   | No
 *
 * Boxes are host-resident (x,y,width,height) rectangles, consumed before return.
 * boxCount is 0 (default), 1 (shared), or the number of samples. A NULL boxes
 * pointer requires boxCount=0. The default starts at (0,0) and covers the source,
 * or the full background for a fill. Image boxes must match source dimensions;
 * a mask must match box dimensions. LA masks also support fills by using their
 * alpha band (an extension: Pillow requires L or RGBA masks for fills).
 * Nonnegative rectangle sizes, negative
 * coordinates and fully clipped placements are supported. Coordinates and
 * rectangle endpoints must fit int32. Padding is never written.
 *
 * Tensor channel interpretation is supplied by the caller. Palette, packed
 * binary, CMYK, automatic mode conversions and overlapping self-paste are excluded.
 * Overlap checks include interior stride gaps. Read-only inputs may overlap.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream Execution stream.
 * @param[in] background Background canvas.
 * @param[in] source Image to paste, or NULL for a constant-color fill.
 * @param[in] mask Coverage mask, or NULL for direct copy/fill.
 * @param[out] out Background-sized destination.
 * @param[in] boxes Optional host rectangles.
 * @param[in] boxCount Number of rectangles.
 * @param[in] color Constant fill channels in storage order; ignored when source is non-NULL.
 * @retval NVCV_SUCCESS Submission succeeded.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Unsupported inputs, geometry or overlap.
 * @retval NVCV_ERROR_INTERNAL CUDA submission failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPasteSubmit(NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle background,
                                           NVCVTensorHandle source, NVCVTensorHandle mask, NVCVTensorHandle out,
                                           const NVCVRectI *boxes, int32_t boxCount, uchar4 color);

/** VarShape equivalent of @ref cvcudaPasteSubmit.
 *
 * Batch counts must match (0 through 65535). Each operand has a uniform U8
 * format. Source/output match the background format; mask formats have 1, 2
 * or 4 channels. Packed or full-resolution one-channel-per-plane L, LA, RGB,
 * BGR, RGBA and BGRA representations are supported, with UNASSOCIATED alpha
 * for LA/RGBA/BGRA and no extra channels. Different per-image sizes and boxes
 * are supported. Empty batches are a no-op. All output planes must be disjoint.
 *
 * @param[in] handle Operator handle.
 * @param[in] stream Execution stream.
 * @param[in] background Background canvases.
 * @param[in] source Source images, or NULL for fill.
 * @param[in] mask Masks, or NULL.
 * @param[out] out Destination canvases.
 * @param[in] boxes Optional host rectangles.
 * @param[in] boxCount Number of rectangles (0, 1, or batch count).
 * @param[in] color Constant fill channels.
 * @retval NVCV_SUCCESS Submission succeeded.
 * @retval NVCV_ERROR_INVALID_ARGUMENT Unsupported inputs, geometry or overlap.
 * @retval NVCV_ERROR_INTERNAL CUDA submission failure.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaPasteVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                   NVCVImageBatchHandle background, NVCVImageBatchHandle source,
                                                   NVCVImageBatchHandle mask, NVCVImageBatchHandle out,
                                                   const NVCVRectI *boxes, int32_t boxCount, uchar4 color);

#ifdef __cplusplus
}
#endif
/** @} */
#endif

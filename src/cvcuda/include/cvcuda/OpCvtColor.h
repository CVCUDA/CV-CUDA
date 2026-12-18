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
 * @file OpCvtColor.h
 *
 * @brief Defines types and functions to handle the CvtColor (convert color) operation.
 * @defgroup NVCV_C_ALGORITHM_CVTCOLOR Cvt Color
 * @{
 */

#ifndef CVCUDA_CVTCOLOR_H
#define CVCUDA_CVTCOLOR_H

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

/** Constructs an instance of the CvtColor (convert color operation).
 *
 * @param [out] handle Where the operator instance handle will be written to.
 *                     + Must not be NULL.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Handle is null.
 * @retval #NVCV_ERROR_OUT_OF_MEMORY    Not enough memory to create the operator.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaCvtColorCreate(NVCVOperatorHandle *handle);

/** Executes the CvtColor (convert color) operation on the given cuda stream.  This operation does not wait for completion.
 *
 *  Limitations:
 *
 *  Input:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [1, 2, 3, 4] depending on conversion code.
 *       Data Type:      [U8, S8, U16, S16, S32, F16, F32, F64] depending on conversion code.
 *
 *  Output:
 *       Data Layout:    [kNHWC, kHWC, kNCHW, kCHW]
 *       Channels:       [1, 2, 3, 4] depending on conversion code.
 *       Data Type:      Same base type as input, depending on conversion code.
 *
 *  Notes:
 *       Planar kNCHW/kCHW support excludes subsampled YUV420 and packed YUV422 conversion codes.
 *       The BGR/RGB-to-Lab and Lab-to-BGR/RGB families accept three-channel U8, F16, or F32 data. The LBGR/LRGB
 *       variants treat RGB components as linear, while the other variants apply the sRGB transfer function. U8 Lab
 *       encodes L as L*255/100 and offsets a and b by 128. Floating-point Lab uses L in [0, 100] and unshifted a and
 *       b; floating-point RGB uses [0, 1].
 *       Alpha conversion Reference: Pillow 12.3.0 Image.convert("RGBa"/"RGBA"/"La"/"LA").
 *       RGBA2mRGBA (also BGRA2mBGRA) and LA2mLA multiply each color/luminance channel by alpha using
 *       floor((color*alpha+127)/255). For unpremultiplication, mRGBA2RGBA (also mBGRA2BGRA) and mLA2LA
 *       preserve stored color when alpha is 0 or 255; otherwise use min(255, floor(color*255/alpha)). Alpha is copied
 *       bit-for-bit. Only U8 is supported. These conversions are lossy and do not guarantee a round trip.
 *       Planar two-channel images are supported only for LA2mLA and mLA2LA. Input/output shape and layout must
 *       match; channels are in RGBA/BGRA or LA storage order with alpha last. Positive padded strides are
 *       supported; singleton-axis strides are ignored. Storage must not overlap. Batches have at most 65535 samples.
 *       Alpha conversion image batches must have uniform pitch-linear packed or full-resolution planar formats;
 *       paired images must have equal sizes, channel order and plane organization. RGBA/BGRA use XYZW/ZYXW;
 *       LA uses XXXY or non-color XY00. Extra channels and subsampled planes are rejected.
 *       The code determines the arithmetic; input alpha metadata is ignored. Caller-provided output metadata is
 *       not changed. The allocating Python image-batch overload sets output alpha metadata according to the code.
 *
 *  BT.601 limited-range 4:4:4 contract (codes ending in _BT601_LIMITED):
 *       Reference: DALI v2.4.0 GPU, color_space_conversion_impl.h and include/dali/core/convert.h.
 *       https://github.com/NVIDIA/DALI/tree/v2.4.0/dali/kernels/imgproc/color_manipulation
 *       RGB/BGR/GRAY to YCbCr and YCbCr to RGB/BGR/GRAY are supported, U8 input/output only.
 *       Tensor channels are in storage order. YCbCr order is Y, Cb, Cr (not Y, Cr, Cb).
 *       Nominal Y is 16..235, Cb/Cr are centered at 128; all input byte values are accepted.
 *       RGB black maps to (16,128,128), white to (235,128,128). Gray uses the full 0..255 range:
 *       GRAY to YCbCr scales by 219/255 and adds 16, with neutral chroma 128; the inverse
 *       scales (Y-16) by 255/219, ignoring chroma. Integer outputs saturate to 0..255.
 *       Arithmetic is float32: RGB dot products multiply G first, then accumulate R and B
 *       using fused multiply-add, then add the bias separately. The inverse first scales Y-16,
 *       then uses fused multiply-add for R/B; G subtracts Cb followed by Cr using fused
 *       multiply-add. Gray-to-Y uses fused multiply-add. Quantization rounds to nearest-even.
 *       Compatibility targets DALI GPU, not DALI CPU (which uses different tie rounding).
 *       Quantized round trips are lossy. Existing YCrCb and AdvCvtColor codes are unchanged.
 *
 *       Property       | Input/output constraint
 *       -------------- | -----------------------
 *       Data Layout    | Matching HWC/NHWC or CHW/NCHW tensors
 *       Data Type      | Scalar U8 tensors; U8 images
 *       Channels       | 3 to 3, GRAY 1 to 3, or YCbCr 3 to 1
 *       Width/Height   | Equal for each pair, positive and at most INT_MAX
 *       Batch size     | Equal, 1..65535 (unbatched tensors have one sample)
 *       Strides        | Positive padded strides with non-overlapping axes in layout order
 *       Storage        | Input/output and all writable storage extents must not overlap
 *
 *       Singleton-axis tensor strides are ignored. Subsampled, block-linear, extra-channel,
 *       mixed-format image batches and unsupported dtypes/layouts are rejected.
 *       VarShape batches support different image sizes but require uniform formats within
 *       each batch. Images use RGB8/RGB8p, BGR8/BGR8p, limited-range YUV8/YUV8p, or full-range
 *       Y8_ER according to the code. Three-channel conversions preserve plane organization;
 *       gray expansion may write packed or planar YCbCr. Allocating Python overloads preserve
 *       tensor layout and three-channel image organization, infer the above output formats,
 *       and default gray expansion to packed YUV8. Use cvtcolor_into for planar gray expansion.
 *
 *  Supported backends:
 *
 *       Backend       | Supported
 *       ------------- | ---------
 *       CUDA          | Yes
 *       CPU           | No
 *
 *  Performance characteristics:
 *
 *       Input         | Supported
 *       ------------- | ---------
 *       Data Layout   | Yes
 *       Data Type     | Yes
 *       Channels      | Yes
 *
 * @param [in] handle Handle to the operator.
 *                    + Must not be NULL.
 * @param [in] stream Handle to a valid CUDA stream.
 *
 * @param [in] in Input tensor.
 *
 * @param [out] out Output tensor.
 *
 * @param [in] code Color conversion code, \ref NVCVColorConversionCode.
 *
 * @retval #NVCV_ERROR_INVALID_ARGUMENT Some parameter is outside valid range.
 * @retval #NVCV_ERROR_INTERNAL         Internal error in the operator, invalid types passed in.
 * @retval #NVCV_SUCCESS                Operation executed successfully.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaCvtColorSubmit(NVCVOperatorHandle handle, cudaStream_t stream, NVCVTensorHandle in,
                                              NVCVTensorHandle out, NVCVColorConversionCode code);

/** Executes the CvtColor operation on an image batch without waiting for completion.
 *
 * @see cvcudaCvtColorSubmit for the shared conversion, input/output, and status requirements.
 *
 * @param[in] handle Handle to the operator.
 * @param[in] stream Handle to a valid CUDA stream.
 * @param[in] in Input image batch.
 * @param[out] out Output image batch.
 * @param[in] code Color conversion code, \ref NVCVColorConversionCode.
 */
CVCUDA_PUBLIC NVCVStatus cvcudaCvtColorVarShapeSubmit(NVCVOperatorHandle handle, cudaStream_t stream,
                                                      NVCVImageBatchHandle in, NVCVImageBatchHandle out,
                                                      NVCVColorConversionCode code);

#ifdef __cplusplus
}
#endif

/** @} */

#endif /* CVCUDA_CVTCOLOR_H */

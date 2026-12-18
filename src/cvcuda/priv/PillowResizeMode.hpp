/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_PILLOW_RESIZE_MODE_HPP
#define CVCUDA_PRIV_PILLOW_RESIZE_MODE_HPP

#include <cvcuda/OpPillowResize.h>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorData.hpp>

#include <optional>

namespace cvcuda::priv::pillow {

inline std::optional<NVCVPillowImageMode> InferMode(nvcv::DataType dtype, int channels,
                                                    nvcv::AlphaType alpha = nvcv::AlphaType::ASSOCIATED)
{
    if (dtype == nvcv::TYPE_U8)
    {
        switch (channels)
        {
        case 1:
            return NVCV_PILLOW_MODE_L;
        case 2:
            return alpha == nvcv::AlphaType::ASSOCIATED ? NVCV_PILLOW_MODE_La : NVCV_PILLOW_MODE_LA;
        case 3:
            return NVCV_PILLOW_MODE_RGB;
        case 4:
            return alpha == nvcv::AlphaType::ASSOCIATED ? NVCV_PILLOW_MODE_RGBa : NVCV_PILLOW_MODE_RGBA;
        default:
            break;
        }
    }
    if (channels == 1)
    {
        if (dtype == nvcv::TYPE_U16)
            return NVCV_PILLOW_MODE_I16;
        if (dtype == nvcv::TYPE_S32)
            return NVCV_PILLOW_MODE_I;
        if (dtype == nvcv::TYPE_F32)
            return NVCV_PILLOW_MODE_F;
    }
    return std::nullopt;
}

inline std::optional<NVCVPillowImageMode> InferMode(nvcv::ImageFormat format)
{
    if (format == nvcv::FMT_LAB8 || format == nvcv::FMT_LAB8p)
        return NVCV_PILLOW_MODE_LAB;
    return InferMode(format.planeDataType(0).channelType(0), format.numChannels(), format.alphaType());
}

NVCVWorkspaceRequirements Requirements(int batchSize, const NVCVSize2D *inputSizes, const NVCVSize2D *outputSizes,
                                       const NVCVPillowResizeParams *params, int numParams);

void Submit(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::Tensor &input, const nvcv::Tensor &output,
            const NVCVPillowResizeParams *params, int numParams);

void Submit(cudaStream_t stream, const NVCVWorkspace &workspace, const nvcv::ImageBatchVarShape &input,
            const nvcv::ImageBatchVarShape &output, const NVCVPillowResizeParams *params, int numParams);

} // namespace cvcuda::priv::pillow

#endif

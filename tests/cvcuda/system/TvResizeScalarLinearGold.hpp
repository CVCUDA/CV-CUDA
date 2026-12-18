/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef CVCUDA_TEST_TV_RESIZE_SCALAR_LINEAR_GOLD_HPP
#define CVCUDA_TEST_TV_RESIZE_SCALAR_LINEAR_GOLD_HPP

#include "TvResizeGold.hpp"

namespace tvscalarlineargold {

inline std::vector<std::vector<tvgold::Tap>> Weights(int source, int destination)
{
    std::vector<std::vector<tvgold::Tap>> weights(destination);
    if (source != destination)
        for (int index = 0; index < destination; ++index)
            weights[index] = tvgold::Weights(source, destination, index, NVCV_INTERP_LINEAR, false);
    return weights;
}

template<class PixelType>
float FusedWeightedSum(const PixelType *input, size_t stride, const std::vector<tvgold::Tap> &taps)
{
    float value = 0.f;
    for (const auto &tap : taps)
        value = std::fma(static_cast<float>(input[size_t(tap.index) * stride]), tap.weight, value);
    return value;
}

template<class PixelType>
std::vector<float> HorizontalPass(const std::vector<PixelType> &input, int sourceHeight, int sourceWidth,
                                  int destinationWidth, const std::vector<std::vector<tvgold::Tap>> &horizontal)
{
    std::vector<float> intermediate(size_t(sourceHeight) * destinationWidth);
    for (int row = 0; row < sourceHeight; ++row)
        for (int column = 0; column < destinationWidth; ++column)
        {
            float value = 0.f;
            if (sourceWidth == destinationWidth)
                value = static_cast<float>(input[size_t(row) * sourceWidth + column]);
            else
                value = FusedWeightedSum(input.data() + size_t(row) * sourceWidth, 1, horizontal[column]);
            intermediate[size_t(row) * destinationWidth + column] = value;
        }
    return intermediate;
}

template<class PixelType>
std::vector<PixelType> VerticalPass(const std::vector<float> &intermediate, int sourceHeight, int destinationHeight,
                                    int destinationWidth, const std::vector<std::vector<tvgold::Tap>> &vertical)
{
    std::vector<PixelType> output(size_t(destinationHeight) * destinationWidth);
    for (int row = 0; row < destinationHeight; ++row)
        for (int column = 0; column < destinationWidth; ++column)
        {
            float value = 0.f;
            if (sourceHeight == destinationHeight)
                value = intermediate[size_t(row) * destinationWidth + column];
            else
                value = FusedWeightedSum(intermediate.data() + column, destinationWidth, vertical[row]);
            output[size_t(row) * destinationWidth + column] = tvgold::Store<PixelType>(value);
        }
    return output;
}

template<class PixelType>
std::vector<PixelType> Resize(const std::vector<PixelType> &input, int sourceHeight, int sourceWidth,
                              int destinationHeight, int destinationWidth)
{
    static_assert(std::is_same_v<PixelType, uint16_t> || std::is_same_v<PixelType, int16_t>);
    if (sourceHeight == destinationHeight && sourceWidth == destinationWidth)
        return input;

    auto horizontal   = Weights(sourceWidth, destinationWidth);
    auto vertical     = Weights(sourceHeight, destinationHeight);
    auto intermediate = HorizontalPass(input, sourceHeight, sourceWidth, destinationWidth, horizontal);
    return VerticalPass<PixelType>(intermediate, sourceHeight, destinationHeight, destinationWidth, vertical);
}

} // namespace tvscalarlineargold
#endif

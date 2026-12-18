/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef CVCUDA_TEST_TV_RESIZE_ANTIALIAS_INTEGER_GOLD_HPP
#define CVCUDA_TEST_TV_RESIZE_ANTIALIAS_INTEGER_GOLD_HPP

#include "TvResizeGold.hpp"

namespace tvaa1integergold {

inline std::vector<std::vector<tvgold::Tap>> Weights(int source, int destination, NVCVInterpolationType interpolation)
{
    std::vector<std::vector<tvgold::Tap>> weights(destination);
    for (int index = 0; index < destination; ++index)
        weights[index] = tvgold::Weights(source, destination, index, interpolation, true);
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
void HorizontalRow(const std::vector<PixelType> &input, std::vector<float> &intermediate, int row, int sourceWidth,
                   int destinationWidth, int channels, const std::vector<std::vector<tvgold::Tap>> &horizontal)
{
    for (int column = 0; column < destinationWidth; ++column)
        for (int channel = 0; channel < channels; ++channel)
            intermediate[(size_t(row) * destinationWidth + column) * channels + channel] = FusedWeightedSum(
                input.data() + size_t(row) * sourceWidth * channels + channel, channels, horizontal[column]);
}

template<class PixelType>
void VerticalRow(const std::vector<float> &intermediate, std::vector<PixelType> &output, int row, int destinationWidth,
                 int channels, const std::vector<std::vector<tvgold::Tap>> &vertical)
{
    for (int column = 0; column < destinationWidth; ++column)
        for (int channel = 0; channel < channels; ++channel)
        {
            float value = FusedWeightedSum(intermediate.data() + size_t(column) * channels + channel,
                                           size_t(destinationWidth) * channels, vertical[row]);
            output[(size_t(row) * destinationWidth + column) * channels + channel] = tvgold::Store<PixelType>(value);
        }
}

template<class PixelType>
std::vector<PixelType> Resize(const std::vector<PixelType> &input, int sourceHeight, int sourceWidth,
                              int destinationHeight, int destinationWidth, int channels,
                              NVCVInterpolationType interpolation)
{
    static_assert(std::is_same_v<PixelType,
                                 uint8_t> || std::is_same_v<PixelType, uint16_t> || std::is_same_v<PixelType, int16_t>);
    auto horizontal = Weights(sourceWidth, destinationWidth, interpolation);
    auto vertical   = Weights(sourceHeight, destinationHeight, interpolation);

    std::vector<float> intermediate(size_t(sourceHeight) * destinationWidth * channels);
    for (int row = 0; row < sourceHeight; ++row)
        HorizontalRow(input, intermediate, row, sourceWidth, destinationWidth, channels, horizontal);

    std::vector<PixelType> output(size_t(destinationHeight) * destinationWidth * channels);
    for (int row = 0; row < destinationHeight; ++row)
        VerticalRow(intermediate, output, row, destinationWidth, channels, vertical);
    return output;
}

} // namespace tvaa1integergold
#endif

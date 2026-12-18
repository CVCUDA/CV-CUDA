/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef CVCUDA_TEST_TV_RESIZE_NON_ANTIALIAS_FLOAT_GOLD_HPP
#define CVCUDA_TEST_TV_RESIZE_NON_ANTIALIAS_FLOAT_GOLD_HPP

#include "TvResizeGold.hpp"

namespace tvnoaafloatgold {

// The fixed-support contract uses clamped taps and independent, ascending FP32 FMA chains.
// Keep this oracle separate from the noncontracted broad reference and the device implementation.
template<class PixelType>
float HorizontalPixel(const std::vector<PixelType> &input, int y, int sourceWidth, int channels, int c,
                      const std::vector<tvgold::Tap> &taps)
{
    float sum = 0.f;
    for (const auto &tap : taps)
        sum = std::fma(tvgold::Float(input[(size_t(y) * sourceWidth + tap.index) * channels + c]), tap.weight, sum);
    return sum;
}

inline float VerticalPixel(const std::vector<float> &rows, int x, int destinationWidth, int channels, int c,
                           const std::vector<tvgold::Tap> &taps)
{
    float sum = 0.f;
    for (const auto &tap : taps)
        sum = std::fma(rows[(size_t(tap.index) * destinationWidth + x) * channels + c], tap.weight, sum);
    return sum;
}

template<class PixelType>
std::vector<PixelType> Resize(const std::vector<PixelType> &input, int sourceHeight, int sourceWidth,
                              int destinationHeight, int destinationWidth, int channels,
                              NVCVInterpolationType interpolation)
{
    static_assert(!std::is_integral_v<PixelType>);
    std::vector<std::vector<tvgold::Tap>> horizontal(destinationWidth);
    std::vector<std::vector<tvgold::Tap>> vertical(destinationHeight);
    for (int x = 0; x < destinationWidth; ++x)
        horizontal[x] = sourceWidth == destinationWidth
                          ? std::vector<tvgold::Tap>{{x, 1.f}}
                          : tvgold::Weights(sourceWidth, destinationWidth, x, interpolation, false);
    for (int y = 0; y < destinationHeight; ++y)
        vertical[y] = sourceHeight == destinationHeight
                        ? std::vector<tvgold::Tap>{{y, 1.f}}
                        : tvgold::Weights(sourceHeight, destinationHeight, y, interpolation, false);
    std::vector<float> rows(size_t(sourceHeight) * destinationWidth * channels);
    for (int y = 0; y < sourceHeight; ++y)
        for (int x = 0; x < destinationWidth; ++x)
            for (int c = 0; c < channels; ++c)
                rows[(size_t(y) * destinationWidth + x) * channels + c]
                    = HorizontalPixel(input, y, sourceWidth, channels, c, horizontal[x]);
    std::vector<PixelType> output(size_t(destinationHeight) * destinationWidth * channels);
    for (int y = 0; y < destinationHeight; ++y)
        for (int x = 0; x < destinationWidth; ++x)
            for (int c = 0; c < channels; ++c)
                output[(size_t(y) * destinationWidth + x) * channels + c]
                    = tvgold::Store<PixelType>(VerticalPixel(rows, x, destinationWidth, channels, c, vertical[y]));
    return output;
}

} // namespace tvnoaafloatgold

#endif

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_TEST_BT601_LIMITED_REFERENCE_HPP
#define CVCUDA_TEST_BT601_LIMITED_REFERENCE_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bt601reference {

inline uint8_t RoundEvenSaturate(float value)
{
    if (value <= 0)
        return 0;
    if (value >= 255)
        return 255;
    int   lower    = static_cast<int>(std::floor(value));
    float fraction = value - lower;
    return static_cast<uint8_t>(lower + (fraction > 0.5f || (fraction == 0.5f && (lower & 1))));
}

inline float LumaOrChroma(const std::array<uint8_t, 3> &rgb, const std::array<float, 3> &weights, float offset)
{
    volatile float product = rgb[1] * weights[1];
    float          dot     = std::fma(static_cast<float>(rgb[0]), weights[0], product);
    dot                    = std::fma(static_cast<float>(rgb[2]), weights[2], dot);
    volatile float shifted = dot + offset;
    return shifted;
}

inline std::array<uint8_t, 3> Pixel(std::array<uint8_t, 3> input, int direction)
{
    if (direction < 2)
    {
        if (direction == 1)
            std::swap(input[0], input[2]);
        return {RoundEvenSaturate(LumaOrChroma(input, {0.25678823529f, 0.50412941176f, 0.09790588235f}, 16.0f)),
                RoundEvenSaturate(LumaOrChroma(input, {-0.14822289945f, -0.29099278682f, 0.43921568627f}, 128.0f)),
                RoundEvenSaturate(LumaOrChroma(input, {0.43921568627f, -0.36778831435f, -0.07142737192f}, 128.0f))};
    }
    volatile float fullRangeY = (input[0] - 16.0f) * (255.0f / 219.0f);
    if (direction == 5)
        return {RoundEvenSaturate(fullRangeY), 0, 0};
    if (direction == 4)
        return {RoundEvenSaturate(std::fma(static_cast<float>(input[0]), 219.0f / 255.0f, 16.0f)), 128, 128};
    float                  cb = input[1] - 128.0f, cr = input[2] - 128.0f;
    std::array<uint8_t, 3> result{
        RoundEvenSaturate(std::fma(1.5960267848f, cr, fullRangeY)),
        RoundEvenSaturate(std::fma(-0.81296764538f, cr, std::fma(-0.39176228842f, cb, fullRangeY))),
        RoundEvenSaturate(std::fma(2.0172321417f, cb, fullRangeY))};
    if (direction == 3)
        std::swap(result[0], result[2]);
    return result;
}

inline std::vector<uint8_t> Image(const std::vector<uint8_t> &input, int direction)
{
    int                  inputChannels = direction == 4 ? 1 : 3, outputChannels = direction == 5 ? 1 : 3;
    size_t               pixels = input.size() / inputChannels;
    std::vector<uint8_t> output(pixels * outputChannels);
    for (size_t pixel = 0; pixel < pixels; ++pixel)
    {
        std::array<uint8_t, 3> source{};
        for (int channel = 0; channel < inputChannels; ++channel)
            source[channel] = input[pixel * inputChannels + channel];
        auto destination = Pixel(source, direction);
        for (int channel = 0; channel < outputChannels; ++channel)
            output[pixel * outputChannels + channel] = destination[channel];
    }
    return output;
}

} // namespace bt601reference

#endif

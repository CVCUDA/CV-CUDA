/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cvcuda/priv/OpHQResizeKernel.cuh>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace hq_resize_load_test {

namespace cuda   = nvcv::cuda;
namespace kernel = cvcuda::priv::hq_resize::kernel::resampling;

template<typename PixelT>
struct PixelWrap
{
    using ValueType = const PixelT;

    const PixelT *pixels;

    const PixelT *__device__ ptr(int, int pixel) const
    {
        return pixels + pixel;
    }
};

template<typename PixelT, int kChannels>
void __global__ CopyPixels(const PixelT *input, PixelT *output, int count)
{
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel < count)
    {
        kernel::NumChannels<kChannels, kChannels == 3> channels{};
        if constexpr (kChannels == -1)
        {
            channels.dynamicChannels = 1;
        }
        output[pixel] = kernel::interpolate::LoadPixelLdg(PixelWrap<PixelT>{input}, channels, int2{pixel, 0});
    }
}

template<typename BaseT, int kChannels>
void CheckPixelLoads()
{
    constexpr int kStaticChannels = kChannels == -1 ? 1 : kChannels;
    using PixelT                  = std::conditional_t<kChannels == -1, BaseT, cuda::MakeType<BaseT, kStaticChannels>>;
    constexpr int kPixelCount     = 257;
    constexpr int kPixelOffset    = 1;

    std::vector<PixelT> input(kPixelCount + kPixelOffset);
    auto               *bytes = reinterpret_cast<unsigned char *>(input.data());
    for (size_t index = 0; index < input.size() * sizeof(PixelT); ++index)
    {
        bytes[index] = static_cast<unsigned char>(index);
    }
    if constexpr (std::is_same_v<BaseT, float>)
    {
        constexpr std::array<uint32_t, 16> kBits{0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
                                                 0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
                                                 0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345};
        for (size_t index = 0; index < input.size() * sizeof(PixelT) / sizeof(BaseT); ++index)
        {
            std::memcpy(bytes + index * sizeof(BaseT), &kBits[index % kBits.size()], sizeof(BaseT));
        }
    }

    PixelT *rawInput = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&rawInput, input.size() * sizeof(PixelT)));
    std::unique_ptr<PixelT, decltype(&cudaFree)> deviceInput(rawInput, &cudaFree);
    PixelT                                      *rawOutput = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&rawOutput, kPixelCount * sizeof(PixelT)));
    std::unique_ptr<PixelT, decltype(&cudaFree)> deviceOutput(rawOutput, &cudaFree);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(deviceInput.get(), input.data(), input.size() * sizeof(PixelT), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(deviceOutput.get(), 0xa5, kPixelCount * sizeof(PixelT)));

    CopyPixels<PixelT, kChannels><<<3, 128>>>(deviceInput.get() + kPixelOffset, deviceOutput.get(), kPixelCount);
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    std::vector<PixelT> output(kPixelCount);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(output.data(), deviceOutput.get(), output.size() * sizeof(PixelT), cudaMemcpyDeviceToHost));
    for (int pixel = 0; pixel < kPixelCount; ++pixel)
    {
        EXPECT_EQ(0, std::memcmp(&input[pixel + kPixelOffset], &output[pixel], sizeof(PixelT))) << "pixel " << pixel;
    }
}

template<typename BaseT>
class HQResizeLoad : public ::testing::Test
{
};

using PixelBaseTypes = ::testing::Types<unsigned char, unsigned short, short, __half, float>;
TYPED_TEST_SUITE(HQResizeLoad, PixelBaseTypes);

TYPED_TEST(HQResizeLoad, static_scalar_preserves_bits)
{
    CheckPixelLoads<TypeParam, 1>();
}

TYPED_TEST(HQResizeLoad, rgb_preserves_bits)
{
    CheckPixelLoads<TypeParam, 3>();
}

TYPED_TEST(HQResizeLoad, dynamic_scalar_preserves_bits)
{
    CheckPixelLoads<TypeParam, -1>();
}

TYPED_TEST(HQResizeLoad, vector_loads_preserve_bits)
{
    CheckPixelLoads<TypeParam, 2>();
    CheckPixelLoads<TypeParam, 4>();
}

void __global__ SampleFilter(const float *coefficients, const float *positions, float *output, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
    {
        const cvcuda::priv::hq_resize::filter::ResamplingFilter filter{const_cast<float *>(coefficients), 4, 0, 1};
        output[2 * index]     = filter(positions[index]);
        output[2 * index + 1] = filter.operator()<true>(positions[index]);
    }
}

TEST(HQResizeLoadFilter, edge_samples_preserve_bits)
{
    constexpr std::array<float, 4>  kCoefficients{2, 4, 8, 16};
    const std::array<float, 14>     positions{-std::numeric_limits<float>::infinity(),
                                          std::numeric_limits<float>::quiet_NaN(),
                                          -1,
                                          -0.5f,
                                          0,
                                          0.25f,
                                          0.5f,
                                          1,
                                          1.5f,
                                          2.75f,
                                          3,
                                          3.5f,
                                          4,
                                          std::numeric_limits<float>::infinity()};
    constexpr std::array<float, 14> kExpected{0, 0, 0, 1, 2, 2.5f, 3, 4, 6, 14, 16, 8, 0, 0};
    constexpr size_t                kInputCount  = kCoefficients.size() + kExpected.size();
    constexpr size_t                kOutputCount = 2 * kExpected.size();
    float                          *rawStorage   = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&rawStorage, (kInputCount + kOutputCount) * sizeof(float)));
    std::unique_ptr<float, decltype(&cudaFree)> storage(rawStorage, &cudaFree);
    float                                      *devicePositions = storage.get() + kCoefficients.size();
    float                                      *deviceOutput    = storage.get() + kInputCount;
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(storage.get(), kCoefficients.data(), sizeof(kCoefficients), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(devicePositions, positions.data(), sizeof(positions), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(deviceOutput, 0xa5, kOutputCount * sizeof(float)));
    SampleFilter<<<1, 32>>>(storage.get(), devicePositions, deviceOutput, positions.size());
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    std::array<float, kOutputCount> output;
    ASSERT_EQ(cudaSuccess, cudaMemcpy(output.data(), deviceOutput, sizeof(output), cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < kExpected.size(); ++index)
    {
        EXPECT_EQ(0, std::memcmp(&output[2 * index], &kExpected[index], sizeof(float))) << index;
        EXPECT_EQ(0, std::memcmp(&output[2 * index + 1], &kExpected[index], sizeof(float))) << index;
    }
}

void __global__ SampleDirectFilterAxis(const float *coefficients, float *output, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
    {
        const cvcuda::priv::hq_resize::filter::ResamplingFilter filter{const_cast<float *>(coefficients), 4, 0, 1};
        kernel::DirectFilterAxis<4>                             original, preserved;
        const float                                             scale = 0.5f + 0.25f * (index % 8);
        original.Init(index - 16, scale, -0.125f, filter);
        preserved.Init<true>(index - 16, scale, -0.125f, filter);
        output[12 * index]     = original.s;
        output[12 * index + 6] = preserved.s;
        for (int coefficient = 0; coefficient < 4; ++coefficient)
        {
            output[12 * index + coefficient + 1] = original.coeffs[coefficient];
            output[12 * index + coefficient + 7] = preserved.coeffs[coefficient];
        }
        output[12 * index + 5]  = original.norm;
        output[12 * index + 11] = preserved.norm;
    }
}

TEST(HQResizeLoadFilter, phased_axis_preserves_bits)
{
    constexpr std::array<float, 4> kCoefficients{2, 4, 8, 16};
    constexpr int                  kCount       = 33;
    constexpr size_t               kOutputCount = 12 * kCount;
    float                         *rawStorage   = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&rawStorage, (kCoefficients.size() + kOutputCount) * sizeof(float)));
    std::unique_ptr<float, decltype(&cudaFree)> storage(rawStorage, &cudaFree);
    float                                      *deviceOutput = storage.get() + kCoefficients.size();
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(storage.get(), kCoefficients.data(), sizeof(kCoefficients), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(deviceOutput, 0xa5, kOutputCount * sizeof(float)));
    SampleDirectFilterAxis<<<2, 32>>>(storage.get(), deviceOutput, kCount);
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    std::array<float, kOutputCount> output;
    ASSERT_EQ(cudaSuccess, cudaMemcpy(output.data(), deviceOutput, sizeof(output), cudaMemcpyDeviceToHost));
    for (int index = 0; index < kCount; ++index)
    {
        EXPECT_EQ(0, std::memcmp(&output[12 * index], &output[12 * index + 6], 6 * sizeof(float))) << index;
    }
}

} // namespace hq_resize_load_test

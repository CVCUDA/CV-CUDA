// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../../src/cvcuda/priv/Bt601LimitedColorConversion.cuh"

#include <gtest/gtest.h>

TEST(OpCvtColorBt601Limited, pending_cuda_error_is_reported)
{
    using namespace cvcuda::priv::bt601limited;
    uint8_t *storage{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&storage, 6));
    TensorAccessor source{storage, 3, 1, 3, 3, 1, 1, 1};
    TensorAccessor destination{storage + 3, 3, 1, 3, 3, 1, 1, 1};
    ASSERT_EQ(cudaSuccess, cudaMemset(storage, 0, 6));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    ASSERT_EQ(cudaErrorInvalidValue, cudaMemset(nullptr, 0, 1));
    ASSERT_EQ(cudaErrorInvalidValue, cudaPeekAtLastError());
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              nvcv::ProtectCall([&] { Launch(nullptr, source, destination, 0, 1, 1, 1); }));
    EXPECT_EQ(cudaSuccess, cudaGetLastError());
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    EXPECT_EQ(cudaSuccess, cudaFree(storage));
}

TEST(OpCvtColorBt601Limited, varshape_rejects_incomplete_image_planes)
{
    for (auto format : {nvcv::FMT_RGB8p, nvcv::FMT_YUV8p})
    {
        for (int planeCount : {1, 2})
        {
            SCOPED_TRACE(format);
            SCOPED_TRACE(planeCount);
            const nvcv::Image storage({2, 2}, format);
            auto              data = storage.exportData<nvcv::ImageDataStridedCuda>();
            ASSERT_NE(nullptr, data);
            nvcv::ImageDataStridedCuda::Buffer buffer{};
            buffer.numPlanes = planeCount;
            for (int planeIndex = 0; planeIndex < planeCount; ++planeIndex)
            {
                buffer.planes[planeIndex] = data->plane(planeIndex);
            }
            const auto malformed = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda{format, buffer});
            std::vector<cvcuda::priv::bt601limited::StorageSpan> spans;
            EXPECT_EQ(
                NVCV_ERROR_INVALID_ARGUMENT,
                nvcv::ProtectCall(
                    [&] { cvcuda::priv::bt601limited::AddImageSpans(malformed, spans, format == nvcv::FMT_YUV8p); }));
            EXPECT_TRUE(spans.empty());
        }
    }
}

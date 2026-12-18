/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cvcuda/priv/TvResizeIndex.cuh>

#include <array>
#include <climits>
#include <memory>
#include <type_traits>

namespace {

namespace index = cvcuda::priv::tvresize_index;

static_assert(std::is_same_v<index::RowIndex, uint32_t>);
static_assert(!index::WholeVector<2>(true, INT_MAX, INT_MAX - 1));
static_assert(!index::WholeVector<4>(true, INT_MAX, INT_MAX - 3));
static_assert(index::WholeVector<2>(true, INT_MAX, INT_MAX - 3));
static_assert(index::WholeVector<4>(true, INT_MAX, INT_MAX - 7));
static_assert(index::WholeVector<2>(true, 4, 2));
static_assert(index::WholeVector<4>(true, 8, 4));
static_assert(!index::WholeVector<4>(false, 8, 4));
static_assert(index::NextRow(INT_MAX - 1, 512u) == int64_t{INT_MAX} + 511);
static_assert(index::NextRow(INT_MAX - 1, 8192u) == int64_t{INT_MAX} + 8191);

struct IndexResult
{
    bool            partial;
    bool            full;
    bool            unpacked;
    int             visits;
    index::RowIndex next;
};

template<int VectorWidth>
__device__ IndexResult EvaluateIndex(int width, int partialColumn, int fullColumn, unsigned int stride)
{
    IndexResult result{};
    result.partial      = index::WholeVector<VectorWidth>(true, width, partialColumn);
    result.full         = index::WholeVector<VectorWidth>(true, width, fullColumn);
    result.unpacked     = index::WholeVector<VectorWidth>(false, width, fullColumn);
    index::RowIndex row = width - 1;
    for (; row < static_cast<index::RowIndex>(width) && result.visits < 2; row = index::NextRow(row, stride))
    {
        ++result.visits;
    }
    result.next = row;
    return result;
}

__global__ void EvaluateTerminalIndex(int width, int partialColumn2, int fullColumn2, int partialColumn4,
                                      int fullColumn4, unsigned int stride, IndexResult *results)
{
    results[0] = EvaluateIndex<2>(width, partialColumn2, fullColumn2, stride);
    results[1] = EvaluateIndex<4>(width, partialColumn4, fullColumn4, stride);
}

} // namespace

TEST(OpTvResizeIndex, terminal_boundaries)
{
    IndexResult *deviceResults = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&deviceResults), 2 * sizeof(IndexResult)));
    auto release = [](IndexResult *pointer)
    {
        EXPECT_EQ(cudaSuccess, cudaFree(pointer));
    };
    std::unique_ptr<IndexResult, decltype(release)> allocation(deviceResults, release);
    for (unsigned int stride : {1u, 512u, 8192u})
    {
        ASSERT_EQ(cudaSuccess, cudaMemset(deviceResults, 0, 2 * sizeof(IndexResult)));
        EvaluateTerminalIndex<<<1, 1>>>(INT_MAX, INT_MAX - 1, INT_MAX - 3, INT_MAX - 3, INT_MAX - 7, stride,
                                        deviceResults);
        ASSERT_EQ(cudaSuccess, cudaGetLastError());
        std::array<IndexResult, 2> results{};
        ASSERT_EQ(cudaSuccess, cudaMemcpy(results.data(), deviceResults, sizeof(results), cudaMemcpyDeviceToHost));
        for (const auto &result : results)
        {
            EXPECT_FALSE(result.partial);
            EXPECT_TRUE(result.full);
            EXPECT_FALSE(result.unpacked);
            EXPECT_EQ(1, result.visits);
            EXPECT_EQ(int64_t{INT_MAX} - 1 + stride, result.next);
            EXPECT_GE(int64_t{result.next}, int64_t{INT_MAX});
        }
    }
}

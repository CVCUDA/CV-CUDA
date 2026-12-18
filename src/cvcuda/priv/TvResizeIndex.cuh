/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_TVRESIZEINDEX_CUH
#define CVCUDA_PRIV_TVRESIZEINDEX_CUH

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace cvcuda::priv::tvresize_index {

using RowIndex = uint32_t;

template<int VectorWidth>
__host__ __forceinline__ constexpr bool SignedSpatialDomain(int height, int width, unsigned int rowStride)
{
    return int64_t{height} - 1 + rowStride <= std::numeric_limits<int32_t>::max()
        && int64_t{width} - 1 + VectorWidth <= std::numeric_limits<int32_t>::max();
}

template<int VectorWidth>
__host__ __device__ __forceinline__ constexpr bool WholeVector(bool packed, int width, int column)
{
    return packed && width - column >= VectorWidth;
}

__host__ __device__ __forceinline__ constexpr RowIndex NextRow(RowIndex row, unsigned int stride)
{
    return row + stride;
}

} // namespace cvcuda::priv::tvresize_index

#endif

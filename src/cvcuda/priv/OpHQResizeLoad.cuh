/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_HQ_RESIZE_LOAD_CUH
#define CVCUDA_PRIV_HQ_RESIZE_LOAD_CUH

#include <cuda_runtime.h>

#include <type_traits>

namespace cvcuda::priv::hq_resize::detail {

template<bool kPreserveScalarLoads, typename T>
T __forceinline__ __device__ LoadScalarLdg(const T *ptr)
{
    if constexpr (kPreserveScalarLoads && std::is_same_v<T, unsigned char>)
    {
        unsigned int value;
        asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(value) : "l"(ptr));
        return static_cast<unsigned char>(value);
    }
    else if constexpr (kPreserveScalarLoads && std::is_same_v<T, float>)
    {
        float value;
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
        return value;
    }
    else
    {
        return __ldg(ptr);
    }
}

} // namespace cvcuda::priv::hq_resize::detail

#endif

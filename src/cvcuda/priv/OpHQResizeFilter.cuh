/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef CVCUDA_PRIV_HQ_RESIZE_FILTER_CUH
#define CVCUDA_PRIV_HQ_RESIZE_FILTER_CUH

#include "OpHQResizePolicy.hpp"
#include "PerDeviceResource.hpp"

#include "OpHQResizeLoad.cuh"

#include <cuda_runtime.h>
#include <cvcuda/Types.h> // for NVCVInterpolationType, etc.
#include <nvcv/Exception.hpp>
#include <nvcv/util/Assert.h>
#include <nvcv/util/CheckError.hpp>
#include <nvcv/util/Math.hpp>

#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>

/* This file implements ResamplingFiltersFactory.
   The class precomputes the coefficients for the supported filter kinds once
   and stores them in the memory of current device.
   Then, the facotory can be used to create ResamplingFilters
   that interpolates the coefficients for a given support size.*/
namespace cvcuda::priv::hq_resize::filter {

/**
 * @brief Internally supported filters.
 *
 * Triangual is short for Linear + antialias (that requiers precomupting an explicit filter's support)
 */
enum class FilterType : uint8_t
{
    Nearest,
    Linear,
    Triangular,
    Gaussian,
    Cubic,
    Lanczos3,
};

/**
 * @brief Internally supported kinds of filters - all the FilterTypes that
 * require coefficients kept in shared memory are mapped to the same kind:
 * `ShmFilter`.
 *
 */
enum class FilterTypeKind : uint8_t
{
    Nearest,
    Linear,
    ShmFilter,
};

inline FilterTypeKind GetFilterTypeKind(FilterType filterType)
{
    FilterTypeKind filterKind;
    switch (filterType)
    {
    case FilterType::Nearest:
        filterKind = FilterTypeKind::Nearest;
        break;
    case FilterType::Linear:
        filterKind = FilterTypeKind::Linear;
        break;
    default:
        filterKind = FilterTypeKind::ShmFilter;
        break;
    }
    return filterKind;
}

struct FilterMode
{
    FilterType filterType;
    bool       antialias;
};

inline FilterMode GetFilterMode(NVCVInterpolationType interpolation, bool antialias)

{
    FilterType filterType;
    switch (interpolation)
    {
    case NVCV_INTERP_NEAREST:
        filterType = FilterType::Nearest;
        break;
    case NVCV_INTERP_LINEAR:
        filterType = FilterType::Linear;
        break;
    case NVCV_INTERP_CUBIC:
        filterType = FilterType::Cubic;
        break;
    case NVCV_INTERP_LANCZOS:
        filterType = FilterType::Lanczos3;
        break;
    case NVCV_INTERP_GAUSSIAN:
        filterType = FilterType::Gaussian;
        break;
    default:
        throw nvcv::Exception(nvcv::Status::ERROR_NOT_IMPLEMENTED,
                              "The resize operator does not support the selected interpolation method");
    }
    if (antialias && filterType == FilterType::Linear)
    {
        filterType = FilterType::Triangular;
    }
    return {filterType, antialias};
}

inline std::tuple<FilterMode, FilterMode> GetFilterModes(NVCVInterpolationType minInterpolation,
                                                         NVCVInterpolationType magInterpolation, bool antialias)
{
    std::tuple<FilterMode, FilterMode> modes;
    auto &[minFilter, magFilter] = modes;
    minFilter                    = GetFilterMode(minInterpolation, antialias);
    magFilter                    = GetFilterMode(magInterpolation, false);
    return modes;
}

struct ResamplingFilter
{
    float *coeffs;
    int    numCoeffs;
    float  anchor; // support / 2
    float  scale;  // (numCoeffs - 1) / support

    void rescale(float support)
    {
        float old_scale = scale;
        scale           = (numCoeffs - 1) / support;
        anchor          = anchor * old_scale / scale;
    }

    __host__ __device__ int support() const
    {
        return ceilf((numCoeffs - 1) / scale);
    }

    template<bool kPreserveScalarLoads = false>
    __device__ float operator()(float x) const
    {
        if (!(x > -1)) // negative and NaN arguments
            return 0;
        if (x >= numCoeffs)
            return 0;
        int   x0 = floorf(x);
        int   x1 = x0 + 1;
        float d  = x - x0;
        float f0 = x0 < 0 ? 0.0f : detail::LoadScalarLdg<kPreserveScalarLoads>(coeffs + x0);
        float f1 = x1 >= numCoeffs ? 0.0f : detail::LoadScalarLdg<kPreserveScalarLoads>(coeffs + x1);
        return f0 + d * (f1 - f0);
    }
};

static_assert(std::is_pod_v<ResamplingFilter>);

inline float LanczosWindow(float x, float a)
{
    if (fabsf(x) >= a)
        return 0.0f;
    return nvcv::util::sinc(x) * nvcv::util::sinc(x / a);
}

inline float CubicWindow(float x)
{
    x = fabsf(x);
    if (x >= 2)
        return 0;

    float x2 = x * x;
    float x3 = x2 * x;
    if (x > 1)
        return -0.5f * x3 + 2.5f * x2 - 4.0f * x + 2.0f;
    else
        return 1.5f * x3 - 2.5f * x2 + 1.0f;
}

template<typename Function>
inline void InitFilter(ResamplingFilter &filter, Function F)
{
    for (int i = 0; i < filter.numCoeffs; i++) filter.coeffs[i] = F(i);
}

inline void InitTriangularFilter(ResamplingFilter filter)
{
    filter.coeffs[0] = 0;
    filter.coeffs[1] = 1;
    filter.coeffs[2] = 0;
}

inline void InitGaussianFilter(ResamplingFilter filter)
{
    InitFilter(filter,
               [&filter](int i)
               {
                   float x = 4 * (i - (filter.numCoeffs - 1) * 0.5f) / (filter.numCoeffs - 1);
                   return expf(-x * x);
               });
}

inline void InitLanczosFilter(ResamplingFilter filter, float a)
{
    InitFilter(filter,
               [&filter, &a](int i)
               {
                   float x = 2 * a * (i - (filter.numCoeffs - 1) * 0.5f) / (filter.numCoeffs - 1);
                   return LanczosWindow(x, a);
               });
    filter.rescale(6); // rescaling to the minimal allowed support
}

inline void InitCubicFilter(ResamplingFilter filter)
{
    InitFilter(filter,
               [&filter](int i)
               {
                   float x = 4 * (i - (filter.numCoeffs - 1) * 0.5f) / (filter.numCoeffs - 1);
                   return CubicWindow(x);
               });
    filter.rescale(4); // rescaling to the minimal allowed support
}

class ResamplingFiltersFactory
{
public:
    enum FilterIdx
    {
        Idx_Triangular = 0,
        Idx_Gaussian,
        Idx_Lanczos3,
        Idx_Cubic,
        kNumFilters
    };

    static constexpr int kLanczosResolution = 32;
    static constexpr int kLanczosA          = 3;

    static constexpr int kTriangularSize = 3;
    static constexpr int kGaussianSize   = 65;
    static constexpr int kCubicSize      = kCubicFilterCoefficients;
    static constexpr int kLanczosSize    = (2 * kLanczosA * kLanczosResolution + 1);

    static_assert(kCubicSize != kTriangularSize && kCubicSize != kGaussianSize && kCubicSize != kLanczosSize,
                  "The adaptive layout identifies the cubic table by its unique coefficient count");

    static constexpr int kTotalSize = kTriangularSize + kGaussianSize + kCubicSize + kLanczosSize;

    ResamplingFiltersFactory()
        : m_state([](int deviceId) { return std::make_unique<DeviceFilterState>(deviceId); })
    {
    }

    int GetDeviceComputeCapability() const
    {
        return m_state.get().computeCapability;
    }

    int GetDeviceMultiprocessorCount() const
    {
        return m_state.get().multiprocessorCount;
    }

    ResamplingFilter CreateCubic(float radius = 2.0f) const
    {
        auto flt = m_state.get().filters[Idx_Cubic];
        flt.rescale(2.0f * std::max(2.0f, radius));
        return flt;
    }

    ResamplingFilter CreateGaussian(float sigma) const
    {
        auto flt = m_state.get().filters[Idx_Gaussian];
        flt.rescale(std::max(1.0f, static_cast<float>(4 * M_SQRT2) * sigma));
        return flt;
    }

    ResamplingFilter CreateLanczos3(float radius = 3.0f) const
    {
        auto flt = m_state.get().filters[Idx_Lanczos3];
        flt.rescale(2.0f * std::max(3.0f, radius));
        return flt;
    }

    ResamplingFilter CreateTriangular(float radius) const
    {
        auto flt = m_state.get().filters[Idx_Triangular];
        flt.rescale(std::max(1.0f, 2 * radius));
        return flt;
    }

private:
    struct DeviceFilterState
    {
        std::unique_ptr<float, std::function<void(void *)>> filterDataGpu;
        ResamplingFilter                                    filters[kNumFilters];
        int                                                 computeCapability{};
        int                                                 multiprocessorCount{};

        explicit DeviceFilterState(int deviceId)
        {
            int major{};
            int minor{};
            NVCV_CHECK_THROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId));
            NVCV_CHECK_THROW(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, deviceId));
            NVCV_CHECK_THROW(cudaDeviceGetAttribute(&multiprocessorCount, cudaDevAttrMultiProcessorCount, deviceId));
            computeCapability = major * 10 + minor;

            std::unique_ptr<float, std::function<void(void *)>> filterDataPinned;
            {
                float *ptr = nullptr;
                NVCV_CHECK_THROW(cudaMallocHost(&ptr, kTotalSize * sizeof(float)));
                filterDataPinned = {ptr, [](void *ptr)
                                    {
                                        NVCV_CHECK_THROW(cudaFreeHost(ptr));
                                    }};
            }
            {
                float *ptr = nullptr;
                NVCV_CHECK_THROW(cudaMalloc(&ptr, kTotalSize * sizeof(float)));
                filterDataGpu = {ptr, [](void *ptr)
                                 {
                                     NVCV_CHECK_THROW(cudaFree(ptr));
                                 }};
            }
            auto addFilter = [this, &filterDataPinned](FilterIdx filterIdx, int size)
            {
                float *base        = filterIdx == 0 ? filterDataPinned.get()
                                                    : filters[filterIdx - 1].coeffs + filters[filterIdx - 1].numCoeffs;
                filters[filterIdx] = {base, size, 1, (size - 1) * 0.5f};
            };
            addFilter(Idx_Triangular, kTriangularSize);
            InitTriangularFilter(filters[Idx_Triangular]);
            addFilter(Idx_Gaussian, kGaussianSize);
            InitGaussianFilter(filters[Idx_Gaussian]);
            addFilter(Idx_Lanczos3, kLanczosSize);
            InitLanczosFilter(filters[Idx_Lanczos3], kLanczosA);
            addFilter(Idx_Cubic, kCubicSize);
            InitCubicFilter(filters[Idx_Cubic]);

            NVCV_CHECK_THROW(cudaMemcpy(filterDataGpu.get(), filterDataPinned.get(), kTotalSize * sizeof(float),
                                        cudaMemcpyHostToDevice));
            ptrdiff_t diff = filterDataGpu.get() - filterDataPinned.get();
            for (auto &f : filters)
            {
                f.coeffs += diff;
            }
        }
    };

    mutable cvcuda::priv::PerDeviceResource<DeviceFilterState> m_state;
};

inline ResamplingFilter GetResamplingFilter(const ResamplingFiltersFactory &filtersFactory,
                                            const FilterMode &filterMode, const float inSize, const float outSize)
{
    bool antialias = filterMode.antialias && (outSize < inSize);
    switch (filterMode.filterType)
    {
    case FilterType::Linear:
    {
        return filtersFactory.CreateTriangular(1);
    }
    break;
    case FilterType::Triangular:
    {
        const float radius = antialias ? inSize / outSize : 1;
        return filtersFactory.CreateTriangular(radius);
    }
    break;
    case FilterType::Gaussian:
    {
        const float radius = antialias ? inSize / outSize : 1;
        return filtersFactory.CreateGaussian(radius * 0.5f / M_SQRT2);
    }
    break;
    case FilterType::Cubic:
    {
        const float radius = antialias ? (2 * inSize / outSize) : 2;
        return filtersFactory.CreateCubic(radius);
    }
    break;
    case FilterType::Lanczos3:
    {
        const float radius = antialias ? (3 * inSize / outSize) : 3;
        return filtersFactory.CreateLanczos3(radius);
    }
    default: // Nearest neighbour
    {
        return {nullptr, 0, 0, 1};
    }
    }
}

} // namespace cvcuda::priv::hq_resize::filter
#endif // CVCUDA_PRIV_HQ_RESIZE_FILTER_CUH

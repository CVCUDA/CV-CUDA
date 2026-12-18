/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "Nvtx.hpp"
#include "OpElastic.hpp"
#include "TensorAccessValidation.hpp"

#include <cuda_fp16.h>
#include <nvcv/DataType.hpp>
#include <nvcv/Exception.hpp>
#include <nvcv/ImageBatchData.hpp>
#include <nvcv/TensorData.hpp>
#include <nvcv/TensorDataAccess.hpp>
#include <nvcv/TensorLayout.hpp>
#include <nvcv/util/CheckError.hpp>
#include <nvcv/util/Math.hpp>

#include <cstdint>
#include <type_traits>

// Bit-exactness with torchvision depends on every rounding step below, so the math is written with
// explicit _rn intrinsics: nvcc must not contract a mul+add into an FMA (or split an FMA) on its own.
namespace cvcuda::priv {

namespace {

namespace util = nvcv::util;

// Rounds to the grid dtype: float for uint8/float32 images, half for float16 images.
template<bool Half>
__host__ __device__ __forceinline__ float RoundGrid(float v)
{
    if constexpr (Half)
        return __half2float(__float2half_rn(v));
    else
        return v;
}

// torch.linspace((1 - s) / s, (s - 1) / s, s)[i] in the grid dtype. torch evaluates the first half
// from the start and the second half backwards from the end. (1 - s) / s rounded once to float equals
// the double expression rounded to float (and to half) for every s below 2^24; likewise (s - 1) / s.
template<bool Half>
__device__ __forceinline__ float3 MakeDeviceAxis(int s)
{
    const float start = RoundGrid<Half>(__fdiv_rn(static_cast<float>(1 - s), static_cast<float>(s)));
    const float end   = RoundGrid<Half>(__fdiv_rn(static_cast<float>(s - 1), static_cast<float>(s)));
    // torch divides by (steps - 1) cast to the grid dtype, which is inexact in half above 2048.
    const float step = RoundGrid<Half>(
        __fdiv_rn(RoundGrid<Half>(__fsub_rn(end, start)), RoundGrid<Half>(static_cast<float>(s > 1 ? s - 1 : 1))));
    return {start, end, step};
}

template<bool Half>
__device__ __forceinline__ float Linspace(int i, int s, float3 axis)
{
    const float start = axis.x, end = axis.y, step = axis.z;
    const bool  head = i < s / 2;
    const float k    = static_cast<float>(head ? i : s - 1 - i);
    if constexpr (Half)
    {
        const float p = RoundGrid<true>(__fmul_rn(step, RoundGrid<true>(k)));
        return RoundGrid<true>(head ? __fadd_rn(start, p) : __fsub_rn(end, p));
    }
    else
    {
        return head ? __fmaf_rn(step, k, start) : __fmaf_rn(-step, k, end);
    }
}

template<bool Half>
__device__ __forceinline__ float Linspace(int i, int s)
{
    return Linspace<Half>(i, s, MakeDeviceAxis<Half>(s));
}

template<bool Half>
float3 MakeAxis(int s)
{
    const float start = RoundGrid<Half>(static_cast<float>(1 - s) / static_cast<float>(s));
    const float end   = RoundGrid<Half>(static_cast<float>(s - 1) / static_cast<float>(s));
    const float step
        = RoundGrid<Half>(RoundGrid<Half>(end - start) / RoundGrid<Half>(static_cast<float>(s > 1 ? s - 1 : 1)));
    return {start, end, step};
}

// grid_sample's align_corners=False unnormalization, evaluated in float like torch's opmath.
__device__ __forceinline__ float Unnormalize(float g, int s)
{
    return __fmul_rn(__fmaf_rn(__fadd_rn(g, 1.f), static_cast<float>(s), -1.f), 0.5f);
}

template<typename T>
__device__ __forceinline__ float Load(const T *p)
{
    if constexpr (std::is_same_v<T, __half>)
        return __half2float(*p);
    else
        return static_cast<float>(*p);
}

template<typename T>
__device__ __forceinline__ void Store(T *p, float v)
{
    if constexpr (std::is_same_v<T, __half>)
        *p = __float2half_rn(v);
    else if constexpr (std::is_same_v<T, uint8_t>)
        *p = static_cast<uint8_t>(fminf(fmaxf(rintf(v), 0.f), 255.f));
    else
        *p = v;
}

struct DispView
{
    const uint8_t *base;
    int64_t        sampleStride, rowStride, colStride, chStride; // sampleStride is 0 for a shared field
    bool           isHalf;

    __device__ __forceinline__ float2 operator()(int n, int y, int x) const
    {
        const uint8_t *p = base + n * sampleStride + y * rowStride + x * colStride;
        if (isHalf)
            return {__half2float(*reinterpret_cast<const __half *>(p)),
                    __half2float(*reinterpret_cast<const __half *>(p + chStride))};
        return {*reinterpret_cast<const float *>(p), *reinterpret_cast<const float *>(p + chStride)};
    }
};

// Interleaved and planar tensors differ only in their strides.
template<typename T, typename Index = int64_t>
struct TensorView
{
    static constexpr bool Uniform = true;
    uint8_t              *src, *dst;
    Index                 srcStride[4], dstStride[4]; // sample, channel, row, column (bytes)
    int                   width, height;

    __device__ __forceinline__ int2 size(int) const
    {
        return {width, height};
    }

    __host__ __device__ __forceinline__ bool planar() const
    {
        return srcStride[1] > srcStride[3];
    }

    const __device__ __forceinline__ T *in(int n, int c, int y, int x) const
    {
        const Index offset = n * srcStride[0] + c * srcStride[1] + y * srcStride[2] + x * srcStride[3];
        return reinterpret_cast<const T *>(src + offset);
    }

    __device__ __forceinline__ T *out(int n, int c, int y, int x) const
    {
        const Index offset = n * dstStride[0] + c * dstStride[1] + y * dstStride[2] + x * dstStride[3];
        return reinterpret_cast<T *>(dst + offset);
    }
};

template<typename T, bool Planar>
struct VarShapeView
{
    static constexpr bool         Uniform = false;
    const NVCVImageBufferStrided *src, *dst;
    int                           channels;

    __device__ __forceinline__ int2 size(int n) const
    {
        return {src[n].planes[0].width, src[n].planes[0].height};
    }

    __device__ __forceinline__ bool planar() const
    {
        return Planar;
    }

    static __device__ __forceinline__ T *At(const NVCVImageBufferStrided &img, int channels, int c, int y, int x)
    {
        const NVCVImagePlaneStrided &p = img.planes[Planar ? c : 0];
        return reinterpret_cast<T *>(p.basePtr + static_cast<int64_t>(y) * p.rowStride)
             + (Planar ? x : x * channels + c);
    }

    const __device__ __forceinline__ T *in(int n, int c, int y, int x) const
    {
        return At(src[n], channels, c, y, x);
    }

    __device__ __forceinline__ T *out(int n, int c, int y, int x) const
    {
        return At(dst[n], channels, c, y, x);
    }
};

// MultiSample: one thread serves every sample of a tensor sharing one displacement field (grid z is 1).
template<typename T, bool Linear, bool HasFill, int Channels, bool MultiSample, int Pixels, class View>
__global__ void ElasticKernel(View view, DispView disp, float4 fill, float3 xAxis, float3 yAxis, int numSamples)
{
    constexpr bool Half     = std::is_same_v<T, __half>;
    constexpr int  channels = Channels;
    constexpr int  pixels   = Pixels;

    const int  n    = MultiSample ? 0 : blockIdx.z;
    const int2 size = view.size(n);
    const int  y    = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= size.y)
        return;

    const bool sharedAxes = View::Uniform || (!std::is_same_v<T, float> && (!Half || !view.planar()));
    if (!View::Uniform && sharedAxes)
    {
        // Each 32-wide warp shares one image row; broadcast before the lane-varying x bounds check.
        if (threadIdx.x == 0)
        {
            xAxis = MakeDeviceAxis<Half>(size.x);
            yAxis = MakeDeviceAxis<Half>(size.y);
        }
        xAxis.x = __shfl_sync(0xffffffff, xAxis.x, 0);
        xAxis.y = __shfl_sync(0xffffffff, xAxis.y, 0);
        xAxis.z = __shfl_sync(0xffffffff, xAxis.z, 0);
        yAxis.x = __shfl_sync(0xffffffff, yAxis.x, 0);
        yAxis.y = __shfl_sync(0xffffffff, yAxis.y, 0);
        yAxis.z = __shfl_sync(0xffffffff, yAxis.z, 0);
    }

#pragma unroll
    for (int pixel = 0; pixel < pixels; ++pixel)
    {
        const int x = blockIdx.x * blockDim.x * pixels + threadIdx.x + pixel * blockDim.x;
        if (x >= size.x)
            continue;
        const float2 d  = disp(n, y, x);
        const float  lx = sharedAxes ? Linspace<Half>(x, size.x, xAxis) : Linspace<Half>(x, size.x);
        const float  ly = sharedAxes ? Linspace<Half>(y, size.y, yAxis) : Linspace<Half>(y, size.y);
        const float  gx = RoundGrid<Half>(__fadd_rn(lx, RoundGrid<Half>(d.x)));
        const float  gy = RoundGrid<Half>(__fadd_rn(ly, RoundGrid<Half>(d.y)));
        const float  ix = Unnormalize(gx, size.x);
        const float  iy = Unnormalize(gy, size.y);

        const float fills[4] = {fill.x, fill.y, fill.z, fill.w};

        if constexpr (!Linear)
        {
            // torch's nearest rounds half to even; the coverage mask is then exactly 0 or 1.
            const float rx = rintf(ix), ry = rintf(iy);
            const bool  ok = rx >= 0.f && rx < size.x && ry >= 0.f && ry < size.y;
            const int   xi = ok ? static_cast<int>(rx) : 0, yi = ok ? static_cast<int>(ry) : 0;
            auto        sample = [&](int s)
            {
                // Load every channel before storing: src and dst may alias, so interleaved loads and stores
                // would serialize on memory.
                float v[channels];
#pragma unroll
                for (int c = 0; c < channels; ++c) v[c] = ok ? Load(view.in(s, c, yi, xi)) : (HasFill ? fills[c] : 0.f);
#pragma unroll
                for (int c = 0; c < channels; ++c) Store(view.out(s, c, y, x), v[c]);
            };
            if constexpr (MultiSample)
                for (int s = 0; s < numSamples; ++s) sample(s);
            else
                sample(n);
        }
        else
        {
            const float fx = floorf(ix), fy = floorf(iy);
            // Corner coordinates stay in float so far-out samples cannot overflow an int.
            const float xe = fx + 1.f, ys = fy + 1.f;
            const float wx1 = __fsub_rn(ix, fx), wx0 = __fsub_rn(xe, ix);
            const float wy1 = __fsub_rn(iy, fy), wy0 = __fsub_rn(ys, iy);
            const float wnw = __fmul_rn(wx0, wy0), wne = __fmul_rn(wx1, wy0);
            const float wsw = __fmul_rn(wx0, wy1), wse = __fmul_rn(wx1, wy1);

            const bool inW = fx >= 0.f && fx < size.x, inE = xe >= 0.f && xe < size.x;
            const bool inN = fy >= 0.f && fy < size.y, inS = ys >= 0.f && ys < size.y;
            const bool bnw = inW && inN, bne = inE && inN, bsw = inW && inS, bse = inE && inS;
            const int  x0 = static_cast<int>(fminf(fmaxf(fx, -1.f), size.x));
            const int  y0 = static_cast<int>(fminf(fmaxf(fy, -1.f), size.y));

            float m = 0.f;
            if constexpr (HasFill)
            {
                if (bnw)
                    m = __fadd_rn(m, wnw);
                if (bne)
                    m = __fadd_rn(m, wne);
                if (bsw)
                    m = __fadd_rn(m, wsw);
                if (bse)
                    m = __fadd_rn(m, wse);
                m = RoundGrid<Half>(m);
            }

            // Compute one channel from its taps, in grid_sample's order. Out-of-bounds taps are skipped, not added
            // as 0 * w.
            auto blend = [&](int c, float tnw, float tne, float tsw, float tse)
            {
                float a = 0.f;
                if (bnw)
                    a = __fmaf_rn(tnw, wnw, a);
                if (bne)
                    a = __fmaf_rn(tne, wne, a);
                if (bsw)
                    a = __fmaf_rn(tsw, wsw, a);
                if (bse)
                    a = __fmaf_rn(tse, wse, a);
                a = RoundGrid<Half>(a);
                if constexpr (HasFill)
                {
                    const float f = fills[c];
                    a = RoundGrid<Half>(__fadd_rn(RoundGrid<Half>(__fmul_rn(RoundGrid<Half>(__fsub_rn(a, f)), m)), f));
                }
                return a;
            };
            auto tap = [&](bool in, int s, int c, int yy, int xx)
            {
                return in ? Load(view.in(s, c, yy, xx)) : 0.f;
            };
            auto sample = [&](int s)
            {
                if (Channels > 1 && view.planar())
                {
                    // Separate planes: gather every channel's taps before the first store, since src and dst may
                    // alias as far as the compiler knows and a store would otherwise fence the next plane's loads.
                    float v[channels][4];
#pragma unroll
                    for (int c = 0; c < channels; ++c)
                    {
                        v[c][0] = tap(bnw, s, c, y0, x0);
                        v[c][1] = tap(bne, s, c, y0, x0 + 1);
                        v[c][2] = tap(bsw, s, c, y0 + 1, x0);
                        v[c][3] = tap(bse, s, c, y0 + 1, x0 + 1);
                    }
#pragma unroll
                    for (int c = 0; c < channels; ++c)
                        Store(view.out(s, c, y, x), blend(c, v[c][0], v[c][1], v[c][2], v[c][3]));
                }
                else
                {
#pragma unroll
                    for (int c = 0; c < channels; ++c)
                        Store(view.out(s, c, y, x), blend(c, tap(bnw, s, c, y0, x0), tap(bne, s, c, y0, x0 + 1),
                                                          tap(bsw, s, c, y0 + 1, x0), tap(bse, s, c, y0 + 1, x0 + 1)));
                }
            };
            if constexpr (MultiSample)
                for (int s = 0; s < numSamples; ++s) sample(s);
            else
                sample(n);
        }
    }
}

template<typename T, int Channels, class View>
void LaunchChannels(cudaStream_t stream, const View &view, const DispView &disp, int2 maxSize, int numSamples,
                    NVCVInterpolationType interp, bool hasFill, float4 fill)
{
    const float3 xAxis = MakeAxis<std::is_same_v<T, __half>>(maxSize.x);
    const float3 yAxis = MakeAxis<std::is_same_v<T, __half>>(maxSize.y);
    const dim3   block(32, 8);
    // Tensor samples sharing one field can reuse each pixel's coordinates and weights. That pays off where the
    // per-pixel math dominates: bilinear, or nearest on pixels narrower than 4 bytes. Multi-plane tensors already
    // gather C planes per pixel and measured slower with the reuse.
    bool         multiSample = false;
    if constexpr (View::Uniform)
    {
        const bool reuse = interp == NVCV_INTERP_LINEAR || sizeof(T) * Channels < 4;
        multiSample      = reuse && disp.sampleStride == 0 && !(Channels > 1 && view.planar());
    }
    // Four pixels per thread hide gather latency, but only once the grid already fills the GPU; small images
    // (e.g. one 224x224) keep one pixel per thread to stay parallel.
    const int64_t threads = int64_t{maxSize.x} * maxSize.y * (multiSample ? 1 : numSamples);
    const int     pixels  = threads >= (int64_t{1} << 20) ? 4 : 1;
    const dim3    grid(util::DivUp(maxSize.x, static_cast<int>(block.x) * pixels), util::DivUp(maxSize.y, block.y),
                    multiSample ? 1 : numSamples);

    auto launch = [&](auto linear, auto hasFillTag, auto multi)
    {
        constexpr bool L = decltype(linear)::value, F = decltype(hasFillTag)::value, M = decltype(multi)::value;
        if (pixels == 4)
            ElasticKernel<T, L, F, Channels, M, 4>
                <<<grid, block, 0, stream>>>(view, disp, fill, xAxis, yAxis, numSamples);
        else
            ElasticKernel<T, L, F, Channels, M, 1>
                <<<grid, block, 0, stream>>>(view, disp, fill, xAxis, yAxis, numSamples);
    };
    auto withMulti = [&](auto linear, auto hasFillTag)
    {
        if constexpr (View::Uniform)
        {
            if (multiSample)
            {
                launch(linear, hasFillTag, std::true_type{});
                return;
            }
        }
        launch(linear, hasFillTag, std::false_type{});
    };
    auto withFill = [&](auto linear)
    {
        if (hasFill)
            withMulti(linear, std::true_type{});
        else
            withMulti(linear, std::false_type{});
    };
    if (interp == NVCV_INTERP_LINEAR)
        withFill(std::true_type{});
    else
        withFill(std::false_type{});
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<typename T, class View>
void Launch(cudaStream_t stream, const View &view, const DispView &disp, int channels, int2 maxSize, int numSamples,
            NVCVInterpolationType interp, bool hasFill, float4 fill)
{
    if (channels == 1)
        LaunchChannels<T, 1>(stream, view, disp, maxSize, numSamples, interp, hasFill, fill);
    else if (channels == 3)
        LaunchChannels<T, 3>(stream, view, disp, maxSize, numSamples, interp, hasFill, fill);
    else
        LaunchChannels<T, 4>(stream, view, disp, maxSize, numSamples, interp, hasFill, fill);
}

inline void CheckInterp(NVCVInterpolationType interp)
{
    if (interp != NVCV_INTERP_NEAREST && interp != NVCV_INTERP_LINEAR)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Elastic supports only NVCV_INTERP_NEAREST and NVCV_INTERP_LINEAR");
    }
}

inline void CheckChannels(int channels)
{
    if (channels != 1 && channels != 3 && channels != 4)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Elastic supports 1, 3 or 4 channels, got %d",
                              channels);
    }
}

inline void CheckGridZ(int64_t numSamples)
{
    if (numSamples > 65535)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Elastic supports at most 65535 samples per call (CUDA grid-z limit)");
    }
}

// Validates an (N|1, H, W, 2) NHWC F32/F16 displacement field covering `width` x `height`.
inline DispView MakeDispView(const nvcv::Tensor &displacement, int numSamples, int width, int height)
{
    auto data = RequireCudaTensor(displacement, "Displacement");
    if (data->layout() != nvcv::TENSOR_NHWC)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Displacement must have NHWC layout");
    }
    const nvcv::DataType dt = data->dtype();
    if (dt != nvcv::TYPE_F32 && dt != nvcv::TYPE_F16)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Displacement must have F32 or F16 data type");
    }
    const int64_t dn = data->shape(0), dh = data->shape(1), dw = data->shape(2), dc = data->shape(3);
    if (dc != 2 || dh != height || dw != width || (dn != 1 && dn != numSamples))
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Displacement shape must be (1 or %d, %d, %d, 2), got (%ld, %ld, %ld, %ld)", numSamples,
                              height, width, (long)dn, (long)dh, (long)dw, (long)dc);
    }
    return {reinterpret_cast<const uint8_t *>(data->basePtr()),
            dn == 1 ? 0 : data->stride(0),
            data->stride(1),
            data->stride(2),
            data->stride(3),
            dt == nvcv::TYPE_F16};
}

template<class F>
inline void DispatchType(nvcv::DataType planeType, F &&f)
{
    if (planeType == nvcv::TYPE_U8)
        f(uint8_t{});
    else if (planeType == nvcv::TYPE_F16)
        f(__half{});
    else if (planeType == nvcv::TYPE_F32)
        f(float{});
    else
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Elastic supports only U8, F16 and F32 images");
}

// torchvision rounds the fill to the grid dtype before blending.
inline float4 RoundFill(float4 fill, bool isHalf)
{
    if (isHalf)
    {
        fill = {RoundGrid<true>(fill.x), RoundGrid<true>(fill.y), RoundGrid<true>(fill.z), RoundGrid<true>(fill.w)};
    }
    return fill;
}

} // namespace

void Elastic::operator()(cudaStream_t stream, const nvcv::Tensor &in, const nvcv::Tensor &out,
                         const nvcv::Tensor &displacement, NVCVInterpolationType interp, bool hasFill,
                         float4 fill) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Elastic::operator()[Tensor]");
    CheckInterp(interp);

    auto inData  = RequireCudaTensor(in, "Input");
    auto outData = RequireCudaTensor(out, "Output");

    const nvcv::TensorLayout layout = inData->layout();
    if (layout != nvcv::TENSOR_NHWC && layout != nvcv::TENSOR_HWC && layout != nvcv::TENSOR_NCHW
        && layout != nvcv::TENSOR_CHW)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "Input must have HWC, NHWC, CHW or NCHW layout");
    }
    RequireSameLayout(*inData, *outData);
    RequireSameDtype(*inData, *outData);

    const auto  inAccessOpt  = nvcv::TensorDataAccessStridedImagePlanar::Create(*inData);
    const auto  outAccessOpt = nvcv::TensorDataAccessStridedImagePlanar::Create(*outData);
    const auto &inAccess     = RequireImageAccess(inAccessOpt, "Input");
    const auto &outAccess    = RequireImageAccess(outAccessOpt, "Output");
    RequireSameImageShape(inAccess, outAccess);
    CheckChannels(inAccess.numChannels());
    CheckGridZ(inAccess.numSamples());

    const int width = inAccess.numCols(), height = inAccess.numRows(), numSamples = inAccess.numSamples();
    DispView  disp = MakeDispView(displacement, numSamples, width, height);
    if (numSamples == 0 || width == 0 || height == 0)
        return;

    DispatchType(
        inData->dtype(),
        [&](auto tag)
        {
            using T     = decltype(tag);
            auto launch = [&](auto index)
            {
                using Index = decltype(index);
                TensorView<T, Index> view{
                    reinterpret_cast<uint8_t *>(inData->basePtr()),
                    reinterpret_cast<uint8_t *>(outData->basePtr()),
                    { static_cast<Index>(inAccess.sampleStride()),  static_cast<Index>(inAccess.chStride()),
                                                     static_cast<Index>(inAccess.rowStride()),  static_cast<Index>(inAccess.colStride()) },
                    {static_cast<Index>(outAccess.sampleStride()), static_cast<Index>(outAccess.chStride()),
                                                     static_cast<Index>(outAccess.rowStride()), static_cast<Index>(outAccess.colStride())},
                    width,
                    height
                };
                Launch<T>(stream, view, disp, inAccess.numChannels(), {width, height}, numSamples, interp, hasFill,
                          RoundFill(fill, std::is_same_v<T, __half>));
            };
            // HWC/CHW have sampleStride=0, so also bound their full per-image offset.
            auto fits = [](const nvcv::TensorDataStridedCuda &data)
            {
                int64_t remaining = INT32_MAX;
                for (int d = 0; d < data.rank(); ++d)
                {
                    const int64_t stride = data.stride(d), extent = data.shape(d) - 1;
                    if (stride < 0 || stride > INT32_MAX || (extent > 0 && stride > remaining / extent))
                        return false;
                    remaining -= extent * stride;
                }
                return true;
            };
            if (FitsInt32Addressing(inAccess) && FitsInt32Addressing(outAccess) && fits(*inData) && fits(*outData))
                launch(int32_t{});
            else
                launch(int64_t{});
        });
}

void Elastic::operator()(cudaStream_t stream, const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out,
                         const nvcv::Tensor &displacement, NVCVInterpolationType interp, bool hasFill,
                         float4 fill) const
{
    CVCUDA_NVTX_RANGE("cvcuda::Elastic::operator()[ImageBatchVarShape]");
    CheckInterp(interp);

    auto inData  = RequireCudaVarShape(in, stream, "Input");
    auto outData = RequireCudaVarShape(out, stream, "Output");
    RequireUniqueFormat(*inData, "input");
    RequireSameFormat(*inData, *outData);
    RequireSameNumImages(*inData, *outData);
    RequireSameVarShapeImageSizes(in, out);

    const nvcv::ImageFormat fmt       = inData->uniqueFormat();
    const int               numPlanes = fmt.numPlanes();
    const int               channels  = fmt.numChannels();
    CheckChannels(channels);
    if (numPlanes != 1 && numPlanes != channels)
    {
        throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT,
                              "Elastic needs interleaved images or one channel per plane");
    }
    for (int p = 1; p < numPlanes; ++p)
    {
        if (fmt.planeDataType(p) != fmt.planeDataType(0))
        {
            throw nvcv::Exception(nvcv::Status::ERROR_INVALID_ARGUMENT, "All planes must have the same data type");
        }
    }
    const nvcv::DataType planeType = fmt.planeDataType(0).channelType(0);

    const int numImages = inData->numImages();
    CheckGridZ(numImages);
    const nvcv::Size2D maxSize = inData->maxSize();
    DispView           disp    = MakeDispView(displacement, numImages, maxSize.w, maxSize.h);
    if (numImages == 0 || maxSize.w == 0 || maxSize.h == 0)
        return;

    DispatchType(planeType,
                 [&](auto tag)
                 {
                     using T            = decltype(tag);
                     const float4 rfill = RoundFill(fill, std::is_same_v<T, __half>);
                     if (numPlanes > 1)
                         Launch<T>(stream, VarShapeView<T, true>{inData->imageList(), outData->imageList(), channels},
                                   disp, channels, {maxSize.w, maxSize.h}, numImages, interp, hasFill, rfill);
                     else
                         Launch<T>(stream, VarShapeView<T, false>{inData->imageList(), outData->imageList(), channels},
                                   disp, channels, {maxSize.w, maxSize.h}, numImages, interp, hasFill, rfill);
                 });
}

} // namespace cvcuda::priv

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_PRIV_TVRESIZEKERNELS_CUH
#define CVCUDA_PRIV_TVRESIZEKERNELS_CUH

#include <cuda_runtime.h>
#include <nvcv/util/CheckError.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace cvcuda::priv { namespace { namespace tvresize_kf {

// Port of the Kernel Factory compact-store resize: warp coefficients, scaled
// FP32 byte filtering, shared-memory fusion, and a packed two-pass fallback.
// The caller admits contiguous U8 planar storage and provides its workspace.
// All resize arithmetic is FP32 with the reference's round-to-nearest boundaries.
__device__ __forceinline__ uint64_t pack_f32_pair(float a, float b)
{
    uint64_t p;
    asm("mov.b64 %0, {%1,%2};" : "=l"(p) : "f"(a), "f"(b));
    return p;
}

__device__ __forceinline__ float2 unpack_f32_pair(uint64_t p)
{
    float a, b;
    asm("mov.b64 {%0,%1}, %2;" : "=f"(a), "=f"(b) : "l"(p));
    return make_float2(a, b);
}

__device__ __forceinline__ uint64_t pair_fma(uint64_t a, uint64_t b, uint64_t c)
{
    uint64_t d;
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12080
    asm("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
#else
    float2 av = unpack_f32_pair(a), bv = unpack_f32_pair(b), cv = unpack_f32_pair(c);
    d = pack_f32_pair(__fmaf_rn(av.x, bv.x, cv.x), __fmaf_rn(av.y, bv.y, cv.y));
#endif
    return d;
}

struct Axis
{
    float *w;
    int   *first;
    int   *count;
    int    size;
};

__device__ __forceinline__ float cubic(float t)
{
    t = fabsf(t);
    if (t < 1.f)
        return __fmaf_rn(t, __fmul_rn(t, __fmaf_rn(1.5f, t, -2.5f)), 1.f);
    if (t < 2.f)
        return __fmaf_rn(t, __fmaf_rn(t, __fmaf_rn(-.5f, t, 2.5f), -4.f), 2.f);
    return 0.f;
}

template<bool Cubic>
inline int resize_tap_bound(int src, int dst)
{
    // Match the coefficient kernel's FP32 scale when bounding allocation.
    // Clamp before converting to int, so 4*scale cannot overflow conversion.
    float  scale = float(src) / float(dst);
    double bound = (Cubic ? 4.0 : 2.0) * double(std::max(1.f, scale)) + 3.0;
    return int(std::min(double(src), bound));
}

__device__ __forceinline__ uint8_t saturate(float v)
{
    uint32_t u;
    asm("cvt.rni.sat.u8.f32 %0,%1;" : "=r"(u) : "f"(v));
    return uint8_t(u);
}

template<int V>
__global__ void vertical(const float *__restrict__ tmp, uint8_t *__restrict__ out, int sh, int dh, int dw, Axis a)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int ox    = (blockIdx.x * 128 + threadIdx.x) * V;
    int oy    = blockIdx.y;
    int plane = blockIdx.z;
    if (ox >= dw)
        return;
    float        acc[V] = {};
    const float *p      = tmp + (uint64_t(plane) * sh + a.first[oy]) * dw + ox;
    for (int t = 0; t < a.count[oy]; ++t)
    {
        float w = a.w[t * dh + oy];
#pragma unroll
        for (int v = 0; v < V; ++v)
            if (ox + v < dw)
                acc[v] = __fmaf_rn(w, p[uint64_t(t) * dw + v], acc[v]);
    }
    uint8_t *q = out + (uint64_t(plane) * dh + oy) * dw + ox;
#pragma unroll
    for (int v = 0; v < V; ++v)
        if (ox + v < dw)
            q[v] = saturate(acc[v]);
}

template<bool Cubic>
__device__ __forceinline__ float filter_weight(float t)
{
    if constexpr (Cubic)
        return cubic(t);
    else
        return fmaxf(0.f, 1.f - fabsf(t));
}

// Cooperative eight-lane groups prepare a tile's exact coefficients.
// Each lane computes up to four taps; all normalization additions remain serial.
template<bool Cubic>
__device__ __forceinline__ void tile_coeff(int index, int src, int dst, int coordinate, int stride, int lane,
                                           unsigned mask, float *weights, int *first, int *count)
{
    float scale    = __fdiv_rn(float(src), float(dst));
    float center   = __fadd_rn(__fmul_rn(__fadd_rn(float(index), .5f), scale), -.5f);
    int   anchor   = int(floorf(center));
    float fraction = center - float(anchor);
    if (anchor >= src)
    {
        anchor   = src - 1;
        fraction = 0;
    }
    float dilation = fmaxf(1.f, scale);
    float support  = (Cubic ? 2.f : 1.f) * dilation;
    int   lo       = max(0, anchor + int(ceilf(fraction - support)));
    int   hi       = min(src, anchor + int(floorf(fraction + support)) + 1);
    int   nt       = hi - lo;
    float r0       = lane < nt ? filter_weight<Cubic>(__fdiv_rn(float(lo + lane - anchor) - fraction, dilation)) : 0.f;
    float r1
        = lane + 8 < nt ? filter_weight<Cubic>(__fdiv_rn(float(lo + lane + 8 - anchor) - fraction, dilation)) : 0.f;
    float r2
        = lane + 16 < nt ? filter_weight<Cubic>(__fdiv_rn(float(lo + lane + 16 - anchor) - fraction, dilation)) : 0.f;
    float r3
        = lane + 24 < nt ? filter_weight<Cubic>(__fdiv_rn(float(lo + lane + 24 - anchor) - fraction, dilation)) : 0.f;
    float sum = 0;
    for (int t = 0; t < nt; ++t)
    {
        float raw = t < 8 ? r0 : t < 16 ? r1 : t < 24 ? r2 : r3;
        sum       = __fadd_rn(sum, __shfl_sync(mask, raw, t & 7, 8));
    }
    if (lane == 0)
    {
        first[coordinate] = lo;
        count[coordinate] = nt;
    }
    if (lane < nt)
        weights[lane * stride + coordinate] = __fdiv_rn(r0, sum);
    if (lane + 8 < nt)
        weights[(lane + 8) * stride + coordinate] = __fdiv_rn(r1, sum);
    if (lane + 16 < nt)
        weights[(lane + 16) * stride + coordinate] = __fdiv_rn(r2, sum);
    if (lane + 24 < nt)
        weights[(lane + 24) * stride + coordinate] = __fdiv_rn(r3, sum);
}

template<int X, int Y, int R, bool Cubic>
__global__ void small_fused(const uint8_t *__restrict__ x, uint8_t *__restrict__ out, int sh, int sw, int dh, int dw)
{
    __shared__ float wx[32 * X], wy[32 * Y];
    __shared__ int   fx[X], nx[X], fy[Y], ny[Y];
    __shared__ float horizontalTile[R * 4 * X];
    int              ox0 = blockIdx.x * X, oy0 = blockIdx.y * Y;
    int              tid  = threadIdx.y * X + threadIdx.x;
    int              lane = tid & 7, group = tid / 8;
    unsigned         mask = 0xffu << ((tid & 31) & ~7);
    for (int k = group; k < X + Y; k += 16)
    {
        if (k < X)
            tile_coeff<Cubic>(ox0 + k < dw ? ox0 + k : 0, sw, dw, k, X, lane, mask, wx, fx, nx);
        else
            tile_coeff<Cubic>(oy0 + k - X < dh ? oy0 + k - X : 0, sh, dh, k - X, Y, lane, mask, wy, fy, ny);
    }
    __syncthreads();
    int endy  = min(Y, dh - oy0) - 1;
    int first = fy[0], span = fy[endy] + ny[endy] - first;
    int ox = ox0 + threadIdx.x;
    if (ox < dw)
    {
        int begin = fx[threadIdx.x], nt = nx[threadIdx.x];
        for (int base = 0; base < span; base += 4 * (128 / X))
        {
            float          acc[4] = {};
            const uint8_t *p      = x + (uint64_t(blockIdx.z) * sh + first + base) * sw + begin;
            for (int t = 0; t < nt; ++t)
            {
                float w = wx[t * X + threadIdx.x];
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (base + threadIdx.y + r * (128 / X) < span)
                        acc[r] = __fmaf_rn(w, float(p[(threadIdx.y + uint64_t(r) * (128 / X)) * sw + t]), acc[r]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (base + threadIdx.y + r * (128 / X) < span)
                    horizontalTile[(base + threadIdx.y + r * (128 / X)) * X + threadIdx.x] = acc[r];
        }
    }
    __syncthreads();
    if (ox < dw)
    {
        for (int ry = threadIdx.y; ry < Y && oy0 + ry < dh; ry += (128 / X))
        {
            float v     = 0;
            int   begin = fy[ry] - first;
            for (int t = 0; t < ny[ry]; ++t)
                v = __fmaf_rn(wy[t * Y + ry], horizontalTile[(begin + t) * X + threadIdx.x], v);
            out[(uint64_t(blockIdx.z) * dh + oy0 + ry) * dw + ox] = saturate(v);
        }
    }
}

__device__ __forceinline__ float4 add_pixel(float4 a, float4 p, float w)
{
    uint64_t wp = pack_f32_pair(w, w);
    float2   lo = unpack_f32_pair(pair_fma(wp, pack_f32_pair(p.x, p.y), pack_f32_pair(a.x, a.y)));
    float2   hi = unpack_f32_pair(pair_fma(wp, pack_f32_pair(p.z, p.w), pack_f32_pair(a.z, a.w)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint32_t pack_pixel(float4 a)
{
    int      x = __float2int_rn(a.x), y = __float2int_rn(a.y), z = __float2int_rn(a.z), w = __float2int_rn(a.w);
    uint32_t high, out;
    asm("cvt.pack.sat.u8.s32.b32 %0,%1,%2,0;" : "=r"(high) : "r"(w), "r"(z));
    asm("cvt.pack.sat.u8.s32.b32 %0,%1,%2,%3;" : "=r"(out) : "r"(y), "r"(x), "r"(high));
    return out;
}

// Separate the leading, overlapping and trailing source intervals. Both
// output accumulators still consume their source rows in ascending order.
__global__ void vertical_phased(const float *__restrict__ tmp, uint8_t *__restrict__ out, int sh, int dh, int dw,
                                Axis a)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int ox = (blockIdx.x * 128 + threadIdx.x) * 4;
    int oy = blockIdx.y * 2;
    if (ox >= dw)
        return;
    int          lo0 = a.first[oy], end0 = lo0 + a.count[oy];
    int          lo1   = oy + 1 < dh ? a.first[oy + 1] : end0;
    int          end1  = oy + 1 < dh ? lo1 + a.count[oy + 1] : end0;
    const float *plane = tmp + uint64_t(blockIdx.z) * sh * dw + ox;
    float4       v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
    if (!(lo0 <= lo1 && lo1 <= end0 && end0 <= end1))
    {
        for (int sy = lo0; sy < end0; ++sy)
            v0 = add_pixel(v0, *reinterpret_cast<const float4 *>(plane + uint64_t(sy) * dw), a.w[(sy - lo0) * dh + oy]);
        if (oy + 1 < dh)
            for (int sy = lo1; sy < end1; ++sy)
                v1 = add_pixel(v1, *reinterpret_cast<const float4 *>(plane + uint64_t(sy) * dw),
                               a.w[(sy - lo1) * dh + oy + 1]);
    }
    else
    {
#pragma unroll 4
        for (int sy = lo0; sy < lo1; ++sy)
        {
            float4 p = *reinterpret_cast<const float4 *>(plane + uint64_t(sy) * dw);
            v0       = add_pixel(v0, p, a.w[(sy - lo0) * dh + oy]);
        }
#pragma unroll 4
        for (int sy = lo1; sy < end0; ++sy)
        {
            float4 p = *reinterpret_cast<const float4 *>(plane + uint64_t(sy) * dw);
            v0       = add_pixel(v0, p, a.w[(sy - lo0) * dh + oy]);
            v1       = add_pixel(v1, p, a.w[(sy - lo1) * dh + oy + 1]);
        }
#pragma unroll 4
        for (int sy = end0; sy < end1; ++sy)
        {
            float4 p = *reinterpret_cast<const float4 *>(plane + uint64_t(sy) * dw);
            v1       = add_pixel(v1, p, a.w[(sy - lo1) * dh + oy + 1]);
        }
    }
    *reinterpret_cast<uint32_t *>(out + (uint64_t(blockIdx.z) * dh + oy) * dw + ox) = pack_pixel(v0);
    if (oy + 1 < dh)
        *reinterpret_cast<uint32_t *>(out + (uint64_t(blockIdx.z) * dh + oy + 1) * dw + ox) = pack_pixel(v1);
}

// Requires Axis, pair_fma, pack_f32_pair, unpack_f32_pair, saturate.
// Launch block64, grid((dw+511)/512,(dh+1)/2,n*3).
// Dispatch only when dw%8==0, actual out pointer8-aligned, and scratch pointer
//16-aligned. Existing packed/scalar or flat kernels handle other conditions.
// One coefficient is shared over four independent packed FP32 FMA chains.

template<bool First, bool Second>
__device__ __forceinline__ void vertical_eight_phase(const float *plane, int dw, int dh, int oy, Axis a, int lo0,
                                                     int lo1, int start, int stop, uint64_t (&acc0)[4],
                                                     uint64_t (&acc1)[4])
{
    const float *p = plane + uint64_t(start) * dw;
#pragma unroll 1
    for (int sy = start; sy < stop; ++sy, p += dw)
    {
        float4   v0        = *reinterpret_cast<const float4 *>(p);
        float4   v1        = *reinterpret_cast<const float4 *>(p + 4);
        uint64_t pixels[4] = {pack_f32_pair(v0.x, v0.y), pack_f32_pair(v0.z, v0.w), pack_f32_pair(v1.x, v1.y),
                              pack_f32_pair(v1.z, v1.w)};
        uint64_t w0 = 0, w1 = 0;
        if constexpr (First)
        {
            float w = a.w[(sy - lo0) * dh + oy];
            w0      = pack_f32_pair(w, w);
        }
        if constexpr (Second)
        {
            float w = a.w[(sy - lo1) * dh + oy + 1];
            w1      = pack_f32_pair(w, w);
        }
#pragma unroll
        for (int pair = 0; pair < 4; ++pair)
        {
            if constexpr (First)
                acc0[pair] = pair_fma(w0, pixels[pair], acc0[pair]);
            if constexpr (Second)
                acc1[pair] = pair_fma(w1, pixels[pair], acc1[pair]);
        }
    }
}

__device__ __forceinline__ uint64_t vertical_eight_pack(const uint64_t (&acc)[4])
{
    uint64_t result = 0;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
    {
        float2 v = unpack_f32_pair(acc[pair]);
        result |= uint64_t(saturate(v.x)) << (pair * 16);
        result |= uint64_t(saturate(v.y)) << (pair * 16 + 8);
    }
    return result;
}

__global__ void vertical_eight_cols(const float *__restrict__ tmp, uint8_t *__restrict__ out, int sh, int dh, int dw,
                                    Axis a)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int ox = (blockIdx.x * 64 + threadIdx.x) * 8, oy = blockIdx.y * 2;
    if (ox >= dw)
        return;
    int          lo0 = a.first[oy], end0 = lo0 + a.count[oy];
    int          lo1     = oy + 1 < dh ? a.first[oy + 1] : end0;
    int          end1    = oy + 1 < dh ? lo1 + a.count[oy + 1] : end0;
    const float *plane   = tmp + uint64_t(blockIdx.z) * sh * dw + ox;
    uint64_t     acc0[4] = {}, acc1[4] = {};
    if (lo0 <= lo1 && lo1 <= end0 && end0 <= end1)
    {
        vertical_eight_phase<true, false>(plane, dw, dh, oy, a, lo0, lo1, lo0, lo1, acc0, acc1);
        vertical_eight_phase<true, true>(plane, dw, dh, oy, a, lo0, lo1, lo1, end0, acc0, acc1);
        vertical_eight_phase<false, true>(plane, dw, dh, oy, a, lo0, lo1, end0, end1, acc0, acc1);
    }
    else
    {
        // General interval fallback retains each original ascending dot.
        vertical_eight_phase<true, false>(plane, dw, dh, oy, a, lo0, lo1, lo0, end0, acc0, acc1);
        if (oy + 1 < dh)
            vertical_eight_phase<false, true>(plane, dw, dh, oy, a, lo0, lo1, lo1, end1, acc0, acc1);
    }
    *reinterpret_cast<uint64_t *>(out + (uint64_t(blockIdx.z) * dh + oy) * dw + ox) = vertical_eight_pack(acc0);
    if (oy + 1 < dh)
        *reinterpret_cast<uint64_t *>(out + (uint64_t(blockIdx.z) * dh + oy + 1) * dw + ox) = vertical_eight_pack(acc1);
}

// More CTAs for low-parallelism cases; same ascending tap FMAs as the
// paired-row path, with aligned four-byte output stores.
__global__ void vertical_single_pair(const float *__restrict__ tmp, uint8_t *__restrict__ out, int sh, int dh, int dw,
                                     Axis a)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int ox = (blockIdx.x * 128 + threadIdx.x) * 4, oy = blockIdx.y;
    if (ox >= dw)
        return;
    float4       value = make_float4(0, 0, 0, 0);
    const float *p     = tmp + (uint64_t(blockIdx.z) * sh + a.first[oy]) * dw + ox;
#pragma unroll 4
    for (int t = 0; t < a.count[oy]; ++t, p += dw)
        value = add_pixel(value, *reinterpret_cast<const float4 *>(p), a.w[t * dh + oy]);
    *reinterpret_cast<uint32_t *>(out + (uint64_t(blockIdx.z) * dh + oy) * dw + ox) = pack_pixel(value);
}

template<bool Cubic>
__device__ __forceinline__ void axis_taps(int i, int src, int dst, int &lo, int &nt, int &anchor, float &fraction,
                                          float &dilation)
{
    float scale  = __fdiv_rn(float(src), float(dst));
    float center = __fadd_rn(__fmul_rn(__fadd_rn(float(i), .5f), scale), -.5f);
    anchor       = int(floorf(center));
    fraction     = center - float(anchor);
    if (anchor >= src)
    {
        anchor   = src - 1;
        fraction = 0;
    }
    dilation      = fmaxf(1.f, scale);
    float support = (Cubic ? 2.f : 1.f) * dilation;
    lo            = max(0, anchor + int(ceilf(fraction - support)));
    int hi        = min(src, anchor + int(floorf(fraction + support)) + 1);
    nt            = hi - lo;
}

// Raw byte bit patterns represent b*2^(s-149). Slot weights compensate by
// 2^(125-s), keeping horizontal sums at 2^-24 scale with FP32 FMA rounding.
// The fused vertical weights restore the scale; this requires subnormals,
// so these kernels must not be compiled with flush-to-zero or fast math.
__device__ __forceinline__ float slot_scale(int j)
{
    int k = j & 3;
    return __int_as_float((127 + 125 - (k == 1 ? 8 : k == 2 ? 16 : 0)) << 23);
}

// Fused shared horizontal values retain scale2^-24. Exactly rescale each
// vertical coefficient by2^24 so the vertical FMA product is unchanged.
// Normalized triangle and cubic weights stay far below FP32 overflow.
template<bool Cubic>
__global__ void coefficients_window(int sh, int sw, Axis ax, Axis ay, float4 *hq, int *bx, int chunks, bool fused)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    int  c    = blockIdx.x * 4 + threadIdx.x / 32;
    int  lane = threadIdx.x % 32;
    bool h    = c < ax.size;
    Axis a    = h ? ax : ay;
    int  i    = h ? c : c - ax.size;
    if (i >= a.size)
        return;
    int   lo, nt, anchor;
    float fraction, dilation;
    axis_taps<Cubic>(i, h ? sw : sh, a.size, lo, nt, anchor, fraction, dilation);
    if (nt <= 32)
    {
        // Fast path: every tap in one lane; the shuffles are independent of
        // the serial ascending sum, so they pipeline.
        float raw = lane < nt ? filter_weight<Cubic>(__fdiv_rn(float(lo + lane - anchor) - fraction, dilation)) : 0.f;
        float sum = 0;
#pragma unroll
        for (int t = 0; t < 32; ++t)
        {
            float v = __shfl_sync(0xffffffff, raw, t);
            if (t < nt)
                sum = __fadd_rn(sum, v);
        }
        float w = __fdiv_rn(raw, sum);
        if (lane == 0)
        {
            a.first[i] = lo;
            a.count[i] = nt;
        }
        if (lane < nt)
            a.w[uint64_t(lane) * a.size + i] = (!h && fused) ? __fmul_rn(w, 16777216.f) : w;
        if (!h)
            return;
        int B = (chunks == 1 && sw <= a.size) ? min(max(0, anchor - 1), sw - 4) : min(lo, sw - 4 * chunks);
        if (lane == 0)
            bx[i] = B;
        for (int base = 0; base < 4 * chunks; base += 32)
        {
            int   j  = base + lane;
            int   t  = B + j - lo;
            float v  = __shfl_sync(0xffffffff, w, t & 31);
            float ws = (t >= 0 && t < nt) ? __fmul_rn(v, slot_scale(j)) : 0.f;
            if (j < 4 * chunks)
                reinterpret_cast<float *>(hq + uint64_t(j >> 2) * a.size + i)[j & 3] = ws;
        }
        return;
    }
    float sum = 0;
    for (int base = 0; base < nt; base += 32)
    {
        float raw = base + lane < nt
                      ? filter_weight<Cubic>(__fdiv_rn(float(lo + base + lane - anchor) - fraction, dilation))
                      : 0.f;
        int   m   = min(32, nt - base);
        for (int t = 0; t < m; ++t) sum = __fadd_rn(sum, __shfl_sync(0xffffffff, raw, t));
    }
    if (lane == 0)
    {
        a.first[i] = lo;
        a.count[i] = nt;
    }
    for (int base = 0; base < nt; base += 32)
    {
        int t = base + lane;
        if (t < nt)
        {
            float w = __fdiv_rn(filter_weight<Cubic>(__fdiv_rn(float(lo + t - anchor) - fraction, dilation)), sum);
            a.w[uint64_t(t) * a.size + i] = (!h && fused) ? __fmul_rn(w, 16777216.f) : w;
        }
    }
    if (!h)
        return;
    int B = (chunks == 1 && sw <= a.size) ? min(max(0, anchor - 1), sw - 4) : min(lo, sw - 4 * chunks);
    if (lane == 0)
        bx[i] = B;
    for (int base = 0; base < 4 * chunks; base += 32)
    {
        int   j = base + lane;
        int   t = B + j - lo;
        float w = 0.f;
        if (t >= 0 && t < nt)
            w = __fmul_rn(__fdiv_rn(filter_weight<Cubic>(__fdiv_rn(float(lo + t - anchor) - fraction, dilation)), sum),
                          slot_scale(j));
        if (j < 4 * chunks)
            reinterpret_cast<float *>(hq + uint64_t(j >> 2) * a.size + i)[j & 3] = w;
    }
}

// Word loads at the tensor edges: an aligned word may straddle the first or
// last byte of the input; bytes outside [lo,hi) are never paired with a
// nonzero weight, so they are read as zero instead of touching them.
__device__ __forceinline__ uint32_t edge_word(const uint32_t *w, const uint8_t *lo, const uint8_t *hi)
{
    const uint8_t *b = reinterpret_cast<const uint8_t *>(w);
    if (b >= lo && b + 4 <= hi)
        return __ldg(w);
    uint32_t v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        if (b + k >= lo && b + k < hi)
            v |= uint32_t(__ldg(b + k)) << (8 * k);
    return v;
}

// Rows row0+4r (r<R, clamped to rmax) of one output column; results go to
// q[r*4*qs] for r<=rmax. Slot weights come from coefficients_window.
template<int R, int C, bool Edge, bool KeepScaled = false>
__device__ __forceinline__ void h16_body(const uint8_t *__restrict__ x, const uint8_t *xend, float *q, int qs, int sw,
                                         int dw, const float4 *__restrict__ hq, int ox, int rmax, const uint32_t *a,
                                         unsigned shift, int lastoff)
{
    const uint32_t *ar[R];
#pragma unroll
    for (int r = 0; r < R; ++r) ar[r] = a + uint64_t(min(r, rmax)) * sw;
    uint32_t cur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) cur[r] = Edge ? edge_word(ar[r], x, xend) : __ldg(ar[r]);
    uint64_t acc[R / 2];
#pragma unroll
    for (int r = 0; r < R / 2; ++r) acc[r] = 0;
    const float4 *wq = hq + ox;
#pragma unroll
    for (int c = 0; c < C; ++c)
    {
        float4   wa = __ldg(wq + uint64_t(c) * dw);
        uint64_t w0 = pack_f32_pair(wa.x, wa.x), w1 = pack_f32_pair(wa.y, wa.y);
        uint64_t w2 = pack_f32_pair(wa.z, wa.z), w3 = pack_f32_pair(wa.w, wa.w);
        float    b0[R], b1[R], b2[R], b3[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
        {
            uint32_t next = c + 1 < C ? __ldg(ar[r] + c + 1)
                                      : (Edge ? edge_word(ar[r] + lastoff, x, xend) : __ldg(ar[r] + lastoff));
            uint32_t v    = __funnelshift_r(cur[r], next, shift);
            cur[r]        = next;
            b0[r]         = __uint_as_float(v & 0xFFu);
            b1[r]         = __uint_as_float(v & 0xFF00u);
            b2[r]         = __uint_as_float(v & 0xFF0000u);
            b3[r]         = __uint_as_float(v >> 24);
        }
#pragma unroll
        for (int r = 0; r < R / 2; ++r)
        {
            acc[r] = pair_fma(w0, pack_f32_pair(b0[2 * r], b0[2 * r + 1]), acc[r]);
            acc[r] = pair_fma(w1, pack_f32_pair(b1[2 * r], b1[2 * r + 1]), acc[r]);
            acc[r] = pair_fma(w2, pack_f32_pair(b2[2 * r], b2[2 * r + 1]), acc[r]);
            acc[r] = pair_fma(w3, pack_f32_pair(b3[2 * r], b3[2 * r + 1]), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R / 2; ++r)
    {
        float2 f = unpack_f32_pair(acc[r]);
        if (2 * r <= rmax)
        {
            if constexpr (KeepScaled)
                q[(2 * r) * 4 * qs] = f.x;
            else
                q[(2 * r) * 4 * qs] = __fmul_rn(f.x, 16777216.f);
        }
        if (2 * r + 1 <= rmax)
        {
            if constexpr (KeepScaled)
                q[(2 * r + 1) * 4 * qs] = f.y;
            else
                q[(2 * r + 1) * 4 * qs] = __fmul_rn(f.y, 16777216.f);
        }
    }
}

template<int R, int C, bool KeepScaled = false>
__device__ __noinline__ void h16_edge(const uint8_t *x, const uint8_t *xend, float *q, int qs, int sw, int dw,
                                      const float4 *hq, int ox, int rmax, const uint32_t *a, unsigned shift,
                                      int lastoff)
{
    h16_body<R, C, true, KeepScaled>(x, xend, q, qs, sw, dw, hq, ox, rmax, a, shift, lastoff);
}

// One thread: rows rowp, rowp+4*sw, ... of one column (rmax = last valid r).
template<int R, int C, bool KeepScaled = false>
__device__ __forceinline__ void h16_rows(const uint8_t *__restrict__ x, const uint8_t *xend, const uint8_t *rowp, int B,
                                         float *q, int qs, int sw, int dw, const float4 *__restrict__ hq, int ox,
                                         int rmax)
{
    const uint8_t  *p     = rowp + B;
    unsigned        shift = unsigned(reinterpret_cast<uintptr_t>(p) & 3) * 8;
    const uint32_t *a     = reinterpret_cast<const uint32_t *>(p - (shift >> 3));
    int lastw = int((reinterpret_cast<uintptr_t>(rowp + sw - 1) & ~uintptr_t(3)) - reinterpret_cast<uintptr_t>(a)) >> 2;
    int lastoff         = min(C, lastw);
    const uint8_t *tail = reinterpret_cast<const uint8_t *>(a + uint64_t(min(R - 1, rmax)) * sw + lastoff) + 4;
    if (reinterpret_cast<const uint8_t *>(a) < x || tail > xend)
        h16_edge<R, C, KeepScaled>(x, xend, q, qs, sw, dw, hq, ox, rmax, a, shift, lastoff);
    else
        h16_body<R, C, false, KeepScaled>(x, xend, q, qs, sw, dw, hq, ox, rmax, a, shift, lastoff);
}

template<int R, int C>
__global__ void __launch_bounds__(128, 8)
    horizontal_h16(const uint8_t *__restrict__ x, const uint8_t *xend, float *__restrict__ tmp, int sh, int sw, int dw,
                   const int *__restrict__ bx, const float4 *__restrict__ hq)
{
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    int ox   = blockIdx.x * 32 + threadIdx.x;
    int row0 = blockIdx.y * R * 4 + threadIdx.y;
    if (ox >= dw || row0 >= sh)
        return;
    int            rmax = (sh - 1 - row0) >> 2;
    const uint8_t *rowp = x + (uint64_t(blockIdx.z) * sh + row0) * sw;
    h16_rows<R, C>(x, xend, rowp, bx[ox], tmp + (uint64_t(blockIdx.z) * sh + row0) * dw + ox, dw, sw, dw, hq, ox, rmax);
}

// Fused tile: 32 columns x oyPer output rows of one plane. Scaled horizontal
// sums stay in shared memory; rescaled vertical weights preserve the original
// ascending FMA chain. Monotone source intervals bound the shared row span by
// [first[oy0], end[oyEnd-1]).
template<int C>
__global__ void __launch_bounds__(128, 8)
    fused_h16(const uint8_t *__restrict__ x, const uint8_t *xend, uint8_t *__restrict__ out, int sh, int sw, int dh,
              int dw, const int *__restrict__ bx, const float4 *__restrict__ hq, Axis ay, int oyPer, bool vec)
{
    extern __shared__ __align__(16) float hsm[];
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    int ox       = blockIdx.x * 32 + threadIdx.x;
    int oy0      = blockIdx.y * oyPer;
    int oyEnd    = min(dh, oy0 + oyPer);
    int plane    = blockIdx.z;
    int rowStart = ay.first[oy0];
    int span     = ay.first[oyEnd - 1] + ay.count[oyEnd - 1] - rowStart;
    if (ox < dw)
    {
        int            B    = bx[ox];
        const uint8_t *rowp = x + (uint64_t(plane) * sh + rowStart + threadIdx.y) * sw;
        float         *q    = hsm + threadIdx.y * 32 + threadIdx.x;
        int            base = 0;
        for (; base + 4 * 8 <= span; base += 4 * 8)
            h16_rows<8, C, true>(x, xend, rowp + uint64_t(base) * sw, B, q + base * 32, 32, sw, dw, hq, ox, 8 - 1);
        int rem = span - base;
        if (int(threadIdx.y) < rem)
        {
            int            rmax = (rem - 1 - int(threadIdx.y)) >> 2;
            const uint8_t *rp   = rowp + uint64_t(base) * sw;
            if (8 > 4 && rem > 16)
                h16_rows<8, C, true>(x, xend, rp, B, q + base * 32, 32, sw, dw, hq, ox, rmax);
            else if (8 > 2 && rem > 8)
                h16_rows<4, C, true>(x, xend, rp, B, q + base * 32, 32, sw, dw, hq, ox, rmax);
            else
                h16_rows<2, C, true>(x, xend, rp, B, q + base * 32, 32, sw, dw, hq, ox, rmax);
        }
    }
    else
    {
        // The final float4 vertical load includes inactive tile columns.
        for (int r = threadIdx.y; r < span; r += 4) hsm[r * 32 + threadIdx.x] = 0.f;
    }
    __syncthreads();
    // Vertical: four consecutive tile columns per thread, 16 output rows at a time.
    int tid = threadIdx.y * 32 + threadIdx.x;
    int c4  = (tid & 7) * 4;
    int ox4 = blockIdx.x * 32 + c4;
    if (ox4 >= dw)
        return;
    for (int oy = oy0 + (tid >> 3); oy < oyEnd; oy += 16)
    {
        int          lo = ay.first[oy], cnt = ay.count[oy];
        const float *row = hsm + (lo - rowStart) * 32 + c4;
        float4       acc = make_float4(0, 0, 0, 0);
#pragma unroll 4
        for (int t = 0; t < cnt; ++t)
            acc = add_pixel(acc, *reinterpret_cast<const float4 *>(row + t * 32), __ldg(ay.w + t * dh + oy));
        uint8_t *o = out + (uint64_t(plane) * dh + oy) * dw + ox4;
        if (vec)
            *reinterpret_cast<uint32_t *>(o) = pack_pixel(acc);
        else
        {
            o[0] = saturate(acc.x);
            if (ox4 + 1 < dw)
                o[1] = saturate(acc.y);
            if (ox4 + 2 < dw)
                o[2] = saturate(acc.z);
            if (ox4 + 3 < dw)
                o[3] = saturate(acc.w);
        }
    }
}

template<typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args)
{
#if CUDART_VERSION >= 12000
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim            = grid;
    cfg.blockDim           = block;
    cfg.dynamicSmemBytes   = smem;
    cfg.stream             = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs                                          = attr;
    cfg.numAttrs                                       = 1;
    NVCV_CHECK_THROW(cudaLaunchKernelEx(&cfg, kernel, KArgs(args)...));
#else
    kernel<<<grid, block, smem, stream>>>(KArgs(args)...);
#endif
    NVCV_CHECK_THROW(cudaGetLastError());
}

template<int R>
bool launch_h16(int chunks, const uint8_t *x, float *tmp, int planes, int sh, int sw, int dw, const int *bx,
                const float4 *hq, cudaStream_t stream)
{
    dim3           grid((dw + 31) / 32, (sh + R * 4 - 1) / (R * 4), planes), block(32, 4);
    const uint8_t *xend = x + uint64_t(planes) * sh * sw;
    switch (chunks)
    {
    case 1:
        launch_pdl(horizontal_h16<R, 1>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 2:
        launch_pdl(horizontal_h16<R, 2>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 3:
        launch_pdl(horizontal_h16<R, 3>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 4:
        launch_pdl(horizontal_h16<R, 4>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 5:
        launch_pdl(horizontal_h16<R, 5>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 6:
        launch_pdl(horizontal_h16<R, 6>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 7:
        launch_pdl(horizontal_h16<R, 7>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    case 8:
        launch_pdl(horizontal_h16<R, 8>, grid, block, 0, stream, x, xend, tmp, sh, sw, dw, bx, hq);
        return true;
    }
    return false;
}

// Shared-memory rows needed by one fused tile of oyPer output rows, from the
// same tap bound as allocation; clamped to the source height.
template<bool Cubic>
inline int64_t fused_span_bound(int sh, int dh, int oyPer)
{
    double  scale = double(sh) / double(dh);
    int64_t bound = int64_t(std::ceil(double(oyPer - 1) * scale)) + resize_tap_bound<Cubic>(sh, dh) + 4;
    return std::min<int64_t>(int64_t(sh) + 4, bound);
}

// Output rows per fused tile, or 0 when the two-pass path must be used.
template<bool Cubic>
inline int fused_tile_rows(int planes, int sh, int sw, int dh, int dw, int sms)
{
    int  tx = resize_tap_bound<Cubic>(sw, dw), ty = resize_tap_bound<Cubic>(sh, dh);
    int  wchunks = (tx + 3) / 4;
    bool wide    = (uint64_t(tx) + 2) * uint64_t(dw) > uint64_t(INT32_MAX)
             || (uint64_t(ty) + 2) * uint64_t(dh) > uint64_t(INT32_MAX)
             || uint64_t(dw) + uint64_t(dh) > uint64_t(INT32_MAX) - 255 || sh > INT32_MAX / 4 || sw > INT32_MAX / 4;
    if (wide || wchunks > 8 || sw < 4 * wchunks || sh < dh || uint64_t(planes) > 65535 || uint64_t(dh) > 65535
        || (uint64_t(sh) + 31) / 32 > 65535)
        return 0;
    uint64_t tilesX = (uint64_t(dw) + 31) / 32;
    int      oyPer  = 64;
    while (oyPer > 16
           && (uint64_t(fused_span_bound<Cubic>(sh, dh, oyPer)) * 32 * sizeof(float) > 22 * 1024
               || tilesX * ((uint64_t(dh) + oyPer - 1) / oyPer) * planes < uint64_t(sms) * 20))
        oyPer /= 2;
    if (uint64_t(fused_span_bound<Cubic>(sh, dh, oyPer)) * 32 * sizeof(float) > 48 * 1024)
        return 0;
    if ((uint64_t(dh) + oyPer - 1) / oyPer > 65535)
        return 0;
    return oyPer;
}

template<int C, bool Cubic>
static void launch_fused_c(const uint8_t *x, uint8_t *out, int planes, int sh, int sw, int dh, int dw, const int *bx,
                           const float4 *hq, Axis ay, int oyPer, cudaStream_t stream)
{
    const uint8_t *xend = x + uint64_t(planes) * sh * sw;
    size_t         smem = size_t(fused_span_bound<Cubic>(sh, dh, oyPer)) * 32 * sizeof(float);
    bool           vec  = dw % 4 == 0 && (reinterpret_cast<uintptr_t>(out) & 3) == 0;
    launch_pdl(fused_h16<C>, dim3((dw + 31) / 32, (dh + oyPer - 1) / oyPer, planes), dim3(32, 4), smem, stream, x, xend,
               out, sh, sw, dh, dw, bx, hq, ay, oyPer, vec);
}

// Keep workspace requirements unchanged. If the packed coefficient layout does
// not fit the caller's existing allocation, use the original TvResize path.
template<bool Cubic>
static bool TryLaunchFilter(cudaStream_t stream, const uint8_t *x, uint8_t *out, float *scratch, size_t scratchBytes,
                            int planes, int sh, int sw, int dh, int dw, int sms)
{
    if (planes <= 0 || planes > 65535 || sh > INT_MAX / 4 || sw > INT_MAX / 4 || dh > 65535
        || uint64_t(dw) + dh > uint64_t(INT_MAX) - 255 || (uint64_t(sh) + 31) / 32 > 65535)
        return false;
    int tx = resize_tap_bound<Cubic>(sw, dw), ty = resize_tap_bound<Cubic>(sh, dh);
    if (tx > 32 || ty > 32 || (uint64_t(tx) + 2) * dw > uint64_t(INT_MAX)
        || (uint64_t(ty) + 2) * dh > uint64_t(INT_MAX))
        return false;
    double span = std::ceil(3 * (double(sh) / dh) + (Cubic ? 4 : 2) * std::max(1., double(sh) / dh)) + 4;
    if (uint64_t(dh) * dw <= 16384 / (uint64_t(planes)) && span <= 64)
    {
        small_fused<8, 4, 16, Cubic>
            <<<dim3((dw + 7) / 8, (dh + 3) / 4, planes), dim3(8, 16), 0, stream>>>(x, out, sh, sw, dh, dw);
        NVCV_CHECK_THROW(cudaGetLastError());
        return true;
    }
    int chunks = (sw <= dw && sw >= 4) ? 1 : (tx + 3) / 4;
    if (chunks > 8 || sw < 4 * chunks)
        return false;
    int oyPer = fused_tile_rows<Cubic>(planes, sh, sw, dh, dw, sms);
    // The two-pass horizontal kernel uses int offsets across eight rows.
    if (!oyPer && dw > INT_MAX / 28)
        return false;
    uint64_t rows = oyPer ? 0 : uint64_t(planes) * sh;
    uint64_t required
        = rows * dw + (uint64_t(tx) + 2) * dw + (uint64_t(ty) + 2) * dh + uint64_t(chunks) * 8 * dw + 4 + dw;
    if (required > scratchBytes / sizeof(float) || (reinterpret_cast<uintptr_t>(scratch) & 15) != 0)
        return false;
    float *coeff = scratch + rows * dw;
    Axis   ax{coeff, reinterpret_cast<int *>(coeff + uint64_t(tx) * dw),
            reinterpret_cast<int *>(coeff + (uint64_t(tx) + 1) * dw), dw};
    coeff += (uint64_t(tx) + 2) * dw;
    Axis    ay{coeff, reinterpret_cast<int *>(coeff + uint64_t(ty) * dh),
            reinterpret_cast<int *>(coeff + (uint64_t(ty) + 1) * dh), dh};
    float4 *hq = reinterpret_cast<float4 *>((reinterpret_cast<uintptr_t>(coeff + (uint64_t(ty) + 2) * dh) + 15)
                                            & ~uintptr_t(15));
    int    *bx = reinterpret_cast<int *>(hq + uint64_t(chunks) * 2 * dw);
    coefficients_window<Cubic><<<(dw + dh + 3) / 4, 128, 0, stream>>>(sh, sw, ax, ay, hq, bx, chunks, oyPer != 0);
    NVCV_CHECK_THROW(cudaGetLastError());
    if (oyPer)
    {
        switch (chunks)
        {
        case 1:
            launch_fused_c<1, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 2:
            launch_fused_c<2, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 3:
            launch_fused_c<3, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 4:
            launch_fused_c<4, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 5:
            launch_fused_c<5, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 6:
            launch_fused_c<6, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 7:
            launch_fused_c<7, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        case 8:
            launch_fused_c<8, Cubic>(x, out, planes, sh, sw, dh, dw, bx, hq, ay, oyPer, stream);
            break;
        }
        return true;
    }
    launch_h16<8>(chunks, x, scratch, planes, sh, sw, dw, bx, hq, stream);
    uint64_t vertical_ctas = ((uint64_t(dw) + 511) / 512) * ((uint64_t(dh) + 1) / 2) * uint64_t(planes);
    if (vertical_ctas < uint64_t(sms) * 8 && dw % 4 == 0 && (reinterpret_cast<uintptr_t>(out) & 3) == 0)
        launch_pdl(vertical_single_pair, dim3((dw + 511) / 512, dh, planes), dim3(128), 0, stream, scratch, out, sh, dh,
                   dw, ay);
    else if (dw % 8 == 0 && (reinterpret_cast<uintptr_t>(out) & 7) == 0)
        launch_pdl(vertical_eight_cols, dim3((dw + 511) / 512, (dh + 1) / 2, planes), dim3(64), 0, stream, scratch, out,
                   sh, dh, dw, ay);
    else if (dw % 4 == 0 && (reinterpret_cast<uintptr_t>(out) & 3) == 0)
        launch_pdl(vertical_phased, dim3((dw + 511) / 512, (dh + 1) / 2, planes), dim3(128), 0, stream, scratch, out,
                   sh, dh, dw, ay);
    else
        launch_pdl(vertical<4>, dim3((dw + 511) / 512, dh, planes), dim3(128), 0, stream, scratch, out, sh, dh, dw, ay);
    return true;
}

static bool TryLaunch(cudaStream_t stream, const uint8_t *x, uint8_t *out, float *scratch, size_t scratchBytes,
                      int planes, int sh, int sw, int dh, int dw, int sms, bool cubic)
{
    if (cubic)
        return TryLaunchFilter<true>(stream, x, out, scratch, scratchBytes, planes, sh, sw, dh, dw, sms);
    return TryLaunchFilter<false>(stream, x, out, scratch, scratchBytes, planes, sh, sw, dh, dw, sms);
}

}}} // namespace cvcuda::priv::tvresize_kf

#endif // CVCUDA_PRIV_TVRESIZEKERNELS_CUH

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

#include "Definitions.hpp"

#include <common/TensorDataUtils.hpp>
#include <common/ValueTests.hpp>
#include <cuda_fp16.h>
#include <cvcuda/OpElastic.hpp>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorDataAccess.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace test = nvcv::test;

// This file is compiled with -ffp-contract=off (see CMakeLists.txt): the gold spells out every fused
// multiply-add with std::fma, and every other operation must round on its own as torch's kernels do.

namespace {

enum class Kind
{
    U8,
    F16,
    F32
};

Kind KindOf(nvcv::ImageFormat fmt)
{
    const nvcv::DataType t = fmt.planeDataType(0).channelType(0);
    if (t == nvcv::TYPE_U8)
        return Kind::U8;
    return t == nvcv::TYPE_F16 ? Kind::F16 : Kind::F32;
}

int ElemSize(Kind k)
{
    if (k == Kind::U8)
        return 1;
    return k == Kind::F16 ? 2 : 4;
}

float ToHalf(float v)
{
    return __half2float(__float2half_rn(v));
}

// Host image: HWC values, exactly representable in the image dtype.
struct HostImage
{
    int                W;
    int                H;
    int                C;
    std::vector<float> v;

    float &at(int y, int x, int c)
    {
        return v[(static_cast<size_t>(y) * W + x) * C + c];
    }

    float at(int y, int x, int c) const
    {
        return v[(static_cast<size_t>(y) * W + x) * C + c];
    }
};

HostImage RandomImage(int W, int H, int C, Kind k,
                      std::mt19937 &rng) // NOSONAR: deterministic test data, not security-sensitive.
{
    HostImage                             img{W, H, C, std::vector<float>(static_cast<size_t>(W) * H * C)};
    std::uniform_int_distribution         u8(0, 255);
    std::uniform_real_distribution<float> uf(-0.25f, 1.25f);
    for (float &x : img.v)
    {
        if (k == Kind::U8)
            x = static_cast<float>(u8(rng));
        else
            x = k == Kind::F16 ? ToHalf(uf(rng)) : uf(rng);
    }
    return img;
}

// (H, W, 2) displacement window of an (Hd, Wd, 2) field.
struct HostDisp
{
    int                W;
    int                H;
    std::vector<float> v;

    float at(int y, int x, int c) const
    {
        return v[(static_cast<size_t>(y) * W + x) * 2 + c];
    }
};

HostDisp RandomDisp(int W, int H, float scale, bool asHalf,
                    std::mt19937 &rng) // NOSONAR: deterministic test data, not security-sensitive.
{
    HostDisp                              d{W, H, std::vector<float>(static_cast<size_t>(W) * H * 2)};
    std::uniform_real_distribution<float> u(-scale, scale);
    for (float &x : d.v) x = asHalf ? ToHalf(u(rng)) : u(rng);
    return d;
}

HostDisp DispWindow(const HostDisp &f, int W, int H)
{
    HostDisp win{W, H, {}};
    for (size_t i = 0; i < static_cast<size_t>(H) * W * 2; ++i)
    {
        const auto c = static_cast<int>(i % 2);
        const auto x = static_cast<int>((i / 2) % W);
        const auto y = static_cast<int>(i / (2 * W));
        win.v.push_back(f.at(y, x, c));
    }
    return win;
}

// ---------------------------------------------------------------------------------------------------
// CPU gold reference, written from torchvision's elastic_image + torch's CUDA linspace and
// grid_sampler_2d (align_corners=False, padding_mode="zeros"). The grid dtype is the image dtype for
// float images and float32 for uint8.

float Round(float v, bool half)
{
    return half ? ToHalf(v) : v;
}

// torch.linspace(start, end, s) in the grid dtype: start/end are rounded from double, the step is
// (end - start) / (s - 1) in the grid dtype, and the second half counts back from the end.
float GoldLinspace(int i, int s, bool half)
{
    const auto  ds    = static_cast<double>(s);
    const float start = half ? __half2float(__double2half((1.0 - ds) / ds)) : static_cast<float>((1.0 - ds) / ds);
    const float end   = half ? __half2float(__double2half((ds - 1.0) / ds)) : static_cast<float>((ds - 1.0) / ds);
    const float step  = Round(Round(end - start, half) / Round(static_cast<float>(s > 1 ? s - 1 : 1), half), half);
    if (half)
    {
        if (i < s / 2)
            return ToHalf(start + ToHalf(step * ToHalf(static_cast<float>(i))));
        return ToHalf(end - ToHalf(step * ToHalf(static_cast<float>(s - 1 - i))));
    }
    if (i < s / 2)
        return std::fma(step, static_cast<float>(i), start);
    return std::fma(-step, static_cast<float>(s - 1 - i), end);
}

float GoldStore(float v, Kind k)
{
    if (k == Kind::U8)
        return std::fmin(std::fmax(std::nearbyint(v), 0.f), 255.f);
    return k == Kind::F16 ? ToHalf(v) : v;
}

// Taps (x, y, weight), in the order grid_sampler_2d visits them.
struct Tap
{
    long  x;
    long  y;
    float w;
};

std::vector<Tap> GoldTaps(float ix, float iy, bool linear)
{
    if (linear)
    {
        const float      x0   = std::floor(ix);
        const float      y0   = std::floor(iy);
        const float      x1   = x0 + 1;
        const float      y1   = y0 + 1;
        std::vector<Tap> taps = {
            {(long)x0, (long)y0, (x1 - ix) * (y1 - iy)},
            {(long)x1, (long)y0, (ix - x0) * (y1 - iy)},
            {(long)x0, (long)y1, (x1 - ix) * (iy - y0)},
            {(long)x1, (long)y1, (ix - x0) * (iy - y0)}
        };
        // Coordinates far outside the image are not representable as long; they are out of bounds anyway.
        if (std::fabs(ix) > 1e9f || std::fabs(iy) > 1e9f)
            taps.clear();
        return taps;
    }
    const float rx = std::nearbyint(ix);
    if (const float ry = std::nearbyint(iy); std::fabs(rx) < 1e9f && std::fabs(ry) < 1e9f)
        return {
            {(long)rx, (long)ry, 1.f}
        };
    return {};
}

bool Inside(const Tap &t, const HostImage &src)
{
    return t.x >= 0 && t.x < src.W && t.y >= 0 && t.y < src.H;
}

float GoldSample(const HostImage &src, const std::vector<Tap> &taps, int c, Kind k, bool linear, bool hasFill,
                 float fill, float mask)
{
    const bool half = k == Kind::F16;
    float      a    = 0.f;
    for (const Tap &t : taps)
        if (Inside(t, src))
            a = linear ? std::fma(src.at(static_cast<int>(t.y), static_cast<int>(t.x), c), t.w, a)
                       : src.at(static_cast<int>(t.y), static_cast<int>(t.x), c);
    a = Round(a, half);
    if (hasFill)
    {
        if (linear)
            a = Round(Round(Round(a - fill, half) * mask, half) + fill, half);
        else
            a = mask < 0.5f ? fill : a;
    }
    return GoldStore(a, k);
}

HostImage GoldElastic(const HostImage &src, const HostDisp &disp, Kind k, bool linear, bool hasFill, float4 fill4)
{
    const bool           half = k == Kind::F16;
    const int            W    = src.W;
    const int            H    = src.H;
    const int            C    = src.C;
    const std::array     rawFill{fill4.x, fill4.y, fill4.z, fill4.w};
    std::array<float, 4> fill;
    for (int c = 0; c < 4; ++c) fill[c] = Round(rawFill[c], half);

    HostImage out{W, H, C, std::vector<float>(src.v.size())};
    for (size_t pixel = 0; pixel < static_cast<size_t>(W) * H; ++pixel)
    {
        const auto             x    = static_cast<int>(pixel % W);
        const auto             y    = static_cast<int>(pixel / W);
        const float            gx   = Round(GoldLinspace(x, W, half) + Round(disp.at(y, x, 0), half), half);
        const float            gy   = Round(GoldLinspace(y, H, half) + Round(disp.at(y, x, 1), half), half);
        const float            ix   = std::fma(gx + 1.f, static_cast<float>(W), -1.f) * 0.5f;
        const float            iy   = std::fma(gy + 1.f, static_cast<float>(H), -1.f) * 0.5f;
        const std::vector<Tap> taps = GoldTaps(ix, iy, linear);

        float mask = 0.f;
        for (const Tap &t : taps)
            if (Inside(t, src))
                mask = std::fma(1.f, t.w, mask);
        mask = Round(mask, half);

        for (int c = 0; c < C; ++c) out.at(y, x, c) = GoldSample(src, taps, c, k, linear, hasFill, fill[c], mask);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------
// Device transfer helpers.

void PutElem(uint8_t *p, float v, Kind k)
{
    if (k == Kind::U8)
        *p = static_cast<uint8_t>(v);
    else if (k == Kind::F16)
    {
        __half h = __float2half_rn(v);
        std::memcpy(p, &h, 2);
    }
    else
        std::memcpy(p, &v, 4);
}

float GetElem(const uint8_t *p, Kind k)
{
    if (k == Kind::U8)
        return *p;
    if (k == Kind::F16)
    {
        __half h;
        std::memcpy(&h, p, 2);
        return __half2float(h);
    }
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

struct TensorStrides
{
    int64_t n;
    int64_t c;
    int64_t y;
    int64_t x;
    int64_t bytes;
};

TensorStrides StridesOf(const nvcv::Tensor &t)
{
    auto data = t.exportData<nvcv::TensorDataStridedCuda>();
    auto acc  = nvcv::TensorDataAccessStridedImagePlanar::Create(*data);
    return {acc->sampleStride(), acc->chStride(), acc->rowStride(), acc->colStride(), data->stride(0) * data->shape(0)};
}

void Upload(const nvcv::Tensor &t, const std::vector<HostImage> &imgs, Kind k)
{
    const TensorStrides  s = StridesOf(t);
    std::vector<uint8_t> buf(s.bytes);
    for (size_t n = 0; n < imgs.size(); ++n)
    {
        const HostImage &img = imgs[n];
        for (size_t i = 0; i < img.v.size(); ++i)
        {
            const auto c = static_cast<int>(i % img.C);
            const auto x = static_cast<int>((i / img.C) % img.W);
            const auto y = static_cast<int>(i / (img.C * img.W));
            PutElem(&buf[n * s.n + c * s.c + y * s.y + x * s.x], img.v[i], k);
        }
    }
    ASSERT_EQ(cudaSuccess, cudaMemcpy(t.exportData<nvcv::TensorDataStridedCuda>()->basePtr(), buf.data(), s.bytes,
                                      cudaMemcpyHostToDevice));
}

// Zeroes a whole output tensor so the full-buffer download below never reads row padding the op leaves unwritten.
nvcv::Tensor Zeroed(nvcv::Tensor t)
{
    const TensorStrides s = StridesOf(t);
    EXPECT_EQ(cudaSuccess, cudaMemset(t.exportData<nvcv::TensorDataStridedCuda>()->basePtr(), 0, s.bytes));
    return t;
}

std::vector<HostImage> Download(const nvcv::Tensor &t, int N, int W, int H, int C, Kind k)
{
    const TensorStrides  s = StridesOf(t);
    std::vector<uint8_t> buf(s.bytes);
    EXPECT_EQ(cudaSuccess, cudaMemcpy(buf.data(), t.exportData<nvcv::TensorDataStridedCuda>()->basePtr(), s.bytes,
                                      cudaMemcpyDeviceToHost));
    std::vector<HostImage> out(N, HostImage{W, H, C, std::vector<float>(static_cast<size_t>(W) * H * C)});
    for (int n = 0; n < N; ++n)
    {
        for (size_t i = 0; i < out[n].v.size(); ++i)
        {
            const auto c = static_cast<int>(i % C);
            const auto x = static_cast<int>((i / C) % W);
            const auto y = static_cast<int>(i / (C * W));
            out[n].v[i]  = GetElem(&buf[n * s.n + c * s.c + y * s.y + x * s.x], k);
        }
    }
    return out;
}

// (numSamples, Hd, Wd, 2) NHWC displacement tensor; sample n holds disps[n] in its top-left corner.
nvcv::Tensor MakeDispTensor(const std::vector<HostDisp> &disps, int Wd, int Hd, bool asHalf)
{
    const auto   N = static_cast<int>(disps.size());
    nvcv::Tensor t(
        nvcv::TensorShape{
            {N, Hd, Wd, 2},
            "NHWC"
    },
        asHalf ? nvcv::TYPE_F16 : nvcv::TYPE_F32);
    auto                 data = t.exportData<nvcv::TensorDataStridedCuda>();
    std::vector<uint8_t> buf(data->stride(0) * N, 0);
    const Kind           k = asHalf ? Kind::F16 : Kind::F32;
    for (int n = 0; n < N; ++n)
    {
        for (size_t i = 0; i < disps[n].v.size(); ++i)
        {
            const auto c = static_cast<int>(i % 2);
            const auto x = static_cast<int>((i / 2) % disps[n].W);
            const auto y = static_cast<int>(i / (2 * disps[n].W));
            PutElem(&buf[n * data->stride(0) + y * data->stride(1) + x * data->stride(2) + c * data->stride(3)],
                    disps[n].v[i], k);
        }
    }
    EXPECT_EQ(cudaSuccess, cudaMemcpy(data->basePtr(), buf.data(), buf.size(), cudaMemcpyHostToDevice));
    return t;
}

void UploadImage(const nvcv::Image &img, const HostImage &h, Kind k, bool planar)
{
    auto data = img.exportData<nvcv::ImageDataStridedCuda>();
    ASSERT_TRUE(data);
    const int es = ElemSize(k);
    for (int p = 0; p < data->numPlanes(); ++p)
    {
        const auto          &pl = data->plane(p);
        std::vector<uint8_t> buf(static_cast<size_t>(pl.rowStride) * pl.height);
        for (size_t i = 0; i < h.v.size(); ++i)
        {
            const auto c = static_cast<int>(i % h.C);
            const auto x = static_cast<int>((i / h.C) % h.W);
            const auto y = static_cast<int>(i / (h.C * h.W));
            if (planar && c != p)
                continue;
            PutElem(&buf[y * pl.rowStride + (planar ? x : x * h.C + c) * es], h.v[i], k);
        }
        ASSERT_EQ(cudaSuccess, cudaMemcpy(pl.basePtr, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    }
}

// Zeroes every plane so the full-plane download never reads row padding the op leaves unwritten.
nvcv::Image ZeroedImage(nvcv::Size2D size, nvcv::ImageFormat fmt)
{
    nvcv::Image img(size, fmt);
    auto        data = img.exportData<nvcv::ImageDataStridedCuda>();
    for (int p = 0; p < data->numPlanes(); ++p)
        EXPECT_EQ(cudaSuccess, cudaMemset(data->plane(p).basePtr, 0,
                                          static_cast<size_t>(data->plane(p).rowStride) * data->plane(p).height));
    return img;
}

HostImage DownloadImage(const nvcv::Image &img, int C, Kind k, bool planar)
{
    auto      data = img.exportData<nvcv::ImageDataStridedCuda>();
    const int es   = ElemSize(k);
    HostImage h{img.size().w, img.size().h, C,
                std::vector<float>(static_cast<size_t>(img.size().w) * img.size().h * C)};
    for (int p = 0; p < data->numPlanes(); ++p)
    {
        const auto          &pl = data->plane(p);
        std::vector<uint8_t> buf(static_cast<size_t>(pl.rowStride) * pl.height);
        EXPECT_EQ(cudaSuccess, cudaMemcpy(buf.data(), pl.basePtr, buf.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h.v.size(); ++i)
        {
            const auto c = static_cast<int>(i % C);
            const auto x = static_cast<int>((i / C) % h.W);
            const auto y = static_cast<int>(i / (C * h.W));
            if (planar && c != p)
                continue;
            h.v[i] = GetElem(&buf[y * pl.rowStride + (planar ? x : x * C + c) * es], k);
        }
    }
    return h;
}

void ExpectSame(const HostImage &gold, const HostImage &test, const char *what, int n)
{
    size_t mismatches = 0;
    size_t first      = 0;
    for (size_t i = 0; i < gold.v.size(); ++i)
    {
        if (gold.v[i] == test.v[i])
            continue;
        if (mismatches == 0)
            first = i;
        ++mismatches;
    }
    EXPECT_EQ(mismatches, 0u) << what << " sample " << n << ": first mismatch at element " << first << " gold "
                              << gold.v[first] << " got " << test.v[first];
}

constexpr float4 kFill{7.25f, 0.5f, 200.f, -1.f};

} // namespace

// ---------------------------------------------------------------------------------------------------
// Tensor: every declared dtype x channel x layout, both interpolations, fill on/off, shared and
// per-sample displacement, displacement scales from sub-pixel to mostly out of bounds.

// clang-format off
NVCV_TEST_SUITE_P(OpElastic, test::ValueList<int, int, int, nvcv::ImageFormat, float, bool>
{
    //  W,   H,  N,            format, dispScale, perSampleDisp
    {  23,  17,  1, nvcv::FMT_U8,           0.1f,  false},
    {  64,  33,  3, nvcv::FMT_RGB8,         0.6f,  true},
    {  31,  40,  2, nvcv::FMT_RGB8p,        0.1f,  false},
    {  19,  21,  2, nvcv::FMT_RGBA8,        6.0f,  true},
    {  20,  21,  1, nvcv::FMT_RGBA8p,       0.6f,  false},
    {  37,  29,  2, nvcv::FMT_F16,          0.6f,  false},
    {  50,  12,  2, nvcv::FMT_RGBf16,       0.1f,  true},
    {  12,  50,  1, nvcv::FMT_RGBf16p,      6.0f,  false},
    {  33,  33,  2, nvcv::FMT_RGBAf16,      0.6f,  false},
    {  16,  15,  2, nvcv::FMT_RGBAf16p,     0.1f,  true},
    {  29,  37,  2, nvcv::FMT_F32,          6.0f,  true},
    {  45,  27,  1, nvcv::FMT_RGBf32,       0.6f,  false},
    {  27,  45,  3, nvcv::FMT_RGBf32p,      0.1f,  true},
    {  41,  23,  2, nvcv::FMT_RGBAf32,      0.1f,  false},
    {  23,  41,  2, nvcv::FMT_RGBAf32p,     0.6f,  false},
    {   1,   1,  2, nvcv::FMT_RGB8,         0.6f,  true},
    {   1,  13,  1, nvcv::FMT_F32,          0.6f,  false},
    {1023, 767,  1, nvcv::FMT_RGBf16,       0.1f,  false},
    {2501,   3,  1, nvcv::FMT_F16,          0.1f,  false},
    // Exceed the four-pixels/thread threshold, including shared-field reuse and planar dispatch.
    {1025,1025,  2, nvcv::FMT_RGB8,         0.1f,  false},
    {1025,1025,  2, nvcv::FMT_RGBf16,       0.1f,  true},
    {1025,1025,  2, nvcv::FMT_RGBf32p,      0.1f,  false},
});

// clang-format on

TEST_P(OpElastic, tensor_correct_output)
{
    const int               W         = GetParamValue<0>();
    const int               H         = GetParamValue<1>();
    const int               N         = GetParamValue<2>();
    const nvcv::ImageFormat fmt       = GetParamValue<3>();
    const float             scale     = GetParamValue<4>();
    const bool              perSample = GetParamValue<5>();
    const Kind              k         = KindOf(fmt);
    const int               C         = fmt.numChannels();

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));

    std::mt19937           rng(W * 131 + H * 7 + N); // NOSONAR: deterministic test data, not security-sensitive.
    std::vector<HostImage> src;
    for (int n = 0; n < N; ++n) src.push_back(RandomImage(W, H, C, k, rng));
    std::vector<HostDisp> disps;
    for (int n = 0; n < (perSample ? N : 1); ++n) disps.push_back(RandomDisp(W, H, scale, false, rng));

    nvcv::Tensor in   = nvcv::util::CreateTensor(N, W, H, fmt);
    nvcv::Tensor out  = Zeroed(nvcv::util::CreateTensor(N, W, H, fmt));
    nvcv::Tensor disp = MakeDispTensor(disps, W, H, false);
    Upload(in, src, k);

    cvcuda::Elastic op;
    for (NVCVInterpolationType interp : {NVCV_INTERP_NEAREST, NVCV_INTERP_LINEAR})
    {
        for (bool hasFill : {false, true})
        {
            ASSERT_NO_THROW(op(stream, in, out, disp, interp, hasFill, kFill));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
            auto got = Download(out, N, W, H, C, k);
            for (int n = 0; n < N; ++n)
            {
                SCOPED_TRACE(testing::Message() << "interp=" << interp << " fill=" << hasFill);
                ExpectSame(
                    GoldElastic(src[n], disps[perSample ? n : 0], k, interp == NVCV_INTERP_LINEAR, hasFill, kFill),
                    got[n], "tensor", n);
            }
        }
    }
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

// A float16 field is widened exactly, so it must match the float32 field holding the same values.
TEST(OpElastic, tensor_f16_displacement_correct_output)
{
    const int              W = 35;
    const int              H = 26;
    const int              N = 2;
    const int              C = 3;
    std::mt19937           rng(5); // NOSONAR: deterministic test data, not security-sensitive.
    std::vector<HostImage> src{RandomImage(W, H, C, Kind::F32, rng), RandomImage(W, H, C, Kind::F32, rng)};
    std::vector<HostDisp>  disps{RandomDisp(W, H, 0.6f, true, rng)};

    nvcv::Tensor in  = nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGBf32);
    nvcv::Tensor out = Zeroed(nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGBf32));
    Upload(in, src, Kind::F32);

    cvcuda::Elastic op;
    ASSERT_NO_THROW(op(nullptr, in, out, MakeDispTensor(disps, W, H, true), NVCV_INTERP_LINEAR, true, kFill));
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    auto got = Download(out, N, W, H, C, Kind::F32);
    for (int n = 0; n < N; ++n)
        ExpectSame(GoldElastic(src[n], disps[0], Kind::F32, true, true, kFill), got[n], "f16 displacement", n);
}

// ---------------------------------------------------------------------------------------------------
// ImageBatchVarShape: images of different sizes, each on its own grid, reading the top-left window of
// an (N, maxH, maxW, 2) field.

class OpElasticVarShape : public ::testing::TestWithParam<std::tuple<nvcv::ImageFormat, bool>>
{
};

TEST_P(OpElasticVarShape, varshape_correct_output)
{
    const nvcv::ImageFormat fmt       = std::get<0>(GetParam());
    const bool              perSample = std::get<1>(GetParam());
    const Kind              k         = KindOf(fmt);
    const int               C         = fmt.numChannels();
    const bool              planar    = fmt.numPlanes() > 1;
    const std::vector<int2> sizes{
        {  37,   21},
        {   8,   40},
        {  64,   64},
        {   1,    1},
        {2501,    3},
        {1025, 1025}
    };
    const auto N  = static_cast<int>(sizes.size());
    const int  Wd = 2501;
    const int  Hd = 1025;

    std::mt19937             rng(11); // NOSONAR: deterministic test data, not security-sensitive.
    std::vector<HostImage>   src;
    std::vector<nvcv::Image> inImgs;
    std::vector<nvcv::Image> outImgs;
    for (const int2 &s : sizes)
    {
        src.push_back(RandomImage(s.x, s.y, C, k, rng));
        inImgs.emplace_back(nvcv::Size2D{s.x, s.y}, fmt);
        outImgs.push_back(ZeroedImage(nvcv::Size2D{s.x, s.y}, fmt));
        UploadImage(inImgs.back(), src.back(), k, planar);
    }
    // Fill the whole window so that reading outside an image's own region would change its result.
    std::vector<HostDisp> full;
    for (int n = 0; n < (perSample ? N : 1); ++n) full.push_back(RandomDisp(Wd, Hd, 0.6f, false, rng));
    nvcv::Tensor disp = MakeDispTensor(full, Wd, Hd, false);

    nvcv::ImageBatchVarShape inBatch(N);
    nvcv::ImageBatchVarShape outBatch(N);
    inBatch.pushBack(inImgs.begin(), inImgs.end());
    outBatch.pushBack(outImgs.begin(), outImgs.end());

    cudaStream_t stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreate(&stream));
    cvcuda::Elastic op;
    for (NVCVInterpolationType interp : {NVCV_INTERP_NEAREST, NVCV_INTERP_LINEAR})
    {
        for (bool hasFill : {false, true})
        {
            ASSERT_NO_THROW(op(stream, inBatch, outBatch, disp, interp, hasFill, kFill));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
            for (int n = 0; n < N; ++n)
            {
                const HostDisp win = DispWindow(full[perSample ? n : 0], sizes[n].x, sizes[n].y);
                SCOPED_TRACE(testing::Message() << "interp=" << interp << " fill=" << hasFill);
                ExpectSame(GoldElastic(src[n], win, k, interp == NVCV_INTERP_LINEAR, hasFill, kFill),
                           DownloadImage(outImgs[n], C, k, planar), "varshape", n);
            }
        }
    }
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(stream));
}

INSTANTIATE_TEST_SUITE_P(_, OpElasticVarShape,
                         ::testing::Combine(::testing::Values(nvcv::FMT_U8, nvcv::FMT_RGB8, nvcv::FMT_RGB8p,
                                                              nvcv::FMT_RGBA8, nvcv::FMT_RGBA8p, nvcv::FMT_F16,
                                                              nvcv::FMT_RGBf16, nvcv::FMT_RGBAf16p, nvcv::FMT_F32,
                                                              nvcv::FMT_RGBf32p, nvcv::FMT_RGBAf32),
                                            ::testing::Bool()));

// ---------------------------------------------------------------------------------------------------
// Equivalent-layout parity: planar and interleaved tensors, and tensor vs var-shape batch, give the
// same bytes for the same images.

TEST(OpElasticPlanar, tensor_rgb8_planar_matches_interleaved)
{
    for (auto [inter, plan] : {
             std::pair{   nvcv::FMT_RGB8,    nvcv::FMT_RGB8p},
             std::pair{nvcv::FMT_RGBAf16, nvcv::FMT_RGBAf16p},
             std::pair{ nvcv::FMT_RGBf32,  nvcv::FMT_RGBf32p}
    })
    {
        const int              W = 47;
        const int              H = 31;
        const int              N = 3;
        const int              C = inter.numChannels();
        const Kind             k = KindOf(inter);
        std::mt19937           rng(3); // NOSONAR: deterministic test data, not security-sensitive.
        std::vector<HostImage> src;
        for (int n = 0; n < N; ++n) src.push_back(RandomImage(W, H, C, k, rng));
        nvcv::Tensor disp = MakeDispTensor({RandomDisp(W, H, 0.6f, false, rng)}, W, H, false);

        nvcv::Tensor inI  = nvcv::util::CreateTensor(N, W, H, inter);
        nvcv::Tensor outI = Zeroed(nvcv::util::CreateTensor(N, W, H, inter));
        nvcv::Tensor inP  = nvcv::util::CreateTensor(N, W, H, plan);
        nvcv::Tensor outP = Zeroed(nvcv::util::CreateTensor(N, W, H, plan));
        Upload(inI, src, k);
        Upload(inP, src, k);

        cvcuda::Elastic op;
        for (NVCVInterpolationType interp : {NVCV_INTERP_NEAREST, NVCV_INTERP_LINEAR})
        {
            ASSERT_NO_THROW(op(nullptr, inI, outI, disp, interp, true, kFill));
            ASSERT_NO_THROW(op(nullptr, inP, outP, disp, interp, true, kFill));
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            auto a = Download(outI, N, W, H, C, k);
            auto b = Download(outP, N, W, H, C, k);
            for (int n = 0; n < N; ++n) EXPECT_EQ(a[n].v, b[n].v) << "planar vs interleaved, sample " << n;
        }
    }
}

TEST(OpElasticPlanar, varshape_matches_tensor)
{
    const int    W = 40;
    const int    H = 24;
    const int    N = 2;
    const int    C = 3;
    std::mt19937 rng(9); // NOSONAR: deterministic test data, not security-sensitive.
    for (nvcv::ImageFormat fmt : {nvcv::FMT_RGB8, nvcv::FMT_RGB8p, nvcv::FMT_RGBf16p})
    {
        const Kind             k = KindOf(fmt);
        std::vector<HostImage> src{RandomImage(W, H, C, k, rng), RandomImage(W, H, C, k, rng)};
        nvcv::Tensor           disp
            = MakeDispTensor({RandomDisp(W, H, 0.6f, false, rng), RandomDisp(W, H, 0.6f, false, rng)}, W, H, false);

        nvcv::Tensor in  = nvcv::util::CreateTensor(N, W, H, fmt);
        nvcv::Tensor out = Zeroed(nvcv::util::CreateTensor(N, W, H, fmt));
        Upload(in, src, k);
        std::vector<nvcv::Image> inImgs;
        std::vector<nvcv::Image> outImgs;
        for (int n = 0; n < N; ++n)
        {
            inImgs.emplace_back(nvcv::Size2D{W, H}, fmt);
            outImgs.push_back(ZeroedImage(nvcv::Size2D{W, H}, fmt));
            UploadImage(inImgs[n], src[n], k, fmt.numPlanes() > 1);
        }
        nvcv::ImageBatchVarShape inB(N);
        nvcv::ImageBatchVarShape outB(N);
        inB.pushBack(inImgs.begin(), inImgs.end());
        outB.pushBack(outImgs.begin(), outImgs.end());

        cvcuda::Elastic op;
        ASSERT_NO_THROW(op(nullptr, in, out, disp, NVCV_INTERP_LINEAR, false, kFill));
        ASSERT_NO_THROW(op(nullptr, inB, outB, disp, NVCV_INTERP_LINEAR, false, kFill));
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        auto t = Download(out, N, W, H, C, k);
        for (int n = 0; n < N; ++n)
            EXPECT_EQ(t[n].v, DownloadImage(outImgs[n], C, k, fmt.numPlanes() > 1).v) << "varshape vs tensor " << n;
    }
}

// ---------------------------------------------------------------------------------------------------
// Complement negatives: everything outside the declared matrix is rejected with INVALID_ARGUMENT.

namespace {

NVCVStatus SubmitTensor(const nvcv::Tensor &in, const nvcv::Tensor &out, const nvcv::Tensor &disp,
                        NVCVInterpolationType interp = NVCV_INTERP_LINEAR)
{
    cvcuda::Elastic op;
    return cvcudaElasticSubmit(op.handle(), nullptr, in.handle(), out.handle(), disp.handle(), interp, 0,
                               float4{0, 0, 0, 0});
}

nvcv::Tensor Disp(int N, int H, int W, int C = 2, nvcv::DataType dt = nvcv::TYPE_F32, const char *layout = "NHWC")
{
    return nvcv::Tensor(
        nvcv::TensorShape{
            {N, H, W, C},
            nvcv::TensorLayout(layout)
    },
        dt);
}

} // namespace

TEST(OpElastic_Negative, rejects_unsupported_inputs)
{
    const int    W      = 8;
    const int    H      = 6;
    const int    N      = 2;
    nvcv::Tensor rgb8   = nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGB8);
    nvcv::Tensor rgb8o  = nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGB8);
    nvcv::Tensor disp   = Disp(1, H, W);
    auto         expect = [](NVCVStatus s, const char *what)
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, s) << what;
    };

    // Unsupported data types.
    for (nvcv::ImageFormat f : {nvcv::FMT_S8, nvcv::FMT_U16, nvcv::FMT_S16, nvcv::FMT_S32, nvcv::FMT_F64})
        expect(SubmitTensor(nvcv::util::CreateTensor(N, W, H, f), nvcv::util::CreateTensor(N, W, H, f), disp),
               "unsupported dtype");

    // Unsupported interpolation.
    for (NVCVInterpolationType i : {NVCV_INTERP_CUBIC, NVCV_INTERP_AREA, NVCV_INTERP_NEAREST_FLOOR})
        expect(SubmitTensor(rgb8, rgb8o, disp, i), "unsupported interp");
    expect(SubmitTensor(rgb8, rgb8o, disp, static_cast<NVCVInterpolationType>(1000)), "out-of-range interp");

    // Unsupported channel counts (2 and > 4).
    for (int c : {2, 5})
    {
        nvcv::Tensor a(
            nvcv::TensorShape{
                {N, H, W, c},
                "NHWC"
        },
            nvcv::TYPE_U8);
        nvcv::Tensor b(
            nvcv::TensorShape{
                {N, H, W, c},
                "NHWC"
        },
            nvcv::TYPE_U8);
        expect(SubmitTensor(a, b, disp), "unsupported channels");
    }

    // Input/output mismatches.
    expect(SubmitTensor(rgb8, nvcv::util::CreateTensor(N, W + 1, H, nvcv::FMT_RGB8), disp), "size mismatch");
    expect(SubmitTensor(rgb8, nvcv::util::CreateTensor(N + 1, W, H, nvcv::FMT_RGB8), disp), "sample mismatch");
    expect(SubmitTensor(rgb8, nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGBf32), disp), "dtype mismatch");
    expect(SubmitTensor(rgb8, nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGB8p), disp), "layout mismatch");
    expect(SubmitTensor(rgb8, nvcv::util::CreateTensor(N, W, H, nvcv::FMT_RGBA8), disp), "channel mismatch");

    // Displacement shape, dtype and layout.
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H, W + 1)), "displacement width");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H - 1, W)), "displacement height");
    expect(SubmitTensor(rgb8, rgb8o, Disp(N + 1, H, W)), "displacement samples");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H, W, 1)), "displacement channels");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H, W, 3)), "displacement channels");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H, W, 2, nvcv::TYPE_U8)), "displacement dtype");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, H, W, 2, nvcv::TYPE_F64)), "displacement dtype");
    expect(SubmitTensor(rgb8, rgb8o, Disp(1, 2, H, W, nvcv::TYPE_F32, "NCHW")), "displacement layout");
}

TEST(OpElastic_Negative, varshape_rejects_mismatches)
{
    auto batch = [](std::vector<nvcv::Image> &imgs)
    {
        nvcv::ImageBatchVarShape b(static_cast<int>(imgs.size()));
        b.pushBack(imgs.begin(), imgs.end());
        return b;
    };
    auto submit = [](const nvcv::ImageBatchVarShape &in, const nvcv::ImageBatchVarShape &out, const nvcv::Tensor &d,
                     NVCVInterpolationType interp = NVCV_INTERP_LINEAR)
    {
        cvcuda::Elastic op;
        return cvcudaElasticVarShapeSubmit(op.handle(), nullptr, in.handle(), out.handle(), d.handle(), interp, 0,
                                           float4{0, 0, 0, 0});
    };
    std::vector<nvcv::Image> in{ZeroedImage({8, 6}, nvcv::FMT_RGB8), ZeroedImage({5, 9}, nvcv::FMT_RGB8)};
    std::vector<nvcv::Image> out{ZeroedImage({8, 6}, nvcv::FMT_RGB8), ZeroedImage({5, 9}, nvcv::FMT_RGB8)};
    std::vector<nvcv::Image> wrongSize{nvcv::Image({8, 6}, nvcv::FMT_RGB8), nvcv::Image({5, 8}, nvcv::FMT_RGB8)};
    std::vector<nvcv::Image> wrongFmt{nvcv::Image({8, 6}, nvcv::FMT_RGBf32), nvcv::Image({5, 9}, nvcv::FMT_RGBf32)};
    std::vector<nvcv::Image> u16{nvcv::Image({8, 6}, nvcv::FMT_U16), nvcv::Image({5, 9}, nvcv::FMT_U16)};
    std::vector<nvcv::Image> mixed{nvcv::Image({8, 6}, nvcv::FMT_RGB8), nvcv::Image({5, 9}, nvcv::FMT_RGBA8)};
    auto                     inB  = batch(in);
    auto                     outB = batch(out);
    nvcv::Tensor             disp = Zeroed(Disp(2, 9, 8));

    EXPECT_EQ(NVCV_SUCCESS, submit(inB, outB, disp));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(inB, batch(wrongSize), disp)) << "size mismatch";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(inB, batch(wrongFmt), disp)) << "format mismatch";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(batch(u16), batch(u16), disp)) << "unsupported dtype";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(batch(mixed), batch(mixed), disp)) << "non-unique format";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(inB, outB, Disp(2, 9, 7))) << "displacement smaller than max size";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(inB, outB, Disp(3, 9, 8))) << "displacement samples";
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(inB, outB, disp, NVCV_INTERP_CUBIC)) << "unsupported interp";
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
}

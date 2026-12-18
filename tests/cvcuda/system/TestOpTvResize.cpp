/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Definitions.hpp"
#include "TvResizeAntialiasIntegerGold.hpp"
#include "TvResizeFixtures.hpp"
#include "TvResizeGold.hpp"
#include "TvResizeNonAntialiasFloatGold.hpp"
#include "TvResizeNonAntialiasIntegerGold.hpp"
#include "TvResizeScalarLinearGold.hpp"

#include <common/TypedTests.hpp>
#include <cvcuda/OpReformat.hpp>
#include <cvcuda/OpTvResize.hpp>
#include <cvcuda/Workspace.hpp>
#include <gtest/gtest.h>
#include <nvcv/Image.hpp>
#include <nvcv/ImageBatch.hpp>
#include <nvcv/Tensor.hpp>
#include <nvcv/TensorData.hpp>

#include <cvcuda/priv/TvResizeIndex.cuh>

#include <array>
#include <climits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

TEST(OpTvResize, signed_spatial_launch_domain)
{
    namespace index = cvcuda::priv::tvresize_index;
    for (unsigned int stride : {1u, 512u, 8192u})
    {
        int height = int64_t{INT_MAX} - stride + 1;
        EXPECT_TRUE(index::SignedSpatialDomain<2>(height, INT_MAX - 1, stride));
        EXPECT_TRUE(index::SignedSpatialDomain<4>(height, INT_MAX - 3, stride));
        EXPECT_FALSE(index::SignedSpatialDomain<2>(height, INT_MAX, stride));
        EXPECT_FALSE(index::SignedSpatialDomain<4>(height, INT_MAX - 2, stride));
        if (stride > 1)
        {
            EXPECT_FALSE(index::SignedSpatialDomain<2>(height + 1, 720, stride));
            EXPECT_FALSE(index::SignedSpatialDomain<4>(height + 1, 720, stride));
        }
        EXPECT_EQ(stride == 1, index::SignedSpatialDomain<2>(INT_MAX, 720, stride));
        EXPECT_EQ(stride == 1, index::SignedSpatialDomain<4>(INT_MAX, 720, stride));
        EXPECT_TRUE(index::SignedSpatialDomain<2>(720, 1280, stride));
        EXPECT_TRUE(index::SignedSpatialDomain<4>(720, 1280, stride));
    }
    EXPECT_FALSE(index::SignedSpatialDomain<2>(1, 1, UINT_MAX));
    EXPECT_FALSE(index::SignedSpatialDomain<4>(1, 1, UINT_MAX));
}

struct Family
{
    NVCVInterpolationType mode;
    bool                  aa;
};

constexpr std::array<Family, 6> kFamilies{
    {{NVCV_INTERP_NEAREST, false},
     {NVCV_INTERP_NEAREST_FLOOR, false},
     {NVCV_INTERP_LINEAR, false},
     {NVCV_INTERP_CUBIC, false},
     {NVCV_INTERP_LINEAR, true},
     {NVCV_INTERP_CUBIC, true}}
};

constexpr std::array<Family, 8> kQueryFamilies{
    {{NVCV_INTERP_NEAREST, false},
     {NVCV_INTERP_NEAREST, true},
     {NVCV_INTERP_NEAREST_FLOOR, false},
     {NVCV_INTERP_NEAREST_FLOOR, true},
     {NVCV_INTERP_LINEAR, false},
     {NVCV_INTERP_LINEAR, true},
     {NVCV_INTERP_CUBIC, false},
     {NVCV_INTERP_CUBIC, true}}
};

constexpr std::array<const char *, 4> kLayouts{
    {"HWC", "NHWC", "CHW", "NCHW"}
};

template<class T>
nvcv::DataType Dtype()
{
    if constexpr (std::is_same_v<T, uint8_t>)
        return nvcv::TYPE_U8;
    if constexpr (std::is_same_v<T, uint16_t>)
        return nvcv::TYPE_U16;
    if constexpr (std::is_same_v<T, int16_t>)
        return nvcv::TYPE_S16;
    if constexpr (std::is_same_v<T, __half>)
        return nvcv::TYPE_F16;
    return nvcv::TYPE_F32;
}

nvcv::ImageFormat Format(nvcv::DataType dtype, int channels)
{
    const std::array<nvcv::Swizzle, 4> swizzle{nvcv::Swizzle::S_X000, nvcv::Swizzle::S_XY00, nvcv::Swizzle::S_XYZ0,
                                               nvcv::Swizzle::S_XYZW};
    const std::array<nvcv::Packing, 4> p8{nvcv::Packing::X8, nvcv::Packing::X8_Y8, nvcv::Packing::X8_Y8_Z8,
                                          nvcv::Packing::X8_Y8_Z8_W8};
    const std::array<nvcv::Packing, 4> p16{nvcv::Packing::X16, nvcv::Packing::X16_Y16, nvcv::Packing::X16_Y16_Z16,
                                           nvcv::Packing::X16_Y16_Z16_W16};
    const std::array<nvcv::Packing, 4> p32{nvcv::Packing::X32, nvcv::Packing::X32_Y32, nvcv::Packing::X32_Y32_Z32,
                                           nvcv::Packing::X32_Y32_Z32_W32};
    auto                               packing = p32[channels - 1];
    if (dtype.strideBytes() == 1)
        packing = p8[channels - 1];
    else if (dtype.strideBytes() == 2)
        packing = p16[channels - 1];
    return nvcv::ImageFormat(nvcv::MemLayout::PL, dtype.dataKind(), swizzle[channels - 1], packing);
}

struct Stream
{
    cudaStream_t value{};

    Stream()
    {
        EXPECT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking));
    }

    Stream(const Stream &)            = delete;
    Stream &operator=(const Stream &) = delete;

    ~Stream()
    {
        EXPECT_EQ(cudaSuccess, cudaStreamDestroy(value));
    }
};

int64_t AxisExtent(char axis, int64_t n, int64_t h, int64_t w, int64_t c)
{
    switch (axis)
    {
    case 'N':
        return n;
    case 'H':
        return h;
    case 'W':
        return w;
    default:
        return c;
    }
}

// Owning guards surround the complete strided allocation, including row/plane/sample padding.
struct GuardedTensor
{
    static constexpr size_t  kGuard    = 256;
    static constexpr uint8_t kSentinel = 0xa5;
    nvcv::Tensor             tensor;
    uint8_t                 *allocation = nullptr;
    std::vector<uint8_t>     host;
    std::vector<bool>        logical;
    int                      n;
    int                      h;
    int                      w;
    int                      c;
    int                      element;
    int64_t                  row;
    int64_t                  plane;
    int64_t                  sample;
    bool                     planar;
    size_t                   baseOffset;

    GuardedTensor(const char *layout, nvcv::DataType dtype, int samples, int height, int width, int channels,
                  bool padded = true, int byteOffset = 0, int rowPadding = 0)
        : n(samples)
        , h(height)
        , w(width)
        , c(channels)
        , element(dtype.strideBytes())
        , planar(std::string(layout).find("CHW") != std::string::npos)
        , baseOffset(kGuard + byteOffset)
    {
        row = int64_t(w) * element * (planar ? 1 : c);
        if (padded)
            row = ((row + 63) / 64) * 64 + 64;
        row += rowPadding;
        plane  = row * h + (padded ? 128 : 0);
        sample = plane * (planar ? c : 1) + (padded ? 256 : 0);
        host.assign(baseOffset + size_t(sample) * std::max(n, 1) + kGuard, kSentinel);
        logical.assign(host.size(), false);
        EXPECT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&allocation), host.size()));
        nvcv::TensorLayout      l(layout);
        std::array<int64_t, 4>  shape{};
        NVCVTensorBufferStrided buffer{};
        buffer.basePtr = reinterpret_cast<NVCVByte *>(allocation + baseOffset);
        for (int i = 0; i < l.rank(); ++i)
        {
            char axis         = l[i];
            shape[i]          = AxisExtent(axis, n, h, w, c);
            buffer.strides[i] = AxisExtent(axis, sample, row, element * (planar ? 1 : c), planar ? plane : element);
        }
        tensor = nvcv::TensorWrapData(
            nvcv::TensorDataStridedCuda(nvcv::TensorShape(shape.data(), l.rank(), l), dtype, buffer));
        Upload();
    }

    ~GuardedTensor()
    {
        EXPECT_EQ(cudaSuccess, cudaFree(allocation));
    }

    GuardedTensor(const GuardedTensor &)            = delete;
    GuardedTensor &operator=(const GuardedTensor &) = delete;

    size_t Offset(int batch, int y, int x, int channel) const
    {
        return baseOffset + batch * sample + y * row
             + (planar ? channel * plane + x * element : (x * c + channel) * element);
    }

    template<class T>
    void Set(int batch, const std::vector<T> &values)
    {
        ASSERT_EQ(size_t(h) * w * c, values.size());
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int channel = 0; channel < c; ++channel)
                {
                    size_t offset = Offset(batch, y, x, channel);
                    std::memcpy(host.data() + offset, &values[(size_t(y) * w + x) * c + channel], sizeof(T));
                    std::fill_n(logical.begin() + offset, sizeof(T), true);
                }
    }

    template<class T>
    std::vector<T> Get(int batch) const
    {
        std::vector<T> result(size_t(h) * w * c);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int channel = 0; channel < c; ++channel)
                    std::memcpy(&result[(size_t(y) * w + x) * c + channel], host.data() + Offset(batch, y, x, channel),
                                sizeof(T));
        return result;
    }

    void Upload() const
    {
        ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation, host.data(), host.size(), cudaMemcpyHostToDevice));
        // Pageable H2D can return after staging; nonblocking test streams do not wait on the default stream.
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    }

    void Download()
    {
        ASSERT_EQ(cudaSuccess, cudaMemcpy(host.data(), allocation, host.size(), cudaMemcpyDeviceToHost));
    }

    void CheckPadding() const
    {
        for (size_t i = 0; i < host.size(); ++i)
            if (!logical[i])
            {
                ASSERT_EQ(kSentinel, host[i]) << "guard/padding byte " << i;
            }
    }

    nvcv::Image AsImage(nvcv::ImageFormat format) const
    {
        nvcv::ImageDataStridedCuda::Buffer buffer{};
        buffer.numPlanes           = 1;
        buffer.planes[0].basePtr   = reinterpret_cast<NVCVByte *>(allocation + baseOffset);
        buffer.planes[0].width     = w;
        buffer.planes[0].height    = h;
        buffer.planes[0].rowStride = static_cast<int32_t>(row);
        return nvcv::ImageWrapData(nvcv::ImageDataStridedCuda(format, buffer));
    }
};

struct WideStrideTensor
{
    static constexpr size_t  kWindow     = 256;
    static constexpr size_t  kGuard      = 16;
    static constexpr int64_t kWideOffset = INT64_C(4294967552);
    static constexpr size_t  kAllocation = static_cast<size_t>(kWideOffset) + 65536;

    nvcv::Tensor tensor;
    uint8_t     *allocation;
    int          samples;
    int          height;
    int          width;
    int          channels;
    int          element;
    bool         planar;
    int64_t      row = kWindow;
    int64_t      plane;
    int64_t      sample;

    WideStrideTensor(uint8_t *storage, const char *layout, nvcv::DataType dtype, int sourceHeight, int sourceWidth,
                     int sourceChannels, bool wide)
        : allocation(storage)
        , samples(layout[0] == 'N' ? 2 : 1)
        , height(sourceHeight)
        , width(sourceWidth)
        , channels(sourceChannels)
        , element(dtype.strideBytes())
        , planar(std::string(layout).find("CHW") != std::string::npos)
        , plane(row * height + kWindow)
        , sample(plane * (planar ? channels : 1) + kWindow)
    {
        if (wide)
        {
            if (samples > 1)
                sample = kWideOffset;
            else if (planar)
                plane = kWideOffset;
            else
                row = kWideOffset / (height - 1);
        }
        nvcv::TensorLayout      layoutInfo(layout);
        std::array<int64_t, 4>  shape{};
        NVCVTensorBufferStrided buffer{};
        buffer.basePtr = reinterpret_cast<NVCVByte *>(allocation + kGuard);
        for (int axisIndex = 0; axisIndex < layoutInfo.rank(); ++axisIndex)
        {
            char axis        = layoutInfo[axisIndex];
            shape[axisIndex] = AxisExtent(axis, samples, height, width, channels);
            buffer.strides[axisIndex]
                = AxisExtent(axis, sample, row, element * (planar ? 1 : channels), planar ? plane : element);
        }
        tensor = nvcv::TensorWrapData(
            nvcv::TensorDataStridedCuda(nvcv::TensorShape(shape.data(), layoutInfo.rank(), layoutInfo), dtype, buffer));
    }

    size_t Offset(int batch, int rowIndex, int planeIndex) const
    {
        return static_cast<size_t>(batch * sample + rowIndex * row + (planar ? planeIndex * plane : 0));
    }

    template<class PixelType>
    void Set(const std::vector<PixelType> &values)
    {
        ASSERT_EQ(static_cast<size_t>(samples) * height * width * channels, values.size());
        int planes     = planar ? channels : 1;
        int components = planar ? 1 : channels;
        for (int windowIndex = 0; windowIndex < samples * planes * height; ++windowIndex)
        {
            int                          batch      = windowIndex / (planes * height);
            int                          planeIndex = (windowIndex / height) % planes;
            int                          rowIndex   = windowIndex % height;
            std::array<uint8_t, kWindow> window;
            window.fill(GuardedTensor::kSentinel);
            for (int column = 0; column < width; ++column)
                for (int component = 0; component < components; ++component)
                {
                    int    channel = planar ? planeIndex : component;
                    size_t index
                        = ((static_cast<size_t>(batch) * height + rowIndex) * width + column) * channels + channel;
                    size_t offset = kGuard + (column * components + component) * sizeof(PixelType);
                    std::memcpy(window.data() + offset, &values[index], sizeof(PixelType));
                }
            ASSERT_EQ(cudaSuccess, cudaMemcpy(allocation + Offset(batch, rowIndex, planeIndex), window.data(),
                                              window.size(), cudaMemcpyHostToDevice));
        }
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    }

    template<class PixelType>
    std::vector<PixelType> Get() const
    {
        std::vector<PixelType> values(static_cast<size_t>(samples) * height * width * channels);
        int                    planes     = planar ? channels : 1;
        int                    components = planar ? 1 : channels;
        size_t                 rowBytes   = static_cast<size_t>(width) * components * sizeof(PixelType);
        for (int windowIndex = 0; windowIndex < samples * planes * height; ++windowIndex)
        {
            int                          batch      = windowIndex / (planes * height);
            int                          planeIndex = (windowIndex / height) % planes;
            int                          rowIndex   = windowIndex % height;
            std::array<uint8_t, kWindow> window{};
            auto status = cudaMemcpy(window.data(), allocation + Offset(batch, rowIndex, planeIndex), window.size(),
                                     cudaMemcpyDeviceToHost);
            EXPECT_EQ(cudaSuccess, status);
            if (status != cudaSuccess)
                return {};
            for (size_t byte = 0; byte < window.size(); ++byte)
                if (byte < kGuard || byte >= kGuard + rowBytes)
                {
                    EXPECT_EQ(GuardedTensor::kSentinel, window[byte]) << "row guard byte " << byte;
                }
            for (int column = 0; column < width; ++column)
                for (int component = 0; component < components; ++component)
                {
                    int    channel = planar ? planeIndex : component;
                    size_t index
                        = ((static_cast<size_t>(batch) * height + rowIndex) * width + column) * channels + channel;
                    size_t offset = kGuard + (column * components + component) * sizeof(PixelType);
                    std::memcpy(&values[index], window.data() + offset, sizeof(PixelType));
                }
        }
        return values;
    }

    nvcv::Image AsImage(nvcv::ImageFormat format) const
    {
        nvcv::ImageDataStridedCuda::Buffer buffer{};
        buffer.numPlanes           = 1;
        buffer.planes[0].basePtr   = reinterpret_cast<NVCVByte *>(allocation + kGuard);
        buffer.planes[0].width     = width;
        buffer.planes[0].height    = height;
        buffer.planes[0].rowStride = static_cast<int32_t>(row);
        return nvcv::ImageWrapData(nvcv::ImageDataStridedCuda(format, buffer));
    }
};

template<class PixelType>
void SetWideBuffers(WideStrideTensor &source, WideStrideTensor &destination, const std::vector<PixelType> &input,
                    size_t outputSize)
{
    ASSERT_NO_FATAL_FAILURE(source.Set(input));
    ASSERT_NO_FATAL_FAILURE(destination.Set(std::vector<PixelType>(outputSize)));
}

enum class Pattern
{
    Random,
    Ramp,
    Constant,
    Checkerboard,
    Step,
    Subnormal,
    Cancellation,
    Impulse
};

template<class T>
float RandomValue(std::mt19937 &generator) // NOSONAR: deterministic test data, not security-sensitive.
{
    auto bits = static_cast<uint32_t>(generator());
    if constexpr (std::is_integral_v<T>)
    {
        T raw;
        std::memcpy(&raw, &bits, sizeof(T));
        return tvgold::Float(raw);
    }
    else
        return float(bits >> 8) / float(0x1000000) * (std::is_same_v<T, __half> ? 255.f : 1.f);
}

template<class T>
float PatternValue(Pattern pattern, size_t i, int h, int w, int channels, unsigned seed, float randomValue)
{
    auto x = int(i / channels % w);
    auto y = int(i / channels / w);
    switch (pattern)
    {
    case Pattern::Ramp:
        return float((i * 17 + seed * 13) % 251);
    case Pattern::Constant:
        return 7.f;
    case Pattern::Checkerboard:
        return ((x + y) & 1) ? 0.f : 255.f;
    case Pattern::Step:
        return x < w / 2 ? float(std::numeric_limits<T>::lowest()) : float(std::numeric_limits<T>::max());
    case Pattern::Subnormal:
        return float(int(i % 17) - 8) * 0x1p-24f;
    case Pattern::Cancellation:
        return ((i & 1) ? -1.f : 1.f) * float(1 + i % 31) * 0x1p12f;
    case Pattern::Impulse:
        return (x == int(seed % 3) * (w - 1) / 2 && y == int(seed / 3 % 3) * (h - 1) / 2) ? 200.f : 0.f;
    case Pattern::Random:
        return randomValue;
    }
    return randomValue;
}

template<class T>
std::vector<T> Input(int h, int w, int channels, unsigned seed, Pattern pattern = Pattern::Random)
{
    std::mt19937   generator(seed); // NOSONAR: test data only.
    std::vector<T> values(size_t(h) * w * channels);
    size_t         i = 0;
    for (T &value : values)
        value = tvgold::Store<T>(PatternValue<T>(pattern, i++, h, w, channels, seed, RandomValue<T>(generator)));
    return values;
}

template<class T>
std::string DifferenceContext(const std::vector<T> &gold, const std::vector<T> &actual)
{
    if (gold.size() != actual.size())
        return "buffer size mismatch";
    size_t worst = gold.size();
    float  error = -1.f;
    for (size_t i = 0; i < gold.size(); ++i)
        if (std::memcmp(&gold[i], &actual[i], sizeof(T)) != 0)
        {
            float difference = std::abs(tvgold::Float(gold[i]) - tvgold::Float(actual[i]));
            if (worst == gold.size() || difference > error)
            {
                worst = i;
                error = difference;
            }
        }
    if (worst == gold.size())
        return "buffers are bit-exact";
    return (::testing::Message() << "largest differing lane=" << worst << " gold=" << tvgold::Float(gold[worst])
                                 << " actual=" << tvgold::Float(actual[worst]) << " abs_error=" << error)
        .GetString();
}

template<class T>
void RunTensor(const char *layout, int channels, Family family, int sh = 13, int sw = 17, int dh = 7, int dw = 11,
               Pattern pattern = Pattern::Random, int batches = 0, bool padded = true, int inputOffset = 0,
               int outputOffset = 0, int rowPadding = 0, bool exact = false)
{
    int n = batches;
    if (!n)
        n = layout[0] == 'N' ? 2 : 1;
    SCOPED_TRACE(::testing::Message() << layout << " C=" << channels << " N=" << n << " mode=" << family.mode
                                      << " AA=" << family.aa << " " << sw << "x" << sh << "->" << dw << "x" << dh
                                      << " pattern=" << int(pattern) << " dtype=" << Dtype<T>());
    Stream                      stream;
    GuardedTensor               input(layout, Dtype<T>(), n, sh, sw, channels, padded, inputOffset, rowPadding);
    GuardedTensor               output(layout, Dtype<T>(), n, dh, dw, channels, padded, outputOffset, rowPadding);
    std::vector<std::vector<T>> inputs(n);
    for (int b = 0; b < n; ++b)
    {
        inputs[b] = Input<T>(sh, sw, channels, 1234 + b, pattern);
        input.Set(b, inputs[b]);
        output.Set(b, std::vector<T>(size_t(dh) * dw * channels));
    }
    input.Upload();
    cvcuda::TvResize op;
    auto             workspace
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(n, sh, sw, dh, dw, channels, family.mode, family.aa));
    op(stream.value, workspace.get(), input.tensor, output.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    output.Download();
    for (int b = 0; b < n; ++b)
    {
        auto gold   = tvgold::Resize(inputs[b], sh, sw, dh, dw, channels, family.mode, family.aa);
        auto actual = output.Get<T>(b);
        if constexpr (std::is_integral_v<T>)
        {
            if (exact && family.aa)
                gold = tvaa1integergold::Resize(inputs[b], sh, sw, dh, dw, channels, family.mode);
            else if (exact && !tvgold::Nearest(family.mode))
                gold = tvnoaaintegergold::Resize(inputs[b], sh, sw, dh, dw, channels, family.mode);
        }
        tvfixture::Export(layout, channels, b, n, padded, sh, sw, dh, dw, family.mode, family.aa, int(pattern),
                          inputs[b], gold, actual);
        if (exact)
            EXPECT_EQ(gold, actual) << "sample=" << b << " " << DifferenceContext(gold, actual);
        else
            EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, family.mode, family.aa, sh == dh && sw == dw))
                << "sample=" << b << " " << DifferenceContext(gold, actual);
    }
    output.CheckPadding();
    input.Download();
    input.CheckPadding();
    for (int b = 0; b < n; ++b)
        EXPECT_TRUE(tvgold::WithinTolerance(inputs[b], input.Get<T>(b), family.mode, family.aa, true));
}

template<class T>
void RunVarShape(int channels, Family family, const std::vector<std::array<int, 4>> &sizes,
                 Pattern pattern = Pattern::Random, int misaligned = -1)
{
    auto n = static_cast<int>(sizes.size());
    SCOPED_TRACE(::testing::Message() << "VarShape C=" << channels << " mode=" << family.mode << " AA=" << family.aa);
    Stream                                      stream;
    nvcv::ImageBatchVarShape                    input(n);
    nvcv::ImageBatchVarShape                    output(n);
    std::vector<std::unique_ptr<GuardedTensor>> sources;
    std::vector<std::unique_ptr<GuardedTensor>> destinations;
    std::vector<std::vector<T>>                 inputs(n);
    std::vector<int32_t>                        sh(n);
    std::vector<int32_t>                        sw(n);
    std::vector<int32_t>                        dh(n);
    std::vector<int32_t>                        dw(n);
    for (int b = 0; b < n; ++b)
    {
        sh[b] = sizes[b][0];
        sw[b] = sizes[b][1];
        dh[b] = sizes[b][2];
        dw[b] = sizes[b][3];
        sources.emplace_back(
            std::make_unique<GuardedTensor>("HWC", Dtype<T>(), 1, sh[b], sw[b], channels, true, b == misaligned, 0));
        destinations.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<T>(), 1, dh[b], dw[b], channels));
        inputs[b] = Input<T>(sh[b], sw[b], channels, 1234 + b, pattern);
        sources[b]->Set(0, inputs[b]);
        sources[b]->Upload();
        destinations[b]->Set(0, std::vector<T>(size_t(dh[b]) * dw[b] * channels));
        input.pushBack(sources[b]->AsImage(Format(Dtype<T>(), channels)));
        output.pushBack(destinations[b]->AsImage(Format(Dtype<T>(), channels)));
    }
    cvcuda::TvResize op;
    auto             workspace = cvcuda::AllocateWorkspace(
                    op.getWorkspaceRequirements(n, sh.data(), sw.data(), dh.data(), dw.data(), channels, family.mode, family.aa));
    op(stream.value, workspace.get(), input, output, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    for (int b = 0; b < n; ++b)
    {
        SCOPED_TRACE(::testing::Message() << "sample=" << b << " " << sw[b] << "x" << sh[b] << "->" << dw[b] << "x"
                                          << dh[b] << " pattern=" << int(pattern) << " dtype=" << Dtype<T>());
        destinations[b]->Download();
        auto gold   = tvgold::Resize(inputs[b], sh[b], sw[b], dh[b], dw[b], channels, family.mode, family.aa);
        auto actual = destinations[b]->Get<T>(0);
        tvfixture::Export("VarShape", channels, b, n, true, sh[b], sw[b], dh[b], dw[b], family.mode, family.aa,
                          int(pattern), inputs[b], gold, actual);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, family.mode, family.aa, sh[b] == dh[b] && sw[b] == dw[b]))
            << DifferenceContext(gold, actual);
        destinations[b]->CheckPadding();
        sources[b]->Download();
        sources[b]->CheckPadding();
        EXPECT_TRUE(tvgold::WithinTolerance(inputs[b], sources[b]->Get<T>(0), family.mode, family.aa, true));
    }
}

template<class T>
void RunLayoutChannels(const char *layout, Family family, bool padded)
{
    for (int channels : {1, 2, 3, 4, 5, 17})
        if (channels <= 4 || std::string(layout).find("CHW") != std::string::npos)
            RunTensor<T>(layout, channels, family, 13, 17, 7, 11, Pattern::Random, 0, padded);
}

NVCV_TYPED_TEST_SUITE(OpTvResize, ::testing::Types<uint8_t, uint16_t, int16_t, __half, float>);

template<class T>
void CheckFloatOutputGold(Stream &stream, cvcuda::TvResize &op, const char *layout, Family family,
                          std::array<int, 4> size)
{
    auto [sh, sw, dh, dw] = size;
    int n                 = layout[0] == 'N' ? 2 : 1;
    int channels          = std::string(layout).find("CHW") != std::string::npos ? 5 : 3;
    SCOPED_TRACE(::testing::Message() << layout << " mode=" << family.mode << " AA=" << family.aa << " " << sh << "x"
                                      << sw << "->" << dh << "x" << dw);
    GuardedTensor                   input(layout, Dtype<T>(), n, sh, sw, channels);
    GuardedTensor                   output(layout, nvcv::TYPE_F32, n, dh, dw, channels);
    std::vector<std::vector<float>> floats(n);
    for (int b = 0; b < n; ++b)
    {
        auto pixels = Input<T>(sh, sw, channels, 1234 + b);
        input.Set(b, pixels);
        output.Set(b, std::vector<float>(size_t(dh) * dw * channels));
        for (auto value : pixels) floats[b].push_back(tvgold::Float(value));
    }
    input.Upload();
    auto workspace
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(n, sh, sw, dh, dw, channels, family.mode, family.aa));
    op(stream.value, workspace.get(), input.tensor, output.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    output.Download();
    for (int b = 0; b < n; ++b)
    {
        auto gold   = tvgold::Resize(floats[b], sh, sw, dh, dw, channels, family.mode, family.aa);
        auto actual = output.Get<float>(b);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, family.mode, family.aa, sh == dh && sw == dw))
            << DifferenceContext(gold, actual);
    }
    output.CheckPadding();
    input.Download();
    for (int b = 0; b < n; ++b)
    {
        auto unchanged = input.Get<T>(b);
        auto expected  = Input<T>(sh, sw, channels, 1234 + b);
        EXPECT_EQ(0, std::memcmp(expected.data(), unchanged.data(), expected.size() * sizeof(T)));
    }
    input.CheckPadding();
}

TYPED_TEST(OpTvResize, tensor_float_output_independent_gold)
{
    const std::array<std::array<int, 4>, 10> sizes{
        {{13, 17, 7, 11},
         {7, 11, 13, 17},
         {13, 17, 13, 11},
         {13, 17, 7, 17},
         {1, 9, 5, 1},
         {7, 11, 7, 11},
         {37, 53, 19, 23},
         {37, 53, 20, 24},
         {65, 97, 3, 4},
         {65, 97, 1, 1}}
    };
    Stream           stream;
    cvcuda::TvResize op;
    for (const char *layout : kLayouts)
        for (auto family : kQueryFamilies)
            for (auto size : sizes)
                ASSERT_NO_FATAL_FAILURE(CheckFloatOutputGold<TypeParam>(stream, op, layout, family, size));
}

template<class T>
void CheckFloatAlignedWorkspace(Stream &stream, cvcuda::TvResize &operation, const char *layout,
                                NVCVInterpolationType mode, int channels)
{
    for (auto size : {
             std::array<int, 4>{37, 53, 20, 24},
             {19, 23, 36, 48}
    })
        for (size_t offset : {4, 8, 12})
        {
            auto [sh, sw, dh, dw] = size;
            SCOPED_TRACE(::testing::Message() << layout << " mode=" << mode << " C=" << channels << " offset=" << offset
                                              << " " << sh << "x" << sw << "->" << dh << "x" << dw);
            GuardedTensor source(layout, Dtype<T>(), 1, sh, sw, channels, false);
            GuardedTensor output(layout, nvcv::TYPE_F32, 1, dh, dw, channels, false);
            output.Set(0, std::vector<float>(size_t(dh) * dw * channels));
            auto pixels = Input<T>(sh, sw, channels, 1234);
            source.Set(0, pixels);
            source.Upload();
            auto requirements = operation.getWorkspaceRequirements(1, sh, sw, dh, dw, channels, mode, true);
            ASSERT_EQ(alignof(float), requirements.cudaMem.alignment);
            auto padded = requirements;
            padded.cudaMem.size += alignof(float4);
            auto storage           = cvcuda::AllocateWorkspace(padded);
            auto workspace         = storage.get();
            workspace.cudaMem.data = static_cast<unsigned char *>(workspace.cudaMem.data) + offset;
            workspace.cudaMem.req  = requirements.cudaMem;
            ASSERT_NE(0U, reinterpret_cast<uintptr_t>(workspace.cudaMem.data) % alignof(float4));
            operation(stream.value, workspace, source.tensor, output.tensor, mode, true);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            output.Download();
            std::vector<float> floats;
            for (auto value : pixels) floats.push_back(tvgold::Float(value));
            auto gold   = tvgold::Resize(floats, sh, sw, dh, dw, channels, mode, true);
            auto actual = output.Get<float>(0);
            EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, mode, true)) << DifferenceContext(gold, actual);
            output.CheckPadding();
        }
}

TYPED_TEST(OpTvResize, tensor_float_output_accepts_float_aligned_workspace)
{
    Stream           stream;
    cvcuda::TvResize operation;
    for (const char *layout : kLayouts)
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            for (int channels : {1, 3, 4})
                ASSERT_NO_FATAL_FAILURE(
                    CheckFloatAlignedWorkspace<TypeParam>(stream, operation, layout, mode, channels));
}

template<class T>
void CheckFloatOutputGraphReplay(Stream &stream, cvcuda::TvResize &op, Family family, bool padded, int channels)
{
    SCOPED_TRACE(::testing::Message() << "C=" << channels << " AA=" << family.aa << " mode=" << family.mode
                                      << " padded=" << padded);
    GuardedTensor interleaved("NHWC", Dtype<T>(), 2, 37, 53, channels, padded);
    GuardedTensor planar("NCHW", Dtype<T>(), 2, 37, 53, channels, padded);
    GuardedTensor interleavedOutput("NHWC", nvcv::TYPE_F32, 2, 20, 24, channels, padded);
    GuardedTensor planarOutput("NCHW", nvcv::TYPE_F32, 2, 20, 24, channels, padded);
    for (int b = 0; b < 2; ++b)
    {
        interleavedOutput.Set(b, std::vector<float>(20 * 24 * channels));
        planarOutput.Set(b, std::vector<float>(20 * 24 * channels));
    }
    auto ws1
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(2, 37, 53, 20, 24, channels, family.mode, family.aa));
    auto ws2
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(2, 37, 53, 20, 24, channels, family.mode, family.aa));
    // Warm operator/workspace events before graph capture on a nondefault stream.
    op(stream.value, ws1.get(), interleaved.tensor, interleavedOutput.tensor, family.mode, family.aa);
    op(stream.value, ws2.get(), planar.tensor, planarOutput.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    op(stream.value, ws1.get(), interleaved.tensor, interleavedOutput.tensor, family.mode, family.aa);
    op(stream.value, ws2.get(), planar.tensor, planarOutput.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay)
    {
        std::array<std::vector<float>, 2> values;
        for (int b = 0; b < 2; ++b)
        {
            auto pixels = Input<T>(37, 53, channels, 762 + b + replay * 2);
            interleaved.Set(b, pixels);
            planar.Set(b, pixels);
            for (auto value : pixels) values[b].push_back(tvgold::Float(value));
        }
        interleaved.Upload();
        planar.Upload();
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        interleavedOutput.Download();
        planarOutput.Download();
        for (int b = 0; b < 2; ++b)
        {
            auto gold = tvgold::Resize(values[b], 37, 53, 20, 24, channels, family.mode, family.aa);
            auto hwc  = interleavedOutput.Get<float>(b);
            auto chw  = planarOutput.Get<float>(b);
            EXPECT_TRUE(tvgold::WithinTolerance(gold, hwc, family.mode, family.aa, false))
                << DifferenceContext(gold, hwc);
            EXPECT_TRUE(tvgold::WithinTolerance(gold, chw, family.mode, family.aa, false))
                << DifferenceContext(gold, chw);
            EXPECT_EQ(0, std::memcmp(hwc.data(), chw.data(), hwc.size() * sizeof(float)))
                << DifferenceContext(hwc, chw);
        }
        interleavedOutput.CheckPadding();
        planarOutput.CheckPadding();
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

TYPED_TEST(OpTvResize, tensor_float_output_graph_replay_and_layout_parity)
{
    Stream           stream;
    cvcuda::TvResize op;
    for (auto family : kQueryFamilies)
        for (bool padded : {false, true})
            for (int channels : {1, 2, 3, 4})
                ASSERT_NO_FATAL_FAILURE(CheckFloatOutputGraphReplay<TypeParam>(stream, op, family, padded, channels));
}

TEST(OpTvResize, tensor_u8_float_output_preserves_cubic_overshoot)
{
    Stream           stream;
    cvcuda::TvResize op;
    for (const char *layout : kLayouts)
    {
        GuardedTensor        input(layout, nvcv::TYPE_U8, 1, 3, 8, 3, false);
        GuardedTensor        output(layout, nvcv::TYPE_F32, 1, 7, 32, 3, false);
        std::vector<uint8_t> pixels(3 * 8 * 3);
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 8; ++x) std::fill_n(pixels.begin() + (y * 8 + x) * 3, 3, x < 4 ? 0 : 255);
        input.Set(0, pixels);
        input.Upload();
        auto workspace
            = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, 3, 8, 7, 32, 3, NVCV_INTERP_CUBIC, true));
        op(stream.value, workspace.get(), input.tensor, output.tensor, NVCV_INTERP_CUBIC, true);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        auto values = output.Get<float>(0);
        EXPECT_LT(*std::min_element(values.begin(), values.end()), 0.f);
        EXPECT_GT(*std::max_element(values.begin(), values.end()), 255.f);
    }
}

template<class T>
void CheckFloatOutputWideStride(Stream &stream, cvcuda::TvResize &op, uint8_t *sourcePointer,
                                uint8_t *destinationPointer, const char *layout, Family family)
{
    int channels = std::string(layout) == "CHW" ? 2 : 3;
    int count    = layout[0] == 'N' ? 2 : 1;
    SCOPED_TRACE(::testing::Message() << layout << " mode=" << family.mode << " AA=" << family.aa);
    WideStrideTensor   source(sourcePointer, layout, Dtype<T>(), 3, 8, channels, true);
    WideStrideTensor   destination(destinationPointer, layout, nvcv::TYPE_F32, 2, 7, channels, true);
    std::vector<T>     pixels;
    std::vector<float> expected;
    for (int b = 0; b < count; ++b)
    {
        auto input = Input<T>(3, 8, channels, 123 + b);
        pixels.insert(pixels.end(), input.begin(), input.end());
        std::vector<float> values;
        for (auto value : input) values.push_back(tvgold::Float(value));
        auto gold = tvgold::Resize(values, 3, 8, 2, 7, channels, family.mode, family.aa);
        expected.insert(expected.end(), gold.begin(), gold.end());
    }
    ASSERT_NO_FATAL_FAILURE(source.Set(pixels));
    ASSERT_NO_FATAL_FAILURE(destination.Set(std::vector<float>(expected.size())));
    auto ws
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(count, 3, 8, 2, 7, channels, family.mode, family.aa));
    op(stream.value, ws.get(), source.tensor, destination.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    auto actual = destination.Get<float>();
    EXPECT_TRUE(tvgold::WithinTolerance(expected, actual, family.mode, family.aa, false))
        << DifferenceContext(expected, actual);
    auto unchanged = source.Get<T>();
    ASSERT_EQ(pixels.size(), unchanged.size());
    EXPECT_EQ(0, std::memcmp(pixels.data(), unchanged.data(), pixels.size() * sizeof(T)));
}

TYPED_TEST(OpTvResize, tensor_float_output_offsets_above_uint_max)
{
    uint8_t *sourcePointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&sourcePointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> sourceOwner(sourcePointer, &cudaFree);
    uint8_t                                      *destinationPointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&destinationPointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> destinationOwner(destinationPointer, &cudaFree);
    Stream                                        stream;
    cvcuda::TvResize                              op;
    for (const char *layout : kLayouts)
        for (auto family : kQueryFamilies)
            ASSERT_NO_FATAL_FAILURE(
                CheckFloatOutputWideStride<TypeParam>(stream, op, sourcePointer, destinationPointer, layout, family));
}

TYPED_TEST(OpTvResize, tensor_offsets_above_uint_max)
{
    uint8_t *sourcePointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&sourcePointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> sourceOwner(sourcePointer, &cudaFree);
    uint8_t                                      *destinationPointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&destinationPointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> destinationOwner(destinationPointer, &cudaFree);
    Stream                                        stream;
    cvcuda::TvResize                              op;
    for (const char *layout : kLayouts)
        for (size_t caseIndex = 0; caseIndex < 2 * kQueryFamilies.size(); ++caseIndex)
        {
            bool   identity          = caseIndex >= kQueryFamilies.size();
            Family family            = kQueryFamilies[caseIndex % kQueryFamilies.size()];
            int    channels          = std::string(layout) == "CHW" ? 2 : 3;
            int    samples           = layout[0] == 'N' ? 2 : 1;
            int    destinationHeight = identity ? 3 : 2;
            int    destinationWidth  = identity ? 8 : 7;
            SCOPED_TRACE(::testing::Message() << layout << " identity=" << identity << " mode=" << family.mode
                                              << " antialias=" << family.aa);
            GuardedTensor referenceInput(layout, Dtype<TypeParam>(), samples, 3, 8, channels);
            GuardedTensor referenceOutput(layout, Dtype<TypeParam>(), samples, destinationHeight, destinationWidth,
                                          channels);
            std::vector<TypeParam> input;
            std::vector<TypeParam> expected;
            for (int batch = 0; batch < samples; ++batch)
            {
                auto pixels = Input<TypeParam>(3, 8, channels, 1234 + batch);
                referenceInput.Set(batch, pixels);
                input.insert(input.end(), pixels.begin(), pixels.end());
            }
            referenceInput.Upload();
            auto workspace = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(
                samples, 3, 8, destinationHeight, destinationWidth, channels, family.mode, family.aa));
            op(stream.value, workspace.get(), referenceInput.tensor, referenceOutput.tensor, family.mode, family.aa);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            referenceOutput.Download();
            for (int batch = 0; batch < samples; ++batch)
            {
                auto pixels = referenceOutput.Get<TypeParam>(batch);
                expected.insert(expected.end(), pixels.begin(), pixels.end());
            }
            for (auto wide : {
                     std::array<bool, 2>{ true, false},
                     {false,  true},
                     { true,  true}
            })
            {
                SCOPED_TRACE(::testing::Message() << "source wide=" << wide[0] << " destination wide=" << wide[1]);
                WideStrideTensor source(sourcePointer, layout, Dtype<TypeParam>(), 3, 8, channels, wide[0]);
                WideStrideTensor destination(destinationPointer, layout, Dtype<TypeParam>(), destinationHeight,
                                             destinationWidth, channels, wide[1]);
                ASSERT_NO_FATAL_FAILURE(SetWideBuffers(source, destination, input, expected.size()));
                op(stream.value, workspace.get(), source.tensor, destination.tensor, family.mode, family.aa);
                ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
                auto actual = destination.Get<TypeParam>();
                EXPECT_TRUE(tvgold::WithinTolerance(expected, actual, family.mode, family.aa, identity));
                auto unchanged = source.Get<TypeParam>();
                ASSERT_EQ(input.size(), unchanged.size());
                EXPECT_EQ(0, std::memcmp(input.data(), unchanged.data(), input.size() * sizeof(TypeParam)));
            }
        }
}

TYPED_TEST(OpTvResize, optimized_filter_sample_offsets_above_uint_max)
{
    uint8_t *sourcePointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&sourcePointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> sourceOwner(sourcePointer, &cudaFree);
    uint8_t                                      *destinationPointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&destinationPointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> destinationOwner(destinationPointer, &cudaFree);
    Stream                                        stream;
    cvcuda::TvResize                              op;
    for (const char *layout : {"NHWC", "NCHW"})
        for (Family family : kFamilies)
        {
            if (tvgold::Nearest(family.mode))
            {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << layout << " mode=" << family.mode << " antialias=" << family.aa);
            std::vector<TypeParam> input;
            std::vector<TypeParam> expected;
            for (int batch = 0; batch < 2; ++batch)
            {
                auto pixels = Input<TypeParam>(17, 17, 3, 1234 + batch);
                auto gold   = tvgold::Resize(pixels, 17, 17, 16, 16, 3, family.mode, family.aa);
                input.insert(input.end(), pixels.begin(), pixels.end());
                expected.insert(expected.end(), gold.begin(), gold.end());
            }
            auto workspace
                = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(2, 17, 17, 16, 16, 3, family.mode, family.aa));
            for (auto wide : {
                     std::array<bool, 2>{ true, false},
                     {false,  true},
                     { true,  true}
            })
            {
                SCOPED_TRACE(::testing::Message() << "source wide=" << wide[0] << " destination wide=" << wide[1]);
                WideStrideTensor source(sourcePointer, layout, Dtype<TypeParam>(), 17, 17, 3, wide[0]);
                WideStrideTensor destination(destinationPointer, layout, Dtype<TypeParam>(), 16, 16, 3, wide[1]);
                ASSERT_NO_FATAL_FAILURE(SetWideBuffers(source, destination, input, expected.size()));
                op(stream.value, workspace.get(), source.tensor, destination.tensor, family.mode, family.aa);
                ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
                EXPECT_TRUE(
                    tvgold::WithinTolerance(expected, destination.Get<TypeParam>(), family.mode, family.aa, false));
                auto unchanged = source.Get<TypeParam>();
                ASSERT_EQ(input.size(), unchanged.size());
                EXPECT_EQ(0, std::memcmp(input.data(), unchanged.data(), input.size() * sizeof(TypeParam)));
            }
        }
}

using WideAxisWindows = std::array<std::array<uint8_t, 64>, 2>;

template<class PixelType>
WideAxisWindows MakeWideAxisWindows(const std::vector<PixelType> &values, int width, int height, int channels)
{
    WideAxisWindows windows;
    for (auto &window : windows) window.fill(GuardedTensor::kSentinel);
    for (int pixelIndex = 0; pixelIndex < height * width * channels; ++pixelIndex)
    {
        int    column      = pixelIndex / channels % width;
        int    windowIndex = channels == 2 ? pixelIndex % channels : pixelIndex / (width * channels);
        size_t offset      = WideStrideTensor::kGuard + column * sizeof(PixelType);
        std::memcpy(windows[windowIndex].data() + offset, &values[pixelIndex], sizeof(PixelType));
    }
    return windows;
}

nvcv::Tensor MakeWideAxisTensor(uint8_t *storage, const char *layout, nvcv::DataType dtype, int width, int height,
                                int channels)
{
    nvcv::TensorLayout      layoutInfo(layout);
    std::array<int64_t, 4>  shape{};
    NVCVTensorBufferStrided buffer{};
    buffer.basePtr = reinterpret_cast<NVCVByte *>(storage + WideStrideTensor::kGuard);
    int64_t plane  = channels == 2 ? WideStrideTensor::kWideOffset : dtype.strideBytes();
    for (int axisIndex = 0; axisIndex < layoutInfo.rank(); ++axisIndex)
    {
        char axis                 = layoutInfo[axisIndex];
        shape[axisIndex]          = AxisExtent(axis, 1, height, width, channels);
        buffer.strides[axisIndex] = AxisExtent(axis, WideStrideTensor::kWideOffset, WideStrideTensor::kWideOffset,
                                               dtype.strideBytes(), plane);
    }
    return nvcv::TensorWrapData(
        nvcv::TensorDataStridedCuda(nvcv::TensorShape(shape.data(), layoutInfo.rank(), layoutInfo), dtype, buffer));
}

template<class PixelType>
void ReadWideAxisWindows(uint8_t *sourcePointer, uint8_t *destinationPointer, const WideAxisWindows &sourceWindows,
                         WideAxisWindows expectedWindows, int width, int channels, std::vector<PixelType> &values)
{
    for (int index = 0; index < 2; ++index)
    {
        size_t                  offset = index * WideStrideTensor::kWideOffset;
        std::array<uint8_t, 64> actual{};
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(actual.data(), destinationPointer + offset, actual.size(), cudaMemcpyDeviceToHost));
        int firstPixel  = channels == 2 ? index : index * width;
        int pixelStride = channels == 2 ? channels : 1;
        int pixelEnd    = channels == 2 ? width * channels : (index + 1) * width;
        for (int valueIndex = firstPixel; valueIndex < pixelEnd; valueIndex += pixelStride)
        {
            int    column      = valueIndex / channels % width;
            size_t pixelOffset = WideStrideTensor::kGuard + column * sizeof(PixelType);
            std::memcpy(&values[valueIndex], actual.data() + pixelOffset, sizeof(PixelType));
            std::memcpy(expectedWindows[index].data() + pixelOffset, actual.data() + pixelOffset, sizeof(PixelType));
        }
        EXPECT_EQ(expectedWindows[index], actual);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(actual.data(), sourcePointer + offset, actual.size(), cudaMemcpyDeviceToHost));
        EXPECT_EQ(sourceWindows[index], actual);
    }
}

template<class PixelType>
void RunWideRowAndChannelOffsets(const char *layout, std::pair<int, int> resizeWidths, Stream &stream,
                                 cvcuda::TvResize &op, uint8_t *sourcePointer, uint8_t *destinationPointer)
{
    auto [sourceWidth, destinationWidth] = resizeWidths;
    char                   wideAxis      = std::string(layout).find("CHW") != std::string::npos ? 'C' : 'H';
    int                    channels      = wideAxis == 'C' ? 2 : 1;
    int                    height        = wideAxis == 'H' ? 2 : 1;
    std::vector<PixelType> pixels(height * sourceWidth * channels);
    for (int pixelIndex = 0; pixelIndex < height * sourceWidth * channels; ++pixelIndex)
    {
        int column         = pixelIndex / channels % sourceWidth;
        int windowIndex    = wideAxis == 'C' ? pixelIndex % channels : pixelIndex / sourceWidth;
        pixels[pixelIndex] = tvgold::Store<PixelType>(35.f + 30.f * static_cast<float>(column)
                                                      + 14.f * static_cast<float>(windowIndex));
    }
    auto sourceWindows  = MakeWideAxisWindows(pixels, sourceWidth, height, channels);
    auto initialWindows = MakeWideAxisWindows(std::vector<PixelType>(height * destinationWidth * channels),
                                              destinationWidth, height, channels);
    std::array<uint8_t, 64> narrowWindow;
    narrowWindow.fill(GuardedTensor::kSentinel);
    size_t narrowOffset = WideStrideTensor::kWideOffset & UINT_MAX;
    for (Family family : kQueryFamilies)
    {
        SCOPED_TRACE(::testing::Message() << layout << " axis=" << wideAxis << " width=" << sourceWidth << "->"
                                          << destinationWidth << " mode=" << family.mode << " antialias=" << family.aa);
        auto source = MakeWideAxisTensor(sourcePointer, layout, Dtype<PixelType>(), sourceWidth, height, channels);
        auto destination
            = MakeWideAxisTensor(destinationPointer, layout, Dtype<PixelType>(), destinationWidth, height, channels);
        auto gold
            = tvgold::Resize(pixels, height, sourceWidth, height, destinationWidth, channels, family.mode, family.aa);
        auto                   expectedWindows = MakeWideAxisWindows(gold, destinationWidth, height, channels);
        std::vector<PixelType> actualValues(gold.size());
        for (auto pointer : {sourcePointer, destinationPointer})
            ASSERT_EQ(cudaSuccess, cudaMemcpy(pointer + narrowOffset, narrowWindow.data(), narrowWindow.size(),
                                              cudaMemcpyHostToDevice));
        for (int index = 0; index < 2; ++index)
        {
            size_t offset = index * WideStrideTensor::kWideOffset;
            ASSERT_EQ(cudaSuccess, cudaMemcpy(sourcePointer + offset, sourceWindows[index].data(),
                                              sourceWindows[index].size(), cudaMemcpyHostToDevice));
            ASSERT_EQ(cudaSuccess, cudaMemcpy(destinationPointer + offset, initialWindows[index].data(),
                                              initialWindows[index].size(), cudaMemcpyHostToDevice));
        }
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
        auto workspace = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(
            1, height, sourceWidth, height, destinationWidth, channels, family.mode, family.aa));
        op(stream.value, workspace.get(), source, destination, family.mode, family.aa);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        ASSERT_NO_FATAL_FAILURE(ReadWideAxisWindows(sourcePointer, destinationPointer, sourceWindows, expectedWindows,
                                                    destinationWidth, channels, actualValues));
        EXPECT_TRUE(
            tvgold::WithinTolerance(gold, actualValues, family.mode, family.aa, sourceWidth == destinationWidth))
            << DifferenceContext(gold, actualValues);
        for (auto pointer : {sourcePointer, destinationPointer})
        {
            std::array<uint8_t, 64> actual{};
            ASSERT_EQ(cudaSuccess,
                      cudaMemcpy(actual.data(), pointer + narrowOffset, actual.size(), cudaMemcpyDeviceToHost));
            EXPECT_EQ(narrowWindow, actual);
        }
    }
}

TYPED_TEST(OpTvResize, row_and_channel_offsets_above_uint_max)
{
    uint8_t *sourcePointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&sourcePointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> sourceOwner(sourcePointer, &cudaFree);
    uint8_t                                      *destinationPointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&destinationPointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> destinationOwner(destinationPointer, &cudaFree);
    Stream                                        stream;
    cvcuda::TvResize                              op;
    for (const char *layout : kLayouts)
    {
        int                                copyWidth = std::string(layout).find("CHW") != std::string::npos ? 1 : 2;
        std::array<std::pair<int, int>, 4> resizeWidths{
            {{copyWidth, copyWidth}, {2, 1}, {1, 2}, {2, 4}}
        };
        for (auto widths : resizeWidths)
            ASSERT_NO_FATAL_FAILURE(
                RunWideRowAndChannelOffsets<TypeParam>(layout, widths, stream, op, sourcePointer, destinationPointer));
    }
}

TYPED_TEST(OpTvResize, image_row_offsets_above_uint_max)
{
    uint8_t *sourcePointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&sourcePointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> sourceOwner(sourcePointer, &cudaFree);
    uint8_t                                      *destinationPointer = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(reinterpret_cast<void **>(&destinationPointer), WideStrideTensor::kAllocation));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> destinationOwner(destinationPointer, &cudaFree);
    Stream                                        stream;
    cvcuda::TvResize                              op;
    auto                                          input = Input<TypeParam>(5, 8, 3, 1234);
    for (Family family : kQueryFamilies)
        for (auto wide : {
                 std::array<bool, 2>{ true, false},
                 {false,  true},
                 { true,  true}
        })
        {
            SCOPED_TRACE(::testing::Message() << "mode=" << family.mode << " antialias=" << family.aa
                                              << " source wide=" << wide[0] << " destination wide=" << wide[1]);
            WideStrideTensor source(sourcePointer, "HWC", Dtype<TypeParam>(), 5, 8, 3, wide[0]);
            WideStrideTensor destination(destinationPointer, "HWC", Dtype<TypeParam>(), 5, 7, 3, wide[1]);
            ASSERT_NO_FATAL_FAILURE(SetWideBuffers(source, destination, input, 5 * 7 * 3));
            nvcv::ImageBatchVarShape sourceBatch(1);
            nvcv::ImageBatchVarShape destinationBatch(1);
            auto                     format = Format(Dtype<TypeParam>(), 3);
            sourceBatch.pushBack(source.AsImage(format));
            destinationBatch.pushBack(destination.AsImage(format));
            auto workspace
                = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, 5, 8, 5, 7, 3, family.mode, family.aa));
            op(stream.value, workspace.get(), sourceBatch, destinationBatch, family.mode, family.aa);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            auto expected = tvgold::Resize(input, 5, 8, 5, 7, 3, family.mode, family.aa);
            EXPECT_TRUE(tvgold::WithinTolerance(expected, destination.Get<TypeParam>(), family.mode, family.aa, false));
            auto unchanged = source.Get<TypeParam>();
            ASSERT_EQ(input.size(), unchanged.size());
            EXPECT_EQ(0, std::memcmp(input.data(), unchanged.data(), input.size() * sizeof(TypeParam)));
        }
}

TEST(OpTvResize, kf_planar_u8_cubic_antialias_geometries)
{
    // Geometry matrix from the optimized kernel, with enough samples to check
    // plane/sample addressing; benchmark runs cover the original batch sizes.
    const int shapes[][4] = {
        {1080, 1920, 448, 448},
        {1081, 1919, 447, 449},
        { 720, 1280, 448, 448},
        { 480,  854, 224, 224},
        {2160, 3840, 448, 640},
        { 513,  769, 257, 383},
        { 225,  337, 448, 672},
        {  97,  131,  31,  43},
        {  33,   35,  17,  19},
        { 481,  853, 480, 854},
        {  32,   36,  17,  19},
        {   1,    5,   3,   9},
        {   9,    1,   7,   3},
        {  13,   17,  13,  17},
        { 257,  193,  17,  19},
        {  32,   36,  17,  36},
        {  32,   36,  32,  19}
    };
    for (const auto &shape : shapes)
        RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, shape[0], shape[1], shape[2], shape[3],
                           Pattern::Random, 2, false);
}

TEST(OpTvResize, kf_planar_u8_cubic_antialias_tap_windows)
{
    // Exercise every compiled packed-tap width, plus the two-pass upscale.
    for (int chunks = 1; chunks <= 8; ++chunks)
    {
        int sw = chunks == 1 ? 47 : (chunks - 1) * 63;
        RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 129, sw, 65, 63, Pattern::Checkerboard, 2, false,
                           chunks % 4, (chunks + 1) % 4);
    }
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 33, 47, 65, 64, Pattern::Ramp, 2, false);
}

void CheckPlanarAntialiasGraphReplay(int channels, bool fusedGold = false,
                                     NVCVInterpolationType mode = NVCV_INTERP_CUBIC, const char *layout = "NCHW",
                                     bool padded = false, int inputOffset = 1, int outputOffset = 3, int rowPadding = 0)
{
    SCOPED_TRACE(::testing::Message() << "C=" << channels << " mode=" << mode << " layout=" << layout
                                      << " padded=" << padded << " inputOffset=" << inputOffset
                                      << " outputOffset=" << outputOffset << " rowPadding=" << rowPadding);
    const int        samples = std::string(layout).find('N') == std::string::npos ? 1 : 2;
    Stream           stream;
    cvcuda::TvResize op;
    GuardedTensor    input(layout, nvcv::TYPE_U8, samples, 129, 193, channels, padded, inputOffset, rowPadding);
    GuardedTensor    output(layout, nvcv::TYPE_U8, samples, 65, 63, channels, padded, outputOffset, rowPadding);
    for (int b = 0; b < samples; ++b)
    {
        input.Set(b, Input<uint8_t>(129, 193, channels, 1234 + b, Pattern::Random));
        output.Set(b, std::vector<uint8_t>(65 * 63 * channels));
    }
    input.Upload();
    output.Upload();
    auto workspace
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(samples, 129, 193, 65, 63, channels, mode, true));
    op(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    op(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int round = 0; round < 3; ++round)
    {
        std::vector<std::vector<uint8_t>> values(samples);
        for (int b = 0; b < samples; ++b)
        {
            values[b] = Input<uint8_t>(129, 193, channels, 4321 + round * samples + b, Pattern::Random);
            input.Set(b, values[b]);
        }
        input.Upload();
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        for (int b = 0; b < samples; ++b)
        {
            auto gold = fusedGold ? tvaa1integergold::Resize(values[b], 129, 193, 65, 63, channels, mode)
                                  : tvgold::Resize(values[b], 129, 193, 65, 63, channels, mode, true);
            EXPECT_EQ(gold, output.Get<uint8_t>(b));
        }
        output.CheckPadding();
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

void CheckAntialiasC1GraphOffsets(const char *layout, NVCVInterpolationType mode)
{
    for (bool padded : {false, true})
        for (int offset = 0; offset < 4; ++offset)
            CheckPlanarAntialiasGraphReplay(1, true, mode, layout, padded, offset, (offset + 2) % 4,
                                            padded ? offset + 1 : 0);
}

TEST(OpTvResize, aa_extension_c1_interleaved_graph_offsets_and_padding)
{
    for (const char *layout : {"HWC", "NHWC"})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC}) CheckAntialiasC1GraphOffsets(layout, mode);
}

TEST(OpTvResize, kf_planar_u8_cubic_antialias_graph_replay)
{
    CheckPlanarAntialiasGraphReplay(3);
}

TEST(OpTvResize, kf_planar_u8_cubic_antialias_alignment_and_tails)
{
    const int shapes[][4] = {
        { 32,  36, 17, 19},
        {129, 193, 65, 63},
        { 33,  35, 65, 71}
    };
    for (const auto &shape : shapes)
        for (int offset = 0; offset < 4; ++offset)
            RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, shape[0], shape[1], shape[2], shape[3],
                               Pattern::Random, 2, false, offset, (offset + 1) % 4);
}

TEST(OpTvResize, kf_planar_u8_cubic_antialias_real_offsets_and_fallbacks)
{
    // Keep actual CUDA pointers offset: cloning/rebasing would hide word-load
    // overreads. Guards also cover stores and strided fallback padding.
    const int shapes[][4] = {
        { 32,  36,  17,  19},
        { 73,  97,  31,  44},
        { 73,  97,  31,  43},
        {225, 337, 448, 672}
    };
    for (const auto &shape : shapes)
        for (int offset = 0; offset < 4; ++offset)
            for (bool padded : {false, true})
                RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, shape[0], shape[1], shape[2], shape[3],
                                   Pattern::Random, 2, padded, offset, (offset + 1) % 4, padded ? 1 : 0);
    for (Pattern pattern : {Pattern::Ramp, Pattern::Constant, Pattern::Checkerboard})
        RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 73, 97, 31, 43, pattern, 2, false, 1, 3);
}

TEST(OpTvResize, planar_five_channel_cubic_antialias_exact)
{
    const std::array shapes{
        std::array<int, 4>{129, 193,  65, 64},
         std::array<int, 4>{129, 193,  65, 63},
         std::array<int, 4>{ 33,  47,  65, 64},
        std::array<int, 4>{ 32,  36,  17, 19},
         std::array<int, 4>{ 65, 193, 129, 63},
         std::array<int, 4>{ 73,  97,  31, 43},
        std::array<int, 4>{ 17,  19,   1,  3},
         std::array<int, 4>{ 17,  19,   3,  1}
    };
    for (const char *layout : {"CHW", "NCHW"})
        for (const auto &shape : shapes)
            for (int storage = 0; storage < 8; ++storage)
            {
                int  offset = storage / 2;
                bool padded = storage % 2 != 0;
                RunTensor<uint8_t>(layout, 5, {NVCV_INTERP_CUBIC, true}, shape[0], shape[1], shape[2], shape[3],
                                   Pattern::Random, 0, padded, offset, (offset + 1) % 4, padded ? 1 : 0, true);
            }
    for (int chunks = 1; chunks <= 8; ++chunks)
    {
        int sw = chunks == 1 ? 47 : (chunks - 1) * 63;
        RunTensor<uint8_t>("NCHW", 5, {NVCV_INTERP_CUBIC, true}, 129, sw, 65, 63, Pattern::Checkerboard, 2, false,
                           chunks % 4, (chunks + 1) % 4, 0, true);
    }
}

TEST(OpTvResize, planar_five_channel_cubic_antialias_graph_replay)
{
    CheckPlanarAntialiasGraphReplay(5, true);
}

void CheckExactExtensionShapes(const char *layout, int channels, Family family,
                               const std::vector<std::array<int, 4>> &shapes)
{
    for (const auto &shape : shapes)
        for (int storage = 0; storage < 4; ++storage)
            RunTensor<uint8_t>(layout, channels, family, shape[0], shape[1], shape[2], shape[3],
                               storage < 2 ? Pattern::Random : Pattern::Checkerboard, 0, storage % 2, storage,
                               (storage + 1) % 4, storage % 2, true);
}

void CheckPlanarAntialiasTapWindows(const char *layout, int channels, NVCVInterpolationType mode)
{
    int tapWindowWidth = mode == NVCV_INTERP_LINEAR ? 126 : 63;
    for (int chunks = 1; chunks <= 8; ++chunks)
    {
        int width = chunks == 1 ? 47 : (chunks - 1) * tapWindowWidth;
        RunTensor<uint8_t>(layout, channels, {mode, true}, 129, width, 65, 63, Pattern::Random, 0, false, chunks % 4,
                           (chunks + 1) % 4, 0, true);
    }
    RunTensor<uint8_t>(layout, channels, {mode, true}, 33, 47, 65, 64, Pattern::Checkerboard, 0, false, 1, 3, 0, true);
    RunTensor<uint8_t>(layout, channels, {mode, true}, 73, 97, 31, 43, Pattern::Random, 0, true, 1, 3, 1, true);
}

TEST(OpTvResize, aa_extension_interleaved_tiles_exact)
{
    const std::vector<std::array<int, 4>> shapes{
        std::array<int, 4>{ 73,  97, 31, 31},
        { 73,  97, 32, 32},
        { 73,  97, 33, 33},
        {129, 193, 65, 63},
        {129, 193, 65, 64},
        {129, 193, 65, 65},
        { 33,  47, 65, 71},
        { 32,  36, 17, 19}
    };
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            for (const char *layout : {"HWC", "NHWC"})
                CheckExactExtensionShapes(layout, channels, {mode, true}, shapes);
}

TEST(OpTvResize, aa_extension_planar_channels_tap_windows_exact)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4, 5})
            for (const char *layout : {"CHW", "NCHW"}) CheckPlanarAntialiasTapWindows(layout, channels, mode);
}

TEST(OpTvResize, planar_float_cubic_antialias_moderate_downscale)
{
    for (int channels : {3, 4})
        for (bool padded : {false, true})
            for (int width : {128, 131})
                ASSERT_NO_FATAL_FAILURE(RunTensor<float>("NCHW", channels, {NVCV_INTERP_CUBIC, true}, 216, 384, 72,
                                                         width, Pattern::Random, 32, padded));
}

TEST(OpTvResize, aa_extension_planar_linear_and_channels_graph_replay)
{
    for (int channels : {1, 3, 4, 5}) CheckPlanarAntialiasGraphReplay(channels, true, NVCV_INTERP_LINEAR);
    for (int channels : {1, 4}) CheckPlanarAntialiasGraphReplay(channels, true, NVCV_INTERP_CUBIC);
}

TEST(OpTvResize, non_aa_extension_integer_fma_exact)
{
    const std::vector<std::array<int, 4>> shapes{
        std::array<int, 4>{ 73,  97, 31, 31},
        { 73,  97, 32, 32},
        { 73,  97, 33, 33},
        {129, 193, 65, 63},
        {129, 193, 65, 64},
        {129, 193, 65, 65},
        { 33,  47, 65, 71},
        { 32,  36, 17, 19},
        {  1,   7,  4, 11},
        {  7,   1, 11,  4},
        { 17,  31, 17, 65},
        { 17,  31,  9, 31}
    };
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            for (const char *layout : kLayouts) CheckExactExtensionShapes(layout, channels, {mode, false}, shapes);
}

TEST(OpTvResize, linear_interleaved_u8_general_randomized)
{
    for (int channels : {1, 3, 4})
    {
        for (auto dims : {
                 std::array<int, 4>{1080, 1920,  720, 1280},
                 {2160, 3840, 1080, 1920},
                 {1080, 1920,  224,  224},
                 {1081, 1921,  719, 1281},
                 { 720, 1280, 1080, 1920},
                 {1080, 1920,  720, 1920},
                 {1080, 1920, 1080, 1280}
        })
            RunTensor<uint8_t>("NHWC", channels, {NVCV_INTERP_LINEAR, false}, dims[0], dims[1], dims[2], dims[3],
                               Pattern::Random, 1, true);
    }
    for (int channels : {3, 4})
        RunVarShape<uint8_t>(channels,
                             {
                                 NVCV_INTERP_LINEAR, false
        },
                             {{1081, 1921, 719, 1281}, {720, 1280, 1080, 1920}, {1080, 1920, 720, 1920}});
}

TYPED_TEST(OpTvResize, independent_gold_all_families_layouts_channels)
{
    for (auto family : kFamilies)
        for (auto layout : kLayouts) RunLayoutChannels<TypeParam>(layout, family, true);
}

TYPED_TEST(OpTvResize, varshape_correct_output_all_families_channels)
{
    for (auto family : kFamilies)
        for (int channels : {1, 3, 4})
            RunVarShape<TypeParam>(channels, family,
                                   {
                                       {13, 17,  7, 11},
                                       { 9, 21, 14, 10},
                                       { 1,  7,  4,  3}
            });
}

TYPED_TEST(OpTvResize, exact_identity_and_geometry)
{
    const std::vector<std::array<int, 4>> sizes{
        {48, 64, 48, 64},
        { 1,  1,  3,  5},
        { 1,  7,  4, 11},
        { 7,  1, 11,  4},
        { 1,  7,  4,  3},
        { 7,  1,  3,  4},
        { 9,  7,  4,  3},
        { 7,  9,  7, 13},
        { 7,  9, 11,  9},
        { 7,  9,  7,  5},
        { 7,  9,  3,  9},
        { 8, 12,  4,  6},
        { 4,  6,  8, 12},
        {13, 17,  7, 23},
        {17, 13, 23,  7}
    };
    for (auto family : kFamilies)
    {
        for (auto size : sizes)
            for (auto layout : kLayouts) RunTensor<TypeParam>(layout, 1, family, size[0], size[1], size[2], size[3]);
        RunVarShape<TypeParam>(1, family, sizes);
    }
}

template<class PixelType>
void CheckVarShapeBatchAgainstSingles(int channels, Family family, const std::vector<std::array<int, 4>> &sizes,
                                      bool exportBeforeSubmit = false, bool capture = false)
{
    auto                                        count = static_cast<int>(sizes.size());
    Stream                                      stream;
    Stream                                      producer;
    cvcuda::TvResize                            operation;
    nvcv::ImageBatchVarShape                    input(count);
    nvcv::ImageBatchVarShape                    output(count);
    std::vector<std::unique_ptr<GuardedTensor>> sources;
    std::vector<std::unique_ptr<GuardedTensor>> destinations;
    std::vector<std::unique_ptr<GuardedTensor>> singles;
    std::vector<std::vector<PixelType>>         values(count);
    std::vector<int32_t>                        sourceHeights(count);
    std::vector<int32_t>                        sourceWidths(count);
    std::vector<int32_t>                        destinationHeights(count);
    std::vector<int32_t>                        destinationWidths(count);
    for (int sample = 0; sample < count; ++sample)
    {
        auto size                  = sizes[sample];
        sourceHeights[sample]      = size[0];
        sourceWidths[sample]       = size[1];
        destinationHeights[sample] = size[2];
        destinationWidths[sample]  = size[3];
        sources.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[0], size[1], channels));
        destinations.emplace_back(
            std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[2], size[3], channels));
        singles.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[2], size[3], channels));
        values[sample] = Input<PixelType>(size[0], size[1], channels, 789 + sample);
        if (family.mode == NVCV_INTERP_NEAREST || family.mode == NVCV_INTERP_NEAREST_FLOOR)
        {
            constexpr std::array<uint32_t, 8> patterns{0x00000000, 0x80008000, 0x7fc17e35, 0xffc1fe71,
                                                       0x00010001, 0x3f803c00, 0xffff7fff, 0x1234abcd};
            for (size_t scalar = 0; scalar < values[sample].size(); ++scalar)
            {
                uint32_t bits = patterns[(scalar + sample) % patterns.size()];
                std::memcpy(static_cast<void *>(&values[sample][scalar]), &bits, sizeof(PixelType));
            }
        }
        sources[sample]->Set(0, values[sample]);
        sources[sample]->Upload();
        destinations[sample]->Set(0, std::vector<PixelType>(size_t(size[2]) * size[3] * channels));
        singles[sample]->Set(0, std::vector<PixelType>(size_t(size[2]) * size[3] * channels));
        input.pushBack(sources[sample]->AsImage(Format(Dtype<PixelType>(), channels)));
        output.pushBack(destinations[sample]->AsImage(Format(Dtype<PixelType>(), channels)));
    }
    auto workspace = cvcuda::AllocateWorkspace(
        operation.getWorkspaceRequirements(count, sourceHeights.data(), sourceWidths.data(), destinationHeights.data(),
                                           destinationWidths.data(), channels, family.mode, family.aa));
    for (int sample = 0; sample < count; ++sample)
    {
        nvcv::ImageBatchVarShape singleInput(1);
        nvcv::ImageBatchVarShape singleOutput(1);
        singleInput.pushBack(input[sample]);
        singleOutput.pushBack(singles[sample]->AsImage(Format(Dtype<PixelType>(), channels)));
        operation(stream.value, workspace.get(), singleInput, singleOutput, family.mode, family.aa);
    }
    if (exportBeforeSubmit)
    {
        ASSERT_TRUE(input.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(producer.value));
        ASSERT_TRUE(output.exportData<nvcv::ImageBatchVarShapeDataStridedCuda>(producer.value));
    }
    if (capture)
    {
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    }
    operation(stream.value, workspace.get(), input, output, family.mode, family.aa);
    if (capture)
    {
        cudaGraph_t     graph;
        cudaGraphExec_t executable;
        ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
        ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
        ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    }
    if (!capture)
    {
        operation(stream.value, workspace.get(), input, output, family.mode, family.aa);
    }
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(producer.value));
    for (int sample = 0; sample < count; ++sample)
    {
        SCOPED_TRACE(::testing::Message()
                     << "sample=" << sample << " channels=" << channels << " mode=" << family.mode);
        destinations[sample]->Download();
        singles[sample]->Download();
        auto actual = destinations[sample]->Get<PixelType>(0);
        auto single = singles[sample]->Get<PixelType>(0);
        EXPECT_EQ(0, std::memcmp(actual.data(), single.data(), actual.size() * sizeof(PixelType)));
        auto gold = tvgold::Resize(values[sample], sizes[sample][0], sizes[sample][1], sizes[sample][2],
                                   sizes[sample][3], channels, family.mode, family.aa);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, family.mode, family.aa));
        destinations[sample]->CheckPadding();
        singles[sample]->CheckPadding();
        sources[sample]->Download();
        auto unchanged = sources[sample]->Get<PixelType>(0);
        EXPECT_EQ(0, std::memcmp(values[sample].data(), unchanged.data(), unchanged.size() * sizeof(PixelType)));
        sources[sample]->CheckPadding();
    }
}

TYPED_TEST(OpTvResize, varshape_nearest_batch_exact_bits_geometry_and_clean_exports)
{
    const std::vector<std::array<int, 4>> sizes{
        {13, 257,  7, 129},
        {31,   5, 17,  19},
        { 1,   1,  3,   5},
        { 1,   7,  4,   7},
        { 7,   1,  7,  11},
        { 9,  17,  9,  17},
        { 3,   5, 11,   9}
    };
    for (int channels : {1, 3, 4})
        for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
            for (bool antialias : {false, true})
                ASSERT_NO_FATAL_FAILURE(
                    CheckVarShapeBatchAgainstSingles<TypeParam>(channels, {mode, antialias}, sizes, true));
}

TEST(OpTvResize, varshape_cubic_batch_exact_heterogeneous_and_mixed_fallback)
{
    std::vector<std::array<int, 4>> sizes{
        {13, 257,  7, 129},
        {31,   5, 17,  19},
        { 3,   7,  9,  13},
        {17,   9,  7,   5},
        { 1,   1,  3,   5}
    };
    for (int channels : {1, 3, 4})
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint8_t>(channels, {NVCV_INTERP_CUBIC, false}, sizes));
    sizes.push_back({7, 9, 7, 9});
    sizes.push_back({7, 9, 7, 13});
    for (int channels : {1, 3, 4})
    {
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint8_t>(channels, {NVCV_INTERP_CUBIC, false}, sizes));
        std::ranges::reverse(sizes);
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint8_t>(channels, {NVCV_INTERP_CUBIC, false}, sizes));
    }
}

TEST(OpTvResize, varshape_float3_cubic_mixed_realistic_downscale)
{
    std::vector<std::array<int, 4>> sizes(33, {3, 5, 7, 9});
    // Put the realistic downscale after a full packet, then before it.
    sizes.back() = {1080, 1920, 720, 1280};
    ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<float>(3, {NVCV_INTERP_CUBIC, false}, sizes));
    std::reverse(sizes.begin(), sizes.end());
    ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<float>(3, {NVCV_INTERP_CUBIC, false}, sizes));
}

TEST(OpTvResize, varshape_float3_cubic_general_geometries_and_packet_tails)
{
    const std::array geometries{
        std::array{ 73,  97, 31, 44},
        std::array{ 31,  47, 63, 95},
        std::array{ 37,  53, 37, 79},
        std::array{ 37,  53, 61, 53},
        std::array{ 37,  53, 61, 27},
        std::array{ 37,  53, 17, 79},
        std::array{ 37,  53, 37, 53},
        std::array{129, 257,  5,  9}
    };
    for (int count : {1, 2, 32, 33})
        for (bool clean : {false, true})
        {
            std::vector<std::array<int, 4>> sizes;
            for (int sample = 0; sample < count; ++sample) sizes.push_back(geometries[sample % geometries.size()]);
            ASSERT_NO_FATAL_FAILURE(
                CheckVarShapeBatchAgainstSingles<float>(3, {NVCV_INTERP_CUBIC, false}, sizes, clean));
            std::reverse(sizes.begin(), sizes.end());
            ASSERT_NO_FATAL_FAILURE(
                CheckVarShapeBatchAgainstSingles<float>(3, {NVCV_INTERP_CUBIC, false}, sizes, clean));
        }
    ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<float>(3,
                                                                    {
                                                                        NVCV_INTERP_CUBIC, false
    },
                                                                    {{31, 47, 63, 95}, {29, 43, 61, 97}}));
}

TEST(OpTvResize, varshape_batched_capture_replay_and_count_tails)
{
    for (int count : {1, 2, 31, 32, 33, 69})
    {
        std::vector<std::array<int, 4>> sizes(count, {3, 5, 7, 9});
        sizes.back() = {7, 257, 5, 129};
        ASSERT_NO_FATAL_FAILURE(
            CheckVarShapeBatchAgainstSingles<uint16_t>(4, {NVCV_INTERP_NEAREST_FLOOR, true}, sizes));
    }
    const std::vector<std::array<int, 4>> sizes{
        {7, 11, 3,  5},
        {5,  9, 9, 13}
    };
    for (bool clean : {false, true})
    {
        ASSERT_NO_FATAL_FAILURE(
            CheckVarShapeBatchAgainstSingles<float>(3, {NVCV_INTERP_NEAREST, false}, sizes, clean, true));
        ASSERT_NO_FATAL_FAILURE(
            CheckVarShapeBatchAgainstSingles<uint8_t>(4, {NVCV_INTERP_CUBIC, false}, sizes, clean, true));
    }
}

TEST(OpTvResize_Negative, varshape_batched_late_invalid_storage_preserves_all_outputs)
{
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    source("HWC", nvcv::TYPE_U16, 1, 9, 13, 3);
    GuardedTensor    first("HWC", nvcv::TYPE_U16, 1, 5, 7, 3);
    GuardedTensor    last("HWC", nvcv::TYPE_U16, 1, 5, 7, 3);
    const auto       untouched = first.host;
    auto             format    = Format(nvcv::TYPE_U16, 3);
    for (bool badInput : {false, true})
    {
        const auto                        &storage = badInput ? source : last;
        nvcv::ImageDataStridedCuda::Buffer buffer{};
        buffer.numPlanes                 = 1;
        buffer.planes[0].basePtr         = reinterpret_cast<NVCVByte *>(storage.allocation + storage.baseOffset);
        buffer.planes[0].width           = storage.w;
        buffer.planes[0].height          = storage.h;
        buffer.planes[0].rowStride       = static_cast<int32_t>(storage.row + 1);
        auto                     invalid = nvcv::ImageWrapData(nvcv::ImageDataStridedCuda(format, buffer));
        nvcv::ImageBatchVarShape input(2);
        nvcv::ImageBatchVarShape output(2);
        input.pushBack(source.AsImage(format));
        output.pushBack(first.AsImage(format));
        input.pushBack(badInput ? invalid : source.AsImage(format));
        output.pushBack(badInput ? last.AsImage(format) : invalid);
        NVCVWorkspace workspace{};
        for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
        {
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaTvResizeImageBatchSubmit(operation.handle(), stream.value, &workspace, input.handle(),
                                                     output.handle(), mode, false));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            first.Download();
            last.Download();
            EXPECT_EQ(untouched, first.host);
            EXPECT_EQ(untouched, last.host);
        }
    }
}

template<class TypeParam>
void CheckReformatParity(Family family, bool batched, int channels, int n = 0, int sh = 97, int sw = 113, int dh = 71,
                         int dw = 53)
{
    Stream stream;
    if (!n)
        n = batched ? 2 : 1;
    auto il = batched ? "NHWC" : "HWC";
    auto pl = batched ? "NCHW" : "CHW";
    SCOPED_TRACE(::testing::Message() << il << "->" << pl << " C=" << channels << " N=" << n << " mode=" << family.mode
                                      << " AA=" << family.aa << " " << sw << "x" << sh << "->" << dw << "x" << dh
                                      << " dtype=" << Dtype<TypeParam>());
    GuardedTensor source(il, Dtype<TypeParam>(), n, sh, sw, channels);
    GuardedTensor planarSource(pl, Dtype<TypeParam>(), n, sh, sw, channels);
    GuardedTensor direct(pl, Dtype<TypeParam>(), n, dh, dw, channels);
    GuardedTensor interleavedResult(il, Dtype<TypeParam>(), n, dh, dw, channels);
    GuardedTensor reformatted(pl, Dtype<TypeParam>(), n, dh, dw, channels);
    for (int b = 0; b < n; ++b) source.Set(b, Input<TypeParam>(sh, sw, channels, b + 61));
    source.Upload();
    cvcuda::Reformat reformat;
    reformat(stream.value, source.tensor, planarSource.tensor);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    planarSource.Download();
    for (int b = 0; b < n; ++b)
    {
        auto expected = source.Get<TypeParam>(b);
        auto actual   = planarSource.Get<TypeParam>(b);
        ASSERT_TRUE(tvgold::WithinTolerance(expected, actual, family.mode, family.aa, true))
            << "input reformat sample=" << b << " " << DifferenceContext(expected, actual);
    }
    cvcuda::TvResize op;
    auto             ws1
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(n, sh, sw, dh, dw, channels, family.mode, family.aa));
    auto ws2
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(n, sh, sw, dh, dw, channels, family.mode, family.aa));
    op(stream.value, ws1.get(), planarSource.tensor, direct.tensor, family.mode, family.aa);
    op(stream.value, ws2.get(), source.tensor, interleavedResult.tensor, family.mode, family.aa);
    reformat(stream.value, interleavedResult.tensor, reformatted.tensor);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    direct.Download();
    reformatted.Download();
    for (int b = 0; b < n; ++b)
    {
        auto expected = direct.Get<TypeParam>(b);
        auto actual   = reformatted.Get<TypeParam>(b);
        EXPECT_TRUE(tvgold::WithinTolerance(expected, actual, family.mode, family.aa, true))
            << "output parity sample=" << b << " " << DifferenceContext(expected, actual);
    }
}

TYPED_TEST(OpTvResize, planar_matches_interleaved_reformat_exactly)
{
    for (auto family : kFamilies)
        for (bool batched : {false, true})
            for (int channels : {1, 2, 3, 4})
                ASSERT_NO_FATAL_FAILURE(CheckReformatParity<TypeParam>(family, batched, channels));
}

TEST(OpTvResize, float3_cubic_general_geometries_and_batches)
{
    for (auto [sh, sw, dh, dw] : {
             std::array{ 73,  97, 31,  44},
             std::array{129, 257, 65, 128},
             std::array{257, 513, 17,  31},
             std::array{ 31,  47, 63,  95},
             std::array{ 37,  53, 37,  79},
             std::array{ 37,  53, 61,  53},
             std::array{ 37,  53, 61,  27},
             std::array{ 37,  53, 17,  79}
    })
        for (int n : {1, 4})
        {
            for (bool padded : {false, true})
                RunTensor<float>(n == 1 ? "HWC" : "NHWC", 3, {NVCV_INTERP_CUBIC, false}, sh, sw, dh, dw,
                                 Pattern::Random, n, padded);
            ASSERT_NO_FATAL_FAILURE(
                CheckReformatParity<float>({NVCV_INTERP_CUBIC, false}, n != 1, 3, n, sh, sw, dh, dw));
        }
    for (int n : {15, 16})
        for (bool padded : {false, true})
            RunTensor<float>("NHWC", 3, {NVCV_INTERP_CUBIC, false}, 259, 133, 257, 129, Pattern::Random, n, padded);
}

// NHWC takes the shared-tap and vectored kernels while NCHW keeps the per-plane kernels, so byte parity on both
// sides of each dispatch threshold pins the fast paths to the previous arithmetic.
TEST(OpTvResize, interleaved_fast_paths_match_planar_bitexactly)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
    {
        for (int channels : {3, 4})
            for (const auto &[aa, n, sh, sw, dh, dw] : {
                     std::array{0, 1, 1080, 1920,  720, 1280},
                     std::array{0, 1,  720, 1280, 1080, 1920},
                     std::array{1, 4, 1080, 1920,  720, 1280}
            })
                ASSERT_NO_FATAL_FAILURE(
                    CheckReformatParity<uint8_t>({mode, aa != 0}, true, channels, n, sh, sw, dh, dw));
        // Planar plane-count thresholds: vectored at >= 4 planes, 8192-block grids at >= 16 planes.
        for (int n : {1, 2, 5, 6})
            ASSERT_NO_FATAL_FAILURE(CheckReformatParity<uint8_t>({mode, false}, true, 3, n, 1080, 1920, 720, 1280));
    }
    // Shared-tap linear kernel starts at 256x256 outputs.
    for (int dh : {256, 255})
        ASSERT_NO_FATAL_FAILURE(
            CheckReformatParity<uint8_t>({NVCV_INTERP_LINEAR, false}, true, 3, 1, 300, 300, dh, 256));
    // AA horizontal ratios around 3.5.
    for (int dw : {200, 199})
        ASSERT_NO_FATAL_FAILURE(
            CheckReformatParity<uint8_t>({NVCV_INTERP_LINEAR, true}, true, 3, 4, 1080, 700, 720, dw));
    // Strong vertical AA reductions.
    for (int sh : {768, 960})
        ASSERT_NO_FATAL_FAILURE(
            CheckReformatParity<uint8_t>({NVCV_INTERP_LINEAR, true}, true, 3, 4, sh, 1024, 64, 1000));
    ASSERT_NO_FATAL_FAILURE(CheckReformatParity<uint8_t>({NVCV_INTERP_CUBIC, true}, true, 3, 4, 448, 1024, 64, 1000));
    ASSERT_NO_FATAL_FAILURE(CheckReformatParity<float>({NVCV_INTERP_LINEAR, true}, true, 3, 4, 1080, 1920, 720, 1280));
}

TEST(OpTvResizeGold, rational_fixture_cross_check)
{
    // Independently derived exact fractions for resizing [[0,8,0,8]] to (1,3).
    const std::array<std::array<float, 3>, 4> rational{
        {{4.f / 3, 4, 20.f / 3}, {139.f / 108, 4, 725.f / 108}, {12.f / 5, 4, 28.f / 5}, {56.f / 23, 4, 128.f / 23}}
    };
    for (int i = 0; i < 4; ++i)
    {
        auto family = kFamilies[i + 2];
        auto gold   = tvgold::Resize(std::vector<float>{0, 8, 0, 8}, 1, 4, 1, 3, 1, family.mode, family.aa);
        EXPECT_TRUE(tvgold::WithinTolerance(std::vector<float>(rational[i].begin(), rational[i].end()), gold,
                                            family.mode, family.aa));
    }
    EXPECT_EQ(51, tvgold::NearestIndex(104, 97, 48, NVCV_INTERP_NEAREST));
    EXPECT_EQ(117, tvgold::NearestIndex(143, 33, 27, NVCV_INTERP_NEAREST_FLOOR));
    EXPECT_EQ(0, tvgold::Store<uint8_t>(0.5f));
    EXPECT_EQ(2, tvgold::Store<uint8_t>(1.5f));
    EXPECT_EQ(-2, tvgold::Store<int16_t>(-1.5f));
    EXPECT_EQ(65535, tvgold::Store<uint16_t>(70000.f));
    EXPECT_EQ(-32768, tvgold::Store<int16_t>(-40000.f));
}

TEST(OpTvResizeGold, frozen_comparator_boundaries)
{
    auto half = [](float x)
    {
        return std::vector<__half>{__float2half_rn(x)};
    };
    for (bool aa : {false, true})
    {
        EXPECT_TRUE(tvgold::WithinTolerance(half(0), half(0x1p-22f), NVCV_INTERP_LINEAR, aa));
        EXPECT_FALSE(tvgold::WithinTolerance(half(0), half(5 * 0x1p-24f), NVCV_INTERP_LINEAR, aa));
        EXPECT_TRUE(tvgold::WithinTolerance(half(1), half(1 + 4 * 0x1p-10f), NVCV_INTERP_CUBIC, aa));
        EXPECT_FALSE(tvgold::WithinTolerance(half(1), half(1 + 5 * 0x1p-10f), NVCV_INTERP_CUBIC, aa));
        float bound = (aa ? 5e-6f : 1e-5f) * 8.f;
        EXPECT_TRUE(
            tvgold::WithinTolerance(std::vector<float>{0, 8}, std::vector<float>{bound, 8}, NVCV_INTERP_LINEAR, aa));
        EXPECT_FALSE(tvgold::WithinTolerance(
            std::vector<float>{0, 8}, std::vector<float>{std::nextafter(bound, INFINITY), 8}, NVCV_INTERP_LINEAR, aa));
    }
    for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
    {
        EXPECT_FALSE(tvgold::WithinTolerance(half(1), half(1 + 0x1p-10f), mode, false));
        EXPECT_FALSE(tvgold::WithinTolerance(std::vector<float>{0.f}, std::vector<float>{-0.f}, mode, false));
    }
    EXPECT_TRUE(
        tvgold::WithinTolerance(std::vector<uint16_t>{255}, std::vector<uint16_t>{256}, NVCV_INTERP_LINEAR, true));
    EXPECT_FALSE(
        tvgold::WithinTolerance(std::vector<int16_t>{-32768}, std::vector<int16_t>{32767}, NVCV_INTERP_LINEAR, true));
}

template<class T>
void CheckFullRangeStepOvershoot()
{
    constexpr float low  = std::numeric_limits<T>::lowest();
    constexpr float high = std::numeric_limits<T>::max();
    SCOPED_TRACE(::testing::Message() << "CPU CUBIC AA 97x1->71x1 step@48 range=[" << low << "," << high << "]");
    std::vector<float> step(97);
    for (int x = 0; x < 97; ++x)
    {
        step[x] = x < 48 ? low : high;
        ASSERT_EQ(x < 48 ? low : high, step[x]) << "input store x=" << x;
        ASSERT_EQ(step[x], tvgold::Float(tvgold::Store<T>(step[x]))) << "integer input store x=" << x;
    }
    auto raw = tvgold::Resize(step, 1, 97, 1, 71, 1, NVCV_INTERP_CUBIC, true);
    EXPECT_LT(*std::min_element(raw.begin(), raw.end()), low);
    EXPECT_GT(*std::max_element(raw.begin(), raw.end()), high);
    ASSERT_LT(raw[34], low) << "lower lobe x=34";
    ASSERT_GT(raw[36], high) << "upper lobe x=36";
    EXPECT_EQ(std::numeric_limits<T>::lowest(), tvgold::Store<T>(raw[34])) << "lower saturated store";
    EXPECT_EQ(std::numeric_limits<T>::max(), tvgold::Store<T>(raw[36])) << "upper saturated store";
}

TEST(OpTvResizeGold, full_range_16bit_aa_cubic_step_overshoots_and_saturates)
{
    CheckFullRangeStepOvershoot<uint16_t>();
    CheckFullRangeStepOvershoot<int16_t>();
}

TEST(OpTvResize, full_range_16bit_aa_cubic_varshape_overshoot)
{
    const Family family{NVCV_INTERP_CUBIC, true};
    for (int channels : {1, 3, 4})
    {
        RunVarShape<uint16_t>(channels, family,
                              {
                                  {113, 97, 53, 71}
        },
                              Pattern::Step);
        RunVarShape<int16_t>(channels, family,
                             {
                                 {113, 97, 53, 71}
        },
                             Pattern::Step);
    }
    CheckFullRangeStepOvershoot<uint16_t>();
    CheckFullRangeStepOvershoot<int16_t>();
}

TYPED_TEST(OpTvResize, deterministic_patterns_and_nearest_rounding)
{
    for (auto family : kFamilies)
    {
        for (auto pattern : {Pattern::Ramp, Pattern::Constant, Pattern::Checkerboard, Pattern::Impulse})
            RunTensor<TypeParam>("NHWC", 3, family, 13, 17, 7, 11, pattern);
        RunTensor<TypeParam>("NHWC", 3, family, 97, 104, 71, 97);
        RunTensor<TypeParam>("NHWC", 3, family, 97, 143, 71, 33);
    }
}

TEST(OpTvResize, finite_float_stress_keeps_frozen_thresholds)
{
    for (auto family : kFamilies)
    {
        RunTensor<__half>("NCHW", 3, family, 13, 17, 7, 11, Pattern::Subnormal);
        RunTensor<float>("NHWC", 3, family, 13, 17, 7, 11, Pattern::Cancellation);
    }
}

TEST(OpTvResize, nchw_non_aa_ramp_unpadded_and_odd_channels)
{
    for (auto geometry : {
             std::array<int, 4>{1080, 1920,  720, 1280},
             {2160, 3840, 1080, 1920}
    })
        for (int channels : {1, 3})
            RunTensor<uint8_t>("NCHW", channels, {NVCV_INTERP_CUBIC, false}, geometry[0], geometry[1], geometry[2],
                               geometry[3], Pattern::Ramp, 1, false);
    RunTensor<uint8_t>("NCHW", 5, {NVCV_INTERP_CUBIC, false}, 37, 53, 19, 31, Pattern::Random, 1, true);
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_LINEAR, false}, 1080, 1920, 720, 1280, Pattern::Ramp, 1, false);
}

TEST(OpTvResize, planar_non_aa_realistic)
{
    for (auto [sh, sw, dh, dw, n] : {
             std::array{1080, 1920,  720, 1280, 2},
             std::array{2160, 3840, 1080, 1920, 1},
             std::array{ 720, 1280, 1080, 1920, 1},
             std::array{1081, 1921,  719, 1283, 2},
             std::array{1080, 1920, 1080, 1280, 1},
             std::array{1080, 1920,  720, 1920, 1}
    })
        for (auto interp : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        {
            RunTensor<uint8_t>("NCHW", 3, {interp, false}, sh, sw, dh, dw, Pattern::Random, n, true);
            RunTensor<uint16_t>("NCHW", 1, {interp, false}, sh, sw, dh, dw, Pattern::Random, 1, true);
            RunTensor<float>("NCHW", 3, {interp, false}, sh, sw, dh, dw, Pattern::Random, 1, false);
        }
}

TEST(OpTvResize, linear_aa_interleaved_realistic)
{
    for (auto [sh, sw, dh, dw, n] : {
             std::array{1080, 1920,  720, 1280, 4},
             std::array{2160, 3840, 1080, 1920, 2},
             std::array{1081, 1921,  719, 1281, 3},
             std::array{1080, 1920, 1080, 1280, 4},
             std::array{1080, 1920,  224,  224, 4}
    })
    {
        for (int channels : {1, 3, 4})
            RunTensor<uint8_t>("NHWC", channels, {NVCV_INTERP_LINEAR, true}, sh, sw, dh, dw, Pattern::Random, n, true);
        RunTensor<float>("NHWC", 3, {NVCV_INTERP_LINEAR, true}, sh, sw, dh, dw, Pattern::Random, n, true);
    }
}

TEST(OpTvResize, nearest_realistic_sizes_layouts_channels)
{
    for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
    {
        for (auto [sh, sw, dh, dw, n] : {
                 std::array{1080, 1920,  720, 1280, 5},
                 std::array{1081, 1921,  719, 1283, 2},
                 std::array{ 480,  641, 1080, 1920, 1}
        })
        {
            for (int channels : {1, 3, 4})
            {
                RunTensor<uint8_t>("NHWC", channels, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
                RunTensor<uint8_t>("NCHW", channels, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
            }
            RunTensor<uint16_t>("NHWC", 1, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
            RunTensor<uint16_t>("NCHW", 3, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
            RunTensor<float>("NHWC", 3, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
            RunTensor<float>("NCHW", 3, {mode, false}, sh, sw, dh, dw, Pattern::Random, n, true);
        }
        const std::vector<std::array<int, 4>> sizes{
            {1080, 1920,  720, 1280},
            {1081, 1921,  719, 1283},
            { 480,  641, 1080, 1920}
        };
        RunVarShape<uint8_t>(3, {mode, false}, sizes);
        RunVarShape<uint16_t>(1, {mode, false}, sizes);
        RunVarShape<float>(4, {mode, false}, sizes);
        // More than 65535 * 8 output rows runs the row grid-stride loop.
        RunTensor<uint8_t>("NHWC", 1, {mode, false}, 7, 1, 524289, 2, Pattern::Random, 1, true);
        RunVarShape<uint8_t>(1,
                             {
                                 mode, false
        },
                             {{7, 1, 524289, 2}, {5, 3, 7, 5}});
    }
}

template<class T>
void RunInterleavedRealistic(bool cubic = true)
{
    for (auto family : {
             Family{NVCV_INTERP_LINEAR, false},
             Family{ NVCV_INTERP_CUBIC, false}
    })
        for (int channels : {3, 4})
        {
            if (!cubic && family.mode == NVCV_INTERP_CUBIC)
                continue;
            for (auto [sh, sw, dh, dw, n] : {
                     std::array{1080, 1920,  720, 1280, 2},
                     std::array{ 720, 1280, 1080, 1920, 1},
                     std::array{1081, 1921,  719, 1281, 1},
                     std::array{1080, 1920, 1080, 1280, 1}
            })
                RunTensor<T>("NHWC", channels, family, sh, sw, dh, dw, Pattern::Random, n, true);
            RunVarShape<T>(channels, family,
                           {
                               {1081, 1921,  719, 1281},
                               { 720, 1280, 1080, 1920},
                               { 480,  640,  360,  500}
            });
        }
}

TEST(OpTvResize, interleaved_shared_taps_non_u8_realistic)
{
    RunInterleavedRealistic<uint16_t>();
    RunInterleavedRealistic<int16_t>();
    // F16 cubic at realistic magnitudes exceeds the frozen gold tolerance on main too; parity below covers it.
    RunInterleavedRealistic<__half>(false);
    RunInterleavedRealistic<float>();
}

// The per-pixel NHWC kernels must match the per-scalar planar path bit-for-bit, inf/NaN and identity axes included.
template<class T>
void CheckInterleavedMatchesPlanar(Family family, int channels, int sh, int sw, int dh, int dw)
{
    SCOPED_TRACE(::testing::Message() << "mode=" << family.mode << " C=" << channels << " " << sw << "x" << sh << "->"
                                      << dw << "x" << dh << " dtype=" << Dtype<T>());
    Stream                     stream;
    GuardedTensor              src("NHWC", Dtype<T>(), 1, sh, sw, channels);
    GuardedTensor              planarSrc("NCHW", Dtype<T>(), 1, sh, sw, channels);
    GuardedTensor              fast("NHWC", Dtype<T>(), 1, dh, dw, channels);
    GuardedTensor              planar("NCHW", Dtype<T>(), 1, dh, dw, channels);
    GuardedTensor              planarInterleaved("NHWC", Dtype<T>(), 1, dh, dw, channels);
    auto                       input = Input<T>(sh, sw, channels, 77);
    const std::array<float, 3> specials
        = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
           -std::numeric_limits<float>::infinity()};
    const size_t marks = (input.size() + 996) / 997;
    for (size_t k = 0; k < marks; ++k) input[k * 997] = tvgold::Store<T>(specials[k % 3]);
    src.Set(0, input);
    src.Upload();
    cvcuda::Reformat reformat;
    reformat(stream.value, src.tensor, planarSrc.tensor);
    cvcuda::TvResize op;
    auto             req = op.getWorkspaceRequirements(1, sh, sw, dh, dw, channels, family.mode, family.aa);
    auto             ws1 = cvcuda::AllocateWorkspace(req);
    auto             ws2 = cvcuda::AllocateWorkspace(req);
    op(stream.value, ws1.get(), src.tensor, fast.tensor, family.mode, family.aa);
    op(stream.value, ws2.get(), planarSrc.tensor, planar.tensor, family.mode, family.aa);
    reformat(stream.value, planar.tensor, planarInterleaved.tensor);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    fast.Download();
    planarInterleaved.Download();
    auto a = fast.Get<T>(0);
    auto b = planarInterleaved.Get<T>(0);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(0, std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}

TEST(OpTvResize, interleaved_float_nonfinite_matches_planar_bitexactly)
{
    for (auto family : {
             Family{NVCV_INTERP_LINEAR, false},
             Family{ NVCV_INTERP_CUBIC, false}
    })
        for (int channels : {3, 4})
            for (auto [sh, sw, dh, dw] : {
                     std::array{1080, 1920,  720, 1280},
                     std::array{ 720, 1280, 1080, 1920},
                     std::array{ 480,  640,  480,  960},
                     std::array{ 480,  640,  720,  640}
            })
            {
                CheckInterleavedMatchesPlanar<float>(family, channels, sh, sw, dh, dw);
                CheckInterleavedMatchesPlanar<__half>(family, channels, sh, sw, dh, dw);
            }
}

TEST(OpTvResize, aa_interleaved_wide_and_small_batches)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (auto [sh, sw, dh, dw, n] : {
                 std::array{1080, 1920,  720, 1280, 1},
                 std::array{2160, 3840,  720, 1280, 2},
                 std::array{1080, 1920,  640,  640, 2},
                 std::array{2160, 3840, 1080, 1920, 1},
                 std::array{1080, 1920,  720, 1280, 4}
        })
        {
            for (int channels : {1, 3, 4})
                RunTensor<uint8_t>("NHWC", channels, {mode, true}, sh, sw, dh, dw, Pattern::Random, n, true);
            RunTensor<float>("NHWC", 3, {mode, true}, sh, sw, dh, dw, Pattern::Random, n, true);
        }
}

TEST(OpTvResize, two_pass_aa_realistic)
{
    for (auto [sh, sw, dh, dw, n] : {
             std::array{1080, 1920,  720, 1280, 2},
             std::array{2160, 3840, 1080, 1920, 1},
             std::array{1080, 1920,  224,  224, 3},
             std::array{1081, 1921,  127,  129, 2},
             std::array{2160, 3840,  128,  128, 1}
    })
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        {
            for (const char *layout : {"NCHW", "NHWC"})
            {
                RunTensor<uint8_t>(layout, 3, {mode, true}, sh, sw, dh, dw, Pattern::Random, n, true);
                RunTensor<float>(layout, 3, {mode, true}, sh, sw, dh, dw, Pattern::Random, 1, true);
                RunTensor<uint16_t>(layout, 3, {mode, true}, sh, sw, dh, dw, Pattern::Random, 1, true);
            }
            RunTensor<uint8_t>("NHWC", 1, {mode, true}, sh, sw, dh, dw, Pattern::Random, n, true);
        }
}

TEST(OpTvResize, planar_half3_linear_antialias_realistic_downscale)
{
    for (bool padded : {false, true})
        RunTensor<__half>("NCHW", 3, {NVCV_INTERP_LINEAR, true}, 1080, 1920, 720, 1280, Pattern::Random, 1, padded);
}

TEST(OpTvResize, planar_half3_linear_antialias_general_geometries_and_batches)
{
    for (auto [sh, sw, dh, dw] : {
             std::array{ 73,  97, 31, 44},
             std::array{ 37, 259, 17, 68},
             std::array{257, 259,  4,  8},
             std::array{ 17,  31,  9, 32},
             std::array{ 16,  32, 16, 20},
             std::array{  7,  11, 29, 36},
             std::array{ 73,  97,  1,  4},
             std::array{ 37,  53, 17, 27}
    })
        for (int n : {1, 4})
            for (bool padded : {false, true})
                RunTensor<__half>(n == 1 ? "CHW" : "NCHW", 3, {NVCV_INTERP_LINEAR, true}, sh, sw, dh, dw,
                                  Pattern::Random, n, padded);
}

template<class T>
void CheckPlanarWideAntialiasTileStorage(NVCVInterpolationType mode, int channels)
{
    for (auto shape : {
             std::array{ 73,  97,  31, 31},
             std::array{ 73,  97,  32, 32},
             std::array{ 73,  97,  33, 33},
             std::array{129, 193,  65, 63},
             std::array{129, 193,  65, 64},
             std::array{129, 193,  65, 65},
             std::array{257, 259,   4,  8},
             std::array{ 33,  47,  65, 71},
             std::array{ 65, 193, 129, 63},
             std::array{ 73,  97,   1,  4}
    })
        for (int storage = 0; storage < 4; ++storage)
            RunTensor<T>(storage < 2 ? "CHW" : "NCHW", channels, {mode, true}, shape[0], shape[1], shape[2], shape[3],
                         storage < 2 ? Pattern::Random : Pattern::Checkerboard, 0, storage % 2, storage * sizeof(T),
                         ((storage + 1) % 4) * sizeof(T), (storage % 2) * sizeof(T));
}

template<class T>
void CheckPlanarWideAntialiasTiles()
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {3, 4})
        {
            CheckPlanarWideAntialiasTileStorage<T>(mode, channels);
            for (bool padded : {false, true})
                RunTensor<T>("NCHW", channels, {mode, true}, 1080, 1920, 720, 1280, Pattern::Random, 2, padded);
            CheckInterleavedMatchesPlanar<T>({mode, true}, channels, 73, 97, 31, 33);
        }
}

TEST(OpTvResize, aa_extension_planar_half_tiles_and_realistic)
{
    CheckPlanarWideAntialiasTiles<__half>();
}

TEST(OpTvResize, aa_extension_planar_float_tiles_and_realistic)
{
    CheckPlanarWideAntialiasTiles<float>();
}

TEST(OpTvResize, aa_extension_planar_float_linear_mild_tiles)
{
    // Keep enough blocks to exercise fused mild reductions with partial producer and consumer tiles.
    for (int channels : {3, 4})
        for (auto [sh, sw, dh, dw, n] : {
                 std::array{129, 193, 65, 97,   4},
                 std::array{128, 192, 64, 96,   4},
                 std::array{ 73,  97, 49, 65, 128}
        })
            for (int storage = 0; storage < 4; ++storage)
                RunTensor<float>("NCHW", channels, {NVCV_INTERP_LINEAR, true}, sh, sw, dh, dw, Pattern::Random, n,
                                 storage % 2, storage * sizeof(float), ((storage + 1) % 4) * sizeof(float),
                                 (storage % 2) * sizeof(float));
}

template<class T>
void CheckPlanarWideAntialiasSupportAndBatch()
{
    for (int channels : {3, 4})
        for (bool padded : {false, true})
        {
            RunTensor<T>("NCHW", channels, {NVCV_INTERP_CUBIC, true}, 129, 193, 17, 65, Pattern::Random, 32, padded);
            RunTensor<T>("NCHW", channels, {NVCV_INTERP_CUBIC, true}, 73, 97, 31, 33, Pattern::Random, 128, padded);
        }
}

TEST(OpTvResize, aa_extension_planar_half_tall_support_and_small_batches)
{
    CheckPlanarWideAntialiasSupportAndBatch<__half>();
}

TEST(OpTvResize, aa_extension_planar_float_tall_support_and_small_batches)
{
    CheckPlanarWideAntialiasSupportAndBatch<float>();
}

TEST(OpTvResize, combined_dispatch_boundaries)
{
    RunTensor<uint8_t>("NHWC", 3, {NVCV_INTERP_LINEAR, false}, 48, 66, 32, 44, Pattern::Random, 48, true);
    RunTensor<uint8_t>("NHWC", 3, {NVCV_INTERP_CUBIC, false}, 37, 53, 61, 27, Pattern::Random, 2, true);
    RunTensor<uint8_t>("NHWC", 3, {NVCV_INTERP_CUBIC, false}, 37, 53, 17, 67, Pattern::Random, 2, true);
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, false}, 37, 53, 61, 67, Pattern::Random, 2, true);
    RunTensor<uint16_t>("NHWC", 3, {NVCV_INTERP_LINEAR, false}, 48, 66, 32, 44, Pattern::Random, 2, true);
}

TEST(OpTvResize, extreme_reduction)
{
    for (auto family : kFamilies)
    {
        RunTensor<uint8_t>("HWC", 1, family, 4096, 4096, 1, 1, Pattern::Checkerboard, 1, false);
        RunTensor<float>("CHW", 1, family, 4096, 4096, 1, 1, Pattern::Constant, 1, false);
    }
}

void RunCubicAntialiasPlanarReuseGeometry(const char *layout, int channels, bool padded)
{
    for (auto geometry : {
             std::array<int, 4>{ 73,  97, 31,   41},
             { 37, 259, 17,   67},
             {  7,  11, 29,   37},
             { 16,  32, 16,    9},
             { 17,  31,  9,   31},
             {257, 259,  4,    7},
             {112, 112, 16,   16},
             {113, 113, 16,   16},
             {  8,   8, 16, 4096},
             {  8,   8, 16, 4097},
             { 73,  97, 31,   44},
             { 37, 259, 17,   68}
    })
        RunTensor<uint8_t>(layout, channels, {NVCV_INTERP_CUBIC, true}, geometry[0], geometry[1], geometry[2],
                           geometry[3], Pattern::Random, 0, padded);
}

TEST(OpTvResize, cubic_antialias_planar_reuse_geometry)
{
    for (const char *layout : {"CHW", "NCHW"})
        for (int channels : {1, 3, 5})
            for (bool padded : {false, true}) RunCubicAntialiasPlanarReuseGeometry(layout, channels, padded);
}

TYPED_TEST(OpTvResize, antialias_packed_paired_rows_match_independent_gold)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
    {
        Family family{mode, true};
        for (int channels : {1, 3, 4})
        {
            for (const char *layout : {"NHWC", "NCHW"})
            {
                RunTensor<TypeParam>(layout, channels, family, 73, 97, 31, 44, Pattern::Random, 2, false);
                RunTensor<TypeParam>(layout, channels, family, 37, 259, 17, 68, Pattern::Random, 2, true);
            }
            RunVarShape<TypeParam>(channels, family,
                                   {
                                       {73,  97, 31, 44},
                                       {37, 259, 17, 68}
            });
        }
        for (int channels : {5, 17})
            RunTensor<TypeParam>("NCHW", channels, family, 73, 97, 31, 44, Pattern::Random, 2, true);
    }
}

TEST(OpTvResize, cubic_antialias_scalar_multiblock_tail)
{
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 73, 97, 31, 513, Pattern::Random, 2, true);
}

TEST(OpTvResize, antialias_varshape_workspace_includes_shared_coefficients)
{
    cvcuda::TvResize             operation;
    const Family                 family{NVCV_INTERP_CUBIC, true};
    const std::array<int32_t, 2> sourceHeights{73, 37};
    const std::array<int32_t, 2> sourceWidths{97, 259};
    const std::array<int32_t, 2> destinationHeights{31, 17};
    const std::array<int32_t, 2> destinationWidths{44, 68};
    for (int channels : {1, 3, 4})
    {
        SCOPED_TRACE(::testing::Message() << "C=" << channels);
        auto   cubic        = operation.getWorkspaceRequirements(2, sourceHeights.data(), sourceWidths.data(),
                                                                 destinationHeights.data(), destinationWidths.data(), channels,
                                                                 NVCV_INTERP_CUBIC, true);
        auto   linear       = operation.getWorkspaceRequirements(2, sourceHeights.data(), sourceWidths.data(),
                                                                 destinationHeights.data(), destinationWidths.data(), channels,
                                                                 NVCV_INTERP_LINEAR, true);
        size_t intermediate = static_cast<size_t>(sourceHeights[0]) * destinationWidths[0] * channels * sizeof(float);
        size_t coefficients = static_cast<size_t>(destinationHeights[0] + destinationWidths[0]) * 34 * sizeof(float);
        EXPECT_EQ(cubic.cudaMem.size, intermediate + coefficients);
        EXPECT_EQ(cubic.cudaMem.size, linear.cudaMem.size);
        auto tensor = operation.getWorkspaceRequirements(1, 73, 97, 31, 44, channels, NVCV_INTERP_CUBIC, true);
        EXPECT_EQ(tensor.cudaMem.size, linear.cudaMem.size);
        RunVarShape<uint8_t>(channels, family,
                             {
                                 {73,  97, 31, 44},
                                 {37, 259, 17, 68}
        });
    }
}

template<class PixelType>
void RunAntialiasEligibleTensorLayouts(Family family)
{
    for (const char *layout : kLayouts)
        for (int channels : {1, 2, 3, 4})
            for (bool padded : {false, true})
                RunTensor<PixelType>(layout, channels, family, 73, 97, 31, 44, Pattern::Random, 0, padded);
}

TYPED_TEST(OpTvResize, antialias_shared_coefficients_eligible_gold)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
    {
        Family family{mode, true};
        RunAntialiasEligibleTensorLayouts<TypeParam>(family);
        RunTensor<TypeParam>("CHW", 17, family, 37, 259, 17, 68, Pattern::Random);
        RunTensor<TypeParam>("HWC", 3, family, 37, 259, 17, 67, Pattern::Random);
        for (int channels : {1, 3, 4})
            RunVarShape<TypeParam>(channels, family,
                                   {
                                       {73,  97, 31, 44},
                                       {37, 259, 17, 68},
                                       { 8,  11, 29, 37},
                                       {13,  17,  7, 11},
                                       {17,  31,  9, 31},
                                       {23,  19, 23, 19}
            });
    }
}

template<class PixelType>
constexpr Pattern FilteredNumericPattern()
{
    if constexpr (std::is_same_v<PixelType, __half>)
        return Pattern::Subnormal;
    if constexpr (std::is_same_v<PixelType, float>)
        return Pattern::Cancellation;
    return Pattern::Step;
}

TEST(OpTvResize, scalar_linear_varshape_packet_boundaries_match_singles)
{
    const std::vector<std::array<int, 4>> geometries{
        {37, 259, 17, 129},
        {73,  97, 31,  44},
        { 1,   7,  4,  11},
        { 7,   1, 11,   4},
        {17,  31,  9,  31},
        {23,  19, 23,  19},
        { 3,   5, 11,   9}
    };
    for (int count : {1, 2, 31, 32, 33, 63, 64, 65})
    {
        SCOPED_TRACE(count);
        std::vector<std::array<int, 4>> sizes;
        for (int sample = 0; sample < count; ++sample) sizes.push_back(geometries[sample % geometries.size()]);
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<int16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
    }
    std::vector<std::array<int, 4>> sizes(33, {73, 97, 31, 44});
    ASSERT_NO_FATAL_FAILURE(
        CheckVarShapeBatchAgainstSingles<uint16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes, true, true));
    ASSERT_NO_FATAL_FAILURE(
        CheckVarShapeBatchAgainstSingles<int16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes, true, true));
}

TEST(OpTvResize, scalar_linear_varshape_launch_geometry_matches_singles)
{
    for (int count : {15, 16, 17, 33})
    {
        SCOPED_TRACE(count);
        const std::vector<std::array<int, 4>> sizes(count, {73, 97, 257, 513});
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
        ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<int16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
    }
    std::vector<std::array<int, 4>> sizes;
    for (int width : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513})
    {
        const std::vector<std::array<int, 4>> uniformSizes(2, {37, 259, 257, width});
        ASSERT_NO_FATAL_FAILURE(
            CheckVarShapeBatchAgainstSingles<uint16_t>(1, {NVCV_INTERP_LINEAR, false}, uniformSizes));
        ASSERT_NO_FATAL_FAILURE(
            CheckVarShapeBatchAgainstSingles<int16_t>(1, {NVCV_INTERP_LINEAR, false}, uniformSizes));
        sizes.push_back({37, 259, 257, width});
        sizes.push_back({17, 31, 1, width});
    }
    ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<uint16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
    ASSERT_NO_FATAL_FAILURE(CheckVarShapeBatchAgainstSingles<int16_t>(1, {NVCV_INTERP_LINEAR, false}, sizes));
}

template<class PixelType>
void CheckScalarLinearBatchStreams()
{
    constexpr int                               count = 33;
    Stream                                      first;
    Stream                                      second;
    cvcuda::TvResize                            operation;
    nvcv::ImageBatchVarShape                    input(count);
    nvcv::ImageBatchVarShape                    outputFirst(count);
    nvcv::ImageBatchVarShape                    outputSecond(count);
    std::vector<std::unique_ptr<GuardedTensor>> sources;
    std::vector<std::unique_ptr<GuardedTensor>> destinationsFirst;
    std::vector<std::unique_ptr<GuardedTensor>> destinationsSecond;
    std::vector<std::vector<PixelType>>         values(count);
    std::vector<int32_t>                        sourceHeights(count, 37);
    std::vector<int32_t>                        sourceWidths(count, 259);
    std::vector<int32_t>                        destinationHeights(count, 17);
    std::vector<int32_t>                        destinationWidths(count, 129);
    for (int sample = 0; sample < count; ++sample)
    {
        sources.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, 37, 259, 1));
        destinationsFirst.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, 17, 129, 1));
        destinationsSecond.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, 17, 129, 1));
        values[sample] = Input<PixelType>(37, 259, 1, 1234 + sample);
        sources[sample]->Set(0, values[sample]);
        sources[sample]->Upload();
        destinationsFirst[sample]->Set(0, std::vector<PixelType>(17 * 129));
        destinationsSecond[sample]->Set(0, std::vector<PixelType>(17 * 129));
        destinationsFirst[sample]->Upload();
        destinationsSecond[sample]->Upload();
        input.pushBack(sources[sample]->AsImage(Format(Dtype<PixelType>(), 1)));
        outputFirst.pushBack(destinationsFirst[sample]->AsImage(Format(Dtype<PixelType>(), 1)));
        outputSecond.pushBack(destinationsSecond[sample]->AsImage(Format(Dtype<PixelType>(), 1)));
    }
    auto requirements    = operation.getWorkspaceRequirements(count, sourceHeights.data(), sourceWidths.data(),
                                                              destinationHeights.data(), destinationWidths.data(), 1,
                                                              NVCV_INTERP_LINEAR, false);
    auto workspaceFirst  = cvcuda::AllocateWorkspace(requirements);
    auto workspaceSecond = cvcuda::AllocateWorkspace(requirements);
    operation(first.value, workspaceFirst.get(), input, outputFirst, NVCV_INTERP_LINEAR, false);
    operation(second.value, workspaceSecond.get(), input, outputSecond, NVCV_INTERP_LINEAR, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(first.value));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(second.value));
    for (int sample = 0; sample < count; ++sample)
    {
        SCOPED_TRACE(sample);
        destinationsFirst[sample]->Download();
        destinationsSecond[sample]->Download();
        auto firstResult  = destinationsFirst[sample]->Get<PixelType>(0);
        auto secondResult = destinationsSecond[sample]->Get<PixelType>(0);
        auto gold         = tvgold::Resize(values[sample], 37, 259, 17, 129, 1, NVCV_INTERP_LINEAR, false);
        EXPECT_EQ(0, std::memcmp(firstResult.data(), secondResult.data(), firstResult.size() * sizeof(PixelType)));
        EXPECT_TRUE(tvgold::WithinTolerance(gold, firstResult, NVCV_INTERP_LINEAR, false));
        destinationsFirst[sample]->CheckPadding();
        destinationsSecond[sample]->CheckPadding();
    }
}

TEST(OpTvResize, scalar_linear_varshape_packets_on_two_caller_streams)
{
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearBatchStreams<uint16_t>());
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearBatchStreams<int16_t>());
}

struct ScalarLinearExactCase
{
    std::array<int, 4> geometry;
    unsigned           seed;
};

template<class PixelType>
void ExpectScalarLinearExact(const std::vector<PixelType> &expected, const std::vector<PixelType> &actual)
{
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t pixel = 0; pixel < expected.size(); ++pixel)
        EXPECT_EQ(expected[pixel], actual[pixel]) << "pixel=" << pixel;
}

template<class PixelType>
void CheckScalarLinearExact(const std::vector<ScalarLinearExactCase> &cases, bool extrema = false, bool capture = false)
{
    const auto                                  count = static_cast<int>(cases.size());
    Stream                                      singletonStream;
    Stream                                      batchStream;
    cvcuda::TvResize                            operation;
    nvcv::ImageBatchVarShape                    input(count);
    nvcv::ImageBatchVarShape                    output(count);
    std::vector<std::unique_ptr<GuardedTensor>> sources;
    std::vector<std::unique_ptr<GuardedTensor>> destinations;
    std::vector<std::unique_ptr<GuardedTensor>> singles;
    std::vector<std::vector<PixelType>>         values(count);
    std::vector<std::vector<PixelType>>         expected(count);
    std::vector<int32_t>                        sourceHeights(count);
    std::vector<int32_t>                        sourceWidths(count);
    std::vector<int32_t>                        destinationHeights(count);
    std::vector<int32_t>                        destinationWidths(count);
    for (int sample = 0; sample < count; ++sample)
    {
        const auto &geometry       = cases[sample].geometry;
        sourceHeights[sample]      = geometry[0];
        sourceWidths[sample]       = geometry[1];
        destinationHeights[sample] = geometry[2];
        destinationWidths[sample]  = geometry[3];
        values[sample]             = Input<PixelType>(geometry[0], geometry[1], 1, cases[sample].seed);
        if (extrema)
        {
            const std::array<PixelType, 8> pattern{std::numeric_limits<PixelType>::lowest(),
                                                   std::numeric_limits<PixelType>::max(),
                                                   PixelType(0),
                                                   PixelType(1),
                                                   PixelType(std::numeric_limits<PixelType>::lowest() + 1),
                                                   PixelType(std::numeric_limits<PixelType>::max() - 1),
                                                   PixelType(32767),
                                                   PixelType(2)};
            std::ranges::generate(values[sample], [&pattern, sample, pixel = size_t{0}]() mutable
                                  { return pattern[(pixel++ + sample) % pattern.size()]; });
        }
        expected[sample]
            = tvscalarlineargold::Resize(values[sample], geometry[0], geometry[1], geometry[2], geometry[3]);
        sources.emplace_back(
            std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, geometry[0], geometry[1], 1));
        destinations.emplace_back(
            std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, geometry[2], geometry[3], 1));
        singles.emplace_back(
            std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, geometry[2], geometry[3], 1));
        sources.back()->Set(0, values[sample]);
        sources.back()->Upload();
        destinations.back()->Set(0, std::vector<PixelType>(size_t(geometry[2]) * geometry[3]));
        destinations.back()->Upload();
        singles.back()->Set(0, std::vector<PixelType>(size_t(geometry[2]) * geometry[3]));
        singles.back()->Upload();
        input.pushBack(sources.back()->AsImage(Format(Dtype<PixelType>(), 1)));
        output.pushBack(destinations.back()->AsImage(Format(Dtype<PixelType>(), 1)));
    }
    auto workspace = cvcuda::AllocateWorkspace(
        operation.getWorkspaceRequirements(count, sourceHeights.data(), sourceWidths.data(), destinationHeights.data(),
                                           destinationWidths.data(), 1, NVCV_INTERP_LINEAR, false));
    for (int sample = 0; sample < count; ++sample)
    {
        nvcv::ImageBatchVarShape singleInput(1);
        nvcv::ImageBatchVarShape singleOutput(1);
        singleInput.pushBack(input[sample]);
        singleOutput.pushBack(singles[sample]->AsImage(Format(Dtype<PixelType>(), 1)));
        operation(singletonStream.value, workspace.get(), singleInput, singleOutput, NVCV_INTERP_LINEAR, false);
    }
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(singletonStream.value));
    operation(batchStream.value, workspace.get(), input, output, NVCV_INTERP_LINEAR, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(batchStream.value));
    if (capture)
    {
        ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(batchStream.value, cudaStreamCaptureModeThreadLocal));
        operation(batchStream.value, workspace.get(), input, output, NVCV_INTERP_LINEAR, false);
        cudaGraph_t     graph;
        cudaGraphExec_t executable;
        ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(batchStream.value, &graph));
        ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, batchStream.value));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, batchStream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(batchStream.value));
        ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
        ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    }
    for (int sample = 0; sample < count; ++sample)
    {
        const auto &geometry = cases[sample].geometry;
        SCOPED_TRACE(::testing::Message()
                     << "sample=" << sample << " count=" << count << " seed=" << cases[sample].seed
                     << " geometry=" << geometry[0] << 'x' << geometry[1] << "->" << geometry[2] << 'x' << geometry[3]);
        destinations[sample]->Download();
        singles[sample]->Download();
        auto actual = destinations[sample]->Get<PixelType>(0);
        ASSERT_NO_FATAL_FAILURE(ExpectScalarLinearExact(expected[sample], actual));
        ASSERT_NO_FATAL_FAILURE(ExpectScalarLinearExact(expected[sample], singles[sample]->Get<PixelType>(0)));
        destinations[sample]->CheckPadding();
        singles[sample]->CheckPadding();
        sources[sample]->Download();
        EXPECT_EQ(values[sample], sources[sample]->Get<PixelType>(0));
        sources[sample]->CheckPadding();
        for (const char *layout : kLayouts)
        {
            SCOPED_TRACE(layout);
            GuardedTensor tensorInput(layout, Dtype<PixelType>(), 1, geometry[0], geometry[1], 1);
            GuardedTensor tensorOutput(layout, Dtype<PixelType>(), 1, geometry[2], geometry[3], 1);
            tensorInput.Set(0, values[sample]);
            tensorInput.Upload();
            tensorOutput.Set(0, std::vector<PixelType>(size_t(geometry[2]) * geometry[3]));
            tensorOutput.Upload();
            auto tensorWorkspace = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
                1, geometry[0], geometry[1], geometry[2], geometry[3], 1, NVCV_INTERP_LINEAR, false));
            operation(batchStream.value, tensorWorkspace.get(), tensorInput.tensor, tensorOutput.tensor,
                      NVCV_INTERP_LINEAR, false);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(batchStream.value));
            tensorOutput.Download();
            auto tensorResult = tensorOutput.Get<PixelType>(0);
            ASSERT_NO_FATAL_FAILURE(ExpectScalarLinearExact(expected[sample], tensorResult));
            EXPECT_EQ(actual, tensorResult);
            tensorOutput.CheckPadding();
            tensorInput.Download();
            EXPECT_EQ(values[sample], tensorInput.Get<PixelType>(0));
            tensorInput.CheckPadding();
        }
    }
}

template<class PixelType>
class OpTvResizeScalarLinearExact : public ::testing::Test
{
};

using ScalarLinearExactTypes = ::testing::Types<uint16_t, int16_t>;
TYPED_TEST_SUITE(OpTvResizeScalarLinearExact, ScalarLinearExactTypes);

TYPED_TEST(OpTvResizeScalarLinearExact, full_range_random_every_packet_tail)
{
    const std::array<std::array<int, 4>, 9> geometries{
        {{73, 97, 31, 44},
         {13, 17, 7, 23},
         {1, 7, 4, 11},
         {7, 1, 11, 4},
         {17, 31, 9, 31},
         {17, 31, 17, 65},
         {23, 19, 23, 19},
         {1, 1, 7, 33},
         {3, 5, 11, 9}}
    };
    for (int count = 1; count <= 65; ++count)
    {
        SCOPED_TRACE(count);
        std::vector<ScalarLinearExactCase> cases;
        for (int sample = 0; sample < count; ++sample)
            cases.push_back({geometries[sample % geometries.size()], unsigned(1234 + sample)});
        ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>(cases));
    }
}

TYPED_TEST(OpTvResizeScalarLinearExact, full_range_extrema_and_saturation)
{
    std::vector<ScalarLinearExactCase>      cases;
    const std::array<std::array<int, 4>, 5> geometries{
        {{13, 17, 7, 23}, {19, 23, 37, 53}, {1, 7, 1, 33}, {7, 1, 33, 1}, {23, 19, 23, 19}}
    };
    for (int sample = 0; sample < 65; ++sample)
        cases.push_back({geometries[sample % geometries.size()], unsigned(4321 + sample)});
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>(cases, true));
}

TYPED_TEST(OpTvResizeScalarLinearExact, all_launch_width_buckets_and_heterogeneous_rows)
{
    std::vector<ScalarLinearExactCase> cases;
    for (int width : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513})
    {
        SCOPED_TRACE(width);
        ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>({
            {{37, 259, 257, width}, 1234},
            {{37, 259, 257, width}, 1235}
        }));
        cases.push_back({
            {37, 259, 257, width},
            unsigned(1234 + width)
        });
        cases.push_back({
            {17, 31, 1, width},
            unsigned(4321 + width)
        });
    }
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>(cases));
}

TYPED_TEST(OpTvResizeScalarLinearExact, grid_height_count_transitions)
{
    for (int count : {15, 16, 17, 31, 32, 33, 63, 64, 65})
    {
        SCOPED_TRACE(count);
        std::vector<ScalarLinearExactCase> cases;
        for (int sample = 0; sample < count; ++sample)
            cases.push_back({
                {73, 97, 257, 513},
                unsigned(1234 + sample)
            });
        ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>(cases));
    }
}

TYPED_TEST(OpTvResizeScalarLinearExact, caller_streams_and_repeated_graph_replay)
{
    std::vector<ScalarLinearExactCase> cases;
    for (int sample = 0; sample < 33; ++sample)
        cases.push_back({
            {73, 97, 31, 44},
            unsigned(1234 + sample)
        });
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<TypeParam>(cases, false, true));
}

void CheckScalarLinearHalfBoundary(std::array<int, 4> geometry, unsigned seed, size_t pixel)
{
    auto input = Input<uint16_t>(geometry[0], geometry[1], 1, seed);
    auto exact = tvscalarlineargold::Resize(input, geometry[0], geometry[1], geometry[2], geometry[3]);
    auto broad
        = tvgold::Resize(input, geometry[0], geometry[1], geometry[2], geometry[3], 1, NVCV_INTERP_LINEAR, false);
    ASSERT_LT(pixel, exact.size());
    EXPECT_NE(exact[pixel], broad[pixel]);
    std::vector<ScalarLinearExactCase> cases(33, {geometry, seed});
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearExact<uint16_t>(cases));
}

TEST(OpTvResizeScalarLinearExactRegression, fused_rounding_below_half_seed1234_pixel508)
{
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearHalfBoundary({73, 97, 31, 44}, 1234, 508));
}

TEST(OpTvResizeScalarLinearExactRegression, fused_rounding_above_half_seed1234_pixel550)
{
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearHalfBoundary({73, 97, 31, 44}, 1234, 550));
}

TEST(OpTvResizeScalarLinearExactRegression, fused_rounding_above_half_seed1247_pixel58)
{
    ASSERT_NO_FATAL_FAILURE(CheckScalarLinearHalfBoundary({13, 17, 7, 23}, 1247, 58));
}

template<class PixelType>
void SetAntialiasExtrema(std::vector<PixelType> &values, size_t sample)
{
    float low;
    float high;
    if constexpr (std::is_integral_v<PixelType>)
    {
        low  = float(std::numeric_limits<PixelType>::lowest());
        high = float(std::numeric_limits<PixelType>::max());
    }
    else if constexpr (std::is_same_v<PixelType, __half>)
    {
        low  = -65504.f;
        high = 65504.f;
    }
    else
    {
        low  = -0x1p100f;
        high = 0x1p100f;
    }
    if constexpr (std::is_same_v<PixelType, __half>)
    {
        std::ranges::fill(values, tvgold::Store<PixelType>(sample % 2 == 0 ? low : high));
    }
    else
    {
        std::ranges::generate(values, [sample, low, high, pixel = size_t{0}]() mutable
                              { return tvgold::Store<PixelType>((pixel++ + sample) % 3 == 0 ? low : high); });
    }
}

template<class PixelType>
struct AntialiasBatchRegressionData
{
    nvcv::ImageBatchVarShape                    input;
    nvcv::ImageBatchVarShape                    output;
    nvcv::ImageBatchVarShape                    singletonOutput;
    std::vector<std::unique_ptr<GuardedTensor>> sources;
    std::vector<std::unique_ptr<GuardedTensor>> destinations;
    std::vector<std::unique_ptr<GuardedTensor>> singles;
    std::vector<std::vector<PixelType>>         values;
    std::vector<int32_t>                        sourceHeights;
    std::vector<int32_t>                        sourceWidths;
    std::vector<int32_t>                        destinationHeights;
    std::vector<int32_t>                        destinationWidths;

    AntialiasBatchRegressionData(int channels, const std::vector<std::array<int, 4>> &sizes, unsigned seed,
                                 bool extrema)
        : input(static_cast<int>(sizes.size()))
        , output(static_cast<int>(sizes.size()))
        , singletonOutput(static_cast<int>(sizes.size()))
        , values(sizes.size())
        , sourceHeights(sizes.size())
        , sourceWidths(sizes.size())
        , destinationHeights(sizes.size())
        , destinationWidths(sizes.size())
    {
        for (size_t sample = 0; sample < sizes.size(); ++sample)
        {
            const auto &size           = sizes[sample];
            sourceHeights[sample]      = size[0];
            sourceWidths[sample]       = size[1];
            destinationHeights[sample] = size[2];
            destinationWidths[sample]  = size[3];
            int element                = Dtype<PixelType>().strideBytes();
            sources.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[0], size[1],
                                                                 channels, true, int(sample % 4) * element,
                                                                 int(sample % 3) * element));
            destinations.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[2], size[3],
                                                                      channels, true, int((sample + 1) % 4) * element,
                                                                      int((sample + 1) % 3) * element));
            singles.emplace_back(std::make_unique<GuardedTensor>("HWC", Dtype<PixelType>(), 1, size[2], size[3],
                                                                 channels, true, int((sample + 2) % 4) * element,
                                                                 int((sample + 2) % 3) * element));
            values[sample] = Input<PixelType>(size[0], size[1], channels, seed + static_cast<unsigned>(sample));
            if (extrema)
            {
                SetAntialiasExtrema(values[sample], sample);
            }
            sources.back()->Set(0, values[sample]);
            sources.back()->Upload();
            destinations.back()->Set(0, std::vector<PixelType>(size_t(size[2]) * size[3] * channels));
            destinations.back()->Upload();
            singles.back()->Set(0, std::vector<PixelType>(size_t(size[2]) * size[3] * channels));
            singles.back()->Upload();
            input.pushBack(sources.back()->AsImage(Format(Dtype<PixelType>(), channels)));
            output.pushBack(destinations.back()->AsImage(Format(Dtype<PixelType>(), channels)));
            singletonOutput.pushBack(singles.back()->AsImage(Format(Dtype<PixelType>(), channels)));
        }
    }
};

bool AntialiasIntegerGoldEligible(const std::array<int, 4> &geometry, NVCVInterpolationType interpolation)
{
    int maximumRatio = interpolation == NVCV_INTERP_CUBIC ? 7 : 15;
    return geometry[0] >= 8 && geometry[1] >= 8 && geometry[2] >= 16 && geometry[3] >= 16 && geometry[0] != geometry[2]
        && geometry[1] != geometry[3] && int64_t(geometry[0]) <= int64_t(maximumRatio) * geometry[2]
        && int64_t(geometry[1]) <= int64_t(maximumRatio) * geometry[3];
}

template<class PixelType>
void CheckAntialiasIntegerGold(const std::vector<PixelType> &input, const std::vector<PixelType> &actual,
                               const std::array<int, 4> &geometry, int channels, NVCVInterpolationType interpolation)
{
    if constexpr (std::is_integral_v<PixelType>)
    {
        if (AntialiasIntegerGoldEligible(geometry, interpolation))
        {
            auto exactGold = tvaa1integergold::Resize(input, geometry[0], geometry[1], geometry[2], geometry[3],
                                                      channels, interpolation);
            EXPECT_EQ(exactGold, actual) << DifferenceContext(exactGold, actual);
        }
    }
}

template<class PixelType>
void CheckAntialiasBatchOutputs(AntialiasBatchRegressionData<PixelType> &data,
                                const std::vector<std::array<int, 4>> &sizes, int channels,
                                NVCVInterpolationType interpolation, bool extrema, bool second)
{
    auto count = static_cast<int>(sizes.size());
    for (int sample = 0; sample < count; ++sample)
    {
        const auto &geometry = sizes[sample];
        SCOPED_TRACE(::testing::Message()
                     << "sample=" << sample << " count=" << count << " channels=" << channels
                     << " mode=" << interpolation << " second=" << second << " geometry=" << geometry[0] << 'x'
                     << geometry[1] << "->" << geometry[2] << 'x' << geometry[3] << " extrema=" << extrema);
        data.destinations[sample]->Download();
        data.singles[sample]->Download();
        auto actual = data.destinations[sample]->template Get<PixelType>(0);
        auto single = data.singles[sample]->template Get<PixelType>(0);
        EXPECT_EQ(0, std::memcmp(actual.data(), single.data(), actual.size() * sizeof(PixelType)));
        ASSERT_NO_FATAL_FAILURE(
            CheckAntialiasIntegerGold(data.values[sample], actual, geometry, channels, interpolation));
        auto gold = tvgold::Resize(data.values[sample], geometry[0], geometry[1], geometry[2], geometry[3], channels,
                                   interpolation, true);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, interpolation, true,
                                            geometry[0] == geometry[2] && geometry[1] == geometry[3]))
            << DifferenceContext(gold, actual);
        data.destinations[sample]->CheckPadding();
        data.singles[sample]->CheckPadding();
        data.sources[sample]->Download();
        auto unchanged = data.sources[sample]->template Get<PixelType>(0);
        EXPECT_EQ(0, std::memcmp(data.values[sample].data(), unchanged.data(), unchanged.size() * sizeof(PixelType)));
        data.sources[sample]->CheckPadding();
    }
}

template<class PixelType>
void CheckAntialiasBatchRegression(int channels, NVCVInterpolationType mode,
                                   const std::vector<std::array<int, 4>> &sizes, bool extrema = false,
                                   bool capture = false, bool changeGeometryAndMode = false)
{
    ASSERT_FALSE(sizes.empty());
    auto count       = static_cast<int>(sizes.size());
    auto secondSizes = sizes;
    auto secondMode  = mode;
    if (changeGeometryAndMode)
    {
        secondSizes.assign(count, {37, 259, 17, 68});
        secondMode = mode == NVCV_INTERP_LINEAR ? NVCV_INTERP_CUBIC : NVCV_INTERP_LINEAR;
    }
    AntialiasBatchRegressionData<PixelType> first(channels, sizes, 1234, extrema);
    AntialiasBatchRegressionData<PixelType> second(channels, secondSizes, 9876, extrema);
    Stream                                  firstStream;
    Stream                                  secondStream;
    cvcuda::TvResize                        operation;
    auto firstWorkspace  = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
         count, first.sourceHeights.data(), first.sourceWidths.data(), first.destinationHeights.data(),
         first.destinationWidths.data(), channels, mode, true));
    auto secondWorkspace = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
        count, second.sourceHeights.data(), second.sourceWidths.data(), second.destinationHeights.data(),
        second.destinationWidths.data(), channels, secondMode, true));
    for (int sample = 0; sample < count; ++sample)
    {
        nvcv::ImageBatchVarShape singleInput(1);
        nvcv::ImageBatchVarShape singleOutput(1);
        singleInput.pushBack(first.input[sample]);
        singleOutput.pushBack(first.singletonOutput[sample]);
        operation(firstStream.value, firstWorkspace.get(), singleInput, singleOutput, mode, true);
        nvcv::ImageBatchVarShape otherInput(1);
        nvcv::ImageBatchVarShape otherOutput(1);
        otherInput.pushBack(second.input[sample]);
        otherOutput.pushBack(second.singletonOutput[sample]);
        operation(secondStream.value, secondWorkspace.get(), otherInput, otherOutput, secondMode, true);
    }
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(firstStream.value));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(secondStream.value));
    for (int replay = 0; replay < 2; ++replay)
    {
        operation(firstStream.value, firstWorkspace.get(), first.input, first.output, mode, true);
        operation(secondStream.value, secondWorkspace.get(), second.input, second.output, secondMode, true);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(firstStream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(secondStream.value));
    }
    if (capture)
    {
        ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(firstStream.value, cudaStreamCaptureModeThreadLocal));
        operation(firstStream.value, firstWorkspace.get(), first.input, first.output, mode, true);
        cudaGraph_t     graph;
        cudaGraphExec_t executable;
        ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(firstStream.value, &graph));
        ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay)
        {
            ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, firstStream.value));
            operation(secondStream.value, secondWorkspace.get(), second.input, second.output, secondMode, true);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(firstStream.value));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(secondStream.value));
        }
        ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
        ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    }
    ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchOutputs(first, sizes, channels, mode, extrema, false));
    ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchOutputs(second, secondSizes, channels, secondMode, extrema, true));
}

template<class PixelType>
void CheckNonAABatchSample(AntialiasBatchRegressionData<PixelType> &data, const std::array<int, 4> &shape, int sample,
                           int channels, int count, NVCVInterpolationType mode, bool exactFloatingFma)
{
    data.destinations[sample]->Download();
    data.singles[sample]->Download();
    auto actual    = data.destinations[sample]->template Get<PixelType>(0);
    auto singleton = data.singles[sample]->template Get<PixelType>(0);
    EXPECT_EQ(0, std::memcmp(actual.data(), singleton.data(), actual.size() * sizeof(PixelType)));
    if constexpr (std::is_integral_v<PixelType>)
    {
        auto gold
            = tvnoaaintegergold::Resize(data.values[sample], shape[0], shape[1], shape[2], shape[3], channels, mode);
        EXPECT_EQ(gold, actual) << DifferenceContext(gold, actual);
    }
    else if (exactFloatingFma)
    {
        SCOPED_TRACE(::testing::Message()
                     << "channels=" << channels << " mode=" << mode << " count=" << count << " sample=" << sample
                     << " shape=" << shape[0] << 'x' << shape[1] << "->" << shape[2] << 'x' << shape[3]);
        auto gold
            = tvnoaafloatgold::Resize(data.values[sample], shape[0], shape[1], shape[2], shape[3], channels, mode);
        EXPECT_EQ(0, std::memcmp(gold.data(), actual.data(), actual.size() * sizeof(PixelType)))
            << DifferenceContext(gold, actual);
    }
    else
    {
        auto gold = tvgold::Resize(data.values[sample], shape[0], shape[1], shape[2], shape[3], channels, mode, false);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, mode, false)) << DifferenceContext(gold, actual);
    }
    data.destinations[sample]->CheckPadding();
    data.singles[sample]->CheckPadding();
    data.sources[sample]->Download();
    data.sources[sample]->CheckPadding();
    auto unchanged = data.sources[sample]->template Get<PixelType>(0);
    EXPECT_EQ(0, std::memcmp(data.values[sample].data(), unchanged.data(), unchanged.size() * sizeof(PixelType)));
}

template<class PixelType>
void CheckNonAABatchExtension(int channels, int count, NVCVInterpolationType mode, bool capture, bool extrema = true,
                              bool onlyBothAxes = false, bool exactFloatingFma = false,
                              const std::vector<std::array<int, 4>> &customGeometries = {})
{
    std::vector<std::array<int, 4>> geometries;
    std::vector<std::array<int, 4>> choices{
        std::array<int, 4>{ 73,  97, 31, 31},
        { 73,  97, 32, 32},
        { 73,  97, 33, 33},
        {129, 193, 65, 63},
        { 33,  47, 65, 71},
        { 17,  31, 17, 65},
        { 17,  31,  9, 31},
        {  1,   7,  4, 11},
        {  7,   1, 11,  4}
    };
    if (onlyBothAxes)
        std::erase_if(choices, [](const auto &shape) { return shape[0] == shape[2] || shape[1] == shape[3]; });
    if (customGeometries.empty())
        for (int sample = 0; sample < count; ++sample) geometries.push_back(choices[sample % choices.size()]);
    else
    {
        ASSERT_EQ(size_t(count), customGeometries.size());
        geometries = customGeometries;
    }
    AntialiasBatchRegressionData<PixelType> first(channels, geometries, 1234, extrema);
    AntialiasBatchRegressionData<PixelType> second(channels, geometries, 9876, extrema);
    Stream                                  firstStream;
    Stream                                  secondStream;
    cvcuda::TvResize                        operation;
    auto                                    workspace = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
                                           count, first.sourceHeights.data(), first.sourceWidths.data(), first.destinationHeights.data(),
                                           first.destinationWidths.data(), channels, mode, false));
    auto otherWorkspace                               = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
                                      count, second.sourceHeights.data(), second.sourceWidths.data(), second.destinationHeights.data(),
                                      second.destinationWidths.data(), channels, mode, false));
    for (int sample = 0; sample < count; ++sample)
    {
        nvcv::ImageBatchVarShape input(1);
        nvcv::ImageBatchVarShape output(1);
        nvcv::ImageBatchVarShape otherInput(1);
        nvcv::ImageBatchVarShape otherOutput(1);
        input.pushBack(first.input[sample]);
        output.pushBack(first.singletonOutput[sample]);
        otherInput.pushBack(second.input[sample]);
        otherOutput.pushBack(second.singletonOutput[sample]);
        operation(firstStream.value, workspace.get(), input, output, mode, false);
        operation(secondStream.value, otherWorkspace.get(), otherInput, otherOutput, mode, false);
    }
    operation(firstStream.value, workspace.get(), first.input, first.output, mode, false);
    operation(secondStream.value, otherWorkspace.get(), second.input, second.output, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(firstStream.value));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(secondStream.value));
    if (capture)
    {
        cudaGraph_t     graph;
        cudaGraphExec_t executable;
        ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(firstStream.value, cudaStreamCaptureModeThreadLocal));
        operation(firstStream.value, workspace.get(), first.input, first.output, mode, false);
        ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(firstStream.value, &graph));
        ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 3; ++replay)
        {
            ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, firstStream.value));
            operation(secondStream.value, otherWorkspace.get(), second.input, second.output, mode, false);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(firstStream.value));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(secondStream.value));
        }
        ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
        ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    }
    for (auto *data : {&first, &second})
        for (int sample = 0; sample < count; ++sample)
            CheckNonAABatchSample(*data, geometries[sample], sample, channels, count, mode, exactFloatingFma);
}

TYPED_TEST(OpTvResize, non_aa_extension_packet_tails_exact_and_graph_replay)
{
    for (int channels : {1, 3, 4})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            for (int count : {31, 32, 33, 43})
                ASSERT_NO_FATAL_FAILURE(CheckNonAABatchExtension<TypeParam>(channels, count, mode, count == 33));
}

void CheckNonAAScalarFullRangePacketTypes(int count, NVCVInterpolationType mode)
{
    ASSERT_NO_FATAL_FAILURE(CheckNonAABatchExtension<uint16_t>(1, count, mode, count == 33, false, true));
    ASSERT_NO_FATAL_FAILURE(CheckNonAABatchExtension<int16_t>(1, count, mode, count == 33, false, true));
}

TEST(OpTvResize, non_aa_extension_scalar_full_range_random_packets_exact)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int count : {31, 32, 33}) ASSERT_NO_FATAL_FAILURE(CheckNonAAScalarFullRangePacketTypes(count, mode));
}

TYPED_TEST(OpTvResize, non_aa_extension_vector_full_range_random_packets)
{
    for (int channels : {3, 4})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            for (int count : {31, 32, 33})
                ASSERT_NO_FATAL_FAILURE(
                    CheckNonAABatchExtension<TypeParam>(channels, count, mode, count == 33, false, true, true));
}

TEST(OpTvResize, non_aa_float4_cubic_packets_reject_late_ineligible_row_pair)
{
    std::vector<std::array<int, 4>> geometries(33, {73, 97, 31, 33});
    geometries.back() = {129, 193, 31, 65};
    ASSERT_NO_FATAL_FAILURE(
        CheckNonAABatchExtension<float>(4, 33, NVCV_INTERP_CUBIC, true, false, true, true, geometries));
}

template<class T>
std::vector<T> NonAntialiasExactGold(const std::vector<T> &values, int sh, int sw, int dh, int dw, int channels,
                                     NVCVInterpolationType mode)
{
    if constexpr (std::is_integral_v<T>)
        return tvnoaaintegergold::Resize(values, sh, sw, dh, dw, channels, mode);
    else
        return tvnoaafloatgold::Resize(values, sh, sw, dh, dw, channels, mode);
}

template<class T>
void CheckNonAAInterleavedActiveTiles(int channels, NVCVInterpolationType mode, int width, bool padded)
{
    constexpr int sh = 513;
    constexpr int sw = 769;
    constexpr int dh = 257;
    SCOPED_TRACE(::testing::Message() << "channels=" << channels << " mode=" << mode << " width=" << width
                                      << " padded=" << padded << " dtype=" << Dtype<T>());
    // The output area admits the interleaved kernels; odd height and width exercise their scalar tails.
    GuardedTensor input("NHWC", Dtype<T>(), 1, sh, sw, channels, padded, padded ? sizeof(T) : 0,
                        padded ? sizeof(T) : 0);
    GuardedTensor tensorOutput("NHWC", Dtype<T>(), 1, dh, width, channels, padded, padded ? 3 * sizeof(T) : 0,
                               padded ? sizeof(T) : 0);
    GuardedTensor imageOutput("NHWC", Dtype<T>(), 1, dh, width, channels, padded, padded ? sizeof(T) : 0,
                              padded ? sizeof(T) : 0);
    auto          values = Input<T>(sh, sw, channels, 1234);
    input.Set(0, values);
    input.Upload();
    tensorOutput.Set(0, std::vector<T>(size_t(dh) * width * channels));
    imageOutput.Set(0, std::vector<T>(size_t(dh) * width * channels));
    tensorOutput.Upload();
    imageOutput.Upload();
    nvcv::ImageBatchVarShape images(1);
    nvcv::ImageBatchVarShape outputs(1);
    images.pushBack(input.AsImage(Format(Dtype<T>(), channels)));
    outputs.pushBack(imageOutput.AsImage(Format(Dtype<T>(), channels)));
    Stream           stream;
    cvcuda::TvResize operation;
    auto             workspace
        = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(1, sh, sw, dh, width, channels, mode, false));
    auto execute = [&]
    {
        operation(stream.value, workspace.get(), input.tensor, tensorOutput.tensor, mode, false);
        operation(stream.value, workspace.get(), images, outputs, mode, false);
    };
    auto check = [&](bool exportFixtures)
    {
        auto gold = NonAntialiasExactGold(values, sh, sw, dh, width, channels, mode);
        for (auto *output : {&tensorOutput, &imageOutput})
        {
            output->Download();
            auto actual = output->template Get<T>(0);
            EXPECT_EQ(0, std::memcmp(gold.data(), actual.data(), gold.size() * sizeof(T)))
                << DifferenceContext(gold, actual);
            output->CheckPadding();
            if (exportFixtures)
                tvfixture::Export(output == &tensorOutput ? "NHWC" : "VarShape", channels, 0, 1, padded, sh, sw, dh,
                                  width, mode, false, int(Pattern::Random), values, gold, actual);
        }
        input.Download();
        auto unchanged = input.template Get<T>(0);
        EXPECT_EQ(0, std::memcmp(values.data(), unchanged.data(), values.size() * sizeof(T)));
        input.CheckPadding();
    };
    execute();
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    ASSERT_NO_FATAL_FAILURE(check(true));
    if (padded && width == 385)
    {
        cudaGraph_t     graph;
        cudaGraphExec_t executable;
        ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
        execute();
        ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
        ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay)
        {
            values = Input<T>(sh, sw, channels, 4321 + replay);
            input.Set(0, values);
            input.Upload();
            ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            ASSERT_NO_FATAL_FAILURE(check(false));
        }
        ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
        ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    }
}

template<class T>
void CheckNonAAInterleavedActiveTileWidths(int channels, NVCVInterpolationType mode)
{
    for (int width : {383, 384, 385})
        for (bool padded : {false, true})
            ASSERT_NO_FATAL_FAILURE(CheckNonAAInterleavedActiveTiles<T>(channels, mode, width, padded));
}

template<class T>
void CheckNonAAInterleavedActiveTileMatrix()
{
    for (int channels : {3, 4})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            ASSERT_NO_FATAL_FAILURE(CheckNonAAInterleavedActiveTileWidths<T>(channels, mode));
}

TEST(OpTvResize, non_aa_interleaved_u16_active_tiles_and_graph)
{
    CheckNonAAInterleavedActiveTileMatrix<uint16_t>();
}

TEST(OpTvResize, non_aa_interleaved_i16_active_tiles_and_graph)
{
    CheckNonAAInterleavedActiveTileMatrix<int16_t>();
}

TEST(OpTvResize, non_aa_interleaved_f16_active_tiles_and_graph)
{
    CheckNonAAInterleavedActiveTileMatrix<__half>();
}

TEST(OpTvResize, non_aa_interleaved_f32_active_tiles_and_graph)
{
    CheckNonAAInterleavedActiveTileMatrix<float>();
}

template<class T>
void CheckNonAAFloatingScalarLateIdentity(NVCVInterpolationType mode, bool lateIdentity = true)
{
    constexpr int                   count = 33;
    std::vector<std::array<int, 4>> sizes(count, {8, 11, 7, 9});
    if (lateIdentity)
        sizes.back() = {8, 11, 8, 11};
    AntialiasBatchRegressionData<T> data(1, sizes, 1234, false);
    if (lateIdentity)
    {
        constexpr std::array<uint16_t, 6> halfBits{0x7c01, 0x7e35, 0xfc01, 0x8000, 0x0001, 0x3c00};
        constexpr std::array<uint32_t, 6> floatBits{0x7f800001, 0x7fc12345, 0xff800001,
                                                    0x80000000, 0x00000001, 0x3f800000};
        for (size_t i = 0; i < data.values.back().size(); ++i)
        {
            if constexpr (std::is_same_v<T, __half>)
                std::memcpy(static_cast<void *>(&data.values.back()[i]), &halfBits[i % halfBits.size()], sizeof(T));
            else
                std::memcpy(&data.values.back()[i], &floatBits[i % floatBits.size()], sizeof(T));
        }
        data.sources.back()->Set(0, data.values.back());
        data.sources.back()->Upload();
    }
    Stream           stream;
    cvcuda::TvResize op;
    auto             workspace = cvcuda::AllocateWorkspace(
                    op.getWorkspaceRequirements(count, data.sourceHeights.data(), data.sourceWidths.data(),
                                                data.destinationHeights.data(), data.destinationWidths.data(), 1, mode, false));
    for (int sample = 0; sample < count; ++sample)
    {
        nvcv::ImageBatchVarShape input(1);
        nvcv::ImageBatchVarShape output(1);
        input.pushBack(data.input[sample]);
        output.pushBack(data.singletonOutput[sample]);
        op(stream.value, workspace.get(), input, output, mode, false);
    }
    op(stream.value, workspace.get(), data.input, data.output, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph;
    cudaGraphExec_t executable;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    op(stream.value, workspace.get(), data.input, data.output, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 3; ++replay) ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    for (int sample = 0; sample < count; ++sample)
    {
        SCOPED_TRACE(::testing::Message() << "mode=" << mode << " sample=" << sample << " bytes=" << sizeof(T));
        data.destinations[sample]->Download();
        data.singles[sample]->Download();
        data.sources[sample]->Download();
        auto actual    = data.destinations[sample]->template Get<T>(0);
        auto singleton = data.singles[sample]->template Get<T>(0);
        auto gold      = lateIdentity && sample == count - 1
                           ? data.values[sample]
                           : tvnoaafloatgold::Resize(data.values[sample], 8, 11, 7, 9, 1, mode);
        EXPECT_EQ(0, std::memcmp(actual.data(), gold.data(), actual.size() * sizeof(T)))
            << DifferenceContext(gold, actual);
        EXPECT_EQ(0, std::memcmp(actual.data(), singleton.data(), actual.size() * sizeof(T)));
        auto unchanged = data.sources[sample]->template Get<T>(0);
        EXPECT_EQ(0, std::memcmp(data.values[sample].data(), unchanged.data(), unchanged.size() * sizeof(T)));
        data.destinations[sample]->CheckPadding();
        data.singles[sample]->CheckPadding();
        data.sources[sample]->CheckPadding();
    }
}

void CheckNonAAFloatingScalarPacketTypes(NVCVInterpolationType mode, bool lateIdentity)
{
    ASSERT_NO_FATAL_FAILURE(CheckNonAAFloatingScalarLateIdentity<__half>(mode, lateIdentity));
    ASSERT_NO_FATAL_FAILURE(CheckNonAAFloatingScalarLateIdentity<float>(mode, lateIdentity));
}

TEST(OpTvResize, non_aa_fp_scalar_packets_preserve_late_identity_payload_bits)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        ASSERT_NO_FATAL_FAILURE(CheckNonAAFloatingScalarPacketTypes(mode, true));
}

TEST(OpTvResize, non_aa_fp_scalar_packets_match_gold_and_singletons)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        ASSERT_NO_FATAL_FAILURE(CheckNonAAFloatingScalarPacketTypes(mode, false));
}

TYPED_TEST(OpTvResize, aa_extension_packet_boundaries_exact)
{
    for (int channels : {1, 3, 4})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            for (int count : {31, 32})
                ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(
                    channels, mode, std::vector<std::array<int, 4>>(count, {129, 193, 65, 63}), true));
}

TYPED_TEST(OpTvResize, antialias_uniform_batch_coefficients_match_singletons)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            for (int count : {1, 2, 33, 43})
                ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(
                    channels, mode, std::vector<std::array<int, 4>>(count, {73, 97, 31, 44})));
}

TYPED_TEST(OpTvResize, antialias_uniform_batch_full_range_extrema)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(
                channels, mode, std::vector<std::array<int, 4>>(33, {73, 97, 31, 44}), true));
}

TYPED_TEST(OpTvResize, antialias_uniform_batch_eligibility_and_heterogeneous_fallback)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
    {
        int                             ratio = mode == NVCV_INTERP_CUBIC ? 7 : 15;
        std::vector<std::array<int, 4>> geometries{
            {    ratio * 16,     ratio * 16, 16, 16},
            {ratio * 16 + 1,     ratio * 16, 16, 16},
            {    ratio * 16, ratio * 16 + 1, 16, 16},
            {             8,              8, 16, 16},
            {             7,              8, 16, 16},
            {             8,              7, 16, 16},
            {            73,             97, 15, 44},
            {            73,             97, 31, 15},
            {            17,             31, 17, 65},
            {            17,             31,  9, 31},
            {            23,             19, 23, 19},
            {             1,              7,  4, 11},
            {             7,              1, 11,  4},
            {            73,             97, 31, 44},
            {            37,            259, 17, 68}
        };
        for (int channels : {1, 3, 4})
        {
            for (const auto &geometry : geometries)
                ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(
                    channels, mode, std::vector<std::array<int, 4>>(2, geometry)));
            ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(channels, mode, geometries));
        }
    }
}

TYPED_TEST(OpTvResize, antialias_uniform_batch_graph_replay_separate_stream_workspaces)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchRegression<TypeParam>(
                channels, mode, std::vector<std::array<int, 4>>(33, {73, 97, 31, 44}), false, true, true));
}

TYPED_TEST(OpTvResize, antialias_uniform_batch_tensor_layout_controls)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            for (const char *layout : kLayouts)
            {
                RunTensor<TypeParam>(layout, channels, {mode, true}, 73, 97, 31, 44);
                RunTensor<TypeParam>(layout, channels, {mode, true}, 37, 259, 17, 68);
            }
}

template<class T>
void CheckAntialiasPixelAlignment(const char *layout, int channels, NVCVInterpolationType mode)
{
    const std::vector<std::array<int, 4>> shapes{
        { 73,  97, 31, 64},
        {129, 193, 65, 63},
        {129, 193, 65, 65}
    };
    for (const auto &shape : shapes)
        for (int storage = 0; storage < 3; ++storage)
            RunTensor<T>(layout, channels, {mode, true}, shape[0], shape[1], shape[2], shape[3],
                         storage == 2 ? Pattern::Checkerboard : Pattern::Random, 0, storage == 2, storage * sizeof(T),
                         storage == 0 ? 0 : ((storage + 1) % 3) * sizeof(T), storage == 2 ? sizeof(T) : 0,
                         std::is_integral_v<T>);
}

template<class T>
void CheckAntialiasPixelAlignmentLayouts(int channels, NVCVInterpolationType mode)
{
    for (const char *layout : kLayouts)
    {
        if (channels != 1 && std::string(layout).find("CHW") != std::string::npos)
            continue;
        CheckAntialiasPixelAlignment<T>(layout, channels, mode);
    }
}

TYPED_TEST(OpTvResize, aa_extension_pixel_types_alignment_and_tails)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4}) CheckAntialiasPixelAlignmentLayouts<TypeParam>(channels, mode);
}

void CheckAntialiasFloat4GraphReplay(NVCVInterpolationType mode, const std::array<int, 4> &shape, int storage)
{
    int sh = shape[0];
    int sw = shape[1];
    int dh = shape[2];
    int dw = shape[3];
    SCOPED_TRACE(::testing::Message() << "mode=" << mode << " storage=" << storage << " shape=" << sh << "x" << sw
                                      << "->" << dh << "x" << dw);
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    input("NHWC", Dtype<float>(), 2, sh, sw, 4, true, storage == 1 ? sizeof(float) : 0,
                        storage == 2 ? sizeof(float) : 0);
    GuardedTensor    output("NHWC", Dtype<float>(), 2, dh, dw, 4, true, sizeof(float));
    for (int sample = 0; sample < 2; ++sample) output.Set(sample, std::vector<float>(size_t(dh) * dw * 4));
    auto data = input.tensor.exportData<nvcv::TensorDataStridedCuda>();
    ASSERT_TRUE(data);
    EXPECT_EQ(storage == 0,
              reinterpret_cast<uintptr_t>(data->basePtr()) % 16 == 0 && input.row % 16 == 0 && input.sample % 16 == 0);
    auto workspace = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(2, sh, sw, dh, dw, 4, mode, true));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 3; ++replay)
    {
        std::array<std::vector<float>, 2> values;
        for (int sample = 0; sample < 2; ++sample)
        {
            values[sample] = Input<float>(sh, sw, 4, 4321 + replay * 2 + sample,
                                          replay == 1 ? Pattern::Cancellation : Pattern::Random);
            input.Set(sample, values[sample]);
        }
        input.Upload();
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        for (int sample = 0; sample < 2; ++sample)
        {
            auto gold = tvgold::Resize(values[sample], sh, sw, dh, dw, 4, mode, true);
            EXPECT_TRUE(tvgold::WithinTolerance(gold, output.Get<float>(sample), mode, true, false));
        }
        output.CheckPadding();
        input.Download();
        for (int sample = 0; sample < 2; ++sample) EXPECT_EQ(values[sample], input.Get<float>(sample));
        input.CheckPadding();
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

TEST(OpTvResize, antialias_float4_aligned_and_fallback_graph_replay)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (auto shape : {
                 std::array{97, 129, 65, 87},
                 std::array{19,  23, 37, 53}
        })
            for (int storage = 0; storage < 3; ++storage)
                ASSERT_NO_FATAL_FAILURE(CheckAntialiasFloat4GraphReplay(mode, shape, storage));
}

template<class T>
void CheckAntialias16BitChannelsGraphReplay(int channels, NVCVInterpolationType mode, const char *layout, bool padded,
                                            bool large)
{
    if (large && std::string(layout).find("CHW") == std::string::npos)
        return;
    int sh = large ? 513 : 73;
    int sw = large ? 769 : 97;
    int dh = large ? 257 : 31;
    int dw = large ? 385 : 64;
    SCOPED_TRACE(::testing::Message() << "C=" << channels << " mode=" << mode << " layout=" << layout
                                      << " padded=" << padded << " large=" << large);
    int              samples = layout[0] == 'N' ? 2 : 1;
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    input(layout, Dtype<T>(), samples, sh, sw, channels, padded, sizeof(T), padded ? sizeof(T) : 0);
    GuardedTensor output(layout, Dtype<T>(), samples, dh, dw, channels, padded, 3 * sizeof(T), padded ? sizeof(T) : 0);
    for (int sample = 0; sample < samples; ++sample)
    {
        input.Set(sample, Input<T>(sh, sw, channels, 1234 + sample));
        output.Set(sample, std::vector<T>(size_t(dh) * dw * channels));
    }
    input.Upload();
    output.Upload();
    auto workspace
        = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(samples, sh, sw, dh, dw, channels, mode, true));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 3; ++replay)
    {
        std::vector<std::vector<T>> values(samples);
        for (int sample = 0; sample < samples; ++sample)
        {
            values[sample] = Input<T>(sh, sw, channels, 4321 + replay * samples + sample);
            input.Set(sample, values[sample]);
        }
        input.Upload();
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        for (int sample = 0; sample < samples; ++sample)
        {
            auto gold = tvaa1integergold::Resize(values[sample], sh, sw, dh, dw, channels, mode);
            EXPECT_EQ(gold, output.Get<T>(sample));
        }
        output.CheckPadding();
        input.Download();
        for (int sample = 0; sample < samples; ++sample) EXPECT_EQ(values[sample], input.Get<T>(sample));
        input.CheckPadding();
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

template<class T>
void CheckAntialias16BitChannelsAlignment(int channels, NVCVInterpolationType mode)
{
    const std::array shapes{
        std::array{ 73,  97, 31, 64},
        std::array{129, 193, 65, 63},
        std::array{129, 193, 65, 65}
    };
    for (const char *layout : kLayouts)
        for (const auto &shape : shapes)
            for (int storage = 0; storage < 3; ++storage)
                RunTensor<T>(layout, channels, {mode, true}, shape[0], shape[1], shape[2], shape[3],
                             storage == 2 ? Pattern::Checkerboard : Pattern::Random, 0, storage == 2,
                             storage * sizeof(T), ((storage + 1) % 3) * sizeof(T), storage == 2 ? sizeof(T) : 0, true);
}

template<class T>
void CheckAntialias16BitChannelsStorage(int channels, NVCVInterpolationType mode)
{
    CheckAntialias16BitChannelsAlignment<T>(channels, mode);
    RunTensor<T>("NCHW", channels, {mode, true}, 513, 769, 257, 385, Pattern::Random, 2, false, 0, 0, 0, true);
    for (int width : {383, 384, 385})
        for (int storage = 0; storage < 3; ++storage)
            RunTensor<T>("NCHW", channels, {mode, true}, 513, 769, 257, width,
                         storage == 2 ? Pattern::Checkerboard : Pattern::Random, 2, storage == 2, storage * sizeof(T),
                         ((storage + 1) % 3) * sizeof(T), storage == 2 ? sizeof(T) : 0, true);
    for (const char *layout : kLayouts)
        for (bool padded : {false, true})
            for (bool large : {false, true})
                ASSERT_NO_FATAL_FAILURE(
                    CheckAntialias16BitChannelsGraphReplay<T>(channels, mode, layout, padded, large));
}

template<class T>
void CheckAntialias16BitChannelsStorageAndGraph()
{
    for (int channels : {3, 4})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            ASSERT_NO_FATAL_FAILURE(CheckAntialias16BitChannelsStorage<T>(channels, mode));
}

TEST(OpTvResize, aa_extension_u16_c34_storage_and_graph)
{
    CheckAntialias16BitChannelsStorageAndGraph<uint16_t>();
}

TEST(OpTvResize, aa_extension_i16_c34_storage_and_graph)
{
    CheckAntialias16BitChannelsStorageAndGraph<int16_t>();
}

TYPED_TEST(OpTvResize, antialias_shared_coefficients_numeric_patterns)
{
    Pattern pattern = FilteredNumericPattern<TypeParam>();
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (const char *layout : {"NHWC", "NCHW"})
            RunTensor<TypeParam>(layout, 3, {mode, true}, 73, 97, 31, 44, pattern);
}

TYPED_TEST(OpTvResize, non_antialias_fixed_taps_gold)
{
    Pattern pattern = FilteredNumericPattern<TypeParam>();
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
    {
        Family family{mode, false};
        for (const char *layout : kLayouts)
            for (int channels : {2, 3, 4})
            {
                RunTensor<TypeParam>(layout, channels, family, 73, 97, 31, 44, pattern);
                RunTensor<TypeParam>(layout, channels, family, 19, 23, 37, 53, Pattern::Random);
                RunTensor<TypeParam>(layout, channels, family, 17, 31, 17, 257, Pattern::Random);
                RunTensor<TypeParam>(layout, channels, family, 17, 31, 37, 31, Pattern::Random);
            }
        RunTensor<TypeParam>("CHW", 17, family, 37, 259, 17, 129, pattern);
        for (int channels : {1, 3, 4})
            RunVarShape<TypeParam>(channels, family,
                                   {
                                       {73, 97, 31, 44},
                                       {19, 23, 37, 53},
                                       {17, 31, 17, 37}
            });
    }
}

template<class Scalar>
void CheckNonAAExactIntegerFixture(const char *layout, NVCVInterpolationType mode)
{
    constexpr Scalar    low   = std::numeric_limits<Scalar>::lowest();
    constexpr Scalar    high  = std::numeric_limits<Scalar>::max();
    bool                cubic = mode == NVCV_INTERP_CUBIC;
    Stream              stream;
    cvcuda::TvResize    operation;
    GuardedTensor       input(layout, Dtype<Scalar>(), 1, 1, cubic ? 4 : 2, 3);
    GuardedTensor       output(layout, Dtype<Scalar>(), 1, 1, cubic ? 8 : 1, 3);
    std::vector<Scalar> values
        = cubic ? std::vector<Scalar>{low, low, low, low, low, low, high, high, high, high, high, high}
                : std::vector<Scalar>{0, 1, 2, 1, 2, 3};
    input.Set(0, values);
    output.Set(0, std::vector<Scalar>(output.w * 3));
    input.Upload();
    output.Upload();
    auto workspace
        = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(1, 1, input.w, 1, output.w, 3, mode, false));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    output.Download();
    auto actual = output.Get<Scalar>(0);
    if (cubic)
    {
        for (int channel = 0; channel < 3; ++channel)
        {
            EXPECT_EQ(actual[3 + channel], low);
            EXPECT_EQ(actual[18 + channel], high);
        }
    }
    else
    {
        EXPECT_EQ(actual, (std::vector<Scalar>{0, 2, 2}));
        if constexpr (std::is_signed_v<Scalar>)
        {
            input.Set(0, std::vector<Scalar>{0, 1, -1, 1, 2, 0});
            input.Upload();
            operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, false);
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            output.Download();
            EXPECT_EQ(output.Get<Scalar>(0), (std::vector<Scalar>{0, 2, 0}));
        }
    }
    output.CheckPadding();
    GuardedTensor twoAxisInput(layout, Dtype<Scalar>(), 1, 2, 2, 3);
    GuardedTensor twoAxisOutput(layout, Dtype<Scalar>(), 1, 1, 1, 3);
    twoAxisInput.Set(0, std::vector<Scalar>{0, 1, 2, 1, 2, 3, 1, 2, 3, 1, 2, 3});
    twoAxisOutput.Set(0, std::vector<Scalar>(3));
    twoAxisInput.Upload();
    twoAxisOutput.Upload();
    auto twoAxisWorkspace
        = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(1, 2, 2, 1, 1, 3, mode, false));
    operation(stream.value, twoAxisWorkspace.get(), twoAxisInput.tensor, twoAxisOutput.tensor, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    twoAxisOutput.Download();
    EXPECT_EQ(twoAxisOutput.Get<Scalar>(0), (std::vector<Scalar>{1, 2, 3}));
    twoAxisOutput.CheckPadding();
}

template<class Scalar>
void CheckNonAAExactIntegerFixtures()
{
    for (const char *layout : {"NHWC", "NCHW"})
        for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
            ASSERT_NO_FATAL_FAILURE(CheckNonAAExactIntegerFixture<Scalar>(layout, mode));
}

TEST(OpTvResizeNonAA, exact_integer_ties_and_cubic_saturation)
{
    CheckNonAAExactIntegerFixtures<uint8_t>();
    CheckNonAAExactIntegerFixtures<uint16_t>();
    CheckNonAAExactIntegerFixtures<int16_t>();
}

template<class PixelType>
void RunFilteredSingletonChannelPixelGaps(const char *layout, Family family)
{
    auto             mode    = family.mode;
    int              samples = layout[0] == 'N' ? 2 : 1;
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    input(layout, Dtype<PixelType>(), samples, 73, 97, 1);
    GuardedTensor    output(layout, Dtype<PixelType>(), samples, 31, 44, 1);
    GuardedTensor    gappedInput(layout, Dtype<PixelType>(), samples, 73, 194, 1);
    GuardedTensor    gappedOutput(layout, Dtype<PixelType>(), samples, 31, 88, 1);
    auto             wrap = [&](GuardedTensor &storage, int height, int width)
    {
        NVCVTensorBufferStrided buffer{};
        buffer.basePtr = reinterpret_cast<NVCVByte *>(storage.allocation + storage.baseOffset);
        nvcv::TensorLayout     tensorLayout(layout);
        std::array<int64_t, 4> shape{};
        for (int axis = 0; axis < tensorLayout.rank(); ++axis)
        {
            shape[axis]          = AxisExtent(tensorLayout[axis], samples, height, width, 1);
            buffer.strides[axis] = AxisExtent(tensorLayout[axis], storage.sample, storage.row, 2 * sizeof(PixelType),
                                              2 * sizeof(PixelType));
        }
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(
            nvcv::TensorShape(shape.data(), tensorLayout.rank(), tensorLayout), Dtype<PixelType>(), buffer));
    };
    auto source      = wrap(gappedInput, 73, 97);
    auto destination = wrap(gappedOutput, 31, 44);
    for (int sample = 0; sample < samples; ++sample)
    {
        auto values = Input<PixelType>(73, 97, 1, 1234 + sample);
        input.Set(sample, values);
        output.Set(sample, std::vector<PixelType>(31 * 44));
        for (int row = 0; row < 73; ++row)
            for (int column = 0; column < 97; ++column)
            {
                auto offset = gappedInput.Offset(sample, row, 2 * column, 0);
                std::memcpy(gappedInput.host.data() + offset, &values[row * 97 + column], sizeof(PixelType));
                std::fill_n(gappedInput.logical.begin() + offset, sizeof(PixelType), true);
            }
        for (int row = 0; row < 31; ++row)
            for (int column = 0; column < 44; ++column)
            {
                auto offset = gappedOutput.Offset(sample, row, 2 * column, 0);
                std::fill_n(gappedOutput.logical.begin() + offset, sizeof(PixelType), true);
            }
    }
    input.Upload();
    output.Upload();
    gappedInput.Upload();
    const auto originalInput = gappedInput.host;
    auto       requirements  = operation.getWorkspaceRequirements(samples, 73, 97, 31, 44, 1, mode, family.aa);
    requirements.cudaMem.size += sizeof(float);
    auto workspace = cvcuda::AllocateWorkspace(requirements);
    operation(stream.value, workspace.get(), input.tensor, output.tensor, mode, family.aa);
    auto scalarWorkspace         = workspace.get();
    scalarWorkspace.cudaMem.data = static_cast<unsigned char *>(scalarWorkspace.cudaMem.data) + sizeof(float);
    scalarWorkspace.cudaMem.req.size -= sizeof(float);
    scalarWorkspace.cudaMem.req.alignment = alignof(float);
    operation(stream.value, scalarWorkspace, source, destination, mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    output.Download();
    gappedInput.Download();
    gappedOutput.Download();
    EXPECT_EQ(originalInput, gappedInput.host);
    for (int sample = 0; sample < samples; ++sample)
    {
        auto expected = output.Get<PixelType>(sample);
        auto physical = gappedOutput.Get<PixelType>(sample);
        for (size_t index = 0; index < expected.size(); ++index)
            EXPECT_EQ(0, std::memcmp(&expected[index], &physical[2 * index], sizeof(PixelType)));
    }
    output.CheckPadding();
    gappedInput.CheckPadding();
    gappedOutput.CheckPadding();
}

TYPED_TEST(OpTvResize, filtered_singleton_channel_pixel_gaps_preserve_sentinels)
{
    for (const char *layout : {"HWC", "NHWC"})
        for (Family family : {
                 Family{NVCV_INTERP_LINEAR, false},
                 Family{ NVCV_INTERP_CUBIC, false},
                 Family{NVCV_INTERP_LINEAR,  true},
                 Family{ NVCV_INTERP_CUBIC,  true}
        })
            ASSERT_NO_FATAL_FAILURE(RunFilteredSingletonChannelPixelGaps<TypeParam>(layout, family));
}

TEST(OpTvResize, cubic_antialias_small_or_thin_planes_do_not_reserve_coefficients)
{
    cvcuda::TvResize operation;
    for (auto geometry : {
             std::array<int32_t, 4>{ 1,  1,   2,   2},
             { 7,  8,  16,  16},
             { 8,  7,  16,  16},
             { 8,  8,  15,  16},
             { 8,  8,  16,  15},
             { 1, 64,   2, 128},
             {64,  1, 128,   2},
             { 2, 64,   4, 128},
             {64,  2, 128,   4}
    })
    {
        SCOPED_TRACE(::testing::Message()
                     << geometry[0] << "x" << geometry[1] << "->" << geometry[2] << "x" << geometry[3]);
        for (int batch : {1, 65535})
        {
            auto requirements = operation.getWorkspaceRequirements(batch, geometry[0], geometry[1], geometry[2],
                                                                   geometry[3], 1, NVCV_INTERP_CUBIC, true);
            EXPECT_EQ(static_cast<size_t>(batch) * geometry[0] * geometry[3] * sizeof(float),
                      requirements.cudaMem.size);
        }
        auto requirements = operation.getWorkspaceRequirements(1, &geometry[0], &geometry[1], &geometry[2],
                                                               &geometry[3], 1, NVCV_INTERP_CUBIC, true);
        EXPECT_EQ(static_cast<size_t>(geometry[0]) * geometry[3] * sizeof(float), requirements.cudaMem.size);
    }
    auto requirements = operation.getWorkspaceRequirements(1, 8, 8, 16, 16, 1, NVCV_INTERP_CUBIC, true);
    EXPECT_GT(requirements.cudaMem.size, 8 * 16 * sizeof(float));
    RunTensor<uint8_t>("NHWC", 1, {NVCV_INTERP_CUBIC, true}, 1, 64, 2, 128, Pattern::Random, 2, true);
    RunTensor<uint8_t>("NHWC", 1, {NVCV_INTERP_CUBIC, true}, 64, 1, 128, 2, Pattern::Random, 2, true);
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 7, 7, 14, 14, Pattern::Random, 2, true);
    RunTensor<uint8_t>("NCHW", 3, {NVCV_INTERP_CUBIC, true}, 8, 8, 16, 16, Pattern::Random, 2, true);
}

void ExpectRejectedUnchanged(cvcuda::TvResize &op, Stream &stream, GuardedTensor &source, GuardedTensor &destination,
                             Family family, bool varshape)
{
    const auto before = destination.host;
    auto ws = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, source.h, source.w, destination.h, destination.w,
                                                                    source.c, family.mode, family.aa));
    NVCVStatus status;
    if (varshape)
    {
        nvcv::ImageBatchVarShape input(1);
        nvcv::ImageBatchVarShape output(1);
        input.pushBack(source.AsImage(Format(source.tensor.dtype(), source.c)));
        output.pushBack(destination.AsImage(Format(destination.tensor.dtype(), destination.c)));
        status = cvcudaTvResizeImageBatchSubmit(op.handle(), stream.value, &ws.get(), input.handle(), output.handle(),
                                                family.mode, family.aa);
    }
    else
        status = cvcudaTvResizeSubmit(op.handle(), stream.value, &ws.get(), source.tensor.handle(),
                                      destination.tensor.handle(), family.mode, family.aa);
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, status);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    destination.Download();
    EXPECT_EQ(before, destination.host);
}

TEST(OpTvResize, cubic_antialias_workspace_alignment_paths_match_exactly)
{
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    input("NCHW", nvcv::TYPE_U8, 2, 73, 97, 3);
    GuardedTensor    alignedOutput("NCHW", nvcv::TYPE_U8, 2, 31, 44, 3);
    GuardedTensor    scalarOutput("NCHW", nvcv::TYPE_U8, 2, 31, 44, 3);
    for (int sample = 0; sample < 2; ++sample)
    {
        input.Set(sample, Input<uint8_t>(73, 97, 3, 1234 + sample, Pattern::Random));
        alignedOutput.Set(sample, std::vector<uint8_t>(31 * 44 * 3));
        scalarOutput.Set(sample, std::vector<uint8_t>(31 * 44 * 3));
    }
    input.Upload();
    alignedOutput.Upload();
    scalarOutput.Upload();
    auto requirements = operation.getWorkspaceRequirements(2, 73, 97, 31, 44, 3, NVCV_INTERP_CUBIC, true);
    requirements.cudaMem.size += 16;
    auto storage = cvcuda::AllocateWorkspace(requirements);
    operation(stream.value, storage.get(), input.tensor, alignedOutput.tensor, NVCV_INTERP_CUBIC, true);
    auto misaligned         = storage.get();
    misaligned.cudaMem.data = static_cast<unsigned char *>(misaligned.cudaMem.data) + sizeof(float);
    misaligned.cudaMem.req.size -= sizeof(float);
    misaligned.cudaMem.req.alignment = alignof(float);
    operation(stream.value, misaligned, input.tensor, scalarOutput.tensor, NVCV_INTERP_CUBIC, true);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    alignedOutput.Download();
    scalarOutput.Download();
    for (int sample = 0; sample < 2; ++sample)
        EXPECT_EQ(alignedOutput.Get<uint8_t>(sample), scalarOutput.Get<uint8_t>(sample));
    alignedOutput.CheckPadding();
    scalarOutput.CheckPadding();
}

TEST(OpTvResize, cubic_antialias_byte_aligned_destination_matches_gold)
{
    Stream           stream;
    cvcuda::TvResize operation;
    GuardedTensor    input("NCHW", nvcv::TYPE_U8, 2, 73, 97, 3);
    for (int sample = 0; sample < 2; ++sample)
        input.Set(sample, Input<uint8_t>(73, 97, 3, 1234 + sample, Pattern::Random));
    input.Upload();
    auto storage
        = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(2, 73, 97, 31, 44, 3, NVCV_INTERP_CUBIC, true));
    ASSERT_EQ(0u, reinterpret_cast<uintptr_t>(storage.get().cudaMem.data) % alignof(float4));
    for (auto alignment : {
             std::array<int, 2>{1, 0},
             {0, 1}
    })
    {
        SCOPED_TRACE(::testing::Message() << "byte offset=" << alignment[0] << " row padding=" << alignment[1]);
        GuardedTensor output("NCHW", nvcv::TYPE_U8, 2, 31, 44, 3, true, alignment[0], alignment[1]);
        for (int sample = 0; sample < 2; ++sample) output.Set(sample, std::vector<uint8_t>(31 * 44 * 3));
        operation(stream.value, storage.get(), input.tensor, output.tensor, NVCV_INTERP_CUBIC, true);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        for (int sample = 0; sample < 2; ++sample)
        {
            auto gold   = tvgold::Resize(input.Get<uint8_t>(sample), 73, 97, 31, 44, 3, NVCV_INTERP_CUBIC, true);
            auto actual = output.Get<uint8_t>(sample);
            EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, NVCV_INTERP_CUBIC, true))
                << "sample=" << sample << " " << DifferenceContext(gold, actual);
        }
        output.CheckPadding();
    }
}

void CheckDtypeMismatch(cvcuda::TvResize &op, Stream &stream, nvcv::DataType sourceType, nvcv::DataType destinationType,
                        Family family)
{
    for (bool varshape : {false, true})
    {
        if (!varshape && destinationType == nvcv::TYPE_F32)
            continue;
        SCOPED_TRACE(::testing::Message() << "mode=" << family.mode << " AA=" << family.aa << " varshape=" << varshape);
        GuardedTensor source("HWC", sourceType, 1, 113, 97, 3);
        GuardedTensor destination("HWC", destinationType, 1, 53, 71, 3);
        ExpectRejectedUnchanged(op, stream, source, destination, family, varshape);
    }
}

TEST(OpTvResize_Negative, dtype_mismatch_rejected_before_any_write)
{
    Stream                                                         stream;
    cvcuda::TvResize                                               op;
    const std::array<std::pair<nvcv::DataType, nvcv::DataType>, 3> pairs{
        {{nvcv::TYPE_U8, nvcv::TYPE_F32}, {nvcv::TYPE_F32, nvcv::TYPE_U8}, {nvcv::TYPE_U16, nvcv::TYPE_S16}}
    };
    for (auto [sourceType, destinationType] : pairs)
        for (auto family : kFamilies)
            ASSERT_NO_FATAL_FAILURE(CheckDtypeMismatch(op, stream, sourceType, destinationType, family));
}

void CheckInvalidTensorMetadata(cvcuda::TvResize &op, Stream &stream, bool badInput, int fault)
{
    auto                                badLayout = fault == 1 ? "NCHW" : "NHWC";
    const std::array<nvcv::DataType, 7> types{nvcv::TYPE_U8,  nvcv::TYPE_U8,  nvcv::TYPE_U8, nvcv::TYPE_U8,
                                              nvcv::TYPE_S32, nvcv::TYPE_3U8, nvcv::TYPE_U8};
    const std::array<int, 7>            channels{3, 3, 4, 5, 3, 3, 3};
    auto                                badType = types[fault];
    int                                 badC    = channels[fault];
    int                                 badN    = fault == 0 ? 2 : 1;
    GuardedTensor                       normal("NHWC", nvcv::TYPE_U8, 1, 7, 11, 3);
    GuardedTensor                       invalid(badLayout, badType, badN, 7, 11, badC);
    if (fault == 6)
    {
        auto                    data = invalid.tensor.exportData<nvcv::TensorDataStridedCuda>();
        NVCVTensorBufferStrided buffer{};
        buffer.basePtr = reinterpret_cast<NVCVByte *>(data->basePtr());
        for (int i = 0; i < 4; ++i) buffer.strides[i] = data->stride(i);
        invalid.tensor = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(
            nvcv::TensorShape{
                {1, 7, 11, 3},
                "NWHC"
        },
            nvcv::TYPE_U8, buffer));
    }
    auto &src = badInput ? invalid : normal;
    auto &dst = badInput ? normal : invalid;
    ExpectRejectedUnchanged(op, stream, src, dst, {NVCV_INTERP_LINEAR, true}, false);
}

TEST(OpTvResize_Negative, tensor_metadata_branch_basis_both_operands)
{
    Stream           stream;
    cvcuda::TvResize op;
    for (bool badInput : {false, true})
        for (int fault = 0; fault < 7; ++fault)
            ASSERT_NO_FATAL_FAILURE(CheckInvalidTensorMetadata(op, stream, badInput, fault));
    for (auto dtype : {nvcv::TYPE_2F16, nvcv::TYPE_3U8, nvcv::TYPE_4F32})
        for (auto layout : kLayouts)
        {
            GuardedTensor src(layout, dtype, 1, 9, 13, 1);
            GuardedTensor dst(layout, dtype, 1, 5, 7, 1);
            ExpectRejectedUnchanged(op, stream, src, dst, {NVCV_INTERP_NEAREST, false}, false);
            ExpectRejectedUnchanged(op, stream, src, dst, {NVCV_INTERP_CUBIC, true}, false);
        }
}

void CheckInvalidVarShapeMetadata(cvcuda::TvResize &op, Stream &stream, bool badInput, int fault)
{
    nvcv::ImageBatchVarShape               input(2);
    nvcv::ImageBatchVarShape               output(2);
    auto                                   good = nvcv::FMT_RGB8;
    const std::array<nvcv::ImageFormat, 5> badFormats{nvcv::FMT_2F32, nvcv::FMT_RGB8p, nvcv::FMT_S32, nvcv::FMT_RGBA8,
                                                      nvcv::FMT_RGBA8};
    auto                                   bad = badFormats[fault];
    input.pushBack(nvcv::Image({17, 13}, badInput && fault < 3 ? bad : good));
    output.pushBack(nvcv::Image({11, 7}, !badInput && fault < 3 ? bad : good));
    if (fault >= 3)
    {
        if (badInput)
            input.pushBack(nvcv::Image({9, 1}, bad));
        else
            output.pushBack(nvcv::Image({5, 4}, bad));
        if (fault == 3)
        {
            if (badInput)
                output.pushBack(nvcv::Image({5, 4}, good));
            else
                input.pushBack(nvcv::Image({9, 1}, good));
        }
    }
    for (bool aa : {false, true})
    {
        auto ws = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(2, 13, 17, 7, 11, 3, NVCV_INTERP_LINEAR, aa));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaTvResizeImageBatchSubmit(op.handle(), stream.value, &ws.get(), input.handle(), output.handle(),
                                                 NVCV_INTERP_LINEAR, aa));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    }
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
}

TEST(OpTvResize_Negative, varshape_formats_counts_multiplane_both_operands)
{
    Stream           stream;
    cvcuda::TvResize op;
    for (bool badInput : {false, true})
        for (int fault = 0; fault < 5; ++fault)
            ASSERT_NO_FATAL_FAILURE(CheckInvalidVarShapeMetadata(op, stream, badInput, fault));
}

void CheckInvalidWorkspaceExtents(cvcuda::TvResize &op, NVCVInterpolationType mode, bool aa, int n)
{
    NVCVWorkspaceRequirements req{};
    for (int axis = 0; axis < 5; ++axis)
        for (int bad : {0, -1})
        {
            std::array<int32_t, 5> dims{2, 2, 2, 2, 3};
            dims[axis] = bad;
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), n, dims[0], dims[1], dims[2], dims[3],
                                                                   dims[4], mode, aa, &req));
            if (n || axis == 4)
            {
                EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                          cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), n, &dims[0], &dims[1], &dims[2],
                                                                           &dims[3], dims[4], mode, aa, &req));
            }
        }
}

void CheckWorkspaceQueryDimensions(cvcuda::TvResize &op, NVCVInterpolationType mode, bool aa,
                                   const std::vector<int32_t> &extents)
{
    NVCVWorkspaceRequirements req{};
    for (int n : {-1, 65536})
    {
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), n, 2, 2, 2, 2, 3, mode, aa, &req));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), n, extents.data(), extents.data(),
                                                                   extents.data(), extents.data(), 3, mode, aa, &req));
    }
    for (int n : {0, 1}) CheckInvalidWorkspaceExtents(op, mode, aa, n);
    for (int n : {0, 1})
        for (int axis = 0; axis < 4; ++axis)
        {
            std::array<const int32_t *, 4> arrays{extents.data(), extents.data(), extents.data(), extents.data()};
            arrays[axis] = nullptr;
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), n, arrays[0], arrays[1], arrays[2],
                                                                       arrays[3], 3, mode, aa, &req));
        }
    EXPECT_EQ(NVCV_SUCCESS,
              cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), 65535, 2, 2, 2, 2, 4, mode, aa, &req));
    EXPECT_EQ(NVCV_SUCCESS,
              cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), 65535, extents.data(), extents.data(),
                                                               extents.data(), extents.data(), 4, mode, aa, &req));
}

TEST(OpTvResize_Negative, queries_validate_before_shortcuts)
{
    cvcuda::TvResize           op;
    NVCVWorkspaceRequirements  req{};
    const std::vector<int32_t> extents(65536, 2);
    for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR, NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (bool aa : {false, true}) ASSERT_NO_FATAL_FAILURE(CheckWorkspaceQueryDimensions(op, mode, aa, extents));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), 65535, INT_MAX, INT_MAX, INT_MAX, INT_MAX,
                                                           INT_MAX, NVCV_INTERP_CUBIC, true, &req));
}

void CheckWorkspaceQueryChannels(cvcuda::TvResize &op, NVCVInterpolationType mode, bool aa, int n, int channels)
{
    const int32_t srcExtent = 3;
    const int32_t dstExtent = 2;
    SCOPED_TRACE(::testing::Message() << "mode=" << mode << " aa=" << aa << " n=" << n << " channels=" << channels);
    NVCVWorkspaceRequirements tensorReq{};
    NVCVWorkspaceRequirements batchReq{};
    EXPECT_EQ(NVCV_SUCCESS,
              cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), n, srcExtent, srcExtent, dstExtent, dstExtent,
                                                           channels, mode, aa, &tensorReq));
    auto expected = channels == 2 || channels == 5 ? NVCV_ERROR_INVALID_ARGUMENT : NVCV_SUCCESS;
    EXPECT_EQ(expected,
              cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), n, &srcExtent, &srcExtent, &dstExtent,
                                                               &dstExtent, channels, mode, aa, &batchReq));
    if (n == 0)
    {
        EXPECT_EQ(0u, tensorReq.hostMem.size + tensorReq.pinnedMem.size + tensorReq.cudaMem.size);
        if (expected == NVCV_SUCCESS)
        {
            EXPECT_EQ(0u, batchReq.hostMem.size + batchReq.pinnedMem.size + batchReq.cudaMem.size);
        }
    }
}

TEST(OpTvResize_Negative, workspace_queries_enforce_channel_contracts)
{
    cvcuda::TvResize op;
    for (auto [mode, aa] : kQueryFamilies)
        for (int n : {0, 1})
            for (int channels : {1, 2, 3, 4, 5})
                ASSERT_NO_FATAL_FAILURE(CheckWorkspaceQueryChannels(op, mode, aa, n, channels));
}

TEST(OpTvResize_Negative, nulls_wrong_operator_and_unsupported_modes)
{
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaTvResizeCreate(nullptr));
    cvcuda::TvResize          op;
    cvcuda::Reformat          wrong;
    int32_t                   extent = 3;
    NVCVWorkspaceRequirements req{};
    for (auto handle : {NVCVOperatorHandle(nullptr), wrong.handle()})
    {
        SCOPED_TRACE(handle ? "wrong operator: ToDynamicRef" : "null operator: ToDynamicRef");
        auto expected = handle ? NVCV_ERROR_NOT_COMPATIBLE : NVCV_ERROR_INVALID_ARGUMENT;
        EXPECT_EQ(expected, cvcudaTvResizeTensorGetWorkspaceRequirements(handle, 1, 3, 3, 2, 2, 1, NVCV_INTERP_LINEAR,
                                                                         false, &req));
        EXPECT_EQ(expected, cvcudaTvResizeImageBatchGetWorkspaceRequirements(
                                handle, 1, &extent, &extent, &extent, &extent, 1, NVCV_INTERP_LINEAR, false, &req));
    }
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaTvResizeTensorGetWorkspaceRequirements(
                                               op.handle(), 1, 3, 3, 2, 2, 1, NVCV_INTERP_LINEAR, false, nullptr));
    EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
              cvcudaTvResizeImageBatchGetWorkspaceRequirements(op.handle(), 1, &extent, &extent, &extent, &extent, 1,
                                                               NVCV_INTERP_LINEAR, false, nullptr));
    GuardedTensor src("HWC", nvcv::TYPE_U8, 1, 3, 3, 1);
    GuardedTensor dst("HWC", nvcv::TYPE_U8, 1, 2, 2, 1);
    for (bool nullInput : {false, true})
    {
        SCOPED_TRACE(nullInput ? "null input: Tensor::exportData" : "null output: Tensor::exportData");
        EXPECT_EQ(NVCV_ERROR_INVALID_OPERATION,
                  cvcudaTvResizeSubmit(op.handle(), nullptr, nullptr, nullInput ? nullptr : src.tensor.handle(),
                                       nullInput ? dst.tensor.handle() : nullptr, NVCV_INTERP_NEAREST, false));
    }
    for (auto mode : {NVCV_INTERP_AREA, NVCV_INTERP_LANCZOS, NVCV_INTERP_GAUSSIAN, NVCV_INTERP_MAX})
    {
        SCOPED_TRACE(::testing::Message() << "unsupported mode=" << mode);
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  cvcudaTvResizeTensorGetWorkspaceRequirements(op.handle(), 0, 3, 3, 2, 2, 1, mode, false, &req));
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaTvResizeSubmit(op.handle(), nullptr, nullptr, src.tensor.handle(),
                                                                    dst.tensor.handle(), mode, false));
    }
    dst.Download();
    EXPECT_TRUE(std::all_of(dst.host.begin(), dst.host.end(), [](uint8_t value) { return value == 0xa5; }));
}

TEST(OpTvResize, matched_empty_has_zero_workspace_and_no_writes)
{
    Stream           stream;
    cvcuda::TvResize op;
    int32_t          sentinel = 1;
    for (auto family : kFamilies)
    {
        auto req = op.getWorkspaceRequirements(0, 13, 17, 7, 11, 3, family.mode, family.aa);
        EXPECT_EQ(0u, req.hostMem.size + req.pinnedMem.size + req.cudaMem.size);
        auto batchReq
            = op.getWorkspaceRequirements(0, &sentinel, &sentinel, &sentinel, &sentinel, 3, family.mode, family.aa);
        EXPECT_EQ(0u, batchReq.hostMem.size + batchReq.pinnedMem.size + batchReq.cudaMem.size);
        nvcv::ImageBatchVarShape src(1);
        nvcv::ImageBatchVarShape dst(1);
        EXPECT_EQ(NVCV_SUCCESS, cvcudaTvResizeImageBatchSubmit(op.handle(), stream.value, nullptr, src.handle(),
                                                               dst.handle(), family.mode, family.aa));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    }
}

TEST(OpTvResize, actual_grid_boundary_launches_write_last_sample_and_plane)
{
    for (auto family : kFamilies)
        for (bool planar : {false, true})
            RunTensor<uint8_t>(planar ? "NCHW" : "NHWC", planar ? 3 : 1, family, 1, 1, 2, 2, Pattern::Ramp,
                               planar ? 21845 : 65535, false);
}

nvcv::Tensor MetadataTensor(const char *layout, int64_t n, int64_t h, int64_t w, int64_t c, uint8_t *pointer,
                            int64_t badInnerStride = 0)
{
    nvcv::TensorLayout      l(layout);
    std::array<int64_t, 4>  dims{};
    NVCVTensorBufferStrided buffer{};
    buffer.basePtr = reinterpret_cast<NVCVByte *>(pointer);
    int64_t stride = 1;
    for (int i = l.rank() - 1; i >= 0; --i)
    {
        dims[i]           = AxisExtent(l[i], n, h, w, c);
        buffer.strides[i] = stride;
        stride *= dims[i];
    }
    if (badInnerStride)
        buffer.strides[l.rank() - 2] = badInnerStride;
    return nvcv::TensorWrapData(
        nvcv::TensorDataStridedCuda(nvcv::TensorShape(dims.data(), l.rank(), l), nvcv::TYPE_U8, buffer));
}

TEST(OpTvResize_Negative, wide_grid_metadata_rejected_before_narrowing)
{
    cvcuda::TvResize op;
    GuardedTensor    storage("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    for (auto dims : {
             std::array<int64_t, 2>{              65536,     1},
             {INT64_C(4294967297),     1},
             {              16384,     4},
             {                  1, 65536}
    })
        for (bool badInput : {false, true})
        {
            auto        invalid = MetadataTensor("NCHW", dims[0], 1, 1, dims[1], storage.allocation + 256);
            const auto &src     = badInput ? invalid : storage.tensor;
            const auto &dst     = badInput ? storage.tensor : invalid;
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, cvcudaTvResizeSubmit(op.handle(), nullptr, nullptr, src.handle(),
                                                                        dst.handle(), NVCV_INTERP_NEAREST, false));
        }
    storage.Download();
    EXPECT_TRUE(std::all_of(storage.host.begin(), storage.host.end(), [](uint8_t x) { return x == 0xa5; }));
}

bool CorruptWorkspaceMemory(NVCVWorkspaceMem &memory, int fault)
{
    if (!memory.req.size)
        return false;
    switch (fault)
    {
    case 0:
        --memory.req.size;
        return true;
    case 1:
        memory.data = nullptr;
        return true;
    case 2:
        if (memory.req.alignment <= 1)
            return false;
        memory.data = static_cast<uint8_t *>(memory.data) + 1;
        return true;
    default:
        return false;
    }
}

void CheckWorkspaceStorage(cvcuda::TvResize &op, Stream &stream, Family family, bool varshape)
{
    GuardedTensor src("HWC", nvcv::TYPE_U8, 1, 13, 17, 3);
    GuardedTensor dst("HWC", nvcv::TYPE_U8, 1, 7, 11, 3);
    src.Set(0, Input<uint8_t>(13, 17, 3, 0));
    src.Upload();
    int32_t sh  = 13;
    int32_t sw  = 17;
    int32_t dh  = 7;
    int32_t dw  = 11;
    auto    req = varshape ? op.getWorkspaceRequirements(1, &sh, &sw, &dh, &dw, 3, family.mode, family.aa)
                           : op.getWorkspaceRequirements(1, sh, sw, dh, dw, 3, family.mode, family.aa);
    auto    ws  = cvcuda::AllocateWorkspace(req);
    nvcv::ImageBatchVarShape input(1);
    nvcv::ImageBatchVarShape output(1);
    input.pushBack(src.AsImage(nvcv::FMT_RGB8));
    output.pushBack(dst.AsImage(nvcv::FMT_RGB8));
    auto submit = [&op, &stream, &src, &dst, &input, &output, family, varshape](const NVCVWorkspace *space)
    {
        return varshape ? cvcudaTvResizeImageBatchSubmit(op.handle(), stream.value, space, input.handle(),
                                                         output.handle(), family.mode, family.aa)
                        : cvcudaTvResizeSubmit(op.handle(), stream.value, space, src.tensor.handle(),
                                               dst.tensor.handle(), family.mode, family.aa);
    };
    bool required = req.hostMem.size || req.pinnedMem.size || req.cudaMem.size;
    EXPECT_EQ(required ? NVCV_ERROR_INVALID_ARGUMENT : NVCV_SUCCESS, submit(nullptr));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    if (required)
    {
        dst.Download();
        EXPECT_TRUE(std::all_of(dst.host.begin(), dst.host.end(), [](uint8_t x) { return x == 0xa5; }));
    }
    for (int kind = 0; kind < 3; ++kind)
        for (int fault = 0; fault < 3; ++fault)
        {
            auto                              broken = ws.get();
            std::array<NVCVWorkspaceMem *, 3> memories{&broken.hostMem, &broken.pinnedMem, &broken.cudaMem};
            if (auto &memory = *memories[kind]; !CorruptWorkspaceMemory(memory, fault))
                continue;
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(&broken));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        }
    EXPECT_EQ(NVCV_SUCCESS, submit(&ws.get()));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    dst.Download();
    auto gold = tvgold::Resize(src.Get<uint8_t>(0), 13, 17, 7, 11, 3, family.mode, family.aa);
    EXPECT_TRUE(tvgold::WithinTolerance(gold, dst.Get<uint8_t>(0), family.mode, family.aa));
}

TEST(OpTvResize, workspace_query_submit_agreement_and_required_storage)
{
    Stream           stream;
    cvcuda::TvResize op;
    for (auto family : kFamilies)
        for (bool varshape : {false, true})
            ASSERT_NO_FATAL_FAILURE(CheckWorkspaceStorage(op, stream, family, varshape));
}

TEST(OpTvResize_Negative, coefficient_tail_workspace_truncation_rejected_before_write)
{
    Stream           stream;
    cvcuda::TvResize operation;
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {1, 3, 4})
            for (bool varshape : {false, true})
            {
                SCOPED_TRACE(::testing::Message() << "VarShape=" << varshape);
                int32_t       sourceHeight      = 73;
                int32_t       sourceWidth       = 97;
                int32_t       destinationHeight = 31;
                int32_t       destinationWidth  = 44;
                GuardedTensor source("HWC", nvcv::TYPE_U8, 1, sourceHeight, sourceWidth, channels);
                GuardedTensor destination("HWC", nvcv::TYPE_U8, 1, destinationHeight, destinationWidth, channels);
                source.Set(0, Input<uint8_t>(sourceHeight, sourceWidth, channels, 1234, Pattern::Random));
                destination.Set(0, std::vector<uint8_t>(destinationHeight * destinationWidth * channels, 0x5a));
                source.Upload();
                destination.Upload();
                const auto before = destination.host;
                auto       requirements
                    = varshape ? operation.getWorkspaceRequirements(1, &sourceHeight, &sourceWidth, &destinationHeight,
                                                                    &destinationWidth, channels, mode, true)
                               : operation.getWorkspaceRequirements(1, sourceHeight, sourceWidth, destinationHeight,
                                                                    destinationWidth, channels, mode, true);
                size_t intermediate = static_cast<size_t>(sourceHeight) * destinationWidth * channels * sizeof(float);
                ASSERT_GT(requirements.cudaMem.size, intermediate);
                auto storage           = cvcuda::AllocateWorkspace(requirements);
                auto exact             = storage.get();
                exact.cudaMem.req.size = requirements.cudaMem.size;
                auto truncated         = exact;
                --truncated.cudaMem.req.size;
                ASSERT_GE(truncated.cudaMem.req.size, intermediate);
                nvcv::ImageBatchVarShape input(1);
                nvcv::ImageBatchVarShape output(1);
                input.pushBack(source.AsImage(Format(nvcv::TYPE_U8, channels)));
                output.pushBack(destination.AsImage(Format(nvcv::TYPE_U8, channels)));
                auto submit = [&](const NVCVWorkspace &workspace)
                {
                    return varshape
                             ? cvcudaTvResizeImageBatchSubmit(operation.handle(), stream.value, &workspace,
                                                              input.handle(), output.handle(), mode, true)
                             : cvcudaTvResizeSubmit(operation.handle(), stream.value, &workspace,
                                                    source.tensor.handle(), destination.tensor.handle(), mode, true);
                };
                EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT, submit(truncated));
                ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
                destination.Download();
                EXPECT_EQ(before, destination.host);
                EXPECT_EQ(NVCV_SUCCESS, submit(exact));
                ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
                destination.Download();
                auto gold = tvgold::Resize(source.Get<uint8_t>(0), sourceHeight, sourceWidth, destinationHeight,
                                           destinationWidth, channels, mode, true);
                EXPECT_TRUE(tvgold::WithinTolerance(gold, destination.Get<uint8_t>(0), mode, true));
                destination.CheckPadding();
            }
}

template<class T>
void RunFrozenValidGeometryParameterizations(bool padded)
{
    // Geometry/mode/N authority: frozen1848 TestOpTvResize.cpp at dc3e476fb0023ab7f09f80ab2c90312ef2301570.
    // Expanded across all scalar types/channels, without importing its non-independent gold or production code.
    struct Case
    {
        int sw;
        int sh;
        int dw;
        int dh;
        int family;
        int n;
    };

    const std::vector<Case> cases{
        { 42,  48,  23,  24, 0, 1},
        { 23,  24,  42,  48, 0, 2},
        { 42,  48,  23,  24, 1, 1},
        { 23,  24,  42,  48, 1, 1},
        {104,  97,  97,  71, 0, 1},
        {143,  97,  33,  71, 1, 1},
        {113,  97,  53,  71, 2, 1},
        { 53,  71, 113,  97, 2, 2},
        {113,  97,  53,  71, 3, 1},
        { 53,  71, 113,  97, 3, 1},
        {113,  97,  53,  71, 4, 1},
        { 53,  71, 113,  97, 4, 1},
        {113,  97,  53,  71, 5, 1},
        { 53,  71, 113,  97, 5, 2},
        {240, 320, 120, 160, 4, 1},
        {113,  97,  53, 130, 4, 2},
        {113,  97,  53, 130, 5, 2},
        { 97, 113, 130,  53, 4, 2},
        { 97, 113, 130,  53, 5, 2},
        { 53,  71, 113,  97, 5, 1},
        {113,  97,  53,  71, 0, 2},
        { 53,  71, 113,  97, 1, 2},
        {113,  97,  53,  71, 2, 2},
        {113,  97,  53,  71, 3, 2},
        {113,  97,  53,  71, 4, 2},
        {113,  97,  53,  71, 5, 2},
        { 53,  71, 113,  97, 2, 1},
        {480, 360, 240, 180, 3, 1},
        {113,  97,  53,  71, 0, 1},
        { 64,  48,  64,  48, 4, 1}
    };
    for (auto fixture : cases)
    {
        std::vector<std::array<int, 4>> sizes;
        for (int b = 0; b < fixture.n; ++b)
            sizes.push_back({fixture.sh - b, fixture.sw - b, fixture.dh - b, fixture.dw - b});
        for (int channels : {1, 2, 3, 4})
        {
            auto family = kFamilies[fixture.family];
            RunTensor<T>("NHWC", channels, family, fixture.sh, fixture.sw, fixture.dh, fixture.dw, Pattern::Random,
                         fixture.n, padded);
            if (channels != 2)
                RunVarShape<T>(channels, family, sizes);
        }
    }
    for (auto family : kFamilies) RunTensor<T>("NCHW", 5, family, 23, 31, 29, 17, Pattern::Random, 0, padded);
}

TYPED_TEST(OpTvResize, frozen_valid_geometry_parameterizations)
{
    RunFrozenValidGeometryParameterizations<TypeParam>(true);
}

TEST(OpTvResize, kf_case09_u8_nhwc_c2_cubic_no_antialias)
{
    RunTensor<uint8_t>("NHWC", 2, {NVCV_INTERP_CUBIC, false}, 7, 9, 13, 17, Pattern::Random, 1, true);
}

TEST(OpTvResize, cubic_u8_interleaved_matches_planar_bitexactly)
{
    Stream        stream;
    GuardedTensor src("NHWC", nvcv::TYPE_U8, 1, 31, 47, 3);
    GuardedTensor planarSrc("NCHW", nvcv::TYPE_U8, 1, 31, 47, 3);
    GuardedTensor fast("NHWC", nvcv::TYPE_U8, 1, 23, 19, 3);
    GuardedTensor fallback("NCHW", nvcv::TYPE_U8, 1, 23, 19, 3);
    GuardedTensor fallbackInterleaved("NHWC", nvcv::TYPE_U8, 1, 23, 19, 3);
    src.Set(0, Input<uint8_t>(31, 47, 3, 1234, Pattern::Step));
    src.Upload();
    cvcuda::Reformat reformat;
    reformat(stream.value, src.tensor, planarSrc.tensor);
    cvcuda::TvResize op;
    auto             req               = op.getWorkspaceRequirements(1, 31, 47, 23, 19, 3, NVCV_INTERP_CUBIC, false);
    auto             fastWorkspace     = cvcuda::AllocateWorkspace(req);
    auto             fallbackWorkspace = cvcuda::AllocateWorkspace(req);
    op(stream.value, fastWorkspace.get(), src.tensor, fast.tensor, NVCV_INTERP_CUBIC, false);
    op(stream.value, fallbackWorkspace.get(), planarSrc.tensor, fallback.tensor, NVCV_INTERP_CUBIC, false);
    reformat(stream.value, fallback.tensor, fallbackInterleaved.tensor);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    fast.Download();
    fallbackInterleaved.Download();
    EXPECT_EQ(fast.Get<uint8_t>(0), fallbackInterleaved.Get<uint8_t>(0));
}

TEST(OpTvResize, cubic_u8_interleaved_general_ratio_frozen)
{
    for (int channels : {1, 2, 3, 4})
    {
        for (auto [sh, sw, dh, dw] : {
                 std::array{ 720, 1280, 1080, 1920},
                 std::array{ 720, 1280, 2160, 3840},
                 std::array{1080, 1920,  720, 1280},
                 std::array{2160, 3840, 1080, 1920},
                 std::array{ 131,  237,   79,  113},
                 std::array{  53,   71,   67,   41},
                 std::array{  53,   71,   37,   97},
                 std::array{  37,   53,   37,   53}
        })
            for (bool padded : {true, false})
                RunTensor<uint8_t>("NHWC", channels, {NVCV_INTERP_CUBIC, false}, sh, sw, dh, dw, Pattern::Random, 1,
                                   padded);
        if (channels != 2)
            RunVarShape<uint8_t>(channels,
                                 {
                                     NVCV_INTERP_CUBIC, false
            },
                                 {{37, 53, 61, 71}, {83, 97, 57, 67}});
    }
    // One misaligned image must force the whole 4-channel batch off the uchar4 path.
    for (int misaligned : {0, 1})
        RunVarShape<uint8_t>(4,
                             {
                                 NVCV_INTERP_CUBIC, false
        },
                             {{37, 53, 61, 71}, {83, 97, 57, 67}, {41, 43, 29, 31}}, Pattern::Random, misaligned);
}

void CheckInterleavedU8LargeUnaligned(NVCVInterpolationType mode, int channels, int sh, int sw, int dh, int dw)
{
    SCOPED_TRACE(::testing::Message() << "mode=" << mode << " C=" << channels << " " << sh << "x" << sw << "->" << dh
                                      << "x" << dw);
    constexpr int                     n = 2;
    Stream                            stream;
    GuardedTensor                     input("NHWC", nvcv::TYPE_U8, n, sh, sw, channels, true, 1, 1);
    GuardedTensor                     output("NHWC", nvcv::TYPE_U8, n, dh, dw, channels, true, 3, 1);
    std::vector<std::vector<uint8_t>> inputs(n);
    for (int b = 0; b < n; ++b)
    {
        inputs[b] = Input<uint8_t>(sh, sw, channels, 4321 + b, Pattern::Random);
        input.Set(b, inputs[b]);
        output.Set(b, std::vector<uint8_t>(size_t(dh) * dw * channels));
    }
    input.Upload();
    output.Upload();
    cvcuda::TvResize op;
    auto workspace = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(n, sh, sw, dh, dw, channels, mode, false));
    op(stream.value, workspace.get(), input.tensor, output.tensor, mode, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    output.Download();
    for (int b = 0; b < n; ++b)
    {
        auto gold   = tvgold::Resize(inputs[b], sh, sw, dh, dw, channels, mode, false);
        auto actual = output.Get<uint8_t>(b);
        tvfixture::Export("NHWC", channels, b, n, true, sh, sw, dh, dw, mode, false, int(Pattern::Random), inputs[b],
                          gold, actual);
        EXPECT_TRUE(tvgold::WithinTolerance(gold, actual, mode, false))
            << "sample=" << b << " " << DifferenceContext(gold, actual);
    }
    output.CheckPadding();
}

TEST(OpTvResize, interleaved_u8_large_unaligned_and_varshape)
{
    // Byte offset and odd row padding force the scalar fallback of the 4-channel vector path.
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int channels : {3, 4})
            for (auto [sh, sw, dh, dw] : {
                     std::array{1081, 1921,  719, 1281},
                     std::array{ 720, 1280, 1080, 1920}
            })
                ASSERT_NO_FATAL_FAILURE(CheckInterleavedU8LargeUnaligned(mode, channels, sh, sw, dh, dw));
    for (int channels : {1, 3, 4})
        RunVarShape<uint8_t>(channels,
                             {
                                 NVCV_INTERP_CUBIC, false
        },
                             {{1081, 1921, 719, 1281}, {720, 1280, 1080, 1920}, {2160, 3840, 1080, 1920}});
}

TEST(OpTvResize, cubic_unchanged_large_width_preserves_source_column)
{
    constexpr int        width = 8388612;
    Stream               stream;
    GuardedTensor        src("NHWC", nvcv::TYPE_U8, 1, 1, width, 1, false);
    GuardedTensor        dst("NHWC", nvcv::TYPE_U8, 1, 2, width, 1, false);
    std::vector<uint8_t> input(width);
    input[8388609] = 255;
    src.Set(0, input);
    src.Upload();
    cvcuda::TvResize op;
    auto             workspace
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, 1, width, 2, width, 1, NVCV_INTERP_CUBIC, false));
    op(stream.value, workspace.get(), src.tensor, dst.tensor, NVCV_INTERP_CUBIC, false);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    dst.Download();
    auto result = dst.Get<uint8_t>(0);
    EXPECT_EQ(result[8388609], 255);
    EXPECT_EQ(result[width + 8388609], 255);
}

TYPED_TEST(OpTvResize, paired_frozen_supported_storage)
{
    // The frozen implementation requires packed planar samples; candidate padding coverage stays separate.
    for (auto family : kFamilies)
        for (auto layout : kLayouts) RunLayoutChannels<TypeParam>(layout, family, false);

    const std::vector<std::array<int, 4>> sizes{
        {48, 64, 48, 64},
        { 1,  1,  3,  5},
        { 1,  7,  4, 11},
        { 7,  1, 11,  4},
        { 1,  7,  4,  3},
        { 7,  1,  3,  4},
        { 9,  7,  4,  3},
        { 7,  9,  7, 13},
        { 7,  9, 11,  9},
        { 7,  9,  7,  5},
        { 7,  9,  3,  9},
        { 8, 12,  4,  6},
        { 4,  6,  8, 12},
        {13, 17,  7, 23},
        {17, 13, 23,  7}
    };
    for (auto family : kFamilies)
    {
        for (auto size : sizes)
            for (auto layout : kLayouts)
                RunTensor<TypeParam>(layout, 1, family, size[0], size[1], size[2], size[3], Pattern::Random, 0, false);
        RunVarShape<TypeParam>(1, family, sizes);
    }
    RunFrozenValidGeometryParameterizations<TypeParam>(false);
}

template<class T, class Bits>
void CheckNearestBits(const std::vector<Bits> &patterns, NVCVInterpolationType mode, bool aa, const char *layout)
{
    Stream         stream;
    GuardedTensor  src(layout, Dtype<T>(), 1, 3, 7, 1);
    GuardedTensor  dst(layout, Dtype<T>(), 1, 5, 11, 1);
    std::vector<T> input(21);
    for (size_t i = 0; i < input.size(); ++i)
    {
        Bits bits = patterns[i % patterns.size()];
        std::memcpy(static_cast<void *>(&input[i]), &bits, sizeof(T));
    }
    src.Set(0, input);
    src.Upload();
    cvcuda::TvResize op;
    auto             ws = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, 3, 7, 5, 11, 1, mode, aa));
    op(stream.value, ws.get(), src.tensor, dst.tensor, mode, aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    dst.Download();
    EXPECT_TRUE(tvgold::WithinTolerance(tvgold::Resize(input, 3, 7, 5, 11, 1, mode, aa), dst.Get<T>(0), mode, aa));
    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(dst.allocation, GuardedTensor::kSentinel, dst.host.size(), stream.value));
    nvcv::ImageBatchVarShape inputBatch(1);
    nvcv::ImageBatchVarShape outputBatch(1);
    // A tensor's channel-major and channel-last storage coincide for C=1.
    inputBatch.pushBack(src.AsImage(Format(Dtype<T>(), 1)));
    outputBatch.pushBack(dst.AsImage(Format(Dtype<T>(), 1)));
    int32_t sh      = 3;
    int32_t sw      = 7;
    int32_t dh      = 5;
    int32_t dw      = 11;
    auto    batchWs = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, &sh, &sw, &dh, &dw, 1, mode, aa));
    op(stream.value, batchWs.get(), inputBatch, outputBatch, mode, aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    dst.Download();
    EXPECT_TRUE(tvgold::WithinTolerance(tvgold::Resize(input, 3, 7, 5, 11, 1, mode, aa), dst.Get<T>(0), mode, aa));
}

template<class T, class Bits>
void NearestBits(const std::vector<Bits> &patterns)
{
    for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
        for (bool aa : {false, true})
            for (auto layout : kLayouts)
                ASSERT_NO_FATAL_FAILURE((CheckNearestBits<T, Bits>(patterns, mode, aa, layout)));
}

TEST(OpTvResize, nearest_preserves_signed_zero_and_nan_payload_bits_aa_ignored)
{
    NearestBits<float, uint32_t>({0x00000000, 0x80000000, 0x7fc12345, 0xffc54321, 0x3f800000, 0x00000001});
    NearestBits<__half, uint16_t>({0x0000, 0x8000, 0x7e35, 0xfe71, 0x3c00, 0x0001});
}

TEST(OpTvResize_Negative, matched_wide_metadata_cannot_wrap_into_valid_launch)
{
    cvcuda::TvResize op;
    Stream           stream;
    GuardedTensor    source("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    GuardedTensor    destination("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    for (auto shape : {
             std::array<int64_t, 4>{INT64_C(4294967297),                   1,                   1,     1},
             {              65536,                   1,                   1,     1},
             {              16384,                   1,                   1,     4},
             {                  1,                   1,                   1, 65536},
             {                  1, INT64_C(4294967297),                   1,     1},
             {                  1,                   1, INT64_C(4294967297),     1}
    })
    {
        auto src = MetadataTensor("NCHW", shape[0], shape[1], shape[2], shape[3], source.allocation + 256);
        auto dst = MetadataTensor("NCHW", shape[0], shape[1], shape[2], shape[3], destination.allocation + 256);
        for (auto family : kFamilies)
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaTvResizeSubmit(op.handle(), stream.value, nullptr, src.handle(), dst.handle(), family.mode,
                                           family.aa));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        destination.Download();
        EXPECT_TRUE(
            std::all_of(destination.host.begin(), destination.host.end(), [](uint8_t value) { return value == 0xa5; }));
    }
}

TEST(OpTvResize, independent_workspaces_on_two_caller_streams)
{
    Stream           first;
    Stream           second;
    cvcuda::TvResize op;
    GuardedTensor    src("NHWC", nvcv::TYPE_F32, 1, 13, 17, 3);
    GuardedTensor    dst1("NHWC", nvcv::TYPE_F32, 1, 7, 11, 3);
    GuardedTensor    dst2("NHWC", nvcv::TYPE_F32, 1, 7, 11, 3);
    auto             input = Input<float>(13, 17, 3, 73);
    src.Set(0, input);
    src.Upload();
    auto        requirements = op.getWorkspaceRequirements(1, 13, 17, 7, 11, 3, NVCV_INTERP_CUBIC, true);
    auto        ws1          = cvcuda::AllocateWorkspace(requirements);
    auto        ws2          = cvcuda::AllocateWorkspace(requirements);
    cudaEvent_t done1{};
    cudaEvent_t done2{};
    ASSERT_EQ(cudaSuccess, cudaEventCreate(&done1));
    ASSERT_EQ(cudaSuccess, cudaEventCreate(&done2));
    op(first.value, ws1.get(), src.tensor, dst1.tensor, NVCV_INTERP_CUBIC, true);
    ASSERT_EQ(cudaSuccess, cudaEventRecord(done1, first.value));
    op(second.value, ws2.get(), src.tensor, dst2.tensor, NVCV_INTERP_CUBIC, true);
    ASSERT_EQ(cudaSuccess, cudaEventRecord(done2, second.value));
    ASSERT_EQ(cudaSuccess, cudaEventSynchronize(done1));
    ASSERT_EQ(cudaSuccess, cudaEventSynchronize(done2));
    dst1.Download();
    dst2.Download();
    auto gold = tvgold::Resize(input, 13, 17, 7, 11, 3, NVCV_INTERP_CUBIC, true);
    EXPECT_TRUE(tvgold::WithinTolerance(gold, dst1.Get<float>(0), NVCV_INTERP_CUBIC, true));
    EXPECT_TRUE(tvgold::WithinTolerance(gold, dst2.Get<float>(0), NVCV_INTERP_CUBIC, true));
    EXPECT_TRUE(tvgold::WithinTolerance(dst1.Get<float>(0), dst2.Get<float>(0), NVCV_INTERP_CUBIC, true, true));
    ASSERT_EQ(cudaSuccess, cudaEventDestroy(done1));
    ASSERT_EQ(cudaSuccess, cudaEventDestroy(done2));
}

TEST(OpTvResize_Negative, singleton_negative_strides_rejected_before_identity)
{
    Stream           stream;
    cvcuda::TvResize op;
    GuardedTensor    srcStorage("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    GuardedTensor    dstStorage("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    for (bool badInput : {false, true})
        for (int axis = 0; axis < 4; ++axis)
        {
            NVCVTensorBufferStrided buffer{};
            buffer.basePtr
                = reinterpret_cast<NVCVByte *>((badInput ? srcStorage.allocation : dstStorage.allocation) + 256);
            for (int i = 0; i < 4; ++i) buffer.strides[i] = 1;
            buffer.strides[axis] = -1;
            // nvcv ignores singleton strides on wrapping; TvResize must still validate them.
            auto invalid = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(
                nvcv::TensorShape{
                    {1, 1, 1, 1},
                    "NHWC"
            },
                nvcv::TYPE_U8, buffer));
            EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                      cvcudaTvResizeSubmit(
                          op.handle(), stream.value, nullptr, badInput ? invalid.handle() : srcStorage.tensor.handle(),
                          badInput ? dstStorage.tensor.handle() : invalid.handle(), NVCV_INTERP_NEAREST, false));
            ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
            dstStorage.Download();
            EXPECT_TRUE(
                std::all_of(dstStorage.host.begin(), dstStorage.host.end(), [](uint8_t x) { return x == 0xa5; }));
        }
}

TEST(OpTvResize, positive_singleton_pitches_above_int_max_are_valid)
{
    Stream           stream;
    cvcuda::TvResize op;
    GuardedTensor    srcStorage("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    GuardedTensor    dstStorage("NHWC", nvcv::TYPE_U8, 1, 1, 1, 1);
    srcStorage.Set(0, std::vector<uint8_t>{73});
    srcStorage.Upload();
    auto wrap = [](uint8_t *pointer)
    {
        NVCVTensorBufferStrided buffer{};
        buffer.basePtr = reinterpret_cast<NVCVByte *>(pointer);
        for (int i = 0; i < 4; ++i) buffer.strides[i] = INT64_C(4294967296);
        return nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(
            nvcv::TensorShape{
                {1, 1, 1, 1},
                "NHWC"
        },
            nvcv::TYPE_U8, buffer));
    };
    auto src = wrap(srcStorage.allocation + 256);
    auto dst = wrap(dstStorage.allocation + 256);
    for (auto family : kFamilies)
    {
        auto ws = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(1, 1, 1, 1, 1, 1, family.mode, family.aa));
        op(stream.value, ws.get(), src, dst, family.mode, family.aa);
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        dstStorage.Download();
        EXPECT_EQ(std::vector<uint8_t>{73}, dstStorage.Get<uint8_t>(0));
    }
}

TEST(OpTvResize_Negative, empty_tensor_is_rejected_by_shared_constructor)
{
    for (auto layout : {"NHWC", "NCHW"})
    {
        const nvcv::TensorShape shape = std::string(layout) == "NHWC" ? nvcv::TensorShape({0, 13, 17, 3}, layout)
                                                                      : nvcv::TensorShape({0, 3, 13, 17}, layout);
        std::array<NVCVByte, 13 * 17 * 3> storage{};
        NVCVTensorBufferStrided           buffer{};
        buffer.basePtr    = storage.data();
        buffer.strides[0] = 13 * 17 * 3;
        buffer.strides[1] = std::string(layout) == "NHWC" ? 17 * 3 : 13 * 17;
        buffer.strides[2] = std::string(layout) == "NHWC" ? 3 : 17;
        buffer.strides[3] = 1;
        // Zero extents are rejected before the wrapper can use the supplied pointer.
        EXPECT_EQ(NVCV_ERROR_INVALID_ARGUMENT,
                  nvcv::ProtectCall(
                      [&shape, &buffer] {
                          auto tensor = nvcv::TensorWrapData(nvcv::TensorDataStridedCuda(shape, nvcv::TYPE_U8, buffer));
                      }));
    }
}

template<class TypeParam>
void CheckPlanarChannelsIndependently(Family family, int channels)
{
    Stream        stream;
    GuardedTensor src("NCHW", Dtype<TypeParam>(), 2, 23, 31, channels);
    GuardedTensor dst("NCHW", Dtype<TypeParam>(), 2, 29, 17, channels);
    GuardedTensor singleSrc("NHWC", Dtype<TypeParam>(), 2 * channels, 23, 31, 1);
    GuardedTensor singleDst("NHWC", Dtype<TypeParam>(), 2 * channels, 29, 17, 1);
    for (int b = 0; b < 2; ++b)
    {
        auto input = Input<TypeParam>(23, 31, channels, 941 + b);
        src.Set(b, input);
        for (int c = 0; c < channels; ++c)
        {
            std::vector<TypeParam> plane(23 * 31);
            size_t                 i = 0;
            for (auto &value : plane) value = input[i++ * channels + c];
            singleSrc.Set(b * channels + c, plane);
        }
    }
    src.Upload();
    singleSrc.Upload();
    cvcuda::TvResize op;
    auto             ws1
        = cvcuda::AllocateWorkspace(op.getWorkspaceRequirements(2, 23, 31, 29, 17, channels, family.mode, family.aa));
    auto ws2 = cvcuda::AllocateWorkspace(
        op.getWorkspaceRequirements(2 * channels, 23, 31, 29, 17, 1, family.mode, family.aa));
    op(stream.value, ws1.get(), src.tensor, dst.tensor, family.mode, family.aa);
    op(stream.value, ws2.get(), singleSrc.tensor, singleDst.tensor, family.mode, family.aa);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    dst.Download();
    singleDst.Download();
    for (int b = 0; b < 2; ++b)
    {
        auto actual = dst.Get<TypeParam>(b);
        for (int c = 0; c < channels; ++c)
        {
            std::vector<TypeParam> plane(29 * 17);
            size_t                 i = 0;
            for (auto &value : plane) value = actual[i++ * channels + c];
            EXPECT_TRUE(tvgold::WithinTolerance(singleDst.Get<TypeParam>(b * channels + c), plane, family.mode,
                                                family.aa, true));
        }
    }
}

TYPED_TEST(OpTvResize, planar_many_channels_match_independent_single_channel_images_exactly)
{
    for (auto family : kFamilies)
        for (int channels : {5, 17})
            ASSERT_NO_FATAL_FAILURE(CheckPlanarChannelsIndependently<TypeParam>(family, channels));
}

TEST(OpTvResizeGold, large_float32_coordinates_preserve_distinct_taps)
{
    const std::array<Family, 4> families{
        {{NVCV_INTERP_LINEAR, false},
         {NVCV_INTERP_LINEAR, true},
         {NVCV_INTERP_CUBIC, false},
         {NVCV_INTERP_CUBIC, true}}
    };
    for (auto [mode, aa] : families)
    {
        auto  taps    = tvgold::Weights(33554433, 33554432, 16777216, mode, aa);
        float sum     = 0;
        int   nonzero = 0;
        for (auto tap : taps)
        {
            sum = tvgold::F32(sum + tap.weight);
            if (tap.weight != 0.f)
            {
                ++nonzero;
                EXPECT_EQ(16777216, tap.index);
                EXPECT_EQ(1.f, tap.weight);
            }
        }
        EXPECT_EQ(1, nonzero);
        EXPECT_EQ(1.f, sum);
    }
}

TEST(OpTvResizeGold, cubic_polynomial_preserves_upstream_float32_evaluation)
{
    // Pinned ATen CUDA polynomial PTX: contracted Horner stages, with q*x*x left-associated.
    EXPECT_EQ(0x1.4p-22f, tvgold::Kernel(0x1.fffff6p-1f, true, false));
    EXPECT_EQ(0x1.800004p-23f, tvgold::Kernel(0x1.fffff6p-1f, true, true));
    EXPECT_EQ(-0x1.8f1c72p-4f, tvgold::Kernel(0x1.7abcdep0f, true, false));
    EXPECT_EQ(-0x1.0a1316p-4f, tvgold::Kernel(0x1.7abcdep0f, true, true));
}

TEST(OpTvResizeGold, int_max_nearest_coordinates_clamp_before_narrowing)
{
    for (auto mode : {NVCV_INTERP_NEAREST, NVCV_INTERP_NEAREST_FLOOR})
        EXPECT_EQ(INT_MAX - 1, tvgold::NearestIndex(INT_MAX, INT_MAX - 1, INT_MAX - 2, mode));
}

TEST(OpTvResizeGold, int_max_coordinates_have_finite_normalized_constant_weights)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (bool aa : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "mode=" << mode << " AA=" << aa);
            auto taps = tvgold::Weights(INT_MAX, INT_MAX - 1, INT_MAX - 2, mode, aa);
            ASSERT_FALSE(taps.empty());
            float sum      = 0.f;
            float constant = 0.f;
            for (auto tap : taps)
            {
                EXPECT_GE(tap.index, 0);
                EXPECT_LT(tap.index, INT_MAX);
                ASSERT_TRUE(std::isfinite(tap.weight));
                sum      = tvgold::F32(sum + tap.weight);
                constant = tvgold::F32(constant + tvgold::F32(7.f * tap.weight));
            }
            EXPECT_EQ(1.f, sum);
            EXPECT_EQ(7.f, constant);
        }
}

TEST(OpTvResize, scalar_two_channel_tensor_formats)
{
    EXPECT_EQ(nvcv::TYPE_F16, nvcv::FMT_2F16.planeDataType(0).channelType(0));
    EXPECT_EQ(nvcv::TYPE_F32, nvcv::FMT_2F32.planeDataType(0).channelType(0));
    for (auto family : kFamilies)
    {
        RunTensor<__half>("HWC", nvcv::FMT_2F16.numChannels(), family);
        RunTensor<float>("CHW", nvcv::FMT_2F32.numChannels(), family);
    }
}

class DeviceAttributeQueryError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

int AntialiasProducerBatchThreshold(int channels, NVCVInterpolationType mode)
{
    if (channels == 1)
        return 2;
    int device          = 0;
    int multiprocessors = 0;
    if (cudaGetDevice(&device) != cudaSuccess
        || cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
        throw DeviceAttributeQueryError("Cannot query GPU multiprocessor count");
    int blocks          = mode == NVCV_INTERP_CUBIC ? 4 * multiprocessors : 128;
    int blocksPerSample = 3 * (mode == NVCV_INTERP_CUBIC ? 3 : 5) * channels;
    return (blocks + blocksPerSample - 1) / blocksPerSample;
}

template<class T>
void CheckAntialiasProducerBatches(int channels, NVCVInterpolationType mode)
{
    int threshold = AntialiasProducerBatchThreshold(channels, mode);
    for (int n : {threshold - 1, threshold, threshold + 1})
        for (bool padded : {false, true})
            RunTensor<T>("NCHW", channels, {mode, true}, 97, 129, 65, 87,
                         n == threshold ? Pattern::Random : Pattern::Checkerboard, n, padded, padded ? sizeof(T) : 0,
                         padded ? 3 * sizeof(T) : 0, padded ? sizeof(T) : 0, true);
}

template<class T>
void CheckAntialiasProducerModes(int channels)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC}) CheckAntialiasProducerBatches<T>(channels, mode);
}

TEST(OpTvResize, antialias_scalar_u8_producer_batches)
{
    CheckAntialiasProducerModes<uint8_t>(1);
}

TEST(OpTvResize, antialias_scalar_u16_producer_batches)
{
    CheckAntialiasProducerModes<uint16_t>(1);
}

TEST(OpTvResize, antialias_scalar_i16_producer_batches)
{
    CheckAntialiasProducerModes<int16_t>(1);
}

TEST(OpTvResize, antialias_planar_u16_producer_batches)
{
    for (int channels : {3, 4}) CheckAntialiasProducerModes<uint16_t>(channels);
}

TEST(OpTvResize, antialias_planar_i16_producer_batches)
{
    for (int channels : {3, 4}) CheckAntialiasProducerModes<int16_t>(channels);
}

template<class T>
void CheckCubicPackedStorage(int channels)
{
    int batches = AntialiasProducerBatchThreshold(channels, NVCV_INTERP_CUBIC);
    for (int storage = 0; storage < 4; ++storage)
    {
        int offset  = storage == 2 ? sizeof(T) : 0;
        int padding = storage == 3 ? sizeof(T) : 0;
        if (storage == 1)
            padding = 16;
        RunTensor<T>("NCHW", channels, {NVCV_INTERP_CUBIC, true}, 97, 129, 65, 88,
                     std::is_integral_v<T> ? Pattern::Random : Pattern::Cancellation, batches, storage != 0, offset,
                     offset, padding, std::is_integral_v<T>);
    }
}

TEST(OpTvResize, antialias_cubic_packed_and_fallback_u16)
{
    for (int channels : {1, 3, 4}) CheckCubicPackedStorage<uint16_t>(channels);
}

TEST(OpTvResize, antialias_cubic_packed_and_fallback_i16)
{
    for (int channels : {1, 3, 4}) CheckCubicPackedStorage<int16_t>(channels);
}

TEST(OpTvResize, antialias_cubic_packed_and_fallback_f32)
{
    for (int channels : {3, 4}) CheckCubicPackedStorage<float>(channels);
}

// Run this test alone in a fresh process to exercise the first architecture query during capture.
TEST(OpTvResize, antialias_packed_cubic_first_call_graph)
{
    constexpr int                      sh       = 97;
    constexpr int                      sw       = 129;
    constexpr int                      dh       = 65;
    constexpr int                      dw       = 88;
    constexpr int                      channels = 3;
    int                                batches  = AntialiasProducerBatchThreshold(channels, NVCV_INTERP_CUBIC);
    Stream                             stream;
    cvcuda::TvResize                   operation;
    GuardedTensor                      input("NCHW", Dtype<uint16_t>(), batches, sh, sw, channels, true);
    GuardedTensor                      output("NCHW", Dtype<uint16_t>(), batches, dh, dw, channels, true);
    std::vector<std::vector<uint16_t>> values(batches);
    for (int sample = 0; sample < batches; ++sample)
    {
        values[sample] = Input<uint16_t>(sh, sw, channels, 9876 + sample, Pattern::Random);
        input.Set(sample, values[sample]);
        output.Set(sample, std::vector<uint16_t>(size_t(dh) * dw * channels));
    }
    input.Upload();
    auto workspace = cvcuda::AllocateWorkspace(
        operation.getWorkspaceRequirements(batches, sh, sw, dh, dw, channels, NVCV_INTERP_CUBIC, true));
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    operation(stream.value, workspace.get(), input.tensor, output.tensor, NVCV_INTERP_CUBIC, true);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay)
    {
        for (int sample = 0; sample < batches; ++sample)
        {
            values[sample] = Input<uint16_t>(sh, sw, channels, 4321 + sample + replay * batches,
                                             replay ? Pattern::Checkerboard : Pattern::Random);
            input.Set(sample, values[sample]);
        }
        input.Upload();
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        output.Download();
        for (int sample = 0; sample < batches; ++sample)
        {
            auto gold = tvaa1integergold::Resize(values[sample], sh, sw, dh, dw, channels, NVCV_INTERP_CUBIC);
            EXPECT_EQ(gold, output.Get<uint16_t>(sample));
        }
        output.CheckPadding();
        input.Download();
        for (int sample = 0; sample < batches; ++sample) EXPECT_EQ(values[sample], input.Get<uint16_t>(sample));
        input.CheckPadding();
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

void CheckPackedFloat4Batch(NVCVInterpolationType mode, int count, int fallback)
{
    std::vector<std::array<int, 4>>     sizes(count, {97, 129, 65, 87});
    AntialiasBatchRegressionData<float> data(4, sizes, 5678, false);
    data.input.clear();
    for (int sample = 0; sample < count; ++sample)
    {
        int offset  = sample == fallback ? 4 : 0;
        int padding = sample == fallback ? 4 : 0;
        data.sources[sample]
            = std::make_unique<GuardedTensor>("HWC", nvcv::TYPE_F32, 1, 97, 129, 4, true, offset, padding);
        data.sources[sample]->Set(0, data.values[sample]);
        data.sources[sample]->Upload();
        data.input.pushBack(data.sources[sample]->AsImage(Format(nvcv::TYPE_F32, 4)));
    }
    Stream           stream;
    cvcuda::TvResize operation;
    auto             workspace = cvcuda::AllocateWorkspace(operation.getWorkspaceRequirements(
                    count, data.sourceHeights.data(), data.sourceWidths.data(), data.destinationHeights.data(),
                    data.destinationWidths.data(), 4, mode, true));
    operation(stream.value, workspace.get(), data.input, data.output, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
    cudaGraph_t     graph;
    cudaGraphExec_t executable;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    operation(stream.value, workspace.get(), data.input, data.output, mode, true);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream.value, &graph));
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay)
    {
        for (int sample = 0; sample < count; ++sample)
        {
            data.values[sample] = Input<float>(97, 129, 4, 9876 + sample + replay * count,
                                               replay ? Pattern::Cancellation : Pattern::Random);
            data.sources[sample]->Set(0, data.values[sample]);
            data.sources[sample]->Upload();
            nvcv::ImageBatchVarShape input(1);
            nvcv::ImageBatchVarShape output(1);
            input.pushBack(data.input[sample]);
            output.pushBack(data.singletonOutput[sample]);
            operation(stream.value, workspace.get(), input, output, mode, true);
        }
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(executable, stream.value));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.value));
        ASSERT_NO_FATAL_FAILURE(CheckAntialiasBatchOutputs(data, sizes, 4, mode, false, replay));
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(executable));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
}

TEST(OpTvResize, antialias_varshape_float4_aligned_and_fallback_graph)
{
    for (auto mode : {NVCV_INTERP_LINEAR, NVCV_INTERP_CUBIC})
        for (int count : {31, 32, 33})
            for (int fallback : {-1, 0, count - 1})
                ASSERT_NO_FATAL_FAILURE(CheckPackedFloat4Batch(mode, count, fallback));
}

} // namespace
